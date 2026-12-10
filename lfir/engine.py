"""
Inverted index + ranking models, written from scratch so every component can be explained.

Ranking models (score_weights)
  TF      : sum_t w_q(t) * tf(t,d)
  TF-IDF  : cosine between (1+log tf)*idf vectors (lnc.ltc)
  BM25    : sum_t w_q(t) * idf(t) * tf*(k1+1) / (tf + k1*(1-b+b*|d|/avgdl))

Query-side extensions
  RM3 (pseudo-relevance feedback): take the top-F documents of a first BM25 pass, build a relevance model
      P(t|R) ~ sum_d P(t|d) * score(d), keep its top-T terms and interpolate with the original query:
      q' = (1-alpha) * q + alpha * expansion.
  Field boost: multiply the weight of attribute tokens (e.g. TYPE_x x3).
  Temporal: drop impossible items (found >1 day before the loss) and add lam * exp(-gap/tau).
"""
import math
from collections import Counter, defaultdict
from datetime import date

from .analysis import TOKENIZERS, analyse


class Index:
    def __init__(self, docs, tokenizer="attribute", stop=True, stem=True):
        """docs: iterable of dicts with keys docno, text, date (ISO string)."""
        self.tokenizer_name = tokenizer
        self.tok = TOKENIZERS[tokenizer]()
        self.stop, self.stem = stop, stem
        docs = list(docs)
        self.docnos = [d["docno"] for d in docs]
        self.pos = {d: i for i, d in enumerate(self.docnos)}
        self.texts = [d["text"] for d in docs]
        self.dates = [date.fromisoformat(d["date"]) for d in docs]
        self.postings = defaultdict(dict)          # term -> {doc_idx: tf}
        self.doc_tf = []                           # doc_idx -> Counter (needed by RM3)
        self.doclen = []
        for i, d in enumerate(docs):
            c = Counter(self.terms(d["text"], d["date"]))
            self.doc_tf.append(c)
            self.doclen.append(sum(c.values()))
            for t, n in c.items():
                self.postings[t][i] = n
        self.N = len(docs)
        self.avgdl = (sum(self.doclen) / self.N) if self.N else 1.0
        self.df = {t: len(p) for t, p in self.postings.items()}
        norms = [0.0] * self.N
        for t, p in self.postings.items():
            idf = math.log(self.N / self.df[t])
            for i, tf in p.items():
                norms[i] += ((1 + math.log(tf)) * idf) ** 2
        self.norm = [math.sqrt(x) or 1.0 for x in norms]

    # ------------------------------------------------------------------ text pipeline
    def terms(self, text, ref=None):
        """ref: the text's own date (document date / query date), for dates written without a year."""
        toks = analyse(self.tok.tokenize(text, ref), self.stop, self.stem)
        return self.tok.post(toks) if hasattr(self.tok, "post") else toks

    @property
    def vocab_size(self):
        return len(self.postings)

    def bm25_idf(self, t):
        df = self.df.get(t, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    # ------------------------------------------------------------------ scoring
    def score_weights(self, q, model="bm25", k1=1.2, b=0.75):
        """q: dict term -> query weight.  Returns dict doc_idx -> score."""
        scores = defaultdict(float)
        if model == "tf":
            for t, w in q.items():
                for i, tf in self.postings.get(t, {}).items():
                    scores[i] += w * tf
        elif model == "tfidf":
            qn = 0.0
            for t, w in q.items():
                if t not in self.df:
                    continue
                idf = math.log(self.N / self.df[t])
                wq = ((1 + math.log(w)) if w >= 1 else w) * idf
                qn += wq * wq
                for i, tf in self.postings[t].items():
                    scores[i] += wq * (1 + math.log(tf)) * idf
            qn = math.sqrt(qn) or 1.0
            for i in scores:
                scores[i] /= self.norm[i] * qn
        elif model == "bm25":
            for t, w in q.items():
                if t not in self.df:
                    continue
                idf = self.bm25_idf(t)
                for i, tf in self.postings[t].items():
                    scores[i] += w * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.doclen[i] / self.avgdl))
        else:
            raise ValueError(f"unknown model {model}")
        return scores

    def query_weights(self, text, field_boost=None, ref=None):
        q = Counter(self.terms(text, ref))
        if field_boost:
            q = Counter({t: c * field_boost.get(t.split("_")[0], 1) if t[:1].isupper() else c for t, c in q.items()})
        return dict(q)

    def rm3(self, q, model="bm25", fb_docs=5, fb_terms=10, alpha=0.3, **kw):
        first = self.score_weights(q, model, **kw)
        top = sorted(first.items(), key=lambda x: -x[1])[:fb_docs]
        if not top:
            return q
        total = sum(s for _, s in top) or 1.0
        rel = defaultdict(float)
        for i, s in top:
            dl = self.doclen[i] or 1
            for t, tf in self.doc_tf[i].items():
                rel[t] += (tf / dl) * (s / total)
        exp = dict(sorted(rel.items(), key=lambda x: -x[1])[:fb_terms])
        z = sum(exp.values()) or 1.0
        qz = sum(q.values()) or 1.0
        out = defaultdict(float)
        for t, w in q.items():
            out[t] += (1 - alpha) * w / qz
        for t, w in exp.items():
            out[t] += alpha * w / z
        return dict(out)

    def search(self, query, model="bm25", k=10, query_date=None, temporal=False, lam=3.0, tau=3.0,
               reverse=False, rm3=False, field_boost=None, rm3_args=None, **kw):
        """Rank documents for a free-text query.
        reverse=False: query is a LOST report and docs are FOUND items (found date should be >= lost date).
        reverse=True : query is a FOUND item and docs are LOST reports (lost date should be <= found date)."""
        if self.N == 0:
            return []
        q = self.query_weights(query, field_boost, ref=query_date)
        if rm3:
            q = self.rm3(q, model, **(rm3_args or {}), **kw)
        scores = self.score_weights(q, model, **kw)
        if temporal and query_date is not None:
            qd = date.fromisoformat(query_date) if isinstance(query_date, str) else query_date
            for i in list(scores):
                gap = (qd - self.dates[i]).days if reverse else (self.dates[i] - qd).days
                if gap < -1:
                    del scores[i]
                else:
                    scores[i] += lam * math.exp(-max(gap, 0) / tau)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.docnos[i], s) for i, s in ranked]
