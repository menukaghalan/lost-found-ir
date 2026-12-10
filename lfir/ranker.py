"""
Two-stage matcher: candidate generation + learning-to-rank re-ranking.

Stage 1 (recall)    : union of the top-50 attribute-aware BM25 results and the top-20 character-3-gram
                      BM25 results.  The n-gram index catches typos the lexicon misses.
Stage 2 (precision) : a LightGBM model scores every candidate from ~25 features: lexical scores from
                      both indexes, exact / similar / conflicting attributes (type, colour, brand, building
                      incl. adjacency), and the date gap.  The model outputs P(true match), which the app
                      shows as a confidence percentage.

Without a trained model the matcher falls back to the hand-tuned "BM25 + date prior" from the experiments.
"""
import math
import os

import numpy as np

from .analysis import attributes
from .campus import buildings_adjacent, colors_similar
from .engine import Index

FEATURES = [
    "bm25_attr", "bm25_attr_rel", "inv_rank_attr", "bm25_char", "bm25_char_rel", "inv_rank_char", "tfidf_attr",
    "type_match", "type_conflict", "q_has_type",
    "color_match", "color_similar", "color_conflict",
    "brand_match", "brand_conflict",
    "loc_match", "loc_adjacent", "loc_conflict",
    "date_gap", "date_impossible", "date_decay",
    "n_exact_attr", "n_conflicts", "doc_len", "query_len",
]


def _date_gap(qdate, ddate, reverse):
    return (qdate - ddate).days if reverse else (ddate - qdate).days


def attr_signals(qa, da):
    """Exact / similar / conflicting attribute comparisons between two attribute dicts."""
    f = {}
    for field, key in (("TYPE", "type"), ("BRAND", "brand")):
        both = bool(qa[field]) and bool(da[field])
        f[f"{key}_match"] = float(bool(qa[field] & da[field]))
        f[f"{key}_conflict"] = float(both and not (qa[field] & da[field]))
    f["q_has_type"] = float(bool(qa["TYPE"]))
    cm = bool(qa["COLOR"] & da["COLOR"])
    cs = (not cm) and any(colors_similar(a, b) for a in qa["COLOR"] for b in da["COLOR"])
    f["color_match"], f["color_similar"] = float(cm), float(cs)
    f["color_conflict"] = float(bool(qa["COLOR"]) and bool(da["COLOR"]) and not cm and not cs)
    lm = bool(qa["LOC"] & da["LOC"])
    la = (not lm) and any(buildings_adjacent(a, b) for a in qa["LOC"] for b in da["LOC"])
    f["loc_match"], f["loc_adjacent"] = float(lm), float(la)
    f["loc_conflict"] = float(bool(qa["LOC"]) and bool(da["LOC"]) and not lm and not la)
    f["n_exact_attr"] = f["type_match"] + f["color_match"] + f["brand_match"] + f["loc_match"]
    f["n_conflicts"] = f["type_conflict"] + f["color_conflict"] + f["brand_conflict"] + f["loc_conflict"]
    return f


class Matcher:
    def __init__(self, docs, model_path=None, k_attr=50, k_char=20):
        docs = list(docs)
        self.docs = {d["docno"]: d for d in docs}
        self.attr = Index(docs, "attribute", stop=True, stem=True)
        self.char = Index(docs, "char3", stop=True, stem=False)
        self.doc_attrs = {d["docno"]: attributes(d["text"], d["date"]) for d in docs}
        self.k_attr, self.k_char = k_attr, k_char
        self.model = None
        if model_path and os.path.exists(model_path):
            from .lgbm_lite import load       # lightgbm if installed, else a NumPy reader of the same file
            self.model = load(model_path)

    def __len__(self):
        return len(self.docs)

    # ------------------------------------------------------------------ features
    def featurize(self, query, qdate, reverse=False):
        """Return (docnos, feature matrix, query attributes) for the candidate pool of one query."""
        from datetime import date as _d
        qdate = _d.fromisoformat(qdate) if isinstance(qdate, str) else qdate
        a_hits = self.attr.search(query, "bm25", k=self.k_attr, query_date=qdate)
        c_hits = self.char.search(query, "bm25", k=self.k_char, query_date=qdate)
        pool = list(dict.fromkeys([d for d, _ in a_hits] + [d for d, _ in c_hits]))
        if not pool:
            return [], np.zeros((0, len(FEATURES))), attributes(query, qdate)
        a_s, c_s = dict(a_hits), dict(c_hits)
        a_rank = {d: r for r, (d, _) in enumerate(a_hits, 1)}
        c_rank = {d: r for r, (d, _) in enumerate(c_hits, 1)}
        # exact scores for pool members that fell outside one of the top-k lists
        qa_w, qc_w = self.attr.query_weights(query, ref=qdate), self.char.query_weights(query, ref=qdate)
        full_a = self.attr.score_weights(qa_w, "bm25")
        full_c = self.char.score_weights(qc_w, "bm25")
        full_t = self.attr.score_weights(qa_w, "tfidf")
        a_max = max(full_a.values(), default=1.0) or 1.0
        c_max = max(full_c.values(), default=1.0) or 1.0
        qa = attributes(query, qdate)
        qlen = len(self.attr.terms(query, qdate))
        rows = []
        for d in pool:
            ai, ci = self.attr.pos[d], self.char.pos[d]
            gap = _date_gap(qdate, self.attr.dates[ai], reverse)
            f = dict(bm25_attr=full_a.get(ai, 0.0), bm25_attr_rel=full_a.get(ai, 0.0) / a_max,
                     inv_rank_attr=1.0 / a_rank[d] if d in a_rank else 0.0,
                     bm25_char=full_c.get(ci, 0.0), bm25_char_rel=full_c.get(ci, 0.0) / c_max,
                     inv_rank_char=1.0 / c_rank[d] if d in c_rank else 0.0,
                     tfidf_attr=full_t.get(ai, 0.0),
                     date_gap=float(max(min(gap, 30), -30)), date_impossible=float(gap < -1),
                     date_decay=math.exp(-gap / 3.0) if gap >= 0 else (0.5 if gap >= -1 else 0.0),
                     doc_len=float(self.attr.doclen[ai]), query_len=float(qlen))
            f.update(attr_signals(qa, self.doc_attrs[d]))
            rows.append([f[k] for k in FEATURES])
        return pool, np.array(rows, dtype=float), qa

    # ------------------------------------------------------------------ ranking
    def rank(self, query, qdate, reverse=False, k=5):
        """Return up to k dicts: docno, confidence (0-1), features (dict), explanation (list)."""
        pool, X, qa = self.featurize(query, qdate, reverse)
        if not pool:
            return []
        if self.model is not None:
            scores = self.model.predict(X)
        else:   # fallback: BM25 + date prior, impossible dates removed
            i_b, i_dec, i_imp = FEATURES.index("bm25_attr"), FEATURES.index("date_decay"), FEATURES.index("date_impossible")
            scores = X[:, i_b] + 3.0 * X[:, i_dec] - 1e6 * X[:, i_imp]
        order = np.argsort(-scores)
        out = []
        for j in order:
            if len(out) >= k:
                break
            feats = dict(zip(FEATURES, X[j]))
            if feats["date_impossible"]:
                continue
            conf = float(scores[j]) if self.model is not None else float(1 / (1 + math.exp(-(scores[j] - 15) / 4)))
            out.append(dict(docno=pool[j], confidence=conf, features=feats,
                            explanation=explain(qa, self.doc_attrs[pool[j]], feats, reverse)))
        return out


def explain(qa, da, f, reverse=False):
    """Human-readable reasons, each (status, label, detail) with status in ok / partial / bad."""
    out = []
    def show(vals):
        return ", ".join(sorted(v.replace("_", " ") for v in vals))
    if f["type_match"]:
        out.append(("ok", "Item type", show(qa["TYPE"] & da["TYPE"])))
    elif f["type_conflict"]:
        out.append(("bad", "Item type", f"{show(qa['TYPE'])} vs {show(da['TYPE'])}"))
    if f["color_match"]:
        out.append(("ok", "Colour", show(qa["COLOR"] & da["COLOR"])))
    elif f["color_similar"]:
        out.append(("partial", "Colour", f"similar: {show(qa['COLOR'])} / {show(da['COLOR'])}"))
    elif f["color_conflict"]:
        out.append(("bad", "Colour", f"{show(qa['COLOR'])} vs {show(da['COLOR'])}"))
    if f["brand_match"]:
        out.append(("ok", "Brand", show(qa["BRAND"] & da["BRAND"])))
    elif f["brand_conflict"]:
        out.append(("bad", "Brand", f"{show(qa['BRAND'])} vs {show(da['BRAND'])}"))
    if f["loc_match"]:
        out.append(("ok", "Place", show(qa["LOC"] & da["LOC"])))
    elif f["loc_adjacent"]:
        out.append(("partial", "Place", f"nearby: {show(qa['LOC'])} / {show(da['LOC'])}"))
    elif f["loc_conflict"]:
        out.append(("bad", "Place", f"{show(qa['LOC'])} vs {show(da['LOC'])}"))
    g = int(f["date_gap"])
    if f["date_impossible"]:
        out.append(("bad", "Date", "dates don't line up"))
    else:
        n = "30+ days" if abs(g) >= 30 else f"{abs(g)} day{'s' if abs(g) != 1 else ''}"
        if g == 0:
            when = "same day"
        elif not reverse:
            when = f"found {n} {'after' if g > 0 else 'before'} the loss"
        else:
            when = f"lost {n} {'before' if g > 0 else 'after'} it was found"
        out.append(("ok" if 0 <= g <= 3 else "partial", "Date", when))
    if f["bm25_char_rel"] > 0.6 and not f["type_match"]:
        out.append(("partial", "Wording", "similar spelling"))
    return out
