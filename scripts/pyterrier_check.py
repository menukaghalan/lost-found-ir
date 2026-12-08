"""
E8: cross-check the from-scratch engine against Terrier (via PyTerrier).

The course asks for "the Terrier platform (or similar)".  The engine in lfir/ is written from scratch, so this
script runs the same collection through Terrier itself and puts the numbers side by side: standard English
tokeniser x {no stemming, Porter} x {stopwords kept, removed} x {Tf, TF_IDF, BM25} = 12 configurations, evaluated
with the same lfir.metrics code and the same qrels.

    pip install python-terrier        (needs Java 11+ on PATH; not in requirements.txt because the app does not need it)
    python scripts/pyterrier_check.py

Writes results/e8_pyterrier_check.csv.  The two systems are not expected to agree to the last digit:
  * Terrier's TF_IDF is Robertson tf x idf, ours is cosine lnc.ltc;
  * Terrier's stopword list is the general English one, ours adds a few domain words ("lost", "found", ...);
  * Terrier's English tokeniser drops some numeric tokens, ours keeps every alphanumeric run.
What should agree is the ordering of the design choices.
"""
import csv, os, re, shutil, sys, tempfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pandas as pd                                    # noqa: E402
import pyterrier as pt                                 # noqa: E402

from lfir.engine import Index                          # noqa: E402
from lfir.metrics import evaluate_query, mean          # noqa: E402

K, DEPTH = 5, 100
SHOW = ["NDCG@5", "MRR", "Success@5", "P@5", "R@5"]
OURS = {"Tf": "tf", "TF_IDF": "tfidf", "BM25": "bm25"}


def load(folder="data"):
    docs = list(csv.DictReader(open(f"{folder}/found_items.csv")))
    qs = list(csv.DictReader(open(f"{folder}/lost_reports.csv")))
    qr = defaultdict(dict)
    for r in csv.DictReader(open(f"{folder}/qrels.csv")):
        qr[r["qid"]][r["docno"]] = int(r["grade"])
    return docs, qs, qr


def sanitise(text):
    """Terrier's query parser rejects punctuation such as apostrophes and slashes."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def main():
    docs, queries, qrels = load()
    if not pt.java.started():
        pt.java.init()
    topics = pd.DataFrame([dict(qid=q["qid"], query=sanitise(q["text"])) for q in queries])
    tmp = tempfile.mkdtemp(prefix="lfir_terrier_")
    rows = []
    try:
        for stem in (None, "porter"):
            for stop in (None, "terrier"):
                path = os.path.join(tmp, f"idx_{stem or 'nostem'}_{stop or 'nostop'}")
                indexer = pt.terrier.IterDictIndexer(path, meta={"docno": 20}, stemmer=stem, stopwords=stop,
                                                     tokeniser="english")
                ref = indexer.index(dict(docno=d["docno"], text=d["text"]) for d in docs)
                ours = Index(docs, "standard", stop=bool(stop), stem=bool(stem))
                for wmodel in ("Tf", "TF_IDF", "BM25"):
                    res = pt.terrier.Retriever(ref, wmodel=wmodel, num_results=DEPTH).transform(topics)
                    runs = defaultdict(list)
                    for qid, docno in zip(res.sort_values(["qid", "rank"])["qid"], res.sort_values(["qid", "rank"])["docno"]):
                        runs[qid].append(docno)
                    # queries with no results score 0 and still count
                    t = mean([evaluate_query(runs.get(q["qid"], []), qrels[q["qid"]], K) for q in queries])
                    o = mean([evaluate_query([d for d, _ in ours.search(q["text"], OURS[wmodel], k=DEPTH)],
                                             qrels[q["qid"]], K) for q in queries])
                    row = dict(stemming=bool(stem), stopwords=bool(stop), model=wmodel)
                    for m in SHOW:
                        row[f"terrier_{m}"] = round(t[m], 4)
                        row[f"ours_{m}"] = round(o[m], 4)
                    rows.append(row)
                    print(f"stem={bool(stem)!s:5} stop={bool(stop)!s:5} {wmodel:6}  Terrier NDCG@5 {t['NDCG@5']:.4f}  "
                          f"ours {o['NDCG@5']:.4f}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs("results", exist_ok=True)
    with open("results/e8_pyterrier_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/e8_pyterrier_check.csv")


if __name__ == "__main__":
    main()
