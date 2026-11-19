"""Run the full grid on one query split and evaluate it.

  python scripts/05_run_experiments.py --split dev --rerank        # iterate freely
  python scripts/05_run_experiments.py --split test --rerank --final   # ONCE, after the freeze

Outputs
  runs/<split>/<system>.run          TREC run files
  results/<split>_grid.csv           one row per system, mean of every metric
  results/<split>_perquery.csv       one row per system x query (for tests and per-tag analysis)
"""
import argparse

import pandas as pd

from lfir import config
from lfir.metrics import METRICS, per_query, read_qrels, write_run
from lfir.pipeline import load_corpus, make_locator, make_preprocessor, split_paths
from lfir.rerank import rerank
from lfir.retrieval import build_index, retriever, search
from lfir.topics import read_topics

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], required=True)
ap.add_argument("--final", action="store_true", help="required for the test split")
ap.add_argument("--rerank", action="store_true", help="also evaluate date+location re-ranking")
ap.add_argument("--window", type=int, default=3)
ap.add_argument("--w-date", type=float, default=0.3)
ap.add_argument("--w-loc", type=float, default=0.2)
args = ap.parse_args()

if args.split == "test" and not args.final:
    raise SystemExit("Test queries are run ONCE, after the lexicon and weights are frozen. "
                     "Add --final if that is now.")

paths = split_paths(args.split)
topics, qrels = read_topics(paths["topics"]), read_qrels(paths["qrels"])
corpus = load_corpus()
locator = make_locator(corpus) if args.rerank else None
run_dir = config.RUN_DIR / args.split
run_dir.mkdir(parents=True, exist_ok=True)

grid, perq = [], []


def record(run, factors):
    name = "__".join(f"{k}-{v}" for k, v in factors.items())
    write_run(run, run_dir / f"{name}.run", name)
    pq = per_query(run, qrels)
    grid.append({**factors, **pq[METRICS].mean().round(4).to_dict()})
    perq.append(pq.assign(system=name, **factors))
    print(f"{name:75s} MRR={pq['MRR'].mean():.3f}  R@5={pq['R@5'].mean():.3f}  nDCG@5={pq['nDCG@5'].mean():.3f}")


for tok, stem, stop in config.index_configs():
    pre = make_preprocessor(tok, corpus)
    idx = build_index(corpus, pre, tok, stem, stop)
    for wm in config.WMODELS:
        run = search(retriever(idx, wm), topics, pre)
        factors = {"tokenizer": tok, "stemmer": stem, "stopwords": stop, "wmodel": wm, "rerank": "no"}
        record(run, factors)
        if args.rerank:
            rr = rerank(run, topics, corpus, locator, args.window, args.w_date, args.w_loc)
            record(rr, {**factors, "rerank": "yes"})

config.RESULTS_DIR.mkdir(exist_ok=True)
pd.DataFrame(grid).to_csv(config.RESULTS_DIR / f"{args.split}_grid.csv", index=False)
out = pd.concat(perq).merge(topics[["qid", "tags"]], on="qid", how="left")
out.to_csv(config.RESULTS_DIR / f"{args.split}_perquery.csv", index=False)
print(f"\nSaved results/{args.split}_grid.csv and results/{args.split}_perquery.csv")
