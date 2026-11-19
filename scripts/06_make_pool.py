"""Pooling for grade-1 ("plausible match") judgments.

  python scripts/06_make_pool.py --split dev            # write the judging sheet
  ... two people fill the `grade` column with 0 or 1 ...
  python scripts/06_make_pool.py --split dev --merge    # add judgments to qrels.txt

Depth defaults to 5: every metric is cut at rank 5, so deeper judgments change nothing.
The `suggest` column is a hint (same item type AND colour family); judges decide.
"""
import argparse

import pandas as pd

from lfir import config
from lfir.metrics import read_qrels, write_qrels
from lfir.pipeline import load_corpus, make_locator, split_paths
from lfir.topics import make_pool, merge_judgments, read_topics

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], required=True)
ap.add_argument("--depth", type=int, default=config.POOL_DEPTH)
ap.add_argument("--merge", action="store_true")
args = ap.parse_args()

paths = split_paths(args.split)
sheet_path = config.QUERIES / "worksheets" / f"{args.split}_pool.csv"
qrels = read_qrels(paths["qrels"])

if args.merge:
    sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    merged = merge_judgments(qrels, sheet)
    write_qrels(merged, paths["qrels"])
    print(merged["label"].value_counts().sort_index().rename("qrels per grade").to_string())
    raise SystemExit

runs = []
for f in sorted((config.RUN_DIR / args.split).glob("*.run")):
    r = pd.read_csv(f, sep=r"\s+", header=None, names=["qid", "q0", "docno", "rank", "score", "tag"],
                    dtype={"qid": str, "docno": str})
    runs.append(r.assign(rank=r["rank"] - 1))
if not runs:
    raise SystemExit(f"No runs in runs/{args.split}/. Run scripts/05_run_experiments.py first.")

corpus = load_corpus()
sheet = make_pool(runs, read_topics(paths["topics"]), qrels, corpus, depth=args.depth)

loc = make_locator(corpus)
def kinds(text, prefix):
    return {t for t in loc.attribute_set(text) if t.startswith(prefix)}
sheet["suggest"] = [
    int(bool(kinds(q, "type") & kinds(d, "type")) and bool(kinds(q, "col") & kinds(d, "col")))
    for q, d in zip(sheet["query"], sheet["item_name"] + " " + sheet["description"])
]
sheet.to_csv(sheet_path, index=False)
print(f"{len(sheet)} pairs to judge ({sheet['qid'].nunique()} queries, "
      f"{sheet['suggest'].sum()} suggested as plausible) -> {sheet_path.relative_to(config.ROOT)}")
