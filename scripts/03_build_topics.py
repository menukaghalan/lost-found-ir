"""Filled worksheet -> queries/<split>/topics.tsv and qrels.txt (grade-2 targets)."""
import argparse

import pandas as pd

from lfir import config
from lfir.metrics import write_qrels
from lfir.pipeline import split_paths
from lfir.topics import build_topics, write_topics

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], required=True)
args = ap.parse_args()

ws = pd.read_csv(config.QUERIES / "worksheets" / f"{args.split}_worksheet.csv", dtype=str, keep_default_na=False)
topics, qrels = build_topics(ws)
p = split_paths(args.split)
p["dir"].mkdir(parents=True, exist_ok=True)
if p["qrels"].exists():
    raise SystemExit(f"{p['qrels']} exists (it may hold pool judgments). Delete it deliberately to rebuild.")
write_topics(topics, p["topics"])
write_qrels(qrels, p["qrels"])
print(f"{len(topics)} topics -> {p['topics'].relative_to(config.ROOT)}")
print(f"{len(qrels)} grade-2 qrels -> {p['qrels'].relative_to(config.ROOT)}")
