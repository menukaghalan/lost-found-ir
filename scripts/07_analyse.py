"""Tables for the report: main effects, one-factor-at-a-time significance, per-tag results.

  python scripts/07_analyse.py --split dev --metric MRR
Writes results/<split>_analysis.md
"""
import argparse

import pandas as pd

from lfir import config
from lfir.metrics import METRICS, main_effects, paired_test

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], required=True)
ap.add_argument("--metric", default="MRR", choices=METRICS)
args = ap.parse_args()
m = args.metric

grid = pd.read_csv(config.RESULTS_DIR / f"{args.split}_grid.csv")
pq = pd.read_csv(config.RESULTS_DIR / f"{args.split}_perquery.csv", dtype={"qid": str})
pq["tags"] = pq["tags"].fillna("")

BASE = {"tokenizer": "standard", "stemmer": "none", "stopwords": "kept", "wmodel": "BM25", "rerank": "no"}
CHANGES = {"tokenizer": "attribute", "stemmer": "porter", "stopwords": "removed", "rerank": "yes"}


def system(**f):
    sel = pq
    for k, v in f.items():
        sel = sel[sel[k] == v]
    return sel


lines = [f"# Analysis: {args.split} split, metric {m}\n"]

no_rr = grid[grid["rerank"] == "no"]
lines += ["## Main effects (first-stage runs, averaged over the other factors)\n",
          main_effects(no_rr, m).to_markdown(index=False), ""]

lines += ["## Ranking models (all first-stage runs)\n",
          no_rr.groupby("wmodel")[METRICS].mean().round(4).to_markdown(), ""]

rows = []
base = system(**BASE)
for factor, level in CHANGES.items():
    alt = system(**{**BASE, factor: level})
    if not alt.empty:
        rows.append({"change from baseline": f"{factor} -> {level}", **paired_test(base, alt, m)})
for wm in config.WMODELS:
    if wm != BASE["wmodel"]:
        alt = system(**{**BASE, "wmodel": wm})
        if not alt.empty:
            rows.append({"change from baseline": f"wmodel -> {wm}", **paired_test(base, alt, m)})
lines += ["## One factor at a time vs baseline (standard, no stem, stopwords kept, BM25)\n",
          pd.DataFrame(rows).round(4).to_markdown(index=False), ""]

best = grid.sort_values(m, ascending=False).iloc[0]
best_f = {k: best[k] for k in ["tokenizer", "stemmer", "stopwords", "wmodel", "rerank"]}
lines += [f"## Best system by {m}\n", ", ".join(f"{k}={v}" for k, v in best_f.items()),
          f"\n{m} = {best[m]:.4f}\n"]

tagged = []
for name, sel in (("baseline", base), ("best", system(**best_f))):
    long = sel.assign(tag=sel["tags"].str.split(";")).explode("tag")
    long = long[long["tag"].str.len() > 0]
    tagged.append(long.groupby("tag")[m].agg(["mean", "count"]).rename(
        columns={"mean": f"{name} {m}", "count": "queries"}))
if tagged and not tagged[0].empty:
    t = tagged[0].join(tagged[1].drop(columns="queries"))
    lines += ["## Per-tag results: where does the best system win?\n", t.round(3).to_markdown(), ""]

out = config.RESULTS_DIR / f"{args.split}_analysis.md"
out.write_text("\n".join(lines))
print("\n".join(lines))
print(f"\nSaved {out.relative_to(config.ROOT)}")
