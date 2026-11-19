"""Evaluation: per-query metrics, main effects, significance tests.

Relevance grades: 2 = the exact item, 1 = plausible match, 0 = not relevant.

  RR, R@5, Success@1   use grade 2 only (did the owner find THEIR item?)
  P@5, F1@5            count grade >= 1 (how much of the first screen is worth checking)
  nDCG@5, DCG@5        use the graded labels (gain = grade)

Note: with one grade-2 item per query, P@5 at grade 2 can never exceed 0.2.
That is why P@5 counts grade-1 matches too.
"""
from __future__ import annotations

import math

import ir_measures
import pandas as pd
from ir_measures import P, R, RR, Success, nDCG
from scipy import stats

K = 5
IRM = {
    "MRR": RR(rel=2),
    "R@5": R(rel=2) @ K,
    "Success@1": Success(rel=2) @ 1,
    "P@5": P(rel=1) @ K,
    "nDCG@5": nDCG @ K,
}
METRICS = ["MRR", "R@5", "Success@1", "P@5", "F1@5", "nDCG@5", "DCG@5"]


def read_qrels(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["qid", "iter", "docno", "label"],
                     dtype={"qid": str, "docno": str})
    return df[["qid", "docno", "label"]].astype({"label": int})


def write_qrels(qrels: pd.DataFrame, path) -> None:
    q = qrels.sort_values(["qid", "label"], ascending=[True, False])
    with open(path, "w") as f:
        for r in q.itertuples():
            f.write(f"{r.qid} 0 {r.docno} {int(r.label)}\n")


def write_run(run: pd.DataFrame, path, tag: str) -> None:
    with open(path, "w") as f:
        for r in run.sort_values(["qid", "rank"]).itertuples():
            f.write(f"{r.qid} Q0 {r.docno} {int(r.rank) + 1} {float(r.score):.6f} {tag}\n")


def _ranked(run: pd.DataFrame) -> pd.DataFrame:
    run = run.copy()
    if "rank" not in run:
        run["rank"] = run.groupby("qid")["score"].rank(ascending=False, method="first") - 1
    return run.sort_values(["qid", "rank"])


def per_query(run: pd.DataFrame, qrels: pd.DataFrame) -> pd.DataFrame:
    """One row per query in qrels, one column per metric. Missing queries score 0."""
    run = _ranked(run)
    qids = sorted(qrels["qid"].unique())
    out = pd.DataFrame(index=pd.Index(qids, name="qid"), columns=METRICS, dtype=float).fillna(0.0)

    irm_qrels = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    irm_run = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    name_of = {repr(m): name for name, m in IRM.items()}
    for m in ir_measures.iter_calc(list(IRM.values()), irm_qrels, irm_run):
        if m.query_id in out.index:
            out.loc[m.query_id, name_of[repr(m.measure)]] = m.value

    labels = {(r.qid, r.docno): r.label for r in qrels.itertuples()}
    n_rel1 = qrels[qrels["label"] >= 1].groupby("qid").size()
    top = run.groupby("qid").head(K)
    for qid, grp in top.groupby("qid"):
        if qid not in out.index:
            continue
        gains = [labels.get((qid, d), 0) for d in grp["docno"]]
        out.loc[qid, "DCG@5"] = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        hits = sum(g >= 1 for g in gains)
        p, r = hits / K, hits / n_rel1.get(qid, 1)
        out.loc[qid, "F1@5"] = 2 * p * r / (p + r) if p + r else 0.0
    return out.reset_index()


def summarise(perq: pd.DataFrame) -> pd.Series:
    return perq[METRICS].mean()


def main_effects(grid: pd.DataFrame, metric: str, factors=("tokenizer", "stemmer", "stopwords", "wmodel")) -> pd.DataFrame:
    """Mean of `metric` per level of each factor, averaged over all other factors."""
    rows = []
    for f in factors:
        for level, val in grid.groupby(f)[metric].mean().items():
            rows.append({"factor": f, "level": level, metric: round(val, 4)})
    return pd.DataFrame(rows)


def paired_test(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
    """Paired t-test and Wilcoxon signed-rank test on per-query scores (b vs a)."""
    m = a[["qid", metric]].merge(b[["qid", metric]], on="qid", suffixes=("_a", "_b"))
    x, y = m[f"{metric}_a"], m[f"{metric}_b"]
    t = stats.ttest_rel(y, x)
    diff = (y - x)
    w = stats.wilcoxon(y, x) if (diff != 0).any() else None
    return {
        "metric": metric, "n": len(m), "mean_a": x.mean(), "mean_b": y.mean(),
        "delta": y.mean() - x.mean(),
        "t_p": float(t.pvalue) if not math.isnan(t.pvalue) else 1.0,
        "wilcoxon_p": float(w.pvalue) if w is not None else 1.0,
    }
