"""Building the test collection: target sampling, topics + qrels, pooling.

Workflow (Data & queries role):
  1. sample_targets()   -> worksheets with one found item per row
  2. a human writes the lost report for each row (lost_report, lost_date, location, tags)
  3. build_topics()     -> topics TSV + grade-2 qrels
  4. after first runs: make_pool() -> judging sheet; merge_judgments() -> grade-1 qrels
"""
from __future__ import annotations

import pandas as pd

WORKSHEET_COLS = ["qid", "split", "target_docno", "item_name", "description", "station",
                  "found_date", "lost_report", "lost_date", "location", "tags"]
VALID_TAGS = {"easy", "synonym", "colour-variant", "vague-location", "brand-only", "typo", "no-description"}


def sample_targets(corpus: pd.DataFrame, n: int = 150, dev_n: int = 50, seed: int = 13,
                   min_per_group: int = 2, top_groups: int = 20) -> pd.DataFrame:
    """Stratified sample by item head-noun (last word of item_name: BAG, PURSE, WATCH...)."""
    c = corpus.copy()
    c["group"] = c["item_name"].str.upper().str.split().str[-1]
    counts = c["group"].value_counts()
    keep = set(counts.index[:top_groups])
    c.loc[~c["group"].isin(keep), "group"] = "OTHER"
    shares = c["group"].value_counts(normalize=True)

    picks = []
    for g, share in shares.items():
        k = max(min_per_group, round(n * share))
        pool = c[c["group"] == g]
        picks.append(pool.sample(min(k, len(pool)), random_state=seed))
    s = pd.concat(picks)
    s = s.sample(min(n, len(s)), random_state=seed).reset_index(drop=True)

    s["qid"] = [f"L{i:03d}" for i in range(1, len(s) + 1)]
    s["split"] = "test"
    s.loc[s.sample(min(dev_n, len(s)), random_state=seed + 1).index, "split"] = "dev"
    s = s.rename(columns={"docno": "target_docno"})
    for col in ("lost_report", "lost_date", "location", "tags"):
        s[col] = ""
    return s[WORKSHEET_COLS]


def build_topics(worksheet: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filled worksheet -> (topics, qrels). Raises on rows that are not filled in."""
    ws = worksheet.fillna("")
    empty = ws[ws["lost_report"].str.strip() == ""]["qid"].tolist()
    if empty:
        raise ValueError(f"{len(empty)} rows have no lost_report yet, e.g. {empty[:5]}")
    bad_dates = ws[pd.to_datetime(ws["lost_date"], errors="coerce").isna()]["qid"].tolist()
    if bad_dates:
        raise ValueError(f"lost_date must be YYYY-MM-DD; check {bad_dates[:5]}")
    bad_tags = {t for tags in ws["tags"] for t in str(tags).split(";") if t and t not in VALID_TAGS}
    if bad_tags:
        raise ValueError(f"unknown tags {sorted(bad_tags)}; allowed: {sorted(VALID_TAGS)}")

    topics = ws.rename(columns={"lost_report": "query"})[["qid", "query", "lost_date", "location", "tags"]]
    qrels = pd.DataFrame({"qid": ws["qid"], "docno": ws["target_docno"], "label": 2})
    return topics.reset_index(drop=True), qrels


def read_topics(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def write_topics(topics: pd.DataFrame, path) -> None:
    topics.to_csv(path, sep="\t", index=False)


def make_pool(runs: list[pd.DataFrame], topics: pd.DataFrame, qrels: pd.DataFrame,
              corpus: pd.DataFrame, depth: int = 10) -> pd.DataFrame:
    """Union of the top-`depth` docs from every run, minus docs already judged."""
    tops = pd.concat([r.sort_values(["qid", "rank"]).groupby("qid").head(depth)[["qid", "docno"]]
                      for r in runs]).drop_duplicates()
    judged = set(zip(qrels["qid"], qrels["docno"]))
    tops = tops[[(q, d) not in judged for q, d in zip(tops["qid"], tops["docno"])]]
    sheet = (tops.merge(topics[["qid", "query", "lost_date", "location"]], on="qid")
                 .merge(corpus[["docno", "item_name", "description", "station", "found_date"]], on="docno"))
    sheet["grade"] = ""
    return sheet.sort_values(["qid", "docno"]).reset_index(drop=True)


def merge_judgments(qrels: pd.DataFrame, sheet: pd.DataFrame) -> pd.DataFrame:
    """Add judged pool rows (grade 0 or 1) to the grade-2 qrels."""
    judged = sheet[sheet["grade"].astype(str).str.strip() != ""].copy()
    judged["label"] = judged["grade"].astype(int)
    if (judged["label"] > 1).any():
        raise ValueError("pool judgments should be 0 or 1; grade 2 is reserved for the target item")
    merged = pd.concat([qrels, judged[["qid", "docno", "label"]]])
    return merged.drop_duplicates(["qid", "docno"], keep="first").reset_index(drop=True)
