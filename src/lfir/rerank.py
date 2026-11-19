"""Date + location re-ranking on top of any first-stage ranking.

final = minmax(score) + w_date * date_match + w_loc * location_match

date_match      1 if the item was found between 1 day before and `window_days`
                after the reported loss date, else 0
location_match  1 for the same station, 0.5 for a shared metro line, else 0

Tune window_days, w_date and w_loc on DEV queries only.
"""
from __future__ import annotations

import pandas as pd

from .preprocess import make_token, station_key


def _minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0 + 1.0


def rerank(results: pd.DataFrame, topics: pd.DataFrame, corpus: pd.DataFrame, locator,
           window_days: int = 3, w_date: float = 0.3, w_loc: float = 0.2) -> pd.DataFrame:
    """
    results  qid, docno, score            (first-stage output)
    topics   qid, lost_date, location     (form fields of the lost report)
    corpus   docno, found_date, station
    locator  an AttributePreprocessor built with the corpus stations, used to read
             station/line tokens out of the free-text `location` field
    """
    if results.empty:
        return results
    df = results[["qid", "docno", "score"]].merge(
        topics[["qid", "lost_date", "location"]], on="qid", how="left"
    ).merge(corpus[["docno", "found_date", "station"]], on="docno", how="left")

    df["base"] = df.groupby("qid")["score"].transform(_minmax)

    delta = (pd.to_datetime(df["found_date"], errors="coerce")
             - pd.to_datetime(df["lost_date"], errors="coerce")).dt.days
    df["date_match"] = ((delta >= -1) & (delta <= window_days)).astype(float)

    q_attrs = {qid: locator.attribute_set(str(loc or ""))
               for qid, loc in topics.set_index("qid")["location"].items()}

    def loc_score(row) -> float:
        attrs = q_attrs.get(row["qid"], set())
        if not attrs or not isinstance(row["station"], str):
            return 0.0
        key = station_key(row["station"])
        if make_token("stn", key) in attrs:
            return 1.0
        doc_lines = {make_token("line", ln) for ln in locator.station_lines.get(key, [])}
        return 0.5 if doc_lines & attrs else 0.0

    df["loc_match"] = df.apply(loc_score, axis=1)
    df["score"] = df["base"] + w_date * df["date_match"] + w_loc * df["loc_match"]
    df = df.sort_values(["qid", "score"], ascending=[True, False])
    df["rank"] = df.groupby("qid").cumcount()
    return df[["qid", "docno", "score", "rank", "date_match", "loc_match"]].reset_index(drop=True)
