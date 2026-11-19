"""Load the Delhi Metro found-item log, clean it, and mask personal names."""
from __future__ import annotations

import re

import pandas as pd

NULLS = {"", "[NULL]", "NULL", "NAN", "NONE", "-", "NA", "N/A"}

# Honorific followed by a name: "MR. NARESH PASWAN", "SMT SUNITA DEVI"
_TITLED_NAME = re.compile(
    r"\b(MR|MRS|MS|MISS|DR|SH|SHRI|SMT|KUMARI|KM)\b\.?\s+[A-Z][A-Z.]*(?:\s+[A-Z][A-Z.]*){0,3}"
)
# "<document> OF <name>" with no title: "BANK CARDS OF SANJAY YADAV"
_DOC_OF_NAME = re.compile(
    r"\b(CARDS?|DOCUMENTS?|DL|PASSPORT|LICEN[CS]E|ID|AADHAA?R|PAN|BAG|PURSE|WALLET)\s+OF\s+"
    r"(?!\[NAME\])([A-Z][A-Z.]*(?:\s+[A-Z][A-Z.]*){0,3})"
)
# Long digit runs (card / ID / phone numbers)
_LONG_NUMBER = re.compile(r"\b\d[\d\s-]{6,}\d\b")


def mask_names(text: str) -> str:
    """Heuristic PII masking. Spot-check the output by hand before submitting."""
    if not text:
        return text
    t = _TITLED_NAME.sub("[NAME]", text)
    t = _DOC_OF_NAME.sub(lambda m: f"{m.group(1)} OF [NAME]", t)
    t = _LONG_NUMBER.sub("[NUMBER]", t)
    return t


def _clean_field(value) -> str:
    if pd.isna(value):
        return ""
    s = re.sub(r"\s+", " ", str(value)).strip()
    return "" if s.upper() in NULLS else s


def load_raw(path) -> pd.DataFrame:
    """Read the Kaggle CSV. Expected columns:
    item_name, description, item_quantity, station_name, receiving_date, receiving_time
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"item_name", "description", "station_name", "receiving_date"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df


def build_corpus(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per found item with a stable docno and a masked text field."""
    out = pd.DataFrame()
    out["item_name"] = raw["item_name"].map(_clean_field).map(mask_names)
    out["description"] = raw["description"].map(_clean_field).map(mask_names)
    out["station"] = raw["station_name"].map(_clean_field)
    out["found_date"] = pd.to_datetime(
        raw["receiving_date"].map(_clean_field), format="%d/%m/%Y", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    out["found_time"] = raw.get("receiving_time", pd.Series([""] * len(raw))).map(_clean_field)
    out["quantity"] = raw.get("item_quantity", pd.Series([""] * len(raw))).map(_clean_field)

    out = out[out["item_name"] != ""].reset_index(drop=True)
    out.insert(0, "docno", [f"DM{i:05d}" for i in range(1, len(out) + 1)])
    # The text that gets indexed (standard condition). The station is part of the record.
    # Mask placeholders are kept for display but not indexed.
    text = out["item_name"] + " " + out["description"] + " " + out["station"]
    out["text"] = text.str.replace(r"\[(NAME|NUMBER)\]", " ", regex=True).str.split().str.join(" ")
    return out


def corpus_stats(corpus: pd.DataFrame) -> dict:
    """Numbers for the report's data section."""
    lengths = corpus["text"].str.split().str.len()
    return {
        "documents": len(corpus),
        "empty_description_pct": round(100 * (corpus["description"] == "").mean(), 1),
        "mean_tokens": round(lengths.mean(), 2),
        "median_tokens": float(lengths.median()),
        "max_tokens": int(lengths.max()),
        "stations": corpus["station"].nunique(),
        "distinct_item_names": corpus["item_name"].nunique(),
        "date_min": corpus["found_date"].min(),
        "date_max": corpus["found_date"].max(),
        "exact_duplicate_texts_pct": round(100 * corpus.duplicated(["item_name", "description"]).mean(), 1),
    }
