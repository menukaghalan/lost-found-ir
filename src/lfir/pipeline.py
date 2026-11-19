"""Shared helpers so every script builds the corpus and preprocessors the same way."""
from __future__ import annotations

import pandas as pd

from . import config
from .preprocess import AttributePreprocessor, get_preprocessor, load_lexicon, load_station_lines


def load_corpus() -> pd.DataFrame:
    if not config.CORPUS_CSV.exists():
        raise SystemExit("No corpus yet. Run: python scripts/01_prepare_data.py")
    return pd.read_csv(config.CORPUS_CSV, dtype=str, keep_default_na=False)


def make_preprocessor(kind: str, corpus: pd.DataFrame):
    return get_preprocessor(kind, stations=sorted(corpus["station"].unique()))


def make_locator(corpus: pd.DataFrame) -> AttributePreprocessor:
    """Reads station/line mentions from a lost report's location field (used by the re-ranker)."""
    return AttributePreprocessor(load_lexicon(config.LEXICON),
                                 stations=sorted(corpus["station"].unique()),
                                 station_lines=load_station_lines(config.STATION_LINES))


def split_paths(split: str) -> dict:
    d = config.QUERIES / split
    return {"dir": d, "topics": d / "topics.tsv", "qrels": d / "qrels.txt"}
