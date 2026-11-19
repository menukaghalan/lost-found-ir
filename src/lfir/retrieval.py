"""PyTerrier wrapper: build the 8 index variants and retrieve with TF / TF-IDF / BM25.

Needs Java 11+ (PyTerrier downloads the Terrier jars on first start).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def init_java() -> None:
    import pyterrier as pt
    if not pt.java.started():
        pt.java.init()


def build_index(corpus: pd.DataFrame, preprocess, tokenizer: str, stemmer: str,
                stopwords: str, overwrite: bool = False) -> Path:
    """Index `corpus.text` after `preprocess`. Returns the index directory."""
    import pyterrier as pt
    init_java()
    path = config.INDEX_DIR / config.index_name(tokenizer, stemmer, stopwords)
    if (path / "data.properties").exists() and not overwrite:
        return path
    docs = ({"docno": r.docno, "text": preprocess(r.text)} for r in corpus.itertuples())
    indexer = pt.terrier.IterDictIndexer(
        str(path),
        overwrite=True,
        meta={"docno": 20},
        stemmer=None if stemmer == "none" else stemmer,
        stopwords=None if stopwords == "kept" else "terrier",
        tokeniser="english",
    )
    indexer.index(docs)
    return path


def retriever(index_path: Path, wmodel: str, num_results: int = config.NUM_RESULTS):
    """Terrier applies the index's own stemmer/stopword settings to the query."""
    import pyterrier as pt
    init_java()
    return pt.terrier.Retriever(str(Path(index_path) / "data.properties"),
                                wmodel=wmodel, num_results=num_results)


def search(retr, topics: pd.DataFrame, preprocess) -> pd.DataFrame:
    """Run topics (qid, query) through the same preprocessor used for the index."""
    q = topics[["qid", "query"]].copy()
    q["query"] = q["query"].map(preprocess)
    empty = q["query"].str.strip() == ""
    if empty.any():
        print(f"warning: {empty.sum()} queries are empty after preprocessing and are skipped")
        q = q[~empty]
    res = retr.transform(q)
    return res[["qid", "docno", "score", "rank"]]
