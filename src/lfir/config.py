"""Paths and the experiment grid. Change things here, not inside scripts."""
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW_CSV = ROOT / "data" / "raw" / "delhimetrorail.csv"
CORPUS_CSV = ROOT / "data" / "processed" / "corpus.csv"
LEXICON = ROOT / "resources" / "lexicon.json"
STATION_LINES = ROOT / "resources" / "station_lines.csv"
QUERIES = ROOT / "queries"
INDEX_DIR = ROOT / "indexes"
RUN_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"

# ---- Experiment grid: 2 x 2 x 2 indexes x 3 ranking models = 24 runs ----
TOKENIZERS = ["standard", "attribute"]
STEMMERS = ["none", "porter"]
STOPWORDS = ["kept", "removed"]
WMODELS = ["Tf", "TF_IDF", "BM25"]          # add "DPH" for a free extra baseline

NUM_RESULTS = 100   # retrieve this many, evaluate the top 5/10
POOL_DEPTH = 5      # pooling depth for grade-1 judgments (all metrics stop at rank 5)


def index_configs():
    """All (tokenizer, stemmer, stopwords) combinations."""
    return list(product(TOKENIZERS, STEMMERS, STOPWORDS))


def index_name(tok: str, stem: str, stop: str) -> str:
    return f"{tok}__stem-{stem}__stop-{stop}"
