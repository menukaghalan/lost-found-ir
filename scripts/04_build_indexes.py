"""Build all 8 index variants (tokenizer x stemming x stopwords)."""
import argparse
import time

from lfir import config
from lfir.pipeline import load_corpus, make_preprocessor
from lfir.retrieval import build_index

ap = argparse.ArgumentParser()
ap.add_argument("--overwrite", action="store_true", help="rebuild even if an index exists "
                "(do this after every lexicon change)")
args = ap.parse_args()

corpus = load_corpus()
for tok, stem, stop in config.index_configs():
    t0 = time.time()
    path = build_index(corpus, make_preprocessor(tok, corpus), tok, stem, stop, overwrite=args.overwrite)
    print(f"{path.name:45s} {time.time() - t0:5.1f}s")
