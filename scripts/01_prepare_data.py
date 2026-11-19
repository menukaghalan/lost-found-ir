"""Raw Kaggle CSV -> data/processed/corpus.csv, plus statistics for the report.

Also prints the most frequent words, which is where the attribute lexicon
(resources/lexicon.json) should come from.
"""
import json
from collections import Counter

from lfir import config
from lfir.data import build_corpus, corpus_stats, load_raw
from lfir.preprocess import sanitise

raw = load_raw(config.RAW_CSV)
corpus = build_corpus(raw)
config.CORPUS_CSV.parent.mkdir(parents=True, exist_ok=True)
corpus.to_csv(config.CORPUS_CSV, index=False)

stats = corpus_stats(corpus)
config.RESULTS_DIR.mkdir(exist_ok=True)
(config.RESULTS_DIR / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))

masked = corpus["description"].str.contains(r"\[NAME\]|\[NUMBER\]", regex=True).sum()
print(f"\nRows with masked names/numbers: {masked}  <- spot-check some by hand")

words = Counter(w for t in (corpus["item_name"] + " " + corpus["description"]) for w in sanitise(t).split())
print("\nTop 80 words (build the lexicon from these):")
print(", ".join(f"{w} {c}" for w, c in words.most_common(80)))
