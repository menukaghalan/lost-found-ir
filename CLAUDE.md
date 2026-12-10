# CLAUDE.md — Lost-and-Found Matching (IR Project B)

Context for Claude working in this repo. Read it fully before changing anything.

> **Status note (updated 2026-12-09): sections 3–8 describe the ORIGINAL plan, not the code.** The `br2` rewrite
> replaced the Delhi Metro data and the PyTerrier pipeline (`src/lfir/`, `scripts/00…07`) with a synthetic WMU
> collection, a from-scratch engine, a LightGBM re-ranker and a Flask app. **The section "Current implementation"
> right below is what the code does.** Sections 1–2 (course requirements and grading) and the rules in section 9
> still apply. Sections 3–8 are kept until the team decides which design the report follows (the original scaffold
> is commit `0e48948`); the human-written dev/test queries they describe do not exist.

## Current implementation (br2) — read this first

Details and results: `README.md`. Branches: `br2` (demo-ready app), `br2-fixes` (fixes on top, PR into `br2`),
`gh-pages` (static site: slides at `/`, browser demo at `/demo/`). `main` still holds only the scaffold.
The site is served publicly from a separate repo, `Raresanju/bronco-lost-found` (`main`), at
https://raresanju.github.io/bronco-lost-found/ — it holds only the site, never the source repo's history.

**Data** (`scripts/data_gen.py`, seed 42; held-out copy in `data/heldout/`, seed 7). 2,000 found items (400 true
matches + 1,600 distractors), 400 lost reports with exactly one true match each, graded qrels: 2 = true match,
1 = same type and colour, found −1…+5 days from the loss. Owners and finders use different vocabularies; the lexicon
deliberately misses some generator words (knapsack, parka, TNF…). The desk an item is held at is the `held_at`
column, never part of the text (until 2026-12-09 it was, and leaked place/brand words into 34% of items).
Regenerating data changes every result: re-run `scripts/run_experiments.py` afterwards.

**Engine** (`lfir/`). `analysis.py`: standard, char-3-gram and attribute-aware tokenizers (lexicon → `TYPE_`,
`COLOR_`, `BRAND_`, `LOC_`, `DATE_yyyymmdd` tokens; typo fixing with a protected-word list), stopwords, Porter stemming.
Dates without a year resolve to the year closest to the text's own date (`ref`): `Index` passes each document's date
and the query date, so pass a `ref` whenever you call `tokenize`, `attributes` or `extract_dates` on dated text.
`engine.py`: inverted index, TF, TF-IDF (lnc.ltc cosine), BM25, RM3, temporal re-rank. `ranker.py`: candidates =
BM25 attribute top 50 ∪ char-3-gram top 20, then LightGBM over 25 features → confidence + explanation chips.
`lgbm_lite.py`: NumPy evaluator of the same model file (browser demo, and fallback when `lightgbm` can't load).

**Experiments** (`scripts/run_experiments.py`, ~2 min): E1 36-config grid, E2 main effects + paired randomization
tests (5,000 trials, so p = 0.0002 is the floor), E2b date-token ablation, E3 BM25 sweep, E4 RM3/field boost, E5
temporal prior, E6 LTR + ablation + hand-rule baseline, E7 held-out collection. Writes `results/`, `figures/`,
`models/ranker.txt`, `models/model_card.json`. E8 (`scripts/pyterrier_check.py`) needs Java and was last run before
the 2026-12-09 data fix.

**Metrics** (`lfir/metrics.py`, cut-off 5): P@5, R@5, F1@5, MAP with relevant = grade ≥ 1; Success@1/5 and MRR on the
true match (grade 2) only; DCG@5/NDCG@5 graded with gain 2^g − 1. Headline (main, 5-fold CV): LTR Success@5 94.0%,
MRR 0.891, NDCG@5 0.776; held-out 94.3% / 0.910 / 0.772.

**App** (`webapp/app.py`, Flask + SQLite, seeded from `data/`): owner tracking links, claims, alerts, staff dashboard
(PIN), insights, JSON API. **Static demo**: `pages/demo/` (+ `scripts/build_pages.py`) runs `lfir` in the browser via
Pyodide over the held-out collection; publish by copying the build to `demo/` on `gh-pages` (README §9).

**Checks**: `pytest -q` (28 tests, incl. lgbm_lite vs LightGBM and the desk/year fixes). The project venv needs
`requirements.txt` + `pytest`; on macOS `brew install libomp` for LightGBM.

## 1. What this project is

A 3-person university **Information Retrieval** group project (Project B: "Development and
Evaluation of an IR system"). We build and evaluate a system that ranks **found-item records**
against a **lost-item report**, so a report like "black backpack near the library" can match a
record logged as "dark laptop bag, engineering building", which keyword search would miss.

The pitch is framed around a campus lost-and-found desk. Because no campus data exists, we
evaluate on a real transit found-item log (Delhi Metro) as a realistic proxy (stations ≈
buildings).

## 2. Course requirements (from the project PDF)

Use the Terrier platform (or similar) to develop and evaluate an IR system:

1. Create or modify an IR system; explain every component or change.
2. At least **two tokenization methods**; a variant may be devised by examining the dataset.
3. **Stemming vs no stemming.**
4. **Stopword removal vs none.**
5. **Different ranking methods:** TF, TF-IDF, etc.
6. **Multiple metrics:** P, R, F, P@rank, DCG, NDCG, …, with interpretation.
7. **Report** ≈ 10 pages incl. figures/tables, 12 pt, single column, single spacing, ≥ 1-inch margins.

Deliverables: report · supplementary files (code + how to run) · presentation/demo ≤ 10 min + Q&A.

| Grading (out of 100, scaled to 30% of course) | Pts |
| --- | --- |
| Complete and functional IR system | 20 |
| Tokenization methods | 10 |
| Stemming vs no stemming | 10 |
| Stopword removal yes vs no | 10 |
| Comparison of ranking methods | 10 |
| Multiple appropriate performance metrics | 10 |
| Interpretation and explanation of results | 10 |
| Final presentation | 20 |

Plagiarism or cheating → 0. Best-presentation award: up to 3% extra credit.

## 3. Data

Source: Kaggle "LostFound" (drishyatomar), MIT licence, 1.33 GB. It is a **bundle of six
unrelated folders**; only `Delhi Metro Dataset/delhimetrorail.csv` is used. The others (a
Laravel app's source code, missing persons, pets, product matching, text similarity) are
ignored.

`delhimetrorail.csv`: ~13.7k rows of **found items only**. Columns: `item_name`, `description`,
`item_quantity`, `station_name`, `receiving_date` (dd/mm/yyyy), `receiving_time`.
Example rows: `BAG | WITH LUNCH BOX | KAROL BAGH | 20/03/2024`,
`MOBILE | ONEPLUS MOBILE | LAJPAT NAGAR`.

Consequences:
- **No lost reports and no ground truth.** We write lost reports (queries) and qrels ourselves.
- **Tiny documents:** ~60% of descriptions are empty; the rest are 2–10 words, ALL CAPS.
- **Many near-duplicates** ("BLACK EARBUDS" × many). Date and station disambiguate, hence the re-ranker.
- **Indian-English vocabulary** (payal = anklet, tiffin = lunch box, dupatta, mangalsutra,
  "cloths"). This is the rubric's "devise a tokenization variant by examining the dataset".
- **Contains real names** ("AADHAR CARD OF MR. …"). They are masked in `data.py`. Raw data is
  git-ignored and must never be committed or quoted in the report or slides.

## 4. Key design decisions (and why)

1. **The attribute-aware tokenizer is the core contribution.** Stemming, stopwords, TF-IDF and
   BM25 cannot match "backpack" to "laptop bag" or "black" to "dark". The tokenizer keeps the
   raw words and **appends canonical attribute tokens**: `typebag`, `coldark`, `brandapple`,
   `stn<station>`, `line<colour>`. These come from `resources/lexicon.json`.
2. **Test-collection protocol** (credibility defence against "you wrote queries your system was
   built to answer"):
   - 150 targets sampled, stratified by item head-noun: **50 dev / 100 test**.
   - The query writer (role A) ≠ the lexicon builder (role B). B sees dev queries only.
   - Each query is tagged: `easy`, `synonym`, `colour-variant`, `vague-location`,
     `brand-only`, `typo`, `no-description`. The per-tag analysis is the main interpretation material.
   - All tuning happens on dev; the **test set is run exactly once** after a freeze.
3. **Graded relevance via pooling (TREC style):** 2 = exact target item; 1 = plausible match
   (same type and colour family, same line or within 3 days); 0 = not relevant. Pool depth 5,
   because every metric is cut at rank 5. Two judges double-label 20 queries and report agreement.
4. **The P@5 trap:** with one grade-2 item per query, P@5 ≤ 0.2. So the grade-2 metrics are
   MRR (headline), R@5 and Success@1. P@5 and F1@5 count grade ≥ 1. nDCG@5 and DCG@5 use the
   graded labels.
5. **Re-ranker (beyond the required grid):** `minmax(score) + w_date·date_match + w_loc·loc_match`.
   `date_match` = found within [−1, +window] days of the reported loss. `loc_match` = 1 for the
   same station, 0.5 for a shared metro line. Defaults: window 3, w_date 0.3, w_loc 0.2. Tune on dev only.
6. **Experiment grid:** tokenizer {standard, attribute} × stemmer {none, porter} × stopwords
   {kept, removed} × wmodel {Tf, TF_IDF, BM25} = 24 runs, each optionally re-ranked.
   Baseline for one-factor-at-a-time tests = standard / none / kept / BM25 / no rerank.
7. **Expected findings (hypotheses to confirm or reject, not assume):** the attribute tokenizer
   gives the largest gain, concentrated in the synonym and colour-variant tags; stemming and
   stopwords change little because documents are short; BM25 ≈ TF-IDF > TF. A null result,
   explained, is a valid finding.

## 5. Repo map

```
src/lfir/
  config.py      paths, experiment grid, NUM_RESULTS=100, POOL_DEPTH=5
  data.py        load_raw, build_corpus (docno DM00001…, text = item+desc+station, masks removed), mask_names, corpus_stats
  preprocess.py  sanitise (standard), AttributePreprocessor (attribute), make_token, station_key, get_preprocessor
  retrieval.py   PyTerrier: init_java, build_index, retriever, search
  rerank.py      date + location re-ranker
  metrics.py     per_query (ir_measures + own F1@5/DCG@5), main_effects, paired_test, read/write qrels and runs
  topics.py      sample_targets, build_topics, make_pool, merge_judgments
  pipeline.py    load_corpus, make_preprocessor, make_locator, split_paths
scripts/         00_check_setup … 07_analyse (numbered pipeline; see README)
resources/       lexicon.json (owner B), station_lines.csv (EMPTY: station,lines as "yellow;blue")
queries/         README.md = query-writing rules; dev/, test/, worksheets/
app/demo.py      Streamlit demo
tests/test_core.py   16 tests, no Java needed
```

Pipeline: `01_prepare_data` → `02_sample_targets` → write worksheets → `03_build_topics --split dev`
→ `04_build_indexes` → `05_run_experiments --split dev --rerank` → `06_make_pool` (judge, then
`--merge`) → `07_analyse --split dev`. Freeze day: `05_run_experiments --split test --rerank --final`.

## 6. Technical notes (easy to get wrong)

- **PyTerrier 1.0 API:** `pt.java.init()`, `pt.terrier.IterDictIndexer(path, meta={"docno":20},
  stemmer=None|"porter", stopwords=None|"terrier", tokeniser="english")`,
  `pt.terrier.Retriever("<index>/data.properties", wmodel="BM25", num_results=100)`.
  `BatchRetrieve` and `pt.init()` are the old names. The index stores its stemmer and stopword
  settings and applies them to queries at retrieval time.
- **Terrier's max term length is 20.** `make_token` hashes long slugs to fit. Attribute tokens
  must be pure alphanumerics (no `_`), or the English tokeniser splits them.
- **Queries must pass through the same preprocessor as the documents.** `search()` handles this.
  Sanitise punctuation; Terrier's query parser rejects characters like apostrophes. Empty
  queries are skipped with a warning.
- In `AttributePreprocessor.attributes`, stations and lines are matched first and their words
  removed, so "red line" doesn't become the colour red. Phrase matching is longest-first and
  non-overlapping.
- **After any lexicon change**, rebuild the indexes: `04_build_indexes.py --overwrite`.
- Metrics: `R(rel=2)@5`, `RR(rel=2)`, `Success(rel=2)@1`, `P(rel=1)@5`, `nDCG@5`. Queries
  with no results score 0 and still count.

## 7. Current status (as of 2026-11-17)

Done:
- Repo scaffold, all modules, scripts, demo, README, query rules, PR template.
- `pytest -q` → 16 passed.
- Scripts 01–07 verified end-to-end on synthetic data with a stand-in scorer.

**Not yet verified:** the PyTerrier and Java parts (`retrieval.py`, `00_check_setup`,
`04_build_indexes`, real runs of `05`, the demo). The authoring sandbox couldn't download the
Terrier jars, so this API code was written against PyTerrier 1.0's source and has never
actually run. **First real task: make these work on a real machine.**

Known gaps / TODO:
- `station_lines.csv` is empty. Fill it for the stations in the sample (from DMRC's official
  site, not memory).
- The lexicon is a starter. Grow it from `01_prepare_data.py`'s top-words output and dev queries.
- Name masking is heuristic. Spot-check the masked rows by hand.
- No lost reports written yet; worksheets are not generated yet.
- Optional extras if time allows: BM25F field weighting (`fields=True` indexer), DPH as a
  fourth model, a dense-retrieval comparison.

## 8. Team, timeline, open questions

Roles: **A** Data & queries (data.py, worksheets, judging) · **B** System (preprocess, lexicon,
retrieval, rerank, demo) · **C** Evaluation & story (runs, metrics, analysis, slides).

Suggested schedule (adjust to the presentation slot):

| Dates | Task |
| --- | --- |
| Nov 17–19 | Clean data |
| Nov 18–22 | Write the 150 lost reports |
| Nov 17–21 | Baseline run |
| Nov 21–27 | Attribute tokenizer, using dev queries only |
| Nov 27–30 | Pool and judge |
| Nov 28–Dec 1 | Full grid and re-ranker |
| **Dec 2** | **Test run, once** |
| Nov 30–Dec 5 | Report and slides |
| Dec 6 | Rehearse the demo |

Open question: the report deadline and presentation date are not in the PDF. Check the
group's registered slot.

Report outline (~10 pp):

| Section | Pages |
| --- | --- |
| Problem | 0.5 |
| Data | 1 |
| Test collection | 1 |
| System | 1.5 |
| Tokenization | 1 |
| Results | 3 |
| Interpretation (per-tag, failure cases, P@5 ceiling, short-document effects) | 1.5 |
| Limitations | 0.5 |

Talk: problem → data and queries → system → one results slide per factor → live demo of the
backpack example → takeaways. Keep a recorded demo as backup.

## 9. Rules for Claude in this repo

- **Never open, read, grep or summarise test queries** (`queries/test/*`,
  `queries/worksheets/test_*`), unless the user explicitly says they are the query writer
  working on them, or that it is freeze day. Reading them while working on the lexicon or
  re-ranker contaminates the evaluation.
- **Never tune anything on test results.** Lexicon, weights and model parameters change based
  on dev only.
- Never commit `data/raw/`, real names, or Kaggle files. Never put real names in the report or slides.
- In the current implementation, `data/heldout/` plays the test set's role: never tune the lexicon, features or
  model on it, and report it separately from the main collection.
- After changing `scripts/data_gen.py`, the lexicon or the ranker features, re-run `scripts/run_experiments.py` and
  update the numbers in `README.md` (and say which collection and configuration they come from).
- Run `pytest -q` after code changes. Add a test for new logic that doesn't need Java.
- Keep metric definitions as in §4. If one changes, say so explicitly, since the report depends on them.
- Don't invent facts about Delhi Metro stations or lines. Ask, or leave a TODO.
- Prefer small, reviewable changes on a branch (the team uses PRs into `main`).
- When reporting results, state the split (dev/test) and the exact system configuration.
