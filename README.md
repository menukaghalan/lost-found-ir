# Lost-and-Found Matching — IR Project B

An IR system that ranks found-item records against a lost-item report, so that
"I lost my **black backpack** near the library" can still find a record logged
as "**dark laptop bag**, engineering building". Built on
[PyTerrier](https://pyterrier.readthedocs.io) (Python front end to Terrier) and
evaluated on the Delhi Metro found-item log with lost reports we write ourselves.

**Experiments** (all 2 × 2 × 2 × 3 = 24 combinations, plus a re-ranking stage):

| Factor | Levels |
| --- | --- |
| Tokenization | standard (Terrier English) · attribute-aware (our lexicon: item types, colour families, brands, stations, lines) |
| Stemming | none · Porter |
| Stopwords | kept · removed (Terrier list) |
| Ranking | TF · TF-IDF · BM25 |
| Re-ranking (extra) | none · date + location boost |

**Metrics:** MRR, Recall@5, Success@1, P@5, F1@5, nDCG@5, DCG@5, with paired
t-tests / Wilcoxon tests across queries.

---

## Setup (once per laptop)

1. **Java 11+** — e.g. [Temurin 17](https://adoptium.net). Check with `java -version`.
2. **Python 3.10+**, then from the repo root:

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e .                   # makes `import lfir` work everywhere
   ```

3. **Data** — download `delhimetrorail.csv` from the
   [Kaggle LostFound dataset](https://www.kaggle.com/datasets/drishyatomar/lostfound)
   (folder *Delhi Metro Dataset*) into `data/raw/`. It is git-ignored: it contains
   real names, so never commit it.
4. **Check:** `python scripts/00_check_setup.py` (first run downloads the Terrier jars).
5. **Tests:** `pytest -q`

## Pipeline

Run from the repo root, in order:

| Step | Command | Who |
| --- | --- | --- |
| 1. Clean data, mask names, print stats + top words | `python scripts/01_prepare_data.py` | A |
| 2. Sample the found items to write lost reports for | `python scripts/02_sample_targets.py` | A |
| 3. Write lost reports in the worksheets (rules: [`queries/README.md`](queries/README.md)), then build topics + qrels | `python scripts/03_build_topics.py --split dev` | A |
| 4. Build the 8 indexes | `python scripts/04_build_indexes.py` (add `--overwrite` after any lexicon change) | B |
| 5. Run the grid on dev | `python scripts/05_run_experiments.py --split dev --rerank` | C |
| 6. Pool + judge grade-1 matches, merge | `python scripts/06_make_pool.py --split dev` → judge → `... --merge` | A + C |
| 7. Tables for the report | `python scripts/07_analyse.py --split dev --metric MRR` | C |
| 8. **Freeze day:** commit test queries, run once | `python scripts/05_run_experiments.py --split test --rerank --final` | C |
| Demo | `streamlit run app/demo.py` | B |

## Repo layout

```
src/lfir/          library code
  data.py          load + clean the Kaggle CSV, mask names
  preprocess.py    standard vs attribute-aware tokenization
  retrieval.py     PyTerrier indexing + TF / TF-IDF / BM25 retrieval
  rerank.py        date + location re-ranker
  metrics.py       all metrics, main effects, significance tests
  topics.py        target sampling, topics/qrels, pooling
  config.py        paths and the experiment grid
resources/
  lexicon.json     attribute lexicon (owner: B) — grow it from corpus words + dev queries ONLY
  station_lines.csv  station -> metro lines, e.g.  RAJIV CHOWK,yellow;blue
scripts/           numbered pipeline steps (above)
queries/           worksheets, topics, qrels (test files private until freeze)
app/demo.py        Streamlit demo for the presentation
results/           committed CSV/Markdown results for the report
report/, slides/   write-up and presentation
```

## Team workflow

**Roles**

| Role | Owns |
| --- | --- |
| A — Data & queries | `data.py`, worksheets, lost reports, judging, report sections on data + test collection |
| B — System | `preprocess.py`, `lexicon.json`, `station_lines.csv`, `retrieval.py`, `rerank.py`, demo |
| C — Evaluation & story | experiment runs, `metrics.py`, analysis, slides |

**Ground rules**

1. **The tokenizer builder (B) never sees test queries.** They are git-ignored until freeze day.
2. **Tune on dev only.** Lexicon, re-ranker weights and BM25 settings are frozen before the single test run.
3. `main` is protected by habit: work on a branch (`git switch -c b/colour-lexicon`), open a PR, one teammate reviews.
4. Run `pytest -q` before every PR. After lexicon changes, rebuild indexes with `--overwrite`.
5. Commit `results/` files that go into the report, so numbers in the report can be traced to a commit.

**Daily loop**

```bash
git switch main && git pull
git switch -c <initial>/<short-topic>
# ...work...
pytest -q
git add -A && git commit -m "Short description"
git push -u origin HEAD        # then open a PR on GitHub
```
