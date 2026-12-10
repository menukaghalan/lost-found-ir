# Bronco Lost & Found

**A campus lost-and-found matching system for Western Michigan University.** Owners and finders describe the same
object in completely different words: *"black JanSport backpack, Waldo Library"* vs *"dark laptop bag, Sangren"*.
This project matches them anyway, using an information-retrieval engine written from scratch plus a learning-to-rank
model, and wraps it in a working web app with private tracking links, claims, automatic alerts and a staff dashboard.

[![CI](https://github.com/menukaghalan/lost-found-ir/actions/workflows/ci.yml/badge.svg?branch=br2)](https://github.com/menukaghalan/lost-found-ir/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/menukaghalan/lost-found-ir/tree/br2)

<p align="center"><img src="docs/screenshots/demo.gif" width="860" alt="Animated walkthrough: an owner reports a lost backpack, a finder logs a 'dark laptop bag', the owner is alerted, claims it, and staff approve the claim"></p>
<p align="center"><i>The whole flow in 25 seconds: report → finder logs it in other words → automatic alert → claim → staff approve → reunited.</i></p>

| | Success@5 | MRR | NDCG@5 |
|---|---|---|---|
| Baseline (standard tokenizer, TF-IDF) | 45.5% | 0.320 | 0.268 |
| Attribute-aware tokenizer + BM25 | 63.5% | 0.482 | 0.403 |
| + date filter and recency prior | 77.8% | 0.631 | 0.553 |
| **Learning-to-rank (LightGBM, 5-fold CV)** | **94.0%** | **0.891** | **0.776** |
| Learning-to-rank on a **held-out collection** it never trained on | 94.3% | 0.910 | 0.772 |

*Success@5: the owner's item is among the top 5 results. 400 labelled lost reports, 2,000 found items.*

**Try it in your browser:** [live matching demo](https://raresanju.github.io/bronco-lost-found/demo/) · [presentation slides](https://raresanju.github.io/bronco-lost-found/) (GitHub Pages,
no server: the matcher runs in the page, see [section 9](#github-pages-demo-static)).

> **Changed on 2026-12-09:** the numbers above are from the corrected collection. Earlier versions put the desk an
> item was handed in at ("Dropped off at Waldo circulation desk") inside the finder's text, where the tokenizer read it
> as the place the item was found or as a brand (34% of found items got a wrong place, 11% a wrong brand). The desk
> is now a separate `held_at` field. Dates written without a year also no longer assume 2026. See
> [section 5](#5-the-data).

---

## Contents

1. [The problem](#1-the-problem)
2. [What the app does](#2-what-the-app-does) (with screenshots)
3. [System architecture](#3-system-architecture)
4. [How matching works](#4-how-matching-works)
5. [The data](#5-the-data)
6. [Experiments and results](#6-experiments-and-results)
7. [Run it locally](#7-run-it-locally)
8. [Live demo script](#8-live-demo-script-5-minutes) (for presenting)
9. [Deploy it](#9-deploy-it) (Render, Docker, and the static GitHub Pages demo)
10. [API](#10-api) · [Configuration](#11-configuration) · [Project layout](#12-project-layout) · [Limitations](#13-limitations-honestly)

---

## 1. The problem

A campus lost-and-found desk is a search problem with an unusual twist: **the query and the document are written
by two different people who have never met**.

| The owner writes… | The finder writes… | Why keyword search fails |
|---|---|---|
| "black **JanSport backpack**" | "dark **laptop bag**, looks like jansport" | different words for the same type and colour |
| "lost it at **Waldo Library**" | "found near **Sangren**" | finders record where they picked it up, often the next building over |
| "**Hydro Flask**" | "hydroflask", "hydro flsk" | brand spelled differently or misspelled |
| "lost on **11/17**" | "found **Nov 18**" | dates in any format; a found item can't predate the loss |

A plain search engine (standard tokenizer + TF-IDF) puts the right item in the top 5 only **45.5%** of the time.
This project gets that to **94%** and explains *why* each match was suggested.

---

## 2. What the app does

| Who | Flow |
|---|---|
| **Owner** | Reports a lost item (free text + optional type, colour, building, date). Gets a **private tracking link** with ranked matches, each with a **confidence %** and **reasons** (✓ agrees, ≈ close, ✕ conflicts). Taps **"This is mine"** and gives a private detail only the owner would know. |
| **Finder** | Logs a found item (+ optional photo, staff-only). The system immediately **alerts owners** whose open reports strongly match (email via SMTP, or in-app). |
| **Staff** | PIN-protected dashboard: **claims review** (owner's private detail side by side with the item and photo), a **triage queue** of open reports sorted by best-match confidence, the **alerts outbox** and an **activity log**. Approving a claim reunites both items and notifies the owner. |
| **Everyone** | Browse/search unclaimed items, a public **Insights** page (live stats + offline evaluation), and a JSON **API**. |

### Screens, in the order of the demo

| | |
|---|---|
| <img src="docs/screenshots/home.png" alt="Home page"><br>**Home.** Live stats and the two entry points. | <img src="docs/screenshots/report.png" alt="Lost item form"><br>**Report a lost item.** Free text; the structured fields are optional. |
| <img src="docs/screenshots/found.png" alt="Found item form"><br>**Log a found item.** The finder words it differently and picks a different building. | <img src="docs/screenshots/thanks.png" alt="Finder thank-you page"><br>**Finder confirmation.** Shows how many owners were alerted. |
| <img src="docs/screenshots/track.png" alt="Owner's tracking page"><br>**Owner's tracking page.** 94% strong match, with a reason for every attribute. | <img src="docs/screenshots/claim.png" alt="Claim form"><br>**"This is mine".** The owner adds a detail that isn't in the public description. |
| <img src="docs/screenshots/staff_claims.png" alt="Staff claims review"><br>**Staff claims review.** Private detail next to the item, plus model confidence. | <img src="docs/screenshots/reunited.png" alt="Reunited page"><br>**Reunited.** The owner sees where to pick it up; the activity log records every step. |
| <img src="docs/screenshots/staff_triage.png" alt="Staff triage queue"><br>**Triage queue.** Open reports ordered by how likely a match is already waiting. | <img src="docs/screenshots/insights.png" alt="Insights page"><br>**Insights.** Live numbers plus the offline evaluation. |
| <img src="docs/screenshots/browse.png" alt="Browse page"><br>**Browse.** Public search over unclaimed items with the same engine. | <img src="docs/screenshots/api.png" alt="API page"><br>**API.** JSON endpoints for matching, stats and health checks. |

**Privacy by design:** owners never need an account (the tracking link is the credential), contact details and
finder photos are staff-only, and a claim must include a detail that is *not* in the public description.

---

## 3. System architecture

<p align="center"><img src="docs/diagrams/architecture.svg" width="900" alt="Architecture: owners, finders, staff and API clients use the Flask app, which calls the lfir matching engine and stores data in SQLite; offline scripts generate the data, run experiments and train the LightGBM model that the app loads at start-up; GitHub Actions tests every push and Render serves the Docker image"></p>

- **Online:** a single Flask app (`webapp/app.py`) serves every page and API. It keeps the search index in memory and
  rebuilds it when items change, so one gunicorn worker with 4 threads is enough for a campus.
- **Engine:** `lfir/` is a small IR library with no search-engine dependencies. Tokenizers, inverted index, TF,
  TF-IDF, BM25 and RM3 are all written from scratch; LightGBM is the only ML dependency.
- **Offline:** `scripts/data_gen.py` builds the labelled collection, `scripts/run_experiments.py` runs E1–E7 and
  writes `models/ranker.txt`, which the app loads at start-up.
- **Ship it:** every push to `br2` runs the tests on GitHub Actions; Render builds the `Dockerfile` and serves it.

---

## 4. How matching works

<p align="center"><img src="docs/diagrams/pipeline.svg" width="900" alt="Pipeline: a lost report is analysed by the attribute-aware tokenizer, candidates are retrieved with BM25 from an attribute index and a character 3-gram index, then re-ranked by LightGBM with 25 features, producing a confidence and reasons"></p>

1. **Analyse: attribute-aware tokenizer** (`lfir/analysis.py`). A longest-match phrase detector over a campus
   lexicon adds canonical tokens next to the words: `"dark laptop bag"` → `COLOR_black COLOR_navy TYPE_backpack`,
   `"CEAS"` → `LOC_floyd`. It parses dates in any format (`11/17`, `Nov 17`, `Monday Nov 17`, `11/17/25`); a date
   without a year gets the year that puts it closest to the report's own date, so "12/28" written on 3 January means
   last December. It also fixes one-letter
   typos (`bakpack` → `backpack`, `bottel` → `bottle`), with a protected list so real words aren't "corrected"
   (`patch` must not become `watch`). Stopword removal and Porter stemming are applied on top.
2. **Retrieve for recall** (`lfir/engine.py`). An inverted index with TF / TF-IDF / BM25 / RM3. Two indexes are
   searched: BM25 over the attribute-aware tokens (top 50) **∪** BM25 over character 3-grams (top 20), which catches
   spellings the lexicon has never seen. About 94% of true matches survive this stage.
3. **Campus knowledge** (`lfir/campus.py`). Which buildings are next to each other (an item lost in Waldo is often
   turned in at Sangren), which colours people confuse (black/navy, gray/silver), and the drop-off desks.
4. **Re-rank for precision** (`lfir/ranker.py`). A LightGBM model scores each candidate with **25 features**:
   lexical scores and ranks from both indexes; exact / similar / conflicting item type, colour, brand and place;
   building adjacency; the date gap (a found date before the loss date is impossible); and lengths. Its output,
   P(true match), is the **confidence %** shown in the app. Where the `lightgbm` package can't load (the browser
   demo, or macOS without OpenMP), `lfir/lgbm_lite.py` evaluates the same model file with NumPy and gives the same
   predictions.
5. **Explain.** The same features become the human-readable reasons chips (✓ / ≈ / ✕), so staff and owners can see
   *why* a match was suggested instead of trusting a black box.

The same `Matcher` runs in both directions: owner → found items (tracking page, API) and finder → open lost
reports (automatic alerts, staff triage).

---

## 5. The data

No public campus lost-and-found dataset exists, so `scripts/data_gen.py` generates a realistic one for a WMU
semester (seed 42):

| File | Contents |
|---|---|
| `data/found_items.csv` | **2,000 found items**: the document collection (400 true matches + 1,600 distractors). `held_at` (the desk holding the item) is a separate column, not part of the text |
| `data/lost_reports.csv` | **400 lost reports**: the queries, each with exactly one true match |
| `data/qrels.csv` | **1,453 graded judgements**: 2 = the exact item, 1 = plausible (same type + colour family, found −1…+5 days from the loss), 0 = everything else |
| `data/heldout/` | a second collection generated with a different seed, never used for training |
| `data/trec/` | the same data in TREC format (topics, qrels, docs) so it can be loaded into Terrier / PyTerrier |

The generator simulates the real vocabulary gap: owners know the brand, exact colour and where they *think* they
lost it; finders use generic words ("dark bag"), skip or misspell brands, record a nearby building, and make
typos. To keep the evaluation honest, the tokenizer lexicon was written separately and **deliberately misses** some
generator vocabulary (`knapsack`, `billfold`, `TNF`, `blk`, `parka`, `spectacles`, …).

**Correction (2026-12-09).** Until this date the generator ended 60% of finder texts with "Dropped off at <desk>.".
Desk names contain building and brand words ("Waldo circulation desk", "SRC front desk", "WMU Public Safety"), so the
attribute tokenizer tagged 684 of 2,000 found items with a place where they were *not* found and 216 with the WMU
brand, and the web app's seeded "held at" desk often contradicted the text. The desk is now the `held_at` column
(the app stores it as `items.dropoff`), both collections were regenerated with the same seeds, and every experiment
was re-run. Results moved by a few points (LTR Success@5 95% → 94%, NDCG@5 0.812 → 0.776); no conclusion changed
except that the best text configuration is now *without* stemming (a 0.004 NDCG@5 difference, not significant).

---

## 6. Experiments and results

`python scripts/run_experiments.py` runs everything (1–7 minutes depending on the machine) and writes `results/` (CSVs) and `figures/` (PNGs).

| # | Experiment | Finding |
|---|---|---|
| E1 | 3 tokenizers × stemming × stopwords × TF / TF-IDF / BM25 = **36 configs** | Attribute-aware + stopwords + BM25 is best (0.403 NDCG@5 without stemming, 0.400 with) |
| E2 | Main effects + paired randomization tests | Tokenizer matters most (+0.10 NDCG@5, p < 0.001). BM25 > TF-IDF (p < 0.001). Stopword removal helps (+0.03 NDCG@5, p < 0.001). **Stemming doesn't matter** (p = 0.24): reports are short and noun-heavy |
| E2b | **Date-token ablation:** attribute tokenizer with its `DATE_yyyymmdd` token withheld | About half of the tokenizer gain is date normalisation, not vocabulary: standard 0.303 → vocabulary only 0.345 → with DATE token 0.403 NDCG@5 (each step p < 0.001) |
| E3 | BM25 k1 / b sweep | Flat: robust to tuning |
| E4 | RM3 query expansion, TYPE field boosting | **Both hurt** (RM3 −0.04 NDCG@5, p < 0.001): feedback documents are mostly *other people's* similar items |
| E5 | Date filter + recency prior | +0.15 NDCG@5: the single biggest hand-built gain |
| E6 | Learning-to-rank: logistic regression, LambdaMART, LightGBM binary; feature-group ablation | LTR +0.22 NDCG@5 over the best hand-tuned system. Date and attribute-conflict features matter most; char n-gram features add nothing on top |
| E6b | **Hand-rule baseline:** same candidates, no training: fewest attribute conflicts, then closest date | 94% Success@5, MRR 0.849, NDCG@5 0.745. LTR is no better on Success@5 (also 94%, p = 1.0); its real gain is ordering inside the top 5 (MRR +0.04, NDCG@5 +0.03, p < 0.001). Most of the jump from 78% to 94% is the generator's own date and attribute rules, which any re-ranker can read off |
| E7 | Re-evaluate on a **held-out collection** generated with a different seed | LTR keeps its gains (94.3% Success@5), so it isn't memorising the training set (but see Limitations: same generator) |
| E8 | **Terrier cross-check** (`scripts/pyterrier_check.py`, optional): the 12 standard-tokenizer configs run through Terrier 5.11 via PyTerrier | TF matches exactly (NDCG@5 0.1622 both); all 12 configs are within 0.03 NDCG@5 of our engine. Stemming and stopword conclusions agree. Terrier's TF_IDF (Robertson tf × idf) ties its BM25, so "BM25 > TF-IDF" holds for our cosine TF-IDF only. **Not yet re-run on the corrected collection** (needs Java): `results/e8_pyterrier_check.csv` is from the previous version |

**Metrics:** P@5, R@5, F1@5 and MAP (relevant = true match or plausible candidate); Success@k and MRR (true match
only); NDCG@5 (graded: 2 = true match, 1 = plausible). Significance uses paired randomization tests over queries.

| | |
|---|---|
| <img src="figures/fig4_headline.png" alt="Headline results"><br>**Headline:** each stage of the system adds a large, significant gain. | <img src="figures/fig7_success_at_k.png" alt="Success at k"><br>**Success@k:** how often the right item is in the top k. |
| <img src="figures/fig1_all_configs.png" alt="All 36 configurations"><br>**E1:** all 36 tokenizer × stemming × stopwords × ranking configurations. | <img src="figures/fig2_main_effects.png" alt="Main effects"><br>**E2:** main effect of each factor; the tokenizer matters most. |
| <img src="figures/fig3_bm25_sweep.png" alt="BM25 parameter sweep"><br>**E3:** BM25 k1 / b sweep: flat, so no fragile tuning. | <img src="figures/fig5_feature_importance.png" alt="Feature importance"><br>**E6:** which of the 25 features the LightGBM model relies on. |
| <img src="figures/fig6_ablation.png" alt="Feature-group ablation"><br>**E6 ablation:** removing date or conflict features hurts most. | Full numbers: [`results/`](results/) · worked examples: [`results/examples.md`](results/examples.md) · model details: [`models/model_card.json`](models/model_card.json) |

---

## 7. Run it locally

```bash
python3.10 -m venv .venv && source .venv/bin/activate     # any Python 3.10-3.12 (what CI tests)
pip install -r requirements.txt
python webapp/app.py                  # http://127.0.0.1:5000   staff PIN: bronco
```

> **macOS port clash:** the AirPlay Receiver (Control Center) also listens on port 5000, so `localhost:5000` can
> show a 403 or a blank page. Run `PORT=5050 python webapp/app.py` and open http://127.0.0.1:5050, or turn off
> *System Settings → General → AirDrop & Handoff → AirPlay Receiver*.

> **macOS:** LightGBM needs the OpenMP runtime: run `brew install libomp` once. Without it, `import lightgbm` fails
> (`Library not loaded: @rpath/libomp.dylib`); the app and CLI still work because they fall back to
> `lfir/lgbm_lite.py`, but `run_experiments.py` needs the real package to train.

The first start seeds a demo database: 2,000 found items, 400 lost reports, 70 already reunited and 6 pending claims,
with dates shifted to end today. To start empty, set `LF_SEED=0`. To reset, delete `webapp/lostfound.db`.

```bash
python scripts/search.py "lost my black jansport backpack at waldo library on 10/03"   # CLI demo
python scripts/run_experiments.py      # all experiments + retrains models/ranker.txt
pytest -q                              # 28 unit + end-to-end tests
python scripts/build_pages.py          # build the static GitHub Pages demo into _site/demo/
pip install python-terrier && python scripts/pyterrier_check.py   # optional E8, needs Java 11+
```

> **Windows:** `.gitattributes` keeps `models/ranker.txt` with LF line endings; LightGBM aborts on a CRLF model
> file. If the app crashes at start-up on an old checkout, run `git rm --cached models/ranker.txt && git reset --hard`.

---

## 8. Live demo script (5 minutes)

**Before you present:** open the live URL 5 minutes early (the free server sleeps after 15 minutes idle and takes
30–60 s to wake up), and have the staff PIN ready (Render dashboard → your service → *Environment* → `STAFF_PIN`).

| Step | Do this | Point out |
|---|---|---|
| 1 | Open the **home page** | The problem in one card: same item, different words. Live stats from the seeded semester. |
| 2 | **I lost something** → *"Lost my black JanSport backpack with a WMU patch on the front and a MacBook inside"*, Waldo Library, date **2 days ago**, any email | Free text is enough; the fields are optional. |
| 3 | Submit → the **tracking page** | Private link, no account. No strong match yet: nobody has turned it in. Copy the URL. |
| 4 | **I found something** → *"Dark laptop bag, looks like jansport, has a WMU patch. Found near the elevators."*, Sangren Hall, date **yesterday** | Different words, different building, no brand field. |
| 5 | Submit | "We just alerted 1 owner": the system matched it to the report instantly. |
| 6 | Open the tracking URL again | **~94% strong match** at the top, with reasons: ✓ type, ✓ colour, ✓ brand, ≈ place (Waldo and Sangren are adjacent), ✓ date. An alert in the sidebar. |
| 7 | **This is mine** → *"Kalamazoo Wings keychain on the zipper"* | The private detail is only shown to staff. |
| 8 | **Staff** → sign in → **Claims** (scroll to the newest) | Staff see the owner's detail next to the item and the model's confidence. **Approve.** |
| 9 | Tracking URL once more | **Reunited**: pickup desk, full activity history, owner notified. |
| 10 | **Insights** page, then `/api/match?q=black+jansport+backpack+waldo&date=…` | The evaluation numbers, and the same engine as a JSON API. |

> **Date gotcha:** the engine treats "found before it was lost" as impossible, so date the lost report a few days
> *before* the found item. A lost report dated today will only match items found today or later.

---

## 9. Deploy it

### Render (free, recommended for the demo)

`render.yaml` is a Render Blueprint already set to the **free plan** and the **`br2`** branch.

1. Sign in at [render.com](https://render.com) with GitHub.
2. *New → Blueprint* and pick this repo (or click the **Deploy to Render** button at the top of this README).
3. Wait for the Docker build (~5 minutes the first time). Render health-checks `/api/health`.
4. Your app is live at `https://<service-name>.onrender.com`. The staff PIN is generated: find it under
   *Environment → `STAFF_PIN`* (or set your own there).

**This repository is private**, so Render can only see it through the Render GitHub app, and only the repo owner
(or an org admin) can grant that. Either the owner signs in to Render and does the steps above, or the owner adds
this repo under *GitHub → Settings → Applications → Render → Repository access*. Making the repo public also works:
then anyone can use *New → Web Service → Public Git Repository* with branch `br2`, runtime **Docker**, instance
**Free**, environment variables `STAFF_PIN` and `SECRET_KEY`, and health check path `/api/health`.

**Free-plan behaviour:** the service sleeps after 15 minutes without traffic, and the SQLite file lives on the
container's disk, so every restart or redeploy re-seeds a fresh demo semester. For a permanent deployment, change
`plan: free` to `plan: starter` in `render.yaml` and add a persistent disk mounted at `/data`.

### Docker (anywhere)

```bash
docker build -t bronco-lost-found .
docker run -p 8000:8000 -v $PWD/.data:/data bronco-lost-found      # http://localhost:8000
```

### Why not GitHub Pages or Netlify?

They only host static files. This app needs a running Python server for the LightGBM model, the SQLite database,
photo uploads, staff sign-in and alerts, so it needs a host that runs containers (Render, Hugging Face Spaces,
Fly.io, Railway, or any VM).

---

### GitHub Pages demo (static)

GitHub Pages only serves static files, so it can't run the Flask app. It hosts two things from the `gh-pages` branch:

| URL | What |
|---|---|
| [https://raresanju.github.io/bronco-lost-found/](https://raresanju.github.io/bronco-lost-found/) | the presentation slides (reveal.js) |
| [https://raresanju.github.io/bronco-lost-found/demo/](https://raresanju.github.io/bronco-lost-found/demo/) | **live matching demo**: type a lost (or found) item and get the ranked matches, confidence and reasons |

The demo runs the real `lfir` code in the browser with [Pyodide](https://pyodide.org) (Python compiled to
WebAssembly): the same tokenizer, BM25 indexes and trained `models/ranker.txt`, evaluated by `lfir/lgbm_lite.py`
because LightGBM has no Pyodide build. Rankings and confidences are identical to the Python app. The site carries
its own pinned copy of Pyodide (`demo/pyodide/`, ~17 MB with the numpy, nltk and regex wheels), so it doesn't depend
on a third-party CDN that ad blockers or campus networks may block; jsDelivr is only a fallback. It searches the
**held-out collection**, since the shipped model was trained on every main-collection report; example buttons and
"Random labelled report" highlight the true match. It loads in about 5 seconds, then matches in about 0.1 s, and
nothing typed leaves the browser. Claims, alerts, photos and the staff dashboard need the server (Render/Docker above).

**Where it is hosted.** This repository is private, so the site is served from a separate **public** repository,
[Raresanju/bronco-lost-found](https://github.com/Raresanju/bronco-lost-found) (Pages from its `main` branch). It
holds only the site: the slides and `demo/`. This repository's `gh-pages` branch carries the same files.

**Rebuild and publish** after changing `lfir/`, the data, the model or `pages/demo/`:

```bash
python scripts/build_pages.py _site/demo        # index.html, app.zip, pyodide/ (downloads Pyodide once, checks hashes)
git clone https://github.com/Raresanju/bronco-lost-found.git ../lf-site
rm -rf ../lf-site/demo && cp -r _site/demo ../lf-site/demo
cd ../lf-site && git add -A demo && git commit -m "Update demo" && git push origin main
git push https://github.com/menukaghalan/lost-found-ir.git main:gh-pages   # keep this repo's gh-pages identical
```

To serve it from this repository instead, a repo admin would enable *Settings → Pages → Deploy from a branch →
`gh-pages` / `(root)`*; GitHub serves Pages from a private repository only on a paid plan (Pro, Team or Enterprise).

## 10. API

```
GET /api/match?q=black+jansport+backpack+waldo&date=2026-11-17&k=5
GET /api/stats
GET /api/health
```
Each match returns `id`, `description`, `found_on`, `held_at`, `confidence`, `strength` and a list of `reasons`
(`status` ok / partial / bad, `field`, `detail`). `date` is when the item was lost (defaults to today). See `/api` in
the app.

## 11. Configuration

| Variable | Default | Purpose |
|---|---|---|
| `STAFF_PIN` | `bronco` | staff sign-in (**change it** in production; Render generates one) |
| `SECRET_KEY` | random per start | session signing (set it in production) |
| `LF_DB` / `UPLOAD_DIR` | `webapp/` | SQLite file / photo folder (`/data/...` in Docker) |
| `ALERT_THRESHOLD` | `0.5` | confidence needed to alert an owner |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM` | unset | send real emails; otherwise alerts are in-app and in the outbox |
| `LF_SEED` | `1` | seed demo data on first start |
| `PORT` | `5000` (local) / `8000` (Docker) | port to listen on |

## 12. Project layout

```
lfir/                 the IR library
  analysis.py         standard / char-3-gram / attribute-aware tokenizers, stopwords, stemming, date parsing
  engine.py           inverted index, TF, TF-IDF, BM25, RM3, temporal re-ranking
  campus.py           buildings, adjacency, colour similarity
  ranker.py           candidate generation + LightGBM re-ranker + explanations
  lgbm_lite.py        NumPy evaluator for the saved LightGBM model (browser demo, no-OpenMP fallback)
  metrics.py          P@k, R@k, F1, Success@k, MRR, DCG/NDCG, MAP, randomization test
scripts/              data_gen.py, run_experiments.py, search.py, pyterrier_check.py (optional Terrier cross-check),
                      build_pages.py (static demo)
pages/demo/           the GitHub Pages demo: index.html + demo.py (Pyodide glue)
webapp/               Flask app + templates
models/               ranker.txt (trained model) + model_card.json
data/                 generated collection (+ data/heldout, + TREC-format export for Terrier/PyTerrier)
results/, figures/    experiment outputs
docs/                 screenshots, demo GIF, architecture + pipeline diagrams
tests/                pytest suite (engine + app end to end)
Dockerfile, render.yaml, Makefile, .github/workflows/ci.yml
```

## 13. Limitations, honestly

- **The data is synthetic.** The held-out collection uses a different seed but the **same generator**, so the LTR
  numbers show it generalises across samples, not to real-world writing. Expect smaller gains on real reports.
- **The labels and the lexicon come from the same place as the data.** Relevance grades are the generator's hidden
  fields, not human judgements, and the tokenizer lexicon covers about 90% of the phrases the generator can emit.
  True matches are always found 0–5 days after the loss, so a two-line date + conflict rule already reaches 94%
  Success@5 (E6b). Treat the LTR numbers as an upper bound.
- **The way to fix that is built in:** every staff "Approve" is a real relevance judgement. Export those pairs, add
  them to the training data and re-run `scripts/run_experiments.py`.
- Staff auth is a shared PIN. A real deployment should use university SSO. SQLite + one worker is fine for one campus.

**Roadmap:** WMU SSO sign-in · photo-to-photo similarity for finder uploads · SMS alerts · auto-expire reports after
60 days · retrain from staff-confirmed matches · multi-campus support.

## License

MIT
