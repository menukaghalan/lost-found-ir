# Bronco Lost & Found

**A campus lost-and-found matching system for Western Michigan University.** Owners and finders describe the same
object in completely different words ("black JanSport backpack, Waldo Library" vs "dark laptop bag, Sangren").
This project matches them anyway, using a two-stage retrieval system with a learning-to-rank model, and wraps it in
a working web app with claims, alerts and a staff dashboard.

![CI](../../actions/workflows/ci.yml/badge.svg)

<p align="center"><img src="docs/screenshots/track.png" width="820" alt="Owner's tracking page with ranked matches, confidence and reasons"></p>

| | Success@5 | MRR | NDCG@5 |
|---|---|---|---|
| Baseline (standard tokenizer, TF-IDF) | 43% | 0.312 | 0.256 |
| Attribute-aware tokenizer + BM25 | 63% | 0.479 | 0.398 |
| + date filter and recency prior | 78% | 0.608 | 0.538 |
| **Learning-to-rank (LightGBM, 5-fold CV)** | **95%** | **0.892** | **0.812** |
| Learning-to-rank on a **held-out collection** it never trained on | 94% | 0.884 | 0.809 |

*Success@5: the owner's item is among the top 5 results. 400 labelled lost reports, 2,000 found items.*

---

## What the app does

| Who | Flow |
|---|---|
| **Owner** | Reports a lost item (free text + optional type, colour, building, date). Gets a **private tracking link** with ranked matches, each with a **confidence %** and **reasons** (✓ agrees, ≈ close, ✕ conflicts). Taps **"This is mine"** and gives a private detail only the owner would know. |
| **Finder** | Logs a found item (+ optional photo, staff-only). The system immediately **alerts owners** whose open reports strongly match (email via SMTP, or in-app). |
| **Staff** | PIN-protected dashboard: **claims review** (owner's private detail side by side with the item and photo), a **triage queue** of open reports sorted by best-match confidence, the **alerts outbox** and an **activity log**. Approving a claim reunites both items and notifies the owner. |
| **Everyone** | Browse/search unclaimed items, a public **Insights** page (live stats + offline evaluation), and a JSON **API**. |

<table><tr>
<td><img src="docs/screenshots/home.png" alt="Home"></td>
<td><img src="docs/screenshots/staff_claims.png" alt="Staff claims review"></td>
</tr><tr>
<td><img src="docs/screenshots/staff_triage.png" alt="Staff triage queue"></td>
<td><img src="docs/screenshots/insights.png" alt="Insights"></td>
</tr></table>

## How matching works

```
lost report ─▶ Analyse ─────────────▶ Retrieve (recall) ──────────────────▶ Re-rank (precision) ─▶ confidence + reasons
               attribute-aware        BM25 on attribute index (top 50)      LightGBM, 25 features:
               tokenizer, stopwords,  ∪ BM25 on char 3-gram index (top 20)  lexical scores, exact / similar /
               Porter stemming        ≈95% of true matches survive          conflicting attributes, building
                                                                            adjacency, date gap
```

1. **Attribute-aware tokenizer** (`lfir/analysis.py`): longest-match phrase detection over a campus lexicon adds
   canonical tokens next to the words: `"dark laptop bag"` → `COLOR_black COLOR_navy TYPE_backpack`,
   `"CEAS"` → `LOC_floyd`. It also parses dates in any format and fixes one-letter typos (`bottel` → `bottle`),
   with a protected list so real words aren't "corrected" (`patch` must not become `watch`).
2. **Inverted index + TF / TF-IDF / BM25 + RM3**, written from scratch (`lfir/engine.py`).
3. **Campus knowledge** (`lfir/campus.py`): which buildings are adjacent, which colours people confuse.
4. **Learning-to-rank** (`lfir/ranker.py`): a LightGBM classifier gives P(true match), shown as the confidence %.
   The same features drive the human-readable reasons.

## Experiments

`python scripts/run_experiments.py` runs everything (~1 minute) and writes `results/` and `figures/`.

| # | Experiment | Finding |
|---|---|---|
| E1 | 3 tokenizers × stemming × stopwords × TF / TF-IDF / BM25 = **36 configs** | Attribute-aware + stemming + stopwords + BM25 is best |
| E2 | Main effects + paired randomization tests | Tokenizer matters most (+0.10 NDCG@5, p < 0.001). BM25 > TF-IDF (p < 0.001). Stopword removal helps (p = 0.003). **Stemming doesn't matter** (p = 0.24): reports are short and noun-heavy |
| E3 | BM25 k1 / b sweep | Flat: robust to tuning |
| E4 | RM3 query expansion, TYPE field boosting | **Both hurt** (RM3 −0.05 NDCG@5, p < 0.001): feedback documents are mostly *other people's* similar items |
| E5 | Date filter + recency prior | +0.14 NDCG@5: the single biggest hand-built gain |
| E6 | Learning-to-rank: logistic regression, LambdaMART, LightGBM binary; feature-group ablation | LTR +0.27 NDCG@5 over the best hand-tuned system. Date and attribute-conflict features matter most; char n-gram features add nothing on top |
| E7 | Re-evaluate on a **held-out collection** generated with a different seed | LTR keeps its gains (94% Success@5), so it isn't memorising the training set |

<p align="center">
<img src="figures/fig4_headline.png" width="640" alt="Headline results"><br>
<img src="figures/fig7_success_at_k.png" width="480" alt="Success at k"> <img src="figures/fig6_ablation.png" width="420" alt="Ablation">
</p>

Metrics: P@5, R@5, F1@5, MAP (relevant = true match or plausible candidate), Success@k and MRR (true match),
NDCG@5 (graded: 2 = true match, 1 = same type + colour within the date window).

## Run it

```bash
pip install -r requirements.txt
python webapp/app.py                  # http://127.0.0.1:5000   staff PIN: bronco
```

The first start seeds a demo database: 2,000 found items, 400 lost reports, 70 already reunited and 6 pending claims,
with dates shifted to end today. To start empty, set `LF_SEED=0`. To reset, delete `webapp/lostfound.db`.

```bash
python scripts/search.py "lost my black jansport backpack at waldo library on 10/03"   # CLI demo
python scripts/run_experiments.py      # all experiments + retrains models/ranker.txt
pytest -q                              # 22 unit + end-to-end tests
```

**Try this demo flow:** report a lost item → log a found item describing the same thing differently → open the
owner's tracking link (alert + match at the top) → "This is mine" → sign in as staff → approve the claim.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `STAFF_PIN` | `bronco` | staff sign-in (**change it**) |
| `SECRET_KEY` | random per start | session signing (set it in production) |
| `LF_DB` / `UPLOAD_DIR` | `webapp/` | SQLite file / photo folder |
| `ALERT_THRESHOLD` | `0.5` | confidence needed to alert an owner |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM` | unset | send real emails; otherwise alerts are in-app and in the outbox |
| `LF_SEED` | `1` | seed demo data on first start |

### Deploy

- **Docker:** `docker build -t bronco-lost-found . && docker run -p 8000:8000 -v $PWD/.data:/data bronco-lost-found`
- **Render:** New → Blueprint → pick this repo (`render.yaml` sets up the container, a persistent disk, a generated PIN and a health check).

## API

```
GET /api/match?q=black+jansport+backpack+waldo&date=2026-11-17&k=5
GET /api/stats
GET /api/health
```
Each match returns `id`, `confidence`, `strength`, `held_at` and a list of `reasons`. See `/api` in the app.

## Project layout

```
lfir/                 the IR library
  analysis.py         standard / char-3-gram / attribute-aware tokenizers, stopwords, stemming, date parsing
  engine.py           inverted index, TF, TF-IDF, BM25, RM3, temporal re-ranking
  campus.py           buildings, adjacency, colour similarity
  ranker.py           candidate generation + LightGBM re-ranker + explanations
  metrics.py          P@k, R@k, F1, Success@k, MRR, DCG/NDCG, MAP, randomization test
scripts/              data_gen.py, run_experiments.py, search.py
webapp/               Flask app + templates
models/               ranker.txt (trained model) + model_card.json
data/                 generated collection (+ data/heldout, + TREC-format export for Terrier/PyTerrier)
results/, figures/    experiment outputs
tests/                pytest suite (engine + app end to end)
```

## Limitations, honestly

- **The data is synthetic.** No public campus lost-and-found dataset exists, so `scripts/data_gen.py` simulates owner
  and finder vocabularies, vague colours, misspelled brands, nearby-building mix-ups and typos. To keep evaluation
  fair, the tokenizer lexicon was written separately and deliberately misses some generator vocabulary (`knapsack`,
  `billfold`, `TNF`, `blk`, `parka`, `spectacles`, …). The held-out collection uses a different seed but the **same
  generator**, so the LTR numbers show it generalises across samples, not to real-world writing. Expect smaller gains
  on real reports.
- **The way to fix that is built in:** every staff "Approve" or "Reunite" is a real relevance judgement. Export those
  pairs, add them to the training data and re-run `scripts/run_experiments.py`.
- Staff auth is a shared PIN. A real deployment should use university SSO. SQLite + one worker is fine for one campus.

## Roadmap

WMU SSO sign-in · photo-to-photo similarity for finder uploads · SMS alerts · auto-expire reports after 60 days ·
retrain from staff-confirmed matches · multi-campus support.

## License

MIT
