"""
Glue between the static demo page (pages/demo/index.html) and the lfir library, run in the browser by Pyodide.

The page unpacks app.zip (lfir/, data/, models/, results/summary.json and this file, built by
scripts/build_pages.py) and calls the functions below; each returns a JSON string.  data/ holds the HELD-OUT
collection (seed 7), which the shipped model never saw in training.  Matching uses the same
Matcher, tokenizer and trained model as the web app; only the model is evaluated by lfir.lgbm_lite because
LightGBM has no Pyodide build.
"""
import csv
import json
import random

from lfir.analysis import extract_dates
from lfir.ranker import Matcher

FOUND = list(csv.DictReader(open("data/found_items.csv", encoding="utf-8")))
LOST = list(csv.DictReader(open("data/lost_reports.csv", encoding="utf-8")))
TRUE = {r["qid"]: r["docno"] for r in csv.DictReader(open("data/qrels.csv")) if r["grade"] == "2"}
FOUND_BY_ID = {r["docno"]: r for r in FOUND}
LOST_BY_ID = {r["qid"]: r for r in LOST}
LAST_DAY = max(r["date"] for r in FOUND)
MODEL = "models/ranker.txt"
_matchers = {}
_rng = random.Random()


def _matcher(kind):
    """Matcher over the collection that `kind` searches: lost reports search found items and vice versa."""
    if kind not in _matchers:
        if kind == "lost":
            docs = [dict(docno=r["docno"], text=r["text"], date=r["date"]) for r in FOUND]
        else:
            docs = [dict(docno=r["qid"], text=r["text"], date=r["date"]) for r in LOST]
        _matchers[kind] = Matcher(docs, MODEL)
    return _matchers[kind]


def prepare(kind="lost"):
    m = _matcher(kind)
    return json.dumps(dict(docs=len(m), model=type(m.model).__module__ if m.model is not None else None))


def info():
    dates = sorted(r["date"] for r in FOUND)
    try:
        summary = json.load(open("results/summary.json"))
    except (OSError, ValueError):
        summary = None
    return json.dumps(dict(found=len(FOUND), lost=len(LOST), first=dates[0], last=dates[-1], summary=summary))


def report(kind, ref):
    """One labelled report (lost report id or found item id) with its known true match, or null."""
    if kind == "lost" and ref in LOST_BY_ID:
        q = LOST_BY_ID[ref]
        return json.dumps(dict(text=q["text"], date=q["date"], truth=TRUE.get(ref), ref=ref))
    if kind == "found" and ref in FOUND_BY_ID and FOUND_BY_ID[ref]["owner_qid"]:
        f = FOUND_BY_ID[ref]
        return json.dumps(dict(text=f["text"], date=f["date"], truth=f["owner_qid"], ref=ref))
    return "null"


def example(kind="lost"):
    """A random report from the labelled collection, with its known true match."""
    if kind == "lost":
        return report(kind, _rng.choice(LOST)["qid"])
    return report(kind, _rng.choice([r for r in FOUND if r["owner_qid"]])["docno"])


def search(text, day, kind="lost", k=5):
    """kind='lost': an owner's report ranked against found items.  kind='found': a found item ranked against
    open lost reports (the app's automatic alerts).  day: ISO date of the loss / find; if empty, the first date
    written in the text, else the last day of the collection."""
    text = (text or "").strip()
    if not day:
        written = extract_dates(text.lower(), LAST_DAY)[0]
        day = written[0].isoformat() if written else LAST_DAY
    m = _matcher(kind)
    res = m.rank(text, day, reverse=(kind == "found"), k=int(k))
    by_id = FOUND_BY_ID if kind == "lost" else LOST_BY_ID
    out = []
    for r in res:
        row = by_id[r["docno"]]
        out.append(dict(id=r["docno"], text=row["text"], date=row["date"], held_at=row.get("held_at", ""),
                        confidence=round(float(r["confidence"]), 4),
                        reasons=[dict(status=s, field=f, detail=v) for s, f, v in r["explanation"]]))
    return json.dumps(dict(day=day, tokens=m.attr.terms(text, day), results=out))
