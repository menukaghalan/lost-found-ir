"""
Bronco Lost & Found: web app on top of the lfir matching engine (two-stage retrieval + LightGBM re-ranker).

Owner  : /lost  -> private tracking page /r/<token>  (matches with confidence + reasons, "This is mine" claims,
         alerts, close report)
Finder : /found -> logs item (+ optional photo), automatically alerts owners of strong-matching open reports
Public : /, /browse, /item/<id>, /insights, /api
Staff  : /staff (claims review, triage queue, outbox, activity), PIN-protected
API    : /api/match, /api/stats, /api/health

Run: python webapp/app.py   (env: STAFF_PIN, SECRET_KEY, LF_DB, UPLOAD_DIR, SMTP_HOST/PORT/USER/PASS/FROM,
                             ALERT_THRESHOLD, LF_SEED=0 to start empty)
"""
import csv, json, os, secrets, smtplib, sqlite3, sys, threading, uuid, zlib
from collections import Counter
from datetime import date, datetime, timedelta
from email.message import EmailMessage
from functools import wraps
from statistics import median

from flask import (Flask, abort, g, jsonify, redirect, render_template, request, send_from_directory, session,
                   url_for)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lfir.campus import BUILDINGS, CATEGORIES, COLORS, DESKS  # noqa: E402
from lfir.ranker import Matcher                                 # noqa: E402

DB_PATH = os.environ.get("LF_DB", os.path.join(ROOT, "webapp", "lostfound.db"))
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(ROOT, "webapp", "uploads"))
MODEL_PATH = os.path.join(ROOT, "models", "ranker.txt")
STAFF_PIN = os.environ.get("STAFF_PIN", "bronco")
ALERT_THRESHOLD = float(os.environ.get("ALERT_THRESHOLD", "0.5"))
ALLOWED_IMG = {"jpg", "jpeg", "png", "webp", "gif"}
BUILDING_NAMES = {k: v[0] for k, v in BUILDINGS.items()}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(16)
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024
os.makedirs(UPLOAD_DIR, exist_ok=True)


# =============================================================================== database
SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('lost','found')),
    description TEXT NOT NULL,
    category TEXT, color TEXT, building TEXT,
    event_date TEXT NOT NULL,
    contact TEXT,                       -- owner email/phone (lost) ; staff-only
    dropoff TEXT,                       -- where a found item is held
    photo TEXT,                         -- uploaded file name (found) ; staff-only
    token TEXT UNIQUE,                  -- private tracking link for owners
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','matched','closed')),
    matched_with INTEGER REFERENCES items(id),
    source TEXT NOT NULL DEFAULT 'user',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_items_kind_status ON items(kind, status);
CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lost_id INTEGER NOT NULL REFERENCES items(id),
    found_id INTEGER NOT NULL REFERENCES items(id),
    proof TEXT NOT NULL,                -- private detail only the owner would know
    confidence REAL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected')),
    created_at TEXT NOT NULL, decided_at TEXT,
    UNIQUE (lost_id, found_id)
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lost_id INTEGER NOT NULL REFERENCES items(id),
    found_id INTEGER REFERENCES items(id),
    recipient TEXT, subject TEXT NOT NULL, body TEXT NOT NULL,
    confidence REAL,
    delivery TEXT NOT NULL DEFAULT 'outbox',   -- 'email' when SMTP is configured and sending succeeded
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER, kind TEXT NOT NULL, detail TEXT, created_at TEXT NOT NULL
);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def _close(_):
    d = g.pop("db", None)
    if d is not None:
        d.close()


def log_event(item_id, kind, detail=""):
    db().execute("INSERT INTO events(item_id,kind,detail,created_at) VALUES (?,?,?,?)", (item_id, kind, detail, now()))


def init_db():
    fresh = not os.path.exists(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    if fresh and os.environ.get("LF_SEED", "1") == "1":
        seed(con)
    con.commit()
    con.close()


def seed(con):
    """Demo data: the synthetic collection, with some items already reunited and a few claims pending,
    so every screen has something to show. Seeded dates are shifted to end today."""
    found = list(csv.DictReader(open(os.path.join(ROOT, "data", "found_items.csv"))))
    lost = list(csv.DictReader(open(os.path.join(ROOT, "data", "lost_reports.csv"))))
    last = max(date.fromisoformat(r["date"]) for r in found + lost)
    shift = (date.today() - last).days
    sd = lambda s: (date.fromisoformat(s) + timedelta(days=shift)).isoformat()   # noqa: E731
    ts = now()
    fid = {}
    for f in found:
        cur = con.execute("INSERT INTO items(kind,description,event_date,dropoff,source,created_at) "
                          "VALUES ('found',?,?,?,'seed',?)",
                          (f["text"], sd(f["date"]), f.get("held_at") or DESKS[zlib.crc32(f["docno"].encode()) % len(DESKS)], ts))
        fid[f["docno"]] = (cur.lastrowid, f["owner_qid"])
    lid = {}
    for q in lost:
        cur = con.execute("INSERT INTO items(kind,description,event_date,contact,token,source,created_at) "
                          "VALUES ('lost',?,?,?,?, 'seed',?)",
                          (q["text"], sd(q["date"]), f"owner{q['qid'][1:]}@wmich.edu", secrets.token_urlsafe(9), ts))
        lid[q["qid"]] = cur.lastrowid
    truth = {owner: f_id for f_id, owner in fid.values() if owner}
    qids = sorted(lid)
    for qid in qids[:70]:                                     # already reunited
        a, b = lid[qid], truth[qid]
        ev = con.execute("SELECT event_date FROM items WHERE id=?", (a,)).fetchone()[0]
        res = (date.fromisoformat(ev) + timedelta(days=1 + zlib.crc32(qid.encode()) % 6)).isoformat() + "T12:00:00"
        con.execute("UPDATE items SET status='matched', matched_with=?, resolved_at=? WHERE id=?", (b, res, a))
        con.execute("UPDATE items SET status='matched', matched_with=?, resolved_at=? WHERE id=?", (a, res, b))
        con.execute("INSERT INTO events(item_id,kind,detail,created_at) VALUES (?,?,?,?)", (a, "reunited", f"#{b}", res))
    proofs = ["Has my initials on a tag inside, and a scratch near the logo.",
              "There's a Detroit Lions sticker on the back and a crack in the top-left corner.",
              "The lock screen is a photo of my dog, a golden retriever.",
              "My name is written on masking tape on the bottom.",
              "One of the zipper pulls is a small red carabiner.",
              "There's a receipt from the Bernhard Center Starbucks in the pocket."]
    for n, qid in enumerate(qids[70:76]):                     # pending claims for the staff queue
        con.execute("INSERT INTO claims(lost_id,found_id,proof,confidence,created_at) VALUES (?,?,?,?,?)",
                    (lid[qid], truth[qid], proofs[n], None, ts))


# =============================================================================== matching
_cache = {"version": 0, "m": {}}
_lock = threading.Lock()


def bump():
    with _lock:
        _cache["version"] += 1


def item_text(r):
    parts = [r["description"]]
    if r["category"]:
        parts.append(CATEGORIES.get(r["category"], "").replace("/", " "))
    if r["color"]:
        parts.append(r["color"])
    if r["building"]:
        parts.append(BUILDING_NAMES.get(r["building"], ""))
    return ". ".join(p for p in parts if p)


def matcher(kind):
    """Matcher over OPEN items of one kind; rebuilt only when the data changed."""
    with _lock:
        hit = _cache["m"].get(kind)
        if hit and hit[0] == _cache["version"]:
            return hit[1]
    rows = db().execute("SELECT * FROM items WHERE kind=? AND status='open'", (kind,)).fetchall()
    m = Matcher([dict(docno=str(r["id"]), text=item_text(r), date=r["event_date"]) for r in rows], MODEL_PATH) \
        if rows else None
    with _lock:
        _cache["m"][kind] = (_cache["version"], m)
    return m


def strength(conf):
    return "strong" if conf >= 0.7 else ("possible" if conf >= 0.3 else "weak")


def find_matches(item, k=5):
    other = "found" if item["kind"] == "lost" else "lost"
    m = matcher(other)
    if m is None:
        return []
    res = m.rank(item_text(item), item["event_date"], reverse=item["kind"] == "found", k=k)
    ids = [int(r["docno"]) for r in res]
    rows = {r["id"]: r for r in db().execute(
        f"SELECT * FROM items WHERE id IN ({','.join('?' * len(ids))})", ids)} if ids else {}
    return [dict(row=rows[int(r["docno"])], confidence=r["confidence"], pct=round(100 * r["confidence"]),
                 strength=strength(r["confidence"]), reasons=r["explanation"]) for r in res]


def owner_side(found, matches):
    """Re-score (found -> lost) candidates from each owner's side, so every page shows the same % for a pair."""
    out = []
    for rc in matches:
        c = next((m for m in find_matches(rc["row"], k=10) if m["row"]["id"] == found["id"]), None)
        if c is not None:
            out.append(dict(rc, confidence=c["confidence"], pct=c["pct"], strength=c["strength"]))
        else:
            out.append(dict(rc, confidence=0.0, pct=0, strength="weak"))
    return sorted(out, key=lambda x: -x["confidence"])


# =============================================================================== notifications
def send_email(to, subject, body):
    host = os.environ.get("SMTP_HOST")
    if not host or not to or "@" not in to:
        return "outbox"
    try:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = os.environ.get("SMTP_FROM", "lostandfound@example.edu"), to, subject
        msg.set_content(body)
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=10) as s:
            s.starttls()
            if os.environ.get("SMTP_USER"):
                s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASS", ""))
            s.send_message(msg)
        return "email"
    except Exception as e:                       # never break the user flow because email failed
        app.logger.warning("email failed: %s", e)
        return "outbox"


def notify(lost, subject, body, found_id=None, confidence=None):
    delivery = send_email(lost["contact"], subject, body)
    db().execute("INSERT INTO notifications(lost_id,found_id,recipient,subject,body,confidence,delivery,created_at) "
                 "VALUES (?,?,?,?,?,?,?,?)", (lost["id"], found_id, lost["contact"], subject, body, confidence,
                                              delivery, now()))


def alert_owners(found):
    """After a found item is logged: alert owners of open lost reports it strongly matches."""
    sent = 0
    for c in owner_side(found, find_matches(found, k=10)):    # candidate owners, scored from their side
        if c["confidence"] < ALERT_THRESHOLD:
            continue
        lost = c["row"]
        link = url_for("track", token=lost["token"], _external=True)
        notify(lost, "A possible match for your lost item was turned in",
               f"Something matching your report was just turned in ({c['pct']}% match):\n\n"
               f"  \"{found['description']}\"\n  Held at: {found['dropoff']}\n\nSee it and claim it: {link}\n",
               found_id=found["id"], confidence=c["confidence"])
        log_event(lost["id"], "alert", f"found #{found['id']} ({c['pct']}%)")
        sent += 1
    return sent


# =============================================================================== security helpers
def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(16)
    return session["_csrf"]


@app.before_request
def csrf_protect():
    if request.method == "POST" and not app.config.get("TESTING_NO_CSRF"):
        if request.form.get("_csrf") != session.get("_csrf"):
            abort(400, "Form expired, please go back and try again.")


def staff_required(f):
    @wraps(f)
    def wrapper(*a, **kw):
        if not session.get("staff"):
            nxt = request.path if request.method == "GET" else url_for("staff")
            return redirect(url_for("staff_login", next=nxt))
        return f(*a, **kw)
    return wrapper


@app.context_processor
def inject():
    return dict(CATEGORIES=CATEGORIES, COLORS=COLORS, BUILDINGS=BUILDING_NAMES, DESKS=DESKS, csrf_token=csrf_token,
                is_staff=session.get("staff", False), today=date.today().isoformat())


@app.template_filter("ago")
def ago(ts):
    if not ts:
        return ""
    d = (date.today() - date.fromisoformat(ts[:10])).days
    return "today" if d == 0 else ("yesterday" if d == 1 else f"{d} days ago")


# =============================================================================== public pages
def stats():
    c = db().execute("""SELECT SUM(kind='lost' AND status='open') lost_open,
        SUM(kind='found' AND status='open') found_open, SUM(kind='lost' AND status='matched') reunited,
        SUM(kind='lost') lost_total FROM items""").fetchone()
    days = [(date.fromisoformat(r["resolved_at"][:10]) - date.fromisoformat(r["event_date"])).days
            for r in db().execute("SELECT event_date, resolved_at FROM items WHERE kind='lost' AND status='matched' "
                                  "AND resolved_at IS NOT NULL")]
    alerts = db().execute("SELECT COUNT(*) FROM notifications").fetchone()[0]
    return dict(lost_open=c["lost_open"] or 0, found_open=c["found_open"] or 0, reunited=c["reunited"] or 0,
                rate=round(100 * (c["reunited"] or 0) / (c["lost_total"] or 1)),
                median_days=median(days) if days else None, alerts=alerts)


@app.route("/")
def home():
    recent = db().execute("SELECT * FROM items WHERE kind='found' AND status='open' ORDER BY event_date DESC, id DESC LIMIT 6").fetchall()
    return render_template("home.html", s=stats(), recent=recent)


def _save(kind):
    f = request.form
    desc = (f.get("description") or "").strip()
    errors = []
    if len(desc) < 8:
        errors.append("Please describe the item in a few words (at least 8 characters).")
    try:
        ev = date.fromisoformat(f.get("event_date") or date.today().isoformat())
        if ev > date.today():
            errors.append("The date can't be in the future.")
        if ev < date.today() - timedelta(days=365):
            errors.append("The date is more than a year ago.")
    except ValueError:
        errors.append("Please enter a valid date.")
        ev = date.today()
    contact = (f.get("contact") or "").strip()
    if kind == "lost" and not contact:
        errors.append("Please leave an email or phone so we can reach you.")
    photo_name = None
    up = request.files.get("photo")
    if kind == "found" and up and up.filename:
        ext = up.filename.rsplit(".", 1)[-1].lower() if "." in up.filename else ""
        if ext not in ALLOWED_IMG:
            errors.append("Photo must be a JPG, PNG, WEBP or GIF.")
        else:
            photo_name = f"{uuid.uuid4().hex}.{ext}"
    if errors:
        return None, errors
    if photo_name:
        up.save(os.path.join(UPLOAD_DIR, photo_name))
    cat = f.get("category") if f.get("category") in CATEGORIES else None
    col = f.get("color") if f.get("color") in COLORS else None
    bld = f.get("building") if f.get("building") in BUILDING_NAMES else None
    cur = db().execute(
        "INSERT INTO items(kind,description,category,color,building,event_date,contact,dropoff,photo,token,created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (kind, desc[:1000], cat, col, bld, ev.isoformat(), contact[:200] or None,
         f.get("dropoff") if f.get("dropoff") in DESKS else (DESKS[0] if kind == "found" else None), photo_name,
         secrets.token_urlsafe(9) if kind == "lost" else None, now()))
    log_event(cur.lastrowid, "created", kind)
    db().commit()
    bump()
    return cur.lastrowid, None


@app.route("/lost", methods=["GET", "POST"])
def report_lost():
    if request.method == "POST":
        item_id, errs = _save("lost")
        if errs:
            return render_template("report.html", kind="lost", errors=errs, form=request.form), 400
        tok = db().execute("SELECT token FROM items WHERE id=?", (item_id,)).fetchone()[0]
        return redirect(url_for("track", token=tok, new=1))
    return render_template("report.html", kind="lost", form={})


@app.route("/found", methods=["GET", "POST"])
def report_found():
    if request.method == "POST":
        item_id, errs = _save("found")
        if errs:
            return render_template("report.html", kind="found", errors=errs, form=request.form), 400
        item = db().execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        n = alert_owners(item)
        db().commit()
        return redirect(url_for("found_thanks", item_id=item_id, alerted=n))
    return render_template("report.html", kind="found", form={})


@app.route("/found/<int:item_id>/thanks")
def found_thanks(item_id):
    item = db().execute("SELECT * FROM items WHERE id=? AND kind='found'", (item_id,)).fetchone() or abort(404)
    return render_template("thanks.html", item=item, alerted=int(request.args.get("alerted", 0)),
                           matches=owner_side(item, find_matches(item, k=5))[:3] if item["status"] == "open" else [])


@app.route("/r/<token>")
def track(token):
    item = db().execute("SELECT * FROM items WHERE token=?", (token,)).fetchone() or abort(404)
    matched = db().execute("SELECT * FROM items WHERE id=?", (item["matched_with"],)).fetchone() \
        if item["matched_with"] else None
    claims = {r["found_id"]: r for r in db().execute("SELECT * FROM claims WHERE lost_id=?", (item["id"],))}
    alerts = db().execute("SELECT * FROM notifications WHERE lost_id=? ORDER BY id DESC", (item["id"],)).fetchall()
    events = db().execute("SELECT * FROM events WHERE item_id=? ORDER BY id", (item["id"],)).fetchall()
    return render_template("track.html", item=item, matched=matched, claims=claims, alerts=alerts, events=events,
                           matches=find_matches(item) if item["status"] == "open" else [], new=request.args.get("new"))


@app.route("/r/<token>/claim/<int:found_id>", methods=["GET", "POST"])
def claim(token, found_id):
    lost = db().execute("SELECT * FROM items WHERE token=? AND status='open'", (token,)).fetchone() or abort(404)
    found = db().execute("SELECT * FROM items WHERE id=? AND kind='found' AND status='open'",
                         (found_id,)).fetchone() or abort(404)
    if request.method == "POST":
        proof = (request.form.get("proof") or "").strip()
        if len(proof) < 10:
            return render_template("claim.html", lost=lost, found=found,
                                   error="Please give a detail only the owner would know (at least 10 characters)."), 400
        conf = next((c["confidence"] for c in find_matches(lost, k=10) if c["row"]["id"] == found_id), None)
        db().execute("INSERT OR IGNORE INTO claims(lost_id,found_id,proof,confidence,created_at) VALUES (?,?,?,?,?)",
                     (lost["id"], found_id, proof[:1000], conf, now()))
        log_event(lost["id"], "claim", f"found #{found_id}")
        db().commit()
        return redirect(url_for("track", token=token))
    return render_template("claim.html", lost=lost, found=found)


@app.route("/r/<token>/close", methods=["POST"])
def close_report(token):
    item = db().execute("SELECT * FROM items WHERE token=? AND status='open'", (token,)).fetchone() or abort(404)
    db().execute("UPDATE items SET status='closed', resolved_at=? WHERE id=?", (now(), item["id"]))
    log_event(item["id"], "closed", "by owner")
    db().commit()
    bump()
    return redirect(url_for("track", token=token))


@app.route("/item/<int:item_id>")
def item(item_id):
    r = db().execute("SELECT * FROM items WHERE id=? AND kind='found'", (item_id,)).fetchone() or abort(404)
    return render_template("item.html", item=r)


@app.route("/browse")
def browse():
    q = (request.args.get("q") or "").strip()
    cat, bld = request.args.get("category") or "", request.args.get("building") or ""
    if q:
        m = matcher("found")
        ids = [int(d) for d, _ in m.attr.search(q, "bm25", k=60)] if m else []
        rows = {r["id"]: r for r in db().execute(
            f"SELECT * FROM items WHERE id IN ({','.join('?' * len(ids))})", ids)} if ids else {}
        results = [rows[i] for i in ids if i in rows]
    else:
        results = db().execute("SELECT * FROM items WHERE kind='found' AND status='open' ORDER BY event_date DESC, "
                               "id DESC LIMIT 60").fetchall()
    if cat:
        results = [r for r in results if (r["category"] == cat) or (CATEGORIES[cat].split(" ")[0].lower()
                                                                    in r["description"].lower())]
    if bld:
        results = [r for r in results if r["building"] == bld or BUILDING_NAMES[bld].split(" ")[0].lower()
                   in r["description"].lower()]
    return render_template("browse.html", q=q, results=results[:40], cat=cat, bld=bld)


@app.route("/insights")
def insights():
    summary = card = None
    try:
        summary = json.load(open(os.path.join(ROOT, "results", "summary.json")))
        card = json.load(open(os.path.join(ROOT, "models", "model_card.json")))
    except (OSError, ValueError):
        pass
    from lfir.analysis import attributes
    open_found = db().execute("SELECT description FROM items WHERE kind='found' AND status='open'").fetchall()
    by_type, by_loc = Counter(), Counter()
    for r in open_found:
        a = attributes(r["description"])
        for t in list(a["TYPE"])[:1]:
            by_type[t] += 1
        for b in list(a["LOC"])[:1]:
            by_loc[b] += 1
    return render_template("insights.html", s=stats(), summary=summary, card=card, threshold=ALERT_THRESHOLD,
                           by_type=by_type.most_common(8), by_loc=by_loc.most_common(8),
                           type_max=max(by_type.values(), default=1), loc_max=max(by_loc.values(), default=1))


@app.route("/api")
def api_docs():
    return render_template("api.html")


# =============================================================================== staff
@app.route("/staff/login", methods=["GET", "POST"])
def staff_login():
    err = None
    if request.method == "POST":
        if secrets.compare_digest(request.form.get("pin", ""), STAFF_PIN):
            session["staff"] = True
            nxt = request.args.get("next") or ""
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("staff"))
        err = "Wrong PIN."
    return render_template("login.html", error=err)


@app.route("/staff/logout")
def staff_logout():
    session.pop("staff", None)
    return redirect(url_for("home"))


@app.route("/staff")
@staff_required
def staff():
    tab = request.args.get("tab", "claims")
    data = {}
    if tab == "claims":
        rows = db().execute("""SELECT c.*, l.description l_desc, l.contact l_contact, l.event_date l_date,
               f.description f_desc, f.event_date f_date, f.dropoff f_dropoff, f.photo f_photo
               FROM claims c JOIN items l ON l.id=c.lost_id JOIN items f ON f.id=c.found_id
               WHERE c.status='pending' ORDER BY c.id""").fetchall()
        data["claims"] = rows
    elif tab == "triage":
        rows = db().execute("SELECT * FROM items WHERE kind='lost' AND status='open' ORDER BY event_date DESC "
                            "LIMIT 40").fetchall()
        tri = []
        for r in rows:
            c = find_matches(r, k=1)
            tri.append(dict(row=r, best=c[0] if c else None))
        tri.sort(key=lambda t: -(t["best"]["confidence"] if t["best"] else 0))
        data["triage"] = tri
    elif tab == "outbox":
        data["outbox"] = db().execute("SELECT n.*, l.description l_desc FROM notifications n JOIN items l "
                                      "ON l.id=n.lost_id ORDER BY n.id DESC LIMIT 50").fetchall()
    else:
        data["events"] = db().execute("SELECT e.*, i.kind ikind, i.description idesc FROM events e LEFT JOIN items i "
                                      "ON i.id=e.item_id ORDER BY e.id DESC LIMIT 60").fetchall()
    counts = dict(claims=db().execute("SELECT COUNT(*) FROM claims WHERE status='pending'").fetchone()[0],
                  outbox=db().execute("SELECT COUNT(*) FROM notifications").fetchone()[0])
    return render_template("staff.html", tab=tab, counts=counts, s=stats(), **data)


def _reunite(lost_id, found_id, how):
    rows = {r["id"]: r for r in db().execute("SELECT * FROM items WHERE id IN (?,?)", (lost_id, found_id))}
    if len(rows) != 2 or rows[lost_id]["kind"] != "lost" or rows[found_id]["kind"] != "found":
        abort(400)
    if any(r["status"] != "open" for r in rows.values()):
        abort(409, "One of these items is no longer open.")
    ts = now()
    db().execute("UPDATE items SET status='matched', matched_with=?, resolved_at=? WHERE id=?", (found_id, ts, lost_id))
    db().execute("UPDATE items SET status='matched', matched_with=?, resolved_at=? WHERE id=?", (lost_id, ts, found_id))
    db().execute("UPDATE claims SET status='approved', decided_at=? WHERE lost_id=? AND found_id=?",
                 (ts, lost_id, found_id))
    db().execute("UPDATE claims SET status='rejected', decided_at=? WHERE status='pending' AND "
                 "(found_id=? OR lost_id=?)", (ts, found_id, lost_id))
    log_event(lost_id, "reunited", f"found #{found_id} ({how})")
    log_event(found_id, "reunited", f"lost #{lost_id} ({how})")
    lost = rows[lost_id]
    notify(lost, "Your item is ready for pickup",
           f"Good news! Staff confirmed that found item #{found_id} is yours.\n"
           f"Pick it up at: {rows[found_id]['dropoff']} (bring a photo ID).\n", found_id=found_id)
    db().commit()
    bump()


@app.route("/staff/claims/<int:claim_id>/<action>", methods=["POST"])
@staff_required
def decide_claim(claim_id, action):
    c = db().execute("SELECT * FROM claims WHERE id=? AND status='pending'", (claim_id,)).fetchone() or abort(404)
    if action == "approve":
        _reunite(c["lost_id"], c["found_id"], "claim approved")
    elif action == "reject":
        db().execute("UPDATE claims SET status='rejected', decided_at=? WHERE id=?", (now(), claim_id))
        log_event(c["lost_id"], "claim_rejected", f"found #{c['found_id']}")
        db().commit()
    else:
        abort(400)
    return redirect(url_for("staff", tab="claims"))


@app.route("/staff/match", methods=["POST"])
@staff_required
def staff_match():
    _reunite(int(request.form["lost_id"]), int(request.form["found_id"]), "matched by staff")
    return redirect(request.form.get("back") or url_for("staff", tab="triage"))


@app.route("/staff/lost/<int:item_id>")
@staff_required
def staff_lost(item_id):
    r = db().execute("SELECT * FROM items WHERE id=? AND kind='lost'", (item_id,)).fetchone() or abort(404)
    return redirect(url_for("track", token=r["token"]))


@app.route("/uploads/<name>")
@staff_required
def uploads(name):
    return send_from_directory(UPLOAD_DIR, name)


# =============================================================================== JSON API
@app.route("/api/match")
def api_match():
    q = (request.args.get("q") or "").strip()
    if len(q) < 3:
        return jsonify(error="query parameter q is required"), 400
    d = request.args.get("date") or date.today().isoformat()
    try:
        date.fromisoformat(d)
    except ValueError:
        return jsonify(error="date must be YYYY-MM-DD"), 400
    k = max(1, min(int(request.args.get("k", 5)), 20))
    fake = dict(kind="lost", description=q, category=None, color=None, building=None, event_date=d)
    return jsonify(query=q, date=d, results=[
        dict(id=c["row"]["id"], description=c["row"]["description"], found_on=c["row"]["event_date"],
             held_at=c["row"]["dropoff"], confidence=round(c["confidence"], 3), strength=c["strength"],
             reasons=[dict(status=s, field=f, detail=v) for s, f, v in c["reasons"]])
        for c in find_matches(fake, k=k)])


@app.route("/api/stats")
def api_stats():
    return jsonify(stats())


@app.route("/api/health")
def api_health():
    m = matcher("found")
    return jsonify(ok=True, model_loaded=bool(m and m.model is not None), indexed_found=len(m) if m else 0)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(409)
@app.errorhandler(413)
def http_error(e):
    titles = {400: "Something's not right", 404: "Not found", 409: "Already handled", 413: "File too large"}
    code = getattr(e, "code", 500)
    if request.path.startswith("/api/"):
        return jsonify(error=titles.get(code, "error")), code
    return render_template("message.html", title=titles.get(code, "Error"),
                           msg=getattr(e, "description", "") if code != 404 else "That page doesn't exist."), code


init_db()

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
