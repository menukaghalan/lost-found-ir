"""End-to-end tests of the web app flows."""
import io
import re
from datetime import date, timedelta

D1 = (date.today() - timedelta(days=3)).isoformat()
D2 = (date.today() - timedelta(days=2)).isoformat()

CSRF = {"_csrf": "tok"}


def lost(client, **kw):
    data = dict(description="Lost my black JanSport backpack with a WMU patch on the front, laptop inside",
                building="waldo", event_date=D1, contact="me@wmich.edu", **CSRF)
    data.update(kw)
    return client.post("/lost", data=data)


def test_public_pages_render(client):
    for url in ("/", "/lost", "/found", "/browse", "/browse?q=blue+hydroflask", "/insights", "/api", "/api/health"):
        assert client.get(url).status_code == 200, url


def test_csrf_required(client):
    r = client.post("/lost", data=dict(description="black backpack lost", contact="a@b.c"))
    assert r.status_code == 400


def test_validation(client):
    assert lost(client, description="bag").status_code == 400
    assert lost(client, event_date="2999-01-01").status_code == 400
    assert lost(client, contact="").status_code == 400


def test_found_item_alerts_matching_owner_and_owner_can_claim(client, app_module):
    r = lost(client)
    assert r.status_code == 302
    track_url = r.headers["Location"].split("?")[0]
    # a finder turns in the same backpack, described differently
    r = client.post("/found", data=dict(description="Dark laptop bag, looks like jansport, WMU patch on it",
                                        building="sangren", event_date=D2,
                                        dropoff="Waldo circulation desk", **CSRF))
    assert r.status_code == 302 and "alerted=" in r.headers["Location"]
    assert int(re.search(r"alerted=(\d+)", r.headers["Location"]).group(1)) >= 1
    found_id = int(re.search(r"/found/(\d+)/thanks", r.headers["Location"]).group(1))

    page = client.get(track_url).get_data(as_text=True)
    assert "Match alert sent" in page
    ids = re.findall(r'href="/item/(\d+)"', page)
    assert str(found_id) == ids[0]                      # the new item is the #1 match

    token = track_url.rsplit("/", 1)[-1]
    assert client.post(f"/r/{token}/claim/{found_id}", data=dict(proof="short", **CSRF)).status_code == 400
    r = client.post(f"/r/{token}/claim/{found_id}", data=dict(proof="My initials KS are inside the front pocket", **CSRF))
    assert r.status_code == 302
    assert "Claim pending" in client.get(track_url).get_data(as_text=True)


def test_staff_flow_approve_claim(staff, app_module):
    page = staff.get("/staff?tab=claims").get_data(as_text=True)
    claim_ids = re.findall(r"/staff/claims/(\d+)/approve", page)
    assert claim_ids, "seeded claims should be pending"
    r = staff.post(f"/staff/claims/{claim_ids[0]}/approve", data=CSRF)
    assert r.status_code == 302
    page = staff.get("/staff?tab=outbox").get_data(as_text=True)
    assert "ready for pickup" in page
    # approving again is rejected
    assert staff.post(f"/staff/claims/{claim_ids[0]}/approve", data=CSRF).status_code == 404


def test_staff_pages_protected(client):
    for url in ("/staff", "/staff?tab=triage", "/uploads/x.png"):
        r = client.get(url)
        assert r.status_code == 302 and "/staff/login" in r.headers["Location"]
    assert client.post("/staff/match", data=dict(lost_id=1, found_id=2, **CSRF)).status_code == 302
    r = client.post("/staff/login?next=//evil.com", data=dict(pin="test-pin", **CSRF))
    assert r.headers["Location"].endswith("/staff")    # no open redirect


def test_staff_tabs_render(staff):
    for tab in ("claims", "triage", "outbox", "activity"):
        assert staff.get(f"/staff?tab={tab}").status_code == 200


def test_photo_upload_is_staff_only(client, staff):
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    r = client.post("/found", data=dict(description="Silver laptop with stickers on the lid", event_date=D1,
                                        dropoff="WMU Public Safety", photo=(io.BytesIO(png), "item.png"), **CSRF),
                    content_type="multipart/form-data")
    assert r.status_code == 302
    fid = re.search(r"/found/(\d+)/", r.headers["Location"]).group(1)
    page = staff.get(f"/item/{fid}").get_data(as_text=True)
    src = re.search(r'src="(/uploads/[^"]+)"', page).group(1)
    assert staff.get(src).status_code == 200
    bad = client.post("/found", data=dict(description="Silver laptop with stickers", event_date=D1,
                                          photo=(io.BytesIO(b"x"), "evil.exe"), **CSRF),
                      content_type="multipart/form-data")
    assert bad.status_code == 400


def test_close_report(client):
    token = lost(client).headers["Location"].split("/r/")[1].split("?")[0]
    assert client.post(f"/r/{token}/close", data=CSRF).status_code == 302
    assert "Closed" in client.get(f"/r/{token}").get_data(as_text=True)


def test_api(client):
    j = client.get(f"/api/match?q=navy+north+face+jacket+sangren&k=3&date={(date.today() - timedelta(days=20)).isoformat()}").get_json()
    assert len(j["results"]) == 3
    r0 = j["results"][0]
    assert {"id", "confidence", "strength", "reasons", "held_at"} <= set(r0)
    assert client.get("/api/match").status_code == 400
    assert client.get("/api/match?q=bag&date=nope").status_code == 400
    h = client.get("/api/health").get_json()
    assert h["ok"] and h["model_loaded"] and h["indexed_found"] > 1000


def test_seeded_items_are_held_where_the_data_says(app_module):
    import csv, os, sqlite3
    held = {r["text"]: r["held_at"] for r in csv.DictReader(open(os.path.join(app_module.ROOT, "data", "found_items.csv")))}
    con = sqlite3.connect(os.environ["LF_DB"])
    rows = con.execute("SELECT description, dropoff FROM items WHERE kind='found' AND source='seed'").fetchall()
    assert rows and all(dropoff == held[desc] for desc, dropoff in rows)
