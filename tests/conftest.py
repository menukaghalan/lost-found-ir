import importlib
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "webapp"))


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    """A fresh app with its own seeded SQLite database and upload folder."""
    monkeypatch.setenv("LF_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("STAFF_PIN", "test-pin")
    monkeypatch.delenv("SMTP_HOST", raising=False)
    import app as app_mod
    app_mod = importlib.reload(app_mod)
    app_mod.app.config["TESTING"] = True
    return app_mod


@pytest.fixture()
def client(app_module):
    c = app_module.app.test_client()
    with c.session_transaction() as s:
        s["_csrf"] = "tok"
    return c


@pytest.fixture()
def staff(client):
    r = client.post("/staff/login", data={"pin": "test-pin", "_csrf": "tok"})
    assert r.status_code == 302
    return client
