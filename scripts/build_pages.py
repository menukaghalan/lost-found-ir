"""Build the static GitHub Pages demo into a folder.

    python scripts/build_pages.py            # -> _site/demo/
    python scripts/build_pages.py OUT_DIR    # -> OUT_DIR/

The output is self-contained: index.html, app.zip (the lfir library, the held-out collection, the trained model,
results/summary.json and pages/demo/demo.py) and pyodide/, a pinned copy of the Pyodide runtime with the numpy,
nltk and regex wheels.  The page loads Python from its own pyodide/ folder (falling back to the jsDelivr CDN), so
it needs no server and no third-party CDN, which ad blockers and some networks block.  Pyodide files are
downloaded once into _site/.cache/ and the wheels are checked against the sha256 in Pyodide's lock file.
To publish, copy the folder to demo/ on the gh-pages branch (see README, "GitHub Pages demo").
"""
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile

PYODIDE_VERSION = "314.0.8"          # keep in step with PYODIDE_VERSION in pages/demo/index.html
PYODIDE_CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
PYODIDE_CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
PACKAGES = ["numpy", "nltk"]         # what the page passes to loadPackage; dependencies are added from the lock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# repo path -> path inside app.zip.  The demo searches the HELD-OUT collection (data/heldout, seed 7): the shipped
# model was trained on every report of the main collection, so the main reports would be questions it has seen.
FILES = {f: f for f in ["lfir/__init__.py", "lfir/analysis.py", "lfir/campus.py", "lfir/engine.py",
                        "lfir/lgbm_lite.py", "lfir/metrics.py", "lfir/ranker.py", "models/ranker.txt",
                        "results/summary.json"]}
FILES.update({f"data/heldout/{n}": f"data/{n}" for n in ["found_items.csv", "lost_reports.csv", "qrels.csv"]})


def _fetch(name, cache, sha256=None):
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        with urllib.request.urlopen(PYODIDE_CDN + name, timeout=120) as r, open(path + ".part", "wb") as fh:
            shutil.copyfileobj(r, fh)
        os.replace(path + ".part", path)
    if sha256:
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if digest != sha256:
            os.remove(path)
            raise SystemExit(f"{name}: sha256 mismatch ({digest} != {sha256})")
    return path


def pyodide_files(out):
    """Copy the pinned Pyodide runtime and the wheels the demo needs into out/pyodide/."""
    cache = os.path.join(ROOT, "_site", ".cache", f"pyodide-{PYODIDE_VERSION}")
    dest = os.path.join(out, "pyodide")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    for name in PYODIDE_CORE:
        shutil.copy(_fetch(name, cache), dest)
    lock = json.load(open(os.path.join(cache, "pyodide-lock.json")))["packages"]
    todo, seen = list(PACKAGES), set()
    while todo:
        pkg = todo.pop()
        if pkg in seen:
            continue
        seen.add(pkg)
        info = lock[pkg]
        shutil.copy(_fetch(info["file_name"], cache, info["sha256"]), dest)
        todo.extend(info["depends"])
    return sorted(seen)


def build(out):
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(os.path.join(out, "app.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for src, dst in FILES.items():
            z.write(os.path.join(ROOT, src), dst)
        z.write(os.path.join(ROOT, "pages", "demo", "demo.py"), "demo.py")
    shutil.copy(os.path.join(ROOT, "pages", "demo", "index.html"), os.path.join(out, "index.html"))
    pyodide_files(out)
    return out


if __name__ == "__main__":
    out = build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_site", "demo"))
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"built {out}: {', '.join(sorted(os.listdir(out)))} ({size / 2**20:.1f} MB, Pyodide {PYODIDE_VERSION})")
