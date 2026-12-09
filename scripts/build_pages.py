"""Build the static GitHub Pages demo into a folder.

    python scripts/build_pages.py            # -> _site/demo/
    python scripts/build_pages.py OUT_DIR    # -> OUT_DIR/

The output is self-contained: index.html plus app.zip, which holds the lfir library, the held-out collection,
the trained model, results/summary.json and pages/demo/demo.py.  The page loads Pyodide from a CDN, unpacks
app.zip and runs the real matcher in the browser, so it needs no server.  To publish, copy the folder to
demo/ on the gh-pages branch (see README, "GitHub Pages demo").
"""
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# repo path -> path inside app.zip.  The demo searches the HELD-OUT collection (data/heldout, seed 7): the shipped
# model was trained on every report of the main collection, so the main reports would be questions it has seen.
FILES = {f: f for f in ["lfir/__init__.py", "lfir/analysis.py", "lfir/campus.py", "lfir/engine.py",
                        "lfir/lgbm_lite.py", "lfir/metrics.py", "lfir/ranker.py", "models/ranker.txt",
                        "results/summary.json"]}
FILES.update({f"data/heldout/{n}": f"data/{n}" for n in ["found_items.csv", "lost_reports.csv", "qrels.csv"]})


def build(out):
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(os.path.join(out, "app.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for src, dst in FILES.items():
            z.write(os.path.join(ROOT, src), dst)
        z.write(os.path.join(ROOT, "pages", "demo", "demo.py"), "demo.py")
    shutil.copy(os.path.join(ROOT, "pages", "demo", "index.html"), os.path.join(out, "index.html"))
    return out


if __name__ == "__main__":
    out = build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_site", "demo"))
    print(f"built {out}: " + ", ".join(f"{n} ({os.path.getsize(os.path.join(out, n)) // 1024} KB)"
                                       for n in sorted(os.listdir(out))))
