"""Command-line demo of the matcher.

    python scripts/search.py "lost my black jansport backpack at waldo library on 10/03"
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lfir.analysis import extract_dates  # noqa: E402
from lfir.ranker import Matcher           # noqa: E402

if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp1252 and cannot print the marks
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

docs = [dict(docno=d["docno"], text=d["text"], date=d["date"])
        for d in csv.DictReader(open(os.path.join(ROOT, "data", "found_items.csv")))]
m = Matcher(docs, os.path.join(ROOT, "models", "ranker.txt"))
query = " ".join(sys.argv[1:]) or input("Describe the lost item: ")
dates = extract_dates(query.lower())[0]
qdate = dates[0].isoformat() if dates else max(d["date"] for d in docs)
by_id = {d["docno"]: d for d in docs}
print(f"\nTokens: {' '.join(m.attr.terms(query, qdate))}\nLost on: {qdate}\n")
for i, r in enumerate(m.rank(query, qdate, k=5), 1):
    print(f"{i}. [{100 * r['confidence']:3.0f}%] {r['docno']} ({by_id[r['docno']]['date']}) {by_id[r['docno']]['text']}")
    print("      " + " | ".join(f"{'✓' if s == 'ok' else '≈' if s == 'partial' else '✕'} {f}: {v}"
                                 for s, f, v in r["explanation"]))
