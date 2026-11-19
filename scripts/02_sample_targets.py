"""Pick the found items that lost reports will be written for.

Writes two worksheets:
  queries/worksheets/dev_worksheet.csv   -> commit it, everyone can see it
  queries/worksheets/test_worksheet.csv  -> git-ignored; the query writer keeps it
                                            private until the freeze date
"""
import argparse

from lfir import config
from lfir.pipeline import load_corpus
from lfir.topics import sample_targets

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--dev", type=int, default=50)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()

ws = sample_targets(load_corpus(), n=args.n, dev_n=args.dev, seed=args.seed)
out = config.QUERIES / "worksheets"
out.mkdir(parents=True, exist_ok=True)
for split in ("dev", "test"):
    path = out / f"{split}_worksheet.csv"
    if path.exists():
        raise SystemExit(f"{path} exists; delete it first if you really want to re-sample")
    ws[ws["split"] == split].to_csv(path, index=False)
    print(f"{split}: {(ws['split'] == split).sum()} rows -> {path.relative_to(config.ROOT)}")
print("\nFill in lost_report, lost_date (YYYY-MM-DD), location and tags. Rules: queries/README.md")
