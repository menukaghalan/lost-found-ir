"""Check that Python packages, Java and the dataset are in place. Run this first."""
import shutil
import subprocess
import sys

from lfir import config

ok = True
print(f"Python {sys.version.split()[0]}")

java = shutil.which("java")
if java:
    out = subprocess.run(["java", "-version"], capture_output=True, text=True)
    print("Java:", (out.stderr or out.stdout).splitlines()[0])
else:
    ok = False
    print("Java: NOT FOUND - install a JDK 11+ (e.g. Temurin 17) and set JAVA_HOME")

try:
    import pyterrier as pt
    print(f"PyTerrier {pt.__version__}")
    if java:
        pt.java.init()   # first run downloads the Terrier jars
        print("Terrier started OK")
except Exception as e:  # noqa: BLE001
    ok = False
    print("PyTerrier problem:", e)

if config.RAW_CSV.exists():
    print(f"Dataset found: {config.RAW_CSV.relative_to(config.ROOT)}")
else:
    ok = False
    print(f"Dataset missing: download delhimetrorail.csv from "
          f"https://www.kaggle.com/datasets/drishyatomar/lostfound (folder 'Delhi Metro Dataset') "
          f"into {config.RAW_CSV.parent.relative_to(config.ROOT)}/")

print("\nAll good." if ok else "\nFix the items above, then re-run.")
sys.exit(0 if ok else 1)
