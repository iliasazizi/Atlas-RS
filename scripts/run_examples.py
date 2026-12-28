"""Run every example that needs no download, and stop at the first failure."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent / "examples"
DOWNLOADS = {"06_pretrained_model.py"}
for path in [*sorted(ROOT.glob("0*.py")), ROOT / "browser/export.py"]:
    if path.name not in DOWNLOADS:
        print(f"--- {path.relative_to(ROOT)}", flush=True)
        subprocess.run([sys.executable, str(path)], check=True, stdout=subprocess.DEVNULL)
print("all examples ran")
