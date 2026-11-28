"""
data/download_nyc311.py
=======================
Convenience wrapper — delegates to scripts/download_nyc311.py.
The canonical download logic lives in scripts/ to keep data/ clean.

Usage:
    python data/download_nyc311.py [--sample-size 20000] [--batch-size 2000]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
script = ROOT / "scripts" / "download_nyc311.py"

if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, str(script)] + sys.argv[1:]))

