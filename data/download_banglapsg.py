"""
data/download_banglapsg.py
==========================
Convenience wrapper — delegates to scripts/download_banglapsg.py.
The canonical download logic lives in scripts/ to keep data/ clean.

Usage:
    python data/download_banglapsg.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
script = ROOT / "scripts" / "download_banglapsg.py"

if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, str(script)] + sys.argv[1:]))

