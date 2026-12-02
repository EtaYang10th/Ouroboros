"""Keep the hyphenated benchmark directory importable in isolated tests."""

import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
for root in (BENCH_ROOT, BENCH_ROOT.parent):
    sys.path.insert(0, str(root))
