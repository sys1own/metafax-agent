from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The native runtime is built into a cache directory; keep it out of the source tree.
os.environ.setdefault("METAFAX_CACHE_DIR", "/tmp/metafax_verify/cache")
