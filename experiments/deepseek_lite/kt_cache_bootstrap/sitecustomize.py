"""Enable KT expert-slot caching only for explicit experiment runs."""

import os
import sys
from pathlib import Path

if os.environ.get("MICRO_KT_CACHE_POLICY"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kt_cached_experts import install

    install()
