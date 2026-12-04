"""Enable the SGLang expert cache only when explicitly requested."""

import os
import sys
from pathlib import Path

if os.environ.get("MICRO_OFFLOAD_POLICY"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine_offload import install

    install()
