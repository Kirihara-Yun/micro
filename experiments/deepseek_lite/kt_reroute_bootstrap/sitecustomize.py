"""Opt in to BF16 cold-expert rerouting on KT's GPU MoE kernel."""

import os
import sys
from pathlib import Path

if os.environ.get("MICRO_KT_REROUTE_REPORT"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kt_bf16_reroute import install

    install()
