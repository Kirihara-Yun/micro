"""Check vertical checkpoint export, exact route traces, and layout schema."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "research_composed_operators"))
sys.path.append(str(ROOT / "integrations" / "sglang_micro"))

from model import ModelConfig  # noqa: E402
from model_vertical import VerticalTransformer  # noqa: E402
from export_vertical_routes import export as export_routes  # noqa: E402
from fit_vertical_layout import make_layout  # noqa: E402
from export import export as export_sglang  # noqa: E402
from check_vertical_budget import check as check_budget  # noqa: E402


def main():
    torch.manual_seed(11)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=3, n_heads=4,
                      context=16, n_groups=4, group_dim=8, n_candidates=4)
    model = VerticalTransformer(cfg, "two_vertical_carry")
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        checkpoint = root / "latest.pt"
        prompts = root / "prompts.npy"
        torch.save({"settings": {"kind": "two_vertical_carry", "config": asdict(cfg)},
                    "model": model.state_dict()}, checkpoint)
        np.save(prompts, np.random.default_rng(19).integers(0, cfg.vocab_size,
                                                           size=(8, cfg.context)))
        exported, _ = export_sglang(checkpoint, root / "sglang")
        assert exported["micro_kind"] == "two_vertical_carry"
        control_checkpoint = root / "control.pt"
        torch.save({"settings": {"kind": "two", "config": asdict(cfg)},
                    "model": model.state_dict()}, control_checkpoint)
        export_sglang(control_checkpoint, root / "control_sglang")
        for offset in (0, 4):
            export_routes(checkpoint, prompts, root / f"routes_{offset}.jsonl",
                          row_offset=offset, requests=4, prompt_len=4,
                          new_tokens=4, mode="fixed")
        layout = root / "layout.npz"
        result = make_layout(root / "routes_0.jsonl", root / "routes_4.jsonl",
                             layout, slots=12, b_weight=2, cohort=2)
        with np.load(layout, allow_pickle=False) as archive:
            assert int((archive["selected"] >= 0).sum()) == 12
            assert json.loads(str(archive["metadata"]))["total_slots"] == 12
        assert sum(result["hits"]) + sum(result["misses"]) > 0
        budget = check_budget(root / "control_sglang", root / "sglang",
                              layout, layout)
        assert budget["candidate_budget_bytes"] == 12 * cfg.group_dim**2 * 2
        for line in (root / "routes_0.jsonl").read_text().splitlines()[1:]:
            row = json.loads(line)
            if row["layer"] == 0:
                previous = row
                continue
            # The immediately preceding record is the previous layer for
            # the same request and position.
            assert row["stages"][0] == previous["stages"][1]
            previous = row
    print("vertical export, carried route trace, and GPU layout schema passed")


if __name__ == "__main__":
    main()
