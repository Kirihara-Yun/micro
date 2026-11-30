"""Inventory routed and shared expert bytes from safetensors headers only."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    args = p.parse_args()
    model = Path(args.model)
    groups = defaultdict(int)
    tensors = defaultdict(int)
    for shard in sorted(model.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in source.keys():
                view = source.get_slice(name)
                shape = view.get_shape()
                itemsize = {"F32": 4, "BF16": 2, "F16": 2, "I8": 1,
                            "U8": 1}.get(view.get_dtype())
                if itemsize is None:
                    raise ValueError(f"unhandled dtype {view.get_dtype()} for {name}")
                size = itemsize
                for dimension in shape:
                    size *= dimension
                match = re.search(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.", name)
                if match:
                    key = f"layer_{match[1]}_expert_{match[2]}"
                elif ".shared_experts." in name:
                    key = "shared"
                else:
                    key = "other"
                groups[key] += size
                tensors[key] += 1
    routed = [value for key, value in groups.items() if key.startswith("layer_")]
    print(json.dumps({"routed_expert_count": len(routed),
                      "routed_bytes_total": sum(routed),
                      "routed_bytes_per_expert_min": min(routed),
                      "routed_bytes_per_expert_max": max(routed),
                      "shared_bytes": groups["shared"], "other_bytes": groups["other"],
                      "routed_tensor_count": sum(tensors[key] for key in groups if key.startswith("layer_")),
                      "shared_tensor_count": tensors["shared"],
                      "other_tensor_count": tensors["other"]}))


if __name__ == "__main__":
    main()
