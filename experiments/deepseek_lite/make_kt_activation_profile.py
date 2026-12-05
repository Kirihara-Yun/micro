"""Convert captured DeepSeek route traces to KT's frequency placement format."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=27)
    parser.add_argument("--experts", type=int, default=64)
    args = parser.parse_args()

    counts = torch.zeros((1, args.layers, args.experts), dtype=torch.int64)
    rows = 0
    for trace in args.trace:
        with trace.open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                layer = int(item["layer"])
                if not 0 <= layer < args.layers:
                    raise ValueError(f"Invalid layer {layer} in {trace}")
                for token_ids in item["expert_ids"]:
                    for expert in token_ids:
                        expert = int(expert)
                        if not 0 <= expert < args.experts:
                            raise ValueError(f"Invalid expert {expert} in {trace}")
                        counts[0, layer, expert] += 1
                rows += 1
    if rows == 0 or not counts.any():
        raise ValueError("The traces contain no routed experts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"logical_count": counts}, args.out)
    print(json.dumps({"rows": rows, "assignments": int(counts.sum()),
                      "output": str(args.out)}))


if __name__ == "__main__":
    main()
