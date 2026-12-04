"""Extract temporal and whole-run expert-footprint statistics from route traces."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


EXPERT_BYTES = 17_301_504


def analyze(path):
    by_step = defaultdict(list)
    all_keys = set()
    for line in path.open(encoding="utf-8"):
        event = json.loads(line)
        step, layer = int(event["step"]), int(event["layer"])
        keys = {(layer, int(expert)) for row in event["expert_ids"]
                for expert in row}
        by_step[step].append(len(keys))
        all_keys.update(keys)
    steps = sorted(by_step)
    if not steps or steps != list(range(len(steps))) or any(len(by_step[s]) != 26 for s in steps):
        raise ValueError(f"Incomplete route trace: {path}")
    n = len(steps)
    quarters = [sum(sum(by_step[s]) for s in range(start, stop)) /
                (26 * (stop - start))
                for start, stop in ((0, n // 4), (3 * n // 4, n))]
    first_half = set()
    last_half = set()
    for line in path.open(encoding="utf-8"):
        event = json.loads(line)
        target = first_half if int(event["step"]) < n // 2 else last_half
        layer = int(event["layer"])
        target.update((layer, int(expert)) for row in event["expert_ids"]
                      for expert in row)
    return {
        "steps": n,
        "distinct_layer_experts": len(all_keys),
        "footprint_gib": len(all_keys) * EXPERT_BYTES / 2**30,
        "first_quarter_unique_per_event": quarters[0],
        "last_quarter_unique_per_event": quarters[1],
        "first_half_distinct": len(first_half),
        "second_half_new_distinct": len(last_half - first_half),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.glob("day*/cases/*/routes.jsonl")):
        rows.append({"day": int(path.parts[-4][3:]),
                     "case": path.parts[-2], **analyze(path)})
    encoded = json.dumps({"rows": rows}, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
