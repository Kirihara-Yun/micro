"""Aggregate alternating architecture benchmarks from their raw JSONL files."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median


PATTERN = re.compile(r"paired_(.+)_b(\d+)_(\d+)\.jsonl$")
METRICS = ("ttft_p50_ms", "tpot_p50_ms", "generated_throughput_p50_tok_s")


def summarize(root):
    values = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob("paired_*.jsonl")):
        match = PATTERN.match(path.name)
        if not match:
            continue
        model, batch, _rep = match.groups()
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            key = model, int(batch), record["policy"]
            for metric in METRICS:
                values[key][metric].append(float(record[metric]))
    summary = []
    for (model, batch, policy), metrics in sorted(values.items()):
        row = {"model": model, "batch": batch, "policy": policy,
               "runs": len(metrics[METRICS[0]])}
        row.update({metric: median(metrics[metric]) for metric in METRICS})
        summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.root)
    payload = json.dumps(rows, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
