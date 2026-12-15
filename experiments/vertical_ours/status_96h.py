"""Summarize the live 96 GPU-hour queue without loading checkpoints."""

import argparse
import json
from pathlib import Path


def latest_metrics(path: Path):
    if not path.exists():
        return None, None
    latest = None
    latest_eval = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            latest = row
            if "val_nll" in row:
                latest_eval = row
    return latest, latest_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?",
                        default=Path("/data/qinzy/micro_vertical_96h_20261215"))
    args = parser.parse_args()
    root = args.root
    ledger = root / "gpu_seconds.tsv"
    intervals = []
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            seconds, output, status = line.split(maxsplit=2)
            intervals.append({"seconds": int(seconds), "case": Path(output).name,
                              "exit_status": int(status)})
    cases = []
    for directory in sorted(root.iterdir()) if root.exists() else ():
        if not directory.is_dir():
            continue
        latest, evaluated = latest_metrics(directory / "metrics.jsonl")
        if latest is None:
            continue
        cases.append({"case": directory.name,
                      "step": latest["step"],
                      "trained_tokens": latest["target_tokens"],
                      "last_val_nll": None if evaluated is None else evaluated["val_nll"],
                      "last_eval_step": None if evaluated is None else evaluated["step"],
                      "completed": (directory / "completed.json").exists(),
                      "checkpoint": (directory / "latest.pt").exists()})
    print(json.dumps({"root": str(root), "gpu_hours_recorded":
                      sum(row["seconds"] for row in intervals) / 3600,
                      "gpu_hours_budget": 96, "intervals": len(intervals),
                      "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
