"""Build a compact, reproducible summary of the V2-Lite three-day matrix."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(root):
    rows = []
    for day in (1, 2, 3):
        for case in sorted((root / f"day{day}" / "cases").iterdir()):
            if not case.is_dir():
                continue
            needed = [case / "routes.jsonl", case / "timing_summary.json"] + [
                case / f"replay_{g}g.json" for g in (8, 16, 24)]
            if any(not path.exists() for path in needed):
                raise FileNotFoundError(f"Incomplete day {day} case {case.name}")
            events = [json.loads(line) for line in needed[0].read_text().splitlines()]
            uses = sum(len(token) for event in events for token in event["expert_ids"])
            unique = sum(len({expert for token in event["expert_ids"]
                              for expert in token}) for event in events)
            timing = json.loads(needed[1].read_text())
            replay = {str(g): json.loads((case / f"replay_{g}g.json").read_text())
                      for g in (8, 16, 24)}
            rows.append({
                "day": day, "case": case.name, "events": len(events),
                "unique_per_event": unique / len(events),
                "duplicate_fraction": 1 - unique / uses,
                "ttft_ms": timing["ttft_p50_ms"],
                "tpot_ms": timing["tpot_p50_ms"],
                "throughput_tok_s": timing["throughput_tok_s"],
                "replay": {str(g): {
                    "misses": replay[str(g)]["per_pass_misses"],
                    "h2d_ms": replay[str(g)]["per_pass_h2d_cuda_event_ms"],
                } for g in (8, 16, 24)},
            })
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
    if len(rows) != 96 or any(len(v) != 3 for v in by_case.values()):
        raise ValueError(f"Expected 96 complete rows and three days per case; got {len(rows)}")
    aggregate = {}
    for case, records in sorted(by_case.items()):
        aggregate[case] = {
            field: statistics.median(record[field] for record in records)
            for field in ("unique_per_event", "duplicate_fraction", "ttft_ms",
                          "tpot_ms", "throughput_tok_s")
        }
        aggregate[case]["tpot_by_day_ms"] = [record["tpot_ms"] for record in records]
        aggregate[case]["cache_24g_misses_cold_steady"] = [
            record["replay"]["24"]["misses"] for record in records]
    return {"rows": rows, "median_by_case": aggregate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
