"""Summarize GPU kernel overlap inside Nsight NVTX ranges."""

import argparse
import json
import sqlite3
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite")
    args = parser.parse_args()
    db = sqlite3.connect(args.sqlite)
    ranges = db.execute("SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE 'mapped_%' AND end IS NOT NULL ORDER BY start").fetchall()
    for label in ("mapped_serial_b8_w256", "mapped_early_b8_w256"):
        matching = [item for item in ranges if item[0] == label]
        if not matching:
            continue
        summaries = []
        for _, begin, finish in matching:
            events = db.execute("""SELECT k.start,k.end,s.value
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
                WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (begin, finish)).fetchall()
            pulls = [(a,b) for a,b,name in events if "pull_bf16" in name]
            gemms = [(a,b) for a,b,name in events if "cutlass" in name]
            if len(pulls) == 2 and gemms:
                summaries.append(dict(
                    first_gemm_us=(gemms[0][1]-gemms[0][0])/1000,
                    b_pull_us=(pulls[1][1]-pulls[1][0])/1000,
                    overlap_us=max(0, min(gemms[0][1], pulls[1][1])
                                   - max(gemms[0][0], pulls[1][0]))/1000,
                ))
        _, first, last = matching[-1]
        kernels = db.execute("""SELECT k.start,k.end,k.streamId,s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (first, last)).fetchall()
        short = []
        for start, end, stream, name in kernels:
            if "pull_bf16" in name:
                kind = "pull"
            elif "cutlass" in name:
                kind = "gemm"
            elif "silu" in name:
                kind = "silu"
            else:
                kind = "other"
            short.append(dict(kind=kind, stream=stream,
                              start_us=round((start-first)/1000, 1),
                              end_us=round((end-first)/1000, 1)))
        print(json.dumps({"range": label, "count": len(summaries),
                          "medians_us": {key: statistics.median(row[key] for row in summaries)
                                         for key in summaries[0]} if summaries else {},
                          "kernels_last": short}))


if __name__ == "__main__":
    main()
