"""Measure SGLang streaming TTFT and per-token intervals after warmup."""

import argparse
import json
import statistics
import time
from urllib.request import Request, urlopen


def stream_once(url, prompt, new_tokens):
    body = json.dumps({"text": prompt, "sampling_params": {
        "temperature": 0, "max_new_tokens": new_tokens}, "stream": True}).encode()
    request = Request(url + "/generate", data=body,
                      headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    events = []
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            ids = event.get("output_ids", [])
            if len(ids) > len(events):
                events.append(time.perf_counter() - start)
    if len(events) != new_tokens:
        raise RuntimeError(f"expected {new_tokens} token events, got {len(events)}")
    return {"ttft_s": events[0], "tpot_s": statistics.mean(
        later - earlier for earlier, later in zip(events, events[1:])),
        "total_s": events[-1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:30123")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--tokens", type=int, default=32)
    args = p.parse_args()
    prompt = "Explain why sparse experts can reduce computation in a language model."
    records = [stream_once(args.url, prompt, args.tokens) for _ in range(args.runs + 1)]
    measured = records[1:]
    print(json.dumps({"warmup": records[0], "runs": measured,
                      "median_ttft_s": statistics.median(x["ttft_s"] for x in measured),
                      "median_tpot_s": statistics.median(x["tpot_s"] for x in measured),
                      "median_total_s": statistics.median(x["total_s"] for x in measured)}))


if __name__ == "__main__":
    main()
