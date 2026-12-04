"""Reproducible V2-Lite route and latency workload for the three-day study."""

import argparse
import concurrent.futures
import hashlib
import json
import statistics
import time
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen


TOPICS = [
    "Explain how a red-black tree maintains balance after insertion.",
    "Write a short poem about winter rain and a railway station.",
    "What are the main causes of inflation in a small open economy?",
    "In Python, how can I parse a CSV file with quoted commas?",
    "Describe the role of mitochondria in cellular respiration.",
    "Plan a three-day visit to Kyoto focused on temples and food.",
    "Prove that the square root of two is irrational.",
    "Translate into French: the meeting starts tomorrow morning.",
    "Compare a lunar eclipse with a solar eclipse for a student.",
    "Explain the difference between TCP congestion control and flow control.",
    "Suggest a vegetarian dinner using mushrooms, beans and rice.",
    "Summarize the causes of the fall of the Roman Republic.",
    "What does a p-value mean in a randomized clinical trial?",
    "Design a small SQL schema for a public library catalog.",
    "Describe how a violin produces different pitches.",
    "Explain why a compiler might inline a short function.",
]


def prompts(kind, batch, length, seed):
    if batch > len(TOPICS):
        raise ValueError("Batch exceeds prompt bank")
    result = []
    for i in range(batch):
        base = TOPICS[i] if kind == "diverse" else TOPICS[0]
        if length == "long":
            base += " Give a careful answer with a concrete example. " * 12
        result.append(f"{base} Request {seed}-{i}.")
    return result


def post(url, payload):
    req = Request(url + "/generate", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=600) as response:
        return json.load(response)


def extract_decode(raw, batch, new_tokens, layers=26):
    by_layer = {}
    for line in raw.splitlines():
        if line.strip():
            event = json.loads(line)
            by_layer.setdefault(int(event["layer"]), []).append(event)
    if len(by_layer) != layers:
        raise ValueError(f"Expected {layers} routed layers, found {len(by_layer)}")
    selected = []
    for layer, events in sorted(by_layer.items()):
        if len(events) < new_tokens:
            raise ValueError(f"Layer {layer}: only {len(events)} calls")
        for step, event in enumerate(events[-new_tokens:]):
            if len(event["expert_ids"]) != batch:
                raise ValueError(f"Layer {layer}, step {step}: token rows "
                                 f"{len(event['expert_ids'])} != batch {batch}")
            event["phase"] = "decode"
            event["step"] = step
            selected.append(event)
    return sorted(selected, key=lambda x: (x["step"], x["layer"]))


def trace_case(url, trace_dir, output, kind, batch, length, new_tokens, seed):
    sources = list(trace_dir.glob("topk-*.jsonl"))
    if len(sources) > 1:
        raise RuntimeError(f"Expected at most one SGLang worker trace, found {sources}")
    for source in sources:
        source.write_text("", encoding="utf-8")
    request_prompts = prompts(kind, batch, length, seed)
    response = post(url, {"text": request_prompts, "sampling_params": {
        "temperature": 0, "max_new_tokens": new_tokens, "ignore_eos": True}})
    if not isinstance(response, list) or len(response) != batch:
        raise ValueError("Unexpected batch response")
    if any(len(item.get("output_ids", [])) != new_tokens for item in response):
        raise ValueError("A request did not generate the requested token count")
    sources = list(trace_dir.glob("topk-*.jsonl"))
    if len(sources) != 1:
        raise RuntimeError(f"Expected one SGLang worker trace after generation, found {sources}")
    source = sources[0]
    raw = source.read_text(encoding="utf-8")
    events = extract_decode(raw, batch, new_tokens)
    output.mkdir(parents=True, exist_ok=True)
    (output / "routes.jsonl").write_text(
        "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events),
        encoding="utf-8")
    (output / "response.json").write_text(json.dumps(response), encoding="utf-8")
    return {"events": len(events), "batch": batch, "new_tokens": new_tokens,
            "kind": kind, "length": length,
            "output_hash": hashlib.sha256(json.dumps(
                [x["output_ids"] for x in response]).encode()).hexdigest()}


def stream_one(url, prompt, new_tokens, barrier):
    barrier.wait(timeout=30)
    body = json.dumps({"text": prompt, "sampling_params": {
        "temperature": 0, "max_new_tokens": new_tokens, "ignore_eos": True},
        "stream": True}).encode()
    req = Request(url + "/generate", data=body,
                  headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    event_times = []
    final_ids = []
    first_event_tokens = 0
    with urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            ids = event.get("output_ids", [])
            if len(ids) > len(final_ids):
                final_ids = ids
                event_times.append(time.perf_counter() - start)
                if len(event_times) == 1:
                    first_event_tokens = len(ids)
    if len(final_ids) != new_tokens or not event_times:
        raise ValueError(f"Expected {new_tokens} output IDs, got {len(final_ids)}")
    return {"ttft_ms": event_times[0] * 1000,
            # An SSE event may contain more than one newly generated token.
            # Mean TPOT uses the first-to-last interval and the output ID count.
            "tpot_ms": (event_times[-1] - event_times[0]) * 1000 / (new_tokens - 1),
            "total_ms": event_times[-1] * 1000,
            "sse_events": len(event_times),
            "first_event_tokens": first_event_tokens,
            "output_ids": final_ids}


def timing_case(url, output, kind, batch, length, new_tokens, seed, rounds):
    measured = []
    for round_id in range(rounds):
        ps = prompts(kind, batch, length, seed + round_id)
        barrier = Barrier(batch)
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
            futures = [pool.submit(stream_one, url, p, new_tokens, barrier) for p in ps]
            results = [f.result() for f in futures]
        wall_s = time.perf_counter() - started
        measured.append({"round": round_id, "ttft_p50_ms": statistics.median(
            x["ttft_ms"] for x in results), "tpot_p50_ms": statistics.median(
            x["tpot_ms"] for x in results), "throughput_tok_s": batch * new_tokens / wall_s,
            "wall_ms": wall_s * 1000,
            "coalesced_tokens": sum(new_tokens - x["sse_events"] for x in results),
            "first_event_max_tokens": max(x["first_event_tokens"] for x in results),
            "output_hash": hashlib.sha256(json.dumps(
                [x["output_ids"] for x in results]).encode()).hexdigest()})
    output.mkdir(parents=True, exist_ok=True)
    (output / "timing.json").write_text(json.dumps(measured, indent=2), encoding="utf-8")
    return {"rounds": rounds,
            "ttft_p50_ms": statistics.median(x["ttft_p50_ms"] for x in measured),
            "tpot_p50_ms": statistics.median(x["tpot_p50_ms"] for x in measured),
            "throughput_tok_s": statistics.median(x["throughput_tok_s"] for x in measured)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["trace", "timing"])
    parser.add_argument("--url", default="http://127.0.0.1:30123")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=["diverse", "correlated"], required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--length", choices=["short", "long"], required=True)
    parser.add_argument("--new-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.new_tokens < 2 or args.batch < 1:
        parser.error("Need at least 2 generated tokens and 1 request")
    if args.mode == "trace":
        if args.trace_dir is None:
            parser.error("Trace mode needs --trace-dir")
        result = trace_case(args.url, args.trace_dir, args.output, args.kind,
                            args.batch, args.length, args.new_tokens, args.seed)
    else:
        result = timing_case(args.url, args.output, args.kind, args.batch,
                             args.length, args.new_tokens, args.seed, args.rounds)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
