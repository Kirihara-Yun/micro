"""Measure concurrent SGLang streaming requests on fixed token IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from threading import Barrier
import time
from urllib.request import Request, urlopen

import numpy as np


def generate(url, ids, count, barrier):
    body = json.dumps({
        "input_ids": ids, "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": count, "ignore_eos": True},
    }).encode()
    request = Request(url + "/generate", data=body,
                      headers={"Content-Type": "application/json"})
    barrier.wait()
    start = time.perf_counter()
    first = None
    with urlopen(request, timeout=180) as response:
        last = None
        output = []
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            ids = event.get("output_ids", [])
            if len(ids) > len(output):
                last = time.perf_counter()
                if first is None:
                    first = last
                output = ids
    if len(output) != count or first is None or last is None:
        raise RuntimeError(f"Expected {count} cumulative output IDs, got {len(output)}")
    return first - start, (last - first) / (count - 1), last, start, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31234")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--row-offset", type=int, default=0,
                        help="First prompt row; use held-out rows for final timing")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if (args.tokens < 2 or min(args.batch, args.rounds, args.prompt_len) < 1
            or args.row_offset < 0):
        parser.error("Require positive workload sizes and at least two output tokens")
    data = np.load(args.prompts, mmap_mode="r")
    if (data.ndim != 2 or data.shape[0] < args.row_offset + args.batch or
            data.shape[1] < args.prompt_len):
        parser.error("Prompt file does not contain enough rows and columns")
    prompts = data[args.row_offset:args.row_offset + args.batch, :args.prompt_len].tolist()
    with ThreadPoolExecutor(max_workers=args.batch) as pool:
        for index in range(args.rounds + 1):
            barrier = Barrier(args.batch)
            jobs = [pool.submit(generate, args.url, prompt, args.tokens, barrier)
                    for prompt in prompts]
            records = [job.result() for job in jobs]
            if index == 0:
                continue
            ttft, tpot, finish, start, output = zip(*records)
            elapsed = max(finish) - min(start)
            print(json.dumps(dict(round=index, batch=args.batch, prompt_tokens=args.prompt_len,
                                  row_offset=args.row_offset,
                                  new_tokens=args.tokens, ttft_p50_ms=float(np.median(ttft)) * 1000,
                                  tpot_p50_ms=float(np.median(tpot)) * 1000,
                                  tok_s=args.batch * args.tokens / elapsed,
                                  output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest())),
                  flush=True)


if __name__ == "__main__":
    main()
