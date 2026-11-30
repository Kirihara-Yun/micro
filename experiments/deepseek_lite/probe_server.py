"""Probe a local SGLang DeepSeek-V2-Lite server with fixed generation."""

import argparse
import json
import time
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:30123")
    args = p.parse_args()
    body = json.dumps({"text": "The future of sparse AI systems is",
                       "sampling_params": {"temperature": 0, "max_new_tokens": 8}}).encode()
    request = Request(args.url + "/generate", data=body,
                      headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    print(json.dumps({"wall_s": time.perf_counter() - start, "result": result}), flush=True)


if __name__ == "__main__":
    main()
