"""Compare SGLang greedy output IDs with the trained cached decoder."""

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import numpy as np
import torch

SOURCE = Path(os.environ.get(
    "MICRO_VERTICAL_BASE",
    Path(__file__).resolve().parents[1] / "research_composed_operators",
))
sys.path.insert(0, str(SOURCE))

from model import ModelConfig  # noqa: E402
from model_v2 import CausalTransformer, KVCache  # noqa: E402
from model_vertical import VerticalTransformer  # noqa: E402


def server_generate(url, prompt, count):
    body = json.dumps({
        "input_ids": prompt, "sampling_params": {
            "temperature": 0, "max_new_tokens": count, "ignore_eos": True,
        },
    }).encode()
    request = Request(url + "/generate", data=body,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    return result["output_ids"]


@torch.inference_mode()
def check(checkpoint, prompts, *, url, row_offset, requests, prompt_len,
          new_tokens, device, bf16):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kind = state["settings"]["kind"]
    if kind not in ("two", "two_vertical_carry"):
        raise ValueError(f"Unsupported checkpoint kind: {kind}")
    cfg = ModelConfig(**state["settings"]["config"])
    if prompt_len + new_tokens - 1 > cfg.context:
        raise ValueError("Sequence exceeds model context")
    data = np.load(prompts, mmap_mode="r")
    if row_offset < 0 or requests < 1 or row_offset + requests > len(data):
        raise ValueError("Prompt rows exceed dataset")
    model = (VerticalTransformer(cfg, kind) if kind == "two_vertical_carry" else
             CausalTransformer(cfg, kind))
    model.load_state_dict(state["model"], strict=True)
    model.to(device=device, dtype=torch.bfloat16 if bf16 else torch.float32).eval()
    for row in range(row_offset, row_offset + requests):
        prompt = np.asarray(data[row, :prompt_len], dtype=np.int64).tolist()
        ids = torch.tensor(prompt, device=device)[None]
        cache = KVCache(prompt_len + new_tokens - 1)
        logits = model(ids, cache)
        token = logits[:, -1:].argmax(dim=-1)
        expected = [int(token.item())]
        for _ in range(new_tokens - 1):
            token = model(token, cache)[:, -1:].argmax(dim=-1)
            expected.append(int(token.item()))
        actual = server_generate(url, prompt, new_tokens)
        if actual != expected:
            first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                         min(len(actual), len(expected)))
            raise AssertionError(f"row {row}: first different generated token at {first}: "
                                 f"server={actual[first:first+3]}, reference={expected[first:first+3]}")
    return {"kind": kind, "requests": requests, "prompt_len": prompt_len,
            "new_tokens": new_tokens, "match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:31370")
    parser.add_argument("--row-offset", type=int, default=32)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.checkpoint, args.prompts, url=args.url,
                           row_offset=args.row_offset, requests=args.requests,
                           prompt_len=args.prompt_len, new_tokens=args.new_tokens,
                           device=args.device, bf16=args.bf16)))


if __name__ == "__main__":
    main()
