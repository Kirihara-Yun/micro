"""Select relocated validation rows and decode their original GPT-2 text."""

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from probe_expert_delivery import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--gpt2-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=4171)
    args = parser.parse_args()
    data = np.load(args.packed, mmap_mode="r")
    if data.ndim != 2 or not 1 <= args.requests <= len(data) or not 1 <= args.gpt2_tokens <= data.shape[1]:
        parser.error("The packed dataset must contain the requested rows and sequence length")
    rows = np.random.default_rng(args.seed).choice(len(data), args.requests, replace=False)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    texts = tokenizer.batch_decode(data[rows, :args.gpt2_tokens].tolist(), skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
    if any(not text.strip() for text in texts):
        raise ValueError("A selected validation row decoded to empty text")
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(texts, stream, ensure_ascii=False)
        stream.write("\n")
    meta = dict(seed=args.seed, packed_sha256=sha256(args.packed), prompts_sha256=sha256(args.out),
                gpt2_tokens=args.gpt2_tokens, tokenizer_snapshot=args.tokenizer.name, rows=rows.tolist())
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
