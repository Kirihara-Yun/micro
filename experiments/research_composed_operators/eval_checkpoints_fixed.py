"""Evaluate checkpoints on identical validation rows, independent of training batch size."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig
from model_v2 import CausalTransformer
from train_v2 import loss_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=80)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    val = np.load(args.data, mmap_mode="r")
    if val.ndim != 2 or not 0 < args.rows <= len(val) or args.batch < 1:
        parser.error("Expected a 2D validation file, valid row count, and positive batch")
    for checkpoint in args.checkpoints:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings = state["settings"]
        model = CausalTransformer(ModelConfig(**settings["config"]), settings["kind"])
        model.load_state_dict(state["model"])
        del state
        gc.collect()
        model = model.to(args.device).eval()
        total, tokens = 0.0, 0
        with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16):
            for begin in range(0, args.rows, args.batch):
                end = min(begin + args.batch, args.rows)
                batch = torch.from_numpy(np.asarray(val[begin:end], dtype=np.int64)).to(args.device)
                n = batch.size(0) * (batch.size(1) - 1)
                total += loss_for(model, batch).item() * n
                tokens += n
        print(json.dumps({"checkpoint": str(checkpoint), "kind": settings["kind"],
                          "rows": args.rows, "tokens": tokens, "val_nll": total / tokens}), flush=True)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
