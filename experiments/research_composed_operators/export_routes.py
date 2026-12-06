"""Export exact block requests from the reference model on a fixed token stream."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess

import torch

import causal_reference
import decode_v2
import execution_runtime
import model as model_module
import model_v2
from decode_v2 import add_decode_arguments, load_decode_inputs
from execution_runtime import install_policy
from model import _router_top1
from model_v2 import KVCache


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_router_ids(sink, layer, stage, cfg):
    def hook(_module, _inputs, output):
        candidates = output.shape[-1] // cfg.n_groups
        logits = output.unflatten(-1, (cfg.n_groups, candidates))
        _, ids = _router_top1(logits, cfg.router_temp)
        sink[layer, stage] = ids

    return hook


@torch.inference_mode()
def export(model, rows, prompt_len, write):
    captured = {}
    stage_counts = []
    with ExitStack() as hooks:
        for layer_index, layer in enumerate(model.layers):
            ffn = layer.ffn
            if hasattr(ffn, "routers"):
                routers = ffn.routers
            else:
                routers = (ffn.router1, ffn.router2) if hasattr(ffn, "router2") else (ffn.router,)
            stage_counts.append(len(routers))
            for stage, router in enumerate(routers):
                if router is None:
                    continue
                handle = router.register_forward_hook(
                    capture_router_ids(captured, layer_index, stage, ffn.cfg)
                )
                hooks.callback(handle.remove)
        for request, tokens in enumerate(rows):
            cache = KVCache(tokens.numel())
            model(tokens[None, :prompt_len], cache)
            for position in range(prompt_len, tokens.numel()):
                captured.clear()
                model(tokens[None, position:position + 1], cache)
                for layer in range(len(model.layers)):
                    if (layer, 0) not in captured and (layer, 1) in captured:
                        captured[layer, 0] = torch.zeros_like(captured[layer, 1])
                if len(captured) != sum(stage_counts):
                    raise RuntimeError("Router observations did not cover all layers and stages")
                for layer, count in enumerate(stage_counts):
                    candidates = torch.stack(
                        [captured[layer, stage].flatten() for stage in range(count)]
                    )
                    write(dict(type="route", request=request, position=position, layer=layer,
                               stages=candidates.tolist()))


@torch.inference_mode()
def export_greedy_batch(model, prompts, new_tokens, write):
    captured = {}
    with ExitStack() as hooks:
        for layer_index, layer in enumerate(model.layers):
            ffn = layer.ffn
            routers = (ffn.router1, ffn.router2) if hasattr(ffn, "router2") else (ffn.router,)
            for stage, router in enumerate(routers):
                if router is None:
                    continue
                handle = router.register_forward_hook(
                    capture_router_ids(captured, layer_index, stage, ffn.cfg)
                )
                hooks.callback(handle.remove)
        cache = KVCache(prompts.size(1) + new_tokens - 1)
        logits = model(prompts, cache)
        token = logits[:, -1:].argmax(dim=-1)
        for position in range(prompts.size(1), prompts.size(1) + new_tokens - 1):
            captured.clear()
            logits = model(token, cache)
            for layer in range(len(model.layers)):
                if (layer, 0) not in captured and (layer, 1) in captured:
                    captured[layer, 0] = torch.zeros_like(captured[layer, 1])
            for layer in range(len(model.layers)):
                for request in range(prompts.size(0)):
                    candidates = torch.stack([
                        captured[layer, stage][request, 0]
                        for stage in range(2)
                    ])
                    write(dict(type="route", request=request, position=position,
                               layer=layer, stages=candidates.tolist()))
            token = logits[:, -1:].argmax(dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_decode_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row-offset", type=int, default=0)
    parser.add_argument("--policy", choices=("reference", "cpu-blocks"), default="reference")
    parser.add_argument("--greedy-batch", action="store_true")
    parser.add_argument("--source-tree", type=Path, default=Path(__file__).resolve().parent,
                        help="Git checkout to record alongside the exact source file hashes")
    args = parser.parse_args()
    configure = None if args.policy == "reference" else partial(install_policy, policy=args.policy)
    model, rows, kind = load_decode_inputs(
        args, parser, configure, fixed_stream=not args.greedy_batch, row_offset=args.row_offset
    )
    if kind not in ("single", "two", "two_no_swap", "two_parallel", "two_shared_a", "two_a4"):
        parser.error("Expected a composed FFN checkpoint")
    cfg = model.layers[0].ffn.cfg
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=args.source_tree, text=True
    ).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--", "."], cwd=args.source_tree, text=True
    ).strip())
    source_modules = (causal_reference, decode_v2, execution_runtime, model_module, model_v2)
    sources = [Path(__file__), *(Path(module.__file__) for module in source_modules)]
    with args.output.open("x", encoding="utf-8") as stream:
        def write(record):
            stream.write(json.dumps(record) + "\n")

        dtype = next(model.parameters()).dtype
        write(dict(type="metadata", schema="micro-routes-v1", kind=kind, revision=revision,
                   checkout_dirty=dirty, code_sha256={source.name: sha256(source) for source in sources},
                   checkpoint_sha256=sha256(args.checkpoint),
                   tokens_sha256=sha256(args.prompts), device=str(rows.device), dtype=str(dtype),
                   policy=args.policy, row_offset=args.row_offset, requests=len(rows),
                   route_mode="greedy-batch" if args.greedy_batch else "fixed-stream",
                   prompt_len=args.prompt_len, decode_steps=args.new_tokens - 1,
                   num_layers=len(model.layers), num_stages=1 if kind == "single" else 2,
                   num_groups=cfg.n_groups, num_candidates=cfg.n_candidates,
                   block_bytes=cfg.group_dim ** 2 * torch.empty((), dtype=dtype).element_size()))
        if args.greedy_batch:
            export_greedy_batch(model, rows, args.new_tokens, write)
        else:
            export(model, rows, args.prompt_len, write)


if __name__ == "__main__":
    main()
