"""Train a causal model with restartable optimizer and data state."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import ModelConfig
from model_v2 import CausalTransformer


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def trim_metrics_after_checkpoint(path, step):
    """Discard logged steps that will be replayed after a crash."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break  # An interrupted append may leave an incomplete final row.
        if row["step"] > step:
            break
        kept.append(line)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    temporary.replace(path)


def batch_at(data, rng, size, device):
    rows = rng.integers(len(data), size=size)
    return torch.from_numpy(data[rows].astype(np.int64)).to(device)


def loss_for(model, batch):
    return F.cross_entropy(model(batch)[:, :-1].transpose(1, 2).float(), batch[:, 1:])


def lr_at(step, total, warmup, lr):
    if step <= warmup:
        return lr * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def expected_unique_fraction(router_outputs, cfg, batch):
    """Differentiable expected distinct candidate count per group and position."""
    if not router_outputs:
        raise RuntimeError("No router outputs captured for the unique-set objective")
    fractions = []
    for logits in router_outputs:
        probabilities = logits.float().unflatten(-1, (cfg.n_groups, cfg.n_candidates))
        probabilities = probabilities.div(cfg.router_temp).softmax(dim=-1)
        distinct = 1 - (1 - probabilities).prod(dim=0)
        fractions.append(distinct.sum(dim=-1).mean() / batch)
    return torch.stack(fractions).mean()


def run(args, *, candidates=None):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_path = args.data / "train.npy"
    val_path = args.data / "val.npy"
    train = np.load(train_path, mmap_mode="r")
    val = np.load(val_path, mmap_mode="r")
    if train.ndim != 2 or val.ndim != 2 or train.shape[1] != val.shape[1] or train.shape[1] < 2:
        raise ValueError("train.npy and val.npy need the same sequence length of at least two")
    cfg = ModelConfig(context=train.shape[1], seed=args.seed)
    if args.tiny:
        cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                          context=train.shape[1], n_groups=4, group_dim=8,
                          n_candidates=4, n_experts=4, moe_intermediate=32, seed=args.seed)
    if candidates is not None:
        cfg = replace(cfg, n_candidates=candidates)
    if args.d_model is not None:
        cfg = replace(cfg, d_model=args.d_model)
    if getattr(args, "n_layers", None) is not None:
        cfg = replace(cfg, n_layers=args.n_layers)
    if args.n_groups is not None:
        cfg = replace(cfg, n_groups=args.n_groups)
    if args.group_dim is not None:
        cfg = replace(cfg, group_dim=args.group_dim)
    if args.n_heads is not None:
        cfg = replace(cfg, n_heads=args.n_heads)
    if args.moe_intermediate is not None:
        cfg = replace(cfg, moe_intermediate=args.moe_intermediate)
    if args.moe_gate_scale is not None:
        cfg = replace(cfg, moe_gate_scale=args.moe_gate_scale)
    if args.moe_down_init_scale is not None:
        cfg = replace(cfg, moe_down_init_scale=args.moe_down_init_scale)
    if cfg.d_model != cfg.n_groups * cfg.group_dim:
        raise ValueError("d_model must equal n_groups * group_dim")
    if cfg.d_model % cfg.n_heads or cfg.group_dim % cfg.n_groups:
        raise ValueError("heads must divide d_model and groups must divide group_dim")
    model = CausalTransformer(cfg, args.kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    unique_coef = getattr(args, "route_unique_coef", 0.0)
    if unique_coef and args.kind in ("moe", "two_shared_a", "two_routed_shared_a", "two_a4"):
        raise ValueError("Unique-set objective is unavailable for this model kind")
    route_outputs = []
    handles = []
    if unique_coef:
        def capture(_module, _inputs, output):
            route_outputs.append(output)

        for layer in model.layers:
            ffn = layer.ffn
            routers = (ffn.router1, ffn.router2) if hasattr(ffn, "router2") else (ffn.router,)
            handles.extend(router.register_forward_hook(capture) for router in routers)
    precision = torch.bfloat16 if args.bf16 else torch.float32
    settings = {
        "kind": args.kind, "config": asdict(cfg), "steps": args.steps,
        "warmup": args.warmup, "lr": args.lr, "batch": args.batch, "accum": args.accum,
        "bf16": args.bf16, "device": str(device),
        "data": [str(p.resolve()) for p in (train_path, val_path)],
    }
    if unique_coef:
        settings["route_unique_coef"] = unique_coef
    start = 0
    marker = args.out / "completed.json"
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Resume requires identical model, schedule, precision, and data paths")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["data_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        start = state["step"]
        trim_metrics_after_checkpoint(args.out / "metrics.jsonl", start)
    else:
        marker.unlink(missing_ok=True)
    end = args.steps if args.stop_after is None else args.stop_after
    if start == end == args.steps:
        marker.write_text(json.dumps({"step": start, "target_tokens":
                                     start * args.batch * args.accum * (cfg.context - 1)}) + "\n",
                          encoding="utf-8")
        return
    if not start < end <= args.steps:
        raise ValueError("The stop step must exceed the checkpoint step and fit the schedule")
    args.out.mkdir(parents=True, exist_ok=True)
    targets_per_step = args.batch * args.accum * (cfg.context - 1)
    save_every = getattr(args, "save_every", 250)
    synchronize = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    for signum in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", None)):
        if signum is not None:
            signal.signal(signum, request_stop)
    with (args.out / "metrics.jsonl").open("a" if args.resume else "w", encoding="utf-8") as log:
        for step in range(start + 1, end + 1):
            model.train()
            synchronize()
            began = time.perf_counter()
            lr = lr_at(step, args.steps, args.warmup, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            losses = []
            unique_losses = []
            for _ in range(args.accum):
                route_outputs.clear()
                batch = batch_at(train, rng, args.batch, device)
                with torch.autocast(device.type, dtype=precision, enabled=args.bf16):
                    language_loss = loss_for(model, batch)
                    unique_loss = (expected_unique_fraction(route_outputs, cfg, args.batch)
                                   if unique_coef else language_loss.new_zeros(()))
                    loss = language_loss + unique_coef * unique_loss
                (loss / args.accum).backward()
                losses.append(language_loss.detach())
                if unique_coef:
                    unique_losses.append(unique_loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            synchronize()
            seconds = time.perf_counter() - began
            metrics = dict(step=step, target_tokens=step * targets_per_step, lr=lr,
                           loss=torch.stack(losses).mean().item(), tokens_per_s=targets_per_step / seconds)
            if unique_losses:
                metrics["expected_unique_fraction"] = torch.stack(unique_losses).mean().item()
            evaluate = step % args.eval_every == 0 or step == end
            if evaluate:
                model.eval()
                val_rng = np.random.default_rng(0)
                with torch.no_grad(), torch.autocast(device.type, dtype=precision, enabled=args.bf16):
                    valid = [loss_for(model, batch_at(val, val_rng, args.batch, device))
                             for _ in range(args.eval_batches)]
                    metrics["val_nll"] = torch.stack(valid).mean().item()
            if evaluate or step % save_every == 0 or stop_requested:
                state = dict(settings=settings, step=step, model=model.state_dict(),
                             optimizer=optimizer.state_dict(), data_rng=rng.bit_generator.state,
                             torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
                save_checkpoint(args.out / "latest.pt", state)
            if device.type == "cuda":
                metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            if stop_requested and step < args.steps:
                raise SystemExit(75)
    if end == args.steps:
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps({"step": end, "target_tokens": end * targets_per_step}) + "\n",
                             encoding="utf-8")
        temporary.replace(marker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=("moe", "single", "two", "two_no_swap", "two_parallel", "two_shared_a", "two_routed_shared_a", "two_a4"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="Use 64-token vocabulary for smoke checks")
    parser.add_argument("--candidates", type=int, help="Override the number of candidates per conditional group")
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-layers", type=int)
    parser.add_argument("--n-groups", type=int)
    parser.add_argument("--group-dim", type=int)
    parser.add_argument("--n-heads", type=int)
    parser.add_argument("--moe-intermediate", type=int)
    parser.add_argument("--moe-gate-scale", type=float)
    parser.add_argument("--moe-down-init-scale", type=float)
    parser.add_argument("--route-unique-coef", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.accum, args.eval_every,
           args.eval_batches, args.save_every) < 1 or args.warmup < 0:
        parser.error("Steps, batch, accumulation and evaluation sizes must be positive")
    if args.n_layers is not None and args.n_layers < 1:
        parser.error("Layer count must be positive")
    if args.candidates is not None and (args.candidates < 1 or args.kind == "moe"):
        parser.error("Candidate overrides require a composed variant and a positive count")
    if (args.moe_gate_scale is not None and args.moe_gate_scale <= 0) or (
            args.moe_down_init_scale is not None and args.moe_down_init_scale <= 0):
        parser.error("MoE scaling factors must be positive")
    if args.route_unique_coef < 0:
        parser.error("Unique-set coefficient must be nonnegative")
    run(args, candidates=args.candidates)


if __name__ == "__main__":
    main()
