"""Compare FFN placement on the same checkpoint and fixed token stream."""

import argparse
from functools import partial
import json
import time

import numpy as np
import torch

from decode_v2 import add_decode_arguments, load_decode_inputs
from execution_runtime import (
    CUDA_POLICIES, EXCHANGE_POLICY, FUSED_POLICIES, GRAPH_POLICY, POLICIES,
    host_weight_bytes, install_policy, logical_transfer_bytes,
)
from model_v2 import KVCache


@torch.inference_mode()
def replay(model, rows, prompt_len, synchronize, *, capture=False):
    timings, logits = [], []
    for row in rows:
        cache = KVCache(row.size(1))
        model(row[:, :prompt_len], cache)
        synchronize()
        for position in range(prompt_len, row.size(1)):
            start = time.perf_counter()
            result = model(row[:, position:position + 1], cache)
            synchronize()
            timings.append((time.perf_counter() - start) * 1000)
            if capture:
                logits.append(result.float().cpu())
    return timings, torch.cat(logits) if capture else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_decode_arguments(parser)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--decode-batch-size", type=int, default=1)
    parser.add_argument("--policies", nargs="+", choices=(*POLICIES, *CUDA_POLICIES, *FUSED_POLICIES, GRAPH_POLICY))
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--audit-failures", action="store_true",
                        help="Record incompatible logits and continue with the remaining policies")
    args = parser.parse_args()
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if args.policies is None:
        args.policies = ("resident", "stage-copy", "joint-copy") if cuda else POLICIES
    if (args.rounds < 1 or args.decode_batch_size < 1 or
            args.requests % args.decode_batch_size or
            len(set(args.policies)) != len(args.policies)):
        parser.error("Use positive rounds and distinct policies")
    if not cuda and set(args.policies).intersection((*CUDA_POLICIES, EXCHANGE_POLICY, GRAPH_POLICY)):
        parser.error("Pinned, fused exchange and graph comparisons require CUDA")

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    base_logits = None
    for policy in ("reference", *args.policies):
        configure = None if policy == "reference" else partial(install_policy, policy=policy)
        model, rows, kind = load_decode_inputs(args, parser, configure=configure, fixed_stream=True)
        if kind not in ("single", "two", "two_no_swap"):
            parser.error("Execution comparison requires a composed FFN checkpoint")
        rows = rows.reshape(-1, args.decode_batch_size, rows.shape[-1])
        # Check all incremental logits on the same batch of fixed sequences.
        _, logits = replay(model, rows, args.prompt_len, synchronize, capture=True)
        if base_logits is None:
            base_logits = logits
        dtype = next(model.parameters()).dtype
        default_tol = 0.03 if args.bf16 else 1e-4
        agreement = (logits.argmax(-1) == base_logits.argmax(-1)).float().mean().item()
        peak_error = (logits - base_logits).abs().max().item()
        try:
            torch.testing.assert_close(
                logits, base_logits,
                atol=default_tol if args.atol is None else args.atol,
                rtol=default_tol if args.rtol is None else args.rtol,
            )
        except AssertionError as error:
            if not args.audit_failures:
                raise
            print(json.dumps(dict(kind=kind, policy=policy, device=str(device), dtype=str(dtype),
                                  passed=False, max_abs_logit_delta=peak_error,
                                  argmax_agreement=agreement, error=str(error))), flush=True)
            del model
            continue
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        rounds = [replay(model, rows, args.prompt_len, synchronize)[0] for _ in range(args.rounds)]
        measured = np.asarray(rounds)
        result = dict(
            kind=kind, policy=policy, device=str(device), dtype=str(dtype), requests=args.requests,
            decode_batch_size=args.decode_batch_size,
            prompt_tokens=args.prompt_len, decode_tokens_per_request=args.new_tokens - 1,
            p50_ms_by_round=np.median(measured, axis=1).tolist(),
            p95_ms_by_round=np.percentile(measured, 95, axis=1).tolist(),
            passed=True, max_abs_logit_delta=peak_error, argmax_agreement=agreement,
            host_candidate_bytes=host_weight_bytes(model) if cuda else None,
        )
        if cuda:
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            result["logical_transfer_bytes_per_token"] = logical_transfer_bytes(model, dtype, policy)
            result["logical_transfer_bytes_per_step"] = logical_transfer_bytes(
                model, dtype, policy, batch=args.decode_batch_size,
            )
        print(json.dumps(result), flush=True)
        del model


if __name__ == "__main__":
    main()
