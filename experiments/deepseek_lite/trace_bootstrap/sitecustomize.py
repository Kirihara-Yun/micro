"""Opt-in SGLang route trace, loaded by Python in launcher and worker processes.

Set MICRO_ROUTE_TRACE_DIR to an existing directory and put this directory first
on PYTHONPATH. Use --disable-cuda-graph for the trace run. This is deliberately
an instrumented run: copying IDs to CPU synchronizes CUDA and invalidates timing.
The model output is unchanged. Each worker writes to its own PID JSONL file.
"""

import json
import os
from collections import defaultdict
from pathlib import Path


def route_event(layer, call, ids, routed_count):
    """Convert TopK IDs into the analyzer schema, excluding padded/shared IDs."""
    rows = []
    for row in ids:
        routed = [int(value) for value in row if 0 <= int(value) < routed_count]
        if routed:
            rows.append(routed)
    if not rows:
        return None
    return {"phase": "unknown", "step": call, "layer": layer,
            "expert_ids": rows, "tokens": len(rows)}


def install(trace_dir):
    from sglang.srt.layers.moe.topk import TopK

    destination = Path(trace_dir)
    if not destination.is_dir():
        raise RuntimeError(f"Route trace directory does not exist: {destination}")
    counts = defaultdict(int)
    path = destination / f"topk-{os.getpid()}.jsonl"

    def wrap(original):
        def traced(self, hidden_states, router_logits, **kwargs):
            output = original(self, hidden_states, router_logits, **kwargs)
            ids = getattr(output, "topk_ids", None)
            if ids is None or self.layer_id is None:
                return output
            # SGLang may call TopK while capturing a CUDA graph. A host read is
            # illegal there; tracing runs disable graphs, and we skip any capture.
            if ids.is_cuda:
                import torch
                if torch.cuda.is_current_stream_capturing():
                    return output
            layer = int(self.layer_id)
            call = counts[layer]
            counts[layer] += 1
            event = route_event(layer, call, ids.detach().cpu().tolist(),
                                int(router_logits.shape[-1]))
            if event is not None:
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(event, separators=(",", ":")) + "\n")
            return output
        return traced

    TopK.forward_cuda = wrap(TopK.forward_cuda)
    TopK.forward_native = wrap(TopK.forward_native)
    TopK.forward_cpu = wrap(TopK.forward_cpu)


if os.environ.get("MICRO_ROUTE_TRACE_DIR"):
    install(os.environ["MICRO_ROUTE_TRACE_DIR"])
