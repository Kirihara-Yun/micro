"""End-to-end exact-router comparison of two DAC storage delivery paths."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from capture_mixtral_prefix import moe_name
from dac_cache_order import CACHE_ORDERS, load_ordered, metered_cache_type
from dac_pinned_store import pinned_store_type
from probe_expert_delivery import kernel_read_bytes, sha256


class CachedMoE(torch.nn.Module):
    def __init__(self, layer, gate, cache, *, prefetch, cache_order="native"):
        super().__init__()
        self.layer = layer
        self.gate = gate
        self.cache = cache
        self.prefetch = prefetch
        self.cache_order = cache_order

    def forward(self, hidden):
        original = hidden.shape
        x = hidden.view(-1, original[-1])
        _, probabilities, ids = self.gate(x)
        keys = [(self.layer, expert) for expert in sorted(set(ids.flatten().tolist()))]
        if self.prefetch and original[-2] > 1:
            self.cache.prefetch_ssd_batch(keys, is_prefill=True)
        y = torch.zeros_like(x, dtype=torch.float32)
        for (_, expert_id), expert in load_ordered(self.cache, keys, self.cache_order):
            row, slot = (ids == expert_id).nonzero(as_tuple=True)
            scores = probabilities[row, slot].float().unsqueeze(-1)
            values = expert(x.index_select(0, row)).float()
            y.index_add_(0, row, values * scores)
        return y.to(x.dtype).view(original)


def build_model(args):
    root = args.mecc_root.resolve()
    e2e = root / "mecc_package" / "e2e"
    sys.path.insert(0, str(e2e))
    from tiered_engine import ExpertWeights, LayerExpertCache, SSDExpertStore

    store_type = SSDExpertStore
    if args.method != "dac_native":
        store_type = pinned_store_type(store_type, ExpertWeights, delivery=args.method)
    config = AutoConfig.from_pretrained(args.snapshot, local_files_only=True)
    if config.model_type != "mixtral" or not 1 <= args.depth <= config.num_hidden_layers:
        raise ValueError("Expected a Mixtral snapshot and a valid model depth")
    full_depth = config.num_hidden_layers
    config.num_hidden_layers = args.depth
    config._attn_implementation = "sdpa"
    config.use_cache = True
    dtype, device = torch.float16, torch.device("cuda")
    index = args.snapshot / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    captured = torch.load(args.profile, map_location="cpu", weights_only=True)
    if captured["checkpoint_index_sha256"] != sha256(index):
        raise ValueError("Ranking trace comes from another Mixtral snapshot")
    fit_end = sum(captured["prompt_lengths"][:args.fit_requests])
    if not 0 < args.fit_requests < len(captured["prompt_lengths"]):
        raise ValueError("Use a valid fit prompt boundary")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config)
    by_file = {}
    for name, _ in model.named_parameters():
        if ".experts." not in name:
            original = name.replace(".mlp.", ".block_sparse_moe.")
            by_file.setdefault(weight_map[original], []).append((name, original))
    for shard, names in by_file.items():
        with safe_open(args.snapshot / shard, framework="pt", device="cpu") as file:
            for name, original in names:
                set_module_tensor_to_device(model, name, device, value=file.get_tensor(original), dtype=dtype)

    store = store_type(str(args.store_root), config.hidden_size, config.intermediate_size, dtype=dtype)
    cache_type = metered_cache_type(LayerExpertCache)
    caches = []
    for index, layer in enumerate(model.model.layers):
        module = moe_name(layer)
        existing = getattr(layer, module)
        routes = captured["routes"].get(index)
        counts = Counter() if routes is None else Counter(routes[:fit_end].flatten().tolist())
        experts = sorted(range(config.num_local_experts), key=lambda expert: (-counts[expert], expert))
        ranked = [(index, expert) for expert in experts]
        if not all(store.has(key) for key in ranked):
            raise ValueError(f"Existing DAC store is incomplete at layer {index}")
        cache = cache_type(index, store, ranked, args.hbm_slots, args.host_slots, device,
                           policy="ours", cold_ssd=True)
        setattr(layer, module, CachedMoE(index, existing.gate, cache, prefetch=args.ssd_prefetch,
                                       cache_order=args.cache_order))
        caches.append(cache)
    model = model.to(device).eval()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return model, caches, full_depth, revision


def step(model, ids, cache, layer_caches):
    torch.cuda.synchronize()
    before = kernel_read_bytes()
    before_copies = sum(layer.h2d_experts for layer in layer_caches)
    start = time.perf_counter()
    result = model(input_ids=ids, past_key_values=cache, use_cache=True)
    logits = result.logits[:, -1]
    token = logits.argmax(dim=-1).unsqueeze(-1)
    torch.cuda.synchronize()
    sample = dict(ms=(time.perf_counter() - start) * 1000,
                  kernel_read_bytes=kernel_read_bytes() - before,
                  h2d_experts=sum(layer.h2d_experts for layer in layer_caches)-before_copies,
                  token=int(token.item()) if len(token) == 1 else token.squeeze(-1).tolist(),
                  logit_sha256=hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest())
    return token, result.past_key_values, sample


@torch.inference_mode()
def run(args):
    import resource

    prepared = time.perf_counter()
    model, caches, full_depth, revision = build_model(args)
    torch.cuda.synchronize()
    setup_ms = (time.perf_counter() - prepared) * 1000
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    trials = []
    torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(args.prompt_ids), args.batch_size):
        prompt_ids = args.prompt_ids[start:start + args.batch_size]
        inputs = tokenizer([prompts[i] for i in prompt_ids], truncation=True,
                           max_length=args.max_prompt_tokens)["input_ids"]
        lengths = {len(ids) for ids in inputs}
        if len(lengths) != 1:
            raise ValueError("Choose prompts of equal tokenized length for unpadded batches")
        token = torch.tensor(inputs, device="cuda")
        context = token.shape[1]
        cache = None
        samples = []
        for _ in range(args.decode_steps + 1):
            token, cache, sample = step(model, token, cache, caches)
            samples.append(sample)
        trial = dict(prompt_ids=prompt_ids, prompt_tokens=context, prefill=samples[0], decode=samples[1:])
        if args.batch_size == 1:
            trial["prompt_id"] = prompt_ids[0]
        trials.append(trial)
    return dict(
        schema="micro-dac-delivery-e2e-v1", method=args.method, dtype="float16",
        scope="full-model" if args.depth == full_depth else "truncated-prefix smoke",
        dac_revision=revision, depth=args.depth, hbm_slots=args.hbm_slots, host_slots=args.host_slots,
        prompt_sha256=sha256(args.prompts), fit_capture_sha256=sha256(args.profile),
        setup_ms=setup_ms, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        host_peak_rss_bytes=1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        batch_size=args.batch_size, ssd_prefetch=args.ssd_prefetch,
        hbm_first=args.cache_order == "hbm-first", cache_order=args.cache_order,
        cache_by_layer=[cache.hit_summary() for cache in caches], trials=trials,
    )


def main():
    from contextlib import redirect_stdout

    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("snapshot", "mecc-root", "store-root", "profile", "prompts"):
        parser.add_argument("--" + source, type=Path, required=True)
    parser.add_argument("--method", choices=("dac_native", "pinned_direct", "pinned_buffered", "pinned_adaptive"),
                        required=True)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--hbm-slots", type=int, default=1)
    parser.add_argument("--host-slots", type=int, default=2)
    parser.add_argument("--fit-requests", type=int, default=10)
    parser.add_argument("--prompt-ids", type=int, nargs="+", default=[10])
    parser.add_argument("--max-prompt-tokens", type=int, default=8)
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--ssd-prefetch", action="store_true", help="Use DAC's selected-expert prefill futures")
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--cache-order", choices=CACHE_ORDERS, default="native")
    order.add_argument("--hbm-first", dest="cache_order", action="store_const", const="hbm-first",
                       help="Shorthand for --cache-order hbm-first")
    args = parser.parse_args()
    if min(args.depth, args.hbm_slots, args.host_slots, args.max_prompt_tokens, args.decode_steps, args.batch_size) < 1:
        parser.error("Positive model and invocation dimensions are required")
    if len(args.prompt_ids) % args.batch_size:
        parser.error("Provide a whole number of equal-sized prompt batches")
    with redirect_stdout(sys.stderr):
        result = run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
