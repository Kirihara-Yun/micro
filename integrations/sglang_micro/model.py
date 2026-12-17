"""SGLang attention and scheduler adapter for a micro two-stage checkpoint."""

import os
import sys
import weakref
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_loader.weight_utils import default_weight_loader

_research = Path(os.environ.get(
    "MICRO_RESEARCH_SOURCE",
    Path(__file__).resolve().parents[2] / "experiments" / "research_composed_operators",
))
if not (_research / "execution_runtime.py").is_file():
    raise FileNotFoundError(f"Set MICRO_RESEARCH_SOURCE to the experiment source directory: {_research}")
sys.path.insert(0, str(_research))
from execution_runtime import (  # noqa: E402
    MAPPED_DEDUP_POLICY, MAPPED_HOT_POLICIES, MAPPED_POLICY, MAPPED_SERIAL_POLICY, install_policy,
)
from model import ModelConfig, TwoStageFFN, _precompute_channel_swap, _router_top1  # noqa: E402


def _micro_config(config):
    return ModelConfig(
        vocab_size=config.vocab_size,
        d_model=config.n_embd,
        n_layers=config.n_layer,
        n_heads=config.n_head,
        context=config.n_positions,
        n_groups=config.n_groups,
        group_dim=config.group_dim,
        n_candidates=config.n_candidates,
        router_temp=getattr(config, "router_temp", 1.0),
        n_experts=getattr(config, "n_routed_experts", 8),
        moe_intermediate=getattr(config, "moe_intermediate_size", 384),
        moe_gate_scale=getattr(config, "moe_gate_scale", 1.0),
    )


class MicroAttention(nn.Module):
    def __init__(self, cfg, layer_id):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d))
        self.out_proj = nn.Linear(d, d)
        self.radix = RadixAttention(
            cfg.n_heads, self.head_dim, scaling=self.head_dim**-0.5,
            num_kv_heads=cfg.n_heads, layer_id=layer_id,
        )

    def forward(self, x, forward_batch):
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        return self.out_proj(self.radix(q, k, v, forward_batch))


class NativeMoE(nn.Module):
    def __init__(self, cfg, layer_id):
        super().__init__()
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        self.cfg = cfg
        self.next_paged = None
        self.copy_stream = None
        self.copy_done = None
        self.resident_first = os.environ.get("MICRO_PAGED_RESIDENT_FIRST") == "1"
        self.upstream_host_waves = os.environ.get("MICRO_PAGED_UPSTREAM_HOST_WAVES") == "1"
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.page_slots = int(os.environ.get("MICRO_NATIVE_PAGE_SLOTS", "0"))
        if self.page_slots and not 1 <= self.page_slots <= cfg.n_experts:
            raise ValueError("MICRO_NATIVE_PAGE_SLOTS must fit the native expert table")
        self.experts = FusedMoE(self.page_slots or cfg.n_experts, cfg.d_model, cfg.moe_intermediate,
                               layer_id, top_k=1, prefix=f"model.layers.{layer_id}.mlp.experts")
        if self.page_slots:
            gpu = (self.experts.w13_weight, self.experts.w2_weight)
            self.page_host = tuple(torch.empty((cfg.n_experts, *p.shape[1:]), dtype=p.dtype,
                                               device="cpu", pin_memory=True) for p in gpu)

    def finish_loading_pages(self):
        from .paged_kernels import DevicePages

        gpu = (self.experts.w13_weight, self.experts.w2_weight)
        self.pages = DevicePages(self.page_host, gpu, upstream_host=self.upstream_host_waves)

    def load_page(self, expert, projection, tensor):
        gate_up, down = self.page_host
        if projection == "down_proj":
            target = down[expert]
        else:
            gate, up = gate_up[expert].chunk(2, dim=0)
            target = gate if projection == "gate_proj" else up
        target.copy_(tensor)

    def run_paged(self, flat, ids, scores, logits, topk_type):
        if ids.numel() <= self.page_slots:
            capture = flat.size(0) == 1 and torch.cuda.is_current_stream_capturing()
            if capture and self.copy_done is not None:
                torch.cuda.current_stream(flat.device).wait_event(self.copy_done)
                self.copy_done = None
            slots, weight = self.pages.prepare(ids, scores)
            if capture and self.next_paged is not None:
                target = self.next_paged()
                self.copy_stream.wait_stream(torch.cuda.current_stream(flat.device))
                with torch.cuda.stream(self.copy_stream):
                    prediction = target.router(flat).flatten()
                    target.pages.precopy(prediction, margin=0.0, blocks=32)
                    target.copy_done = self.copy_stream.record_event()
            return self.experts(flat, topk_type(weight, slots, logits))

        if self.upstream_host_waves:
            return self.run_upstream_host_waves(flat, ids, scores, logits, topk_type)
        if self.resident_first:
            return self.run_resident_first(flat, ids, scores, logits, topk_type)

        # Prefill and larger batches page one wave of distinct experts at a time.
        # Top-1 lets each token's output be written directly to its original row.
        host_ids = ids.flatten().cpu()
        ids_by_expert = {expert: (host_ids == expert).nonzero().flatten()
                         for expert in host_ids.unique(sorted=True).tolist()}
        output = torch.empty_like(flat)
        expert_ids = list(ids_by_expert)
        for offset in range(0, len(expert_ids), self.page_slots):
            wave = expert_ids[offset:offset+self.page_slots]
            keys = torch.tensor(wave, device=flat.device, dtype=torch.int32)
            slot_ids, _ = self.pages.prepare(keys, torch.ones_like(keys, dtype=torch.float32))
            rows = torch.cat([ids_by_expert[i] for i in wave]).to(flat.device)
            sizes = torch.tensor([len(ids_by_expert[i]) for i in wave], device=flat.device)
            route = slot_ids.repeat_interleave(sizes, output_size=rows.numel())[:, None]
            topk = topk_type(scores.index_select(0, rows), route, logits.index_select(0, rows))
            values = self.experts(flat.index_select(0, rows), topk)
            output.index_copy_(0, rows, values)
        return output

    def run_upstream_host_waves(self, flat, ids, scores, logits, topk_type):
        """Use upstream residency and compact wave rows for this top-1 runner."""
        routed, waves = self.pages.host_plan(ids)
        to_slot = torch.full((len(waves), self.cfg.n_experts + 1), -1, dtype=torch.int32)
        for index, wave in enumerate(waves):
            to_slot[index, wave.experts] = torch.tensor(wave.slots, dtype=torch.int32)
        if flat.is_cuda:
            to_slot = to_slot.pin_memory().to(flat.device, non_blocking=True)
        compact_rows = 4096  # The pinned upstream Triton runner's row cap.
        output = torch.empty_like(flat)
        for mapping, wave in zip(to_slot, waves):
            self.pages.host_page_in(wave.loads)
            slots = mapping[ids]
            if len(waves) == 1 and ids.numel() <= compact_rows:
                output = self.experts(flat, topk_type(scores, slots, logits))
                break
            entries = sum(routed[expert] for expert in wave.experts)
            rows = (slots.flatten() >= 0).nonzero_static(size=entries).flatten()
            for part in rows.split(compact_rows):
                count = part.numel()
                row_step = max(16, 1 << max(0, count.bit_length() - 4))
                pad = -count % row_step
                tokens = F.pad(part, (0, pad))
                weights = F.pad(scores[part, 0], (0, pad))[:, None]
                routes = F.pad(slots[part, 0], (0, pad))[:, None]
                topk = topk_type(weights, routes, logits.index_select(0, tokens))
                values = self.experts(flat.index_select(0, tokens), topk)
                output.index_copy_(0, part, values[:count])
        self.pages.host_residency.store_from(self.pages.host_policy)
        return output

    def run_resident_first(self, flat, ids, scores, logits, topk_type):
        # Reuse demanded resident experts in the first wave. Upload all wave
        # row lists and their local expert indices in one transfer.
        snapshot = torch.cat((ids.flatten().int(), self.pages.slot_expert)).cpu()
        host_ids = snapshot[:-self.page_slots]
        residents = set(snapshot[-self.page_slots:].tolist())
        experts = host_ids.unique(sorted=True).tolist()
        experts.sort(key=lambda expert: expert not in residents)
        wave_rows = []
        assignments = []
        wave_keys = []
        counts = []
        for offset in range(0, len(experts), self.page_slots):
            wave = experts[offset:offset+self.page_slots]
            rows = [(host_ids == expert).nonzero().flatten() for expert in wave]
            wave_rows.extend(rows)
            assignments.extend(torch.full_like(row, index) for index, row in enumerate(rows))
            wave_keys.extend(wave)
            counts.append(sum(row.numel() for row in rows))
        indexes = torch.stack((torch.cat(wave_rows), torch.cat(assignments))).pin_memory()
        indexes = indexes.to(flat.device, non_blocking=True)
        keys = torch.tensor(wave_keys, dtype=torch.int32, pin_memory=True).to(flat.device, non_blocking=True)
        output = torch.empty_like(flat)
        start = 0
        for begin, size in zip(range(0, len(wave_keys), self.page_slots), counts):
            wave = keys[begin:begin+self.page_slots]
            slot_ids, _ = self.pages.prepare(wave, torch.ones_like(wave, dtype=torch.float32))
            rows, expert_index = indexes[:, start:start+size]
            route = slot_ids.index_select(0, expert_index)[:, None]
            topk = topk_type(scores.index_select(0, rows), route, logits.index_select(0, rows))
            values = self.experts(flat.index_select(0, rows), topk)
            output.index_copy_(0, rows, values)
            start += size
        return output

    def forward(self, x):
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        flat = x.squeeze(1)
        logits = self.router(flat)
        prob, ids = _router_top1(logits, self.cfg.router_temp)
        ids = ids[:, None]
        scores = prob.gather(-1, ids).float() * self.cfg.moe_gate_scale
        if self.page_slots:
            return self.run_paged(flat, ids, scores, logits, StandardTopKOutput).unsqueeze(1)
        topk = StandardTopKOutput(scores, ids.to(torch.int32), logits)
        return self.experts(flat, topk).unsqueeze(1)


class TwoStageFusedLoadFFN(nn.Module):
    """Serving-only A/B FFN with the checkpoint input projections pre-fused."""

    def __init__(self, cfg, candidate_device):
        super().__init__()
        d, groups, candidates, width = cfg.d_model, cfg.n_groups, cfg.n_candidates, cfg.group_dim
        self.cfg = cfg
        self.input_and_route_weight = nn.Parameter(torch.empty(2*d + 2*groups*candidates, d))
        self.w_out = nn.Linear(d, d, bias=False)
        self.blocks1 = nn.Parameter(torch.empty(groups, candidates, width, width, device=candidate_device))
        self.blocks2 = nn.Parameter(torch.empty(groups, candidates, width, width, device=candidate_device))
        self.register_buffer("swap_idx", _precompute_channel_swap(groups, width))


class MicroBlock(nn.Module):
    def __init__(self, cfg, layer_id, native, candidate_device=None, fused_load=False):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.attn = MicroAttention(cfg, layer_id)
        self.ffn = (NativeMoE(cfg, layer_id) if native else
                    TwoStageFusedLoadFFN(cfg, candidate_device) if fused_load else
                    TwoStageFFN(cfg, block_device=candidate_device))

    def forward(self, x, forward_batch):
        x = x + self.attn(self.norm1(x), forward_batch)
        return x + self.ffn(self.norm2(x).unsqueeze(1)).squeeze(1)


class MicroComposedForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        cap_mib = int(os.environ.get("MICRO_TORCH_CUDA_CAP_MIB", "0"))
        if cap_mib:
            device = torch.cuda.current_device()
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            fraction = cap_mib * 2**20 / total_bytes
            if not 0 < fraction <= 1:
                raise ValueError("CUDA allocation cap must be within the device capacity")
            torch.cuda.set_per_process_memory_fraction(fraction, device)
            print(f"micro PyTorch CUDA allocation cap: {cap_mib} MiB on cuda:{device}", flush=True)
        if quant_config is not None:
            raise ValueError("micro checkpoint currently requires BF16/FP16 weights")
        cfg = _micro_config(config)
        if cfg.d_model != cfg.n_groups * cfg.group_dim:
            raise ValueError("d_model must equal n_groups * group_dim")
        self.config = config
        self.cfg = cfg
        self.tok = VocabParallelEmbedding(cfg.vocab_size, cfg.d_model)
        self.position = nn.Embedding(cfg.context, cfg.d_model)
        self.native = getattr(config, "micro_kind", "two") == "moe"
        self.vertical_carry = getattr(config, "micro_kind", "two") == "two_vertical_carry"
        self.vertical_early_prefetch = os.environ.get("MICRO_VERTICAL_EARLY_PREFETCH") == "1"
        if self.vertical_early_prefetch and not self.vertical_carry:
            raise ValueError("MICRO_VERTICAL_EARLY_PREFETCH requires a carried A/B checkpoint")
        self.ab_policy = os.environ.get("MICRO_SGLANG_POLICY", "mapped-pull")
        if self.vertical_early_prefetch and self.ab_policy != "mapped-hot-fused-input":
            raise ValueError("Early vertical A delivery requires mapped-hot-fused-input")
        mapped = self.ab_policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, MAPPED_DEDUP_POLICY,
                                    *MAPPED_HOT_POLICIES)
        host_candidates = mapped and os.environ.get("MICRO_AB_HOST_CANDIDATE_LOAD") == "1"
        self.fused_load = (not self.native and self.ab_policy == "mapped-hot-fused-input" and
                           os.environ.get("MICRO_AB_FUSED_INITIAL_LOAD") == "1")
        candidate_device = "cpu" if host_candidates and not self.native else None
        self.layers = nn.ModuleList(MicroBlock(cfg, i, self.native, candidate_device, self.fused_load)
                                    for i in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = self.tok
        self.logits_processor = LogitsProcessor(config)

    def forward(self, input_ids, positions, forward_batch):
        x = self.tok(input_ids) + self.position(positions)
        if self.vertical_carry:
            carried = None
            for index, layer in enumerate(self.layers):
                x = x + layer.attn(layer.norm1(x), forward_batch)
                next_ffn = (self.layers[index + 1].ffn if index + 1 < len(self.layers)
                            else None)
                output, carried = layer.ffn(
                    layer.norm2(x).unsqueeze(1), carried=carried, next_ffn=next_ffn,
                    early_prefetch=self.vertical_early_prefetch,
                )
                x = x + output.squeeze(1)
        else:
            for layer in self.layers:
                x = layer(x, forward_batch)
        return self.logits_processor(input_ids, self.norm(x), self.lm_head, forward_batch)

    def load_weights(self, weights):
        params = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())
        loaded = set()
        loaded_experts = set()
        loaded_fused_parts = set()
        for name, tensor in weights:
            if name == "lm_head.weight":
                continue
            if self.native and name.startswith("model.layers."):
                _, _, layer, _, _, expert, projection, suffix = name.split(".")
                native = self.layers[int(layer)].ffn
                ffn = native.experts
                param_name, shard = {"gate_proj": ("w13_weight", "w1"),
                                     "up_proj": ("w13_weight", "w3"),
                                     "down_proj": ("w2_weight", "w2")}[projection]
                if suffix != "weight":
                    raise ValueError(f"Unexpected expert tensor: {name}")
                if native.page_slots:
                    native.load_page(int(expert), projection, tensor)
                else:
                    param = getattr(ffn, param_name)
                    param.weight_loader(param, tensor, param_name, shard_id=shard, expert_id=int(expert))
                loaded_experts.add((int(layer), int(expert), projection))
                continue
            if self.fused_load and name.startswith("layers.") and ".ffn." in name:
                parts = name.split(".")
                if (len(parts) == 5 and parts[2] == "ffn" and parts[4] == "weight" and
                        parts[3] in ("w_gate", "w_up", "router1", "router2")):
                    layer_id, component = int(parts[1]), parts[3]
                    rows = self.cfg.d_model
                    route_rows = self.cfg.n_groups * self.cfg.n_candidates
                    start, count = {
                        "w_gate": (0, rows), "w_up": (rows, rows),
                        "router1": (2*rows, route_rows),
                        "router2": (2*rows + route_rows, route_rows),
                    }[component]
                    dest = self.layers[layer_id].ffn.input_and_route_weight.data[start:start+count]
                    if tuple(dest.shape) != tuple(tensor.shape):
                        raise ValueError(f"Fused input shape mismatch: {name}")
                    dest.copy_(tensor.to(device=dest.device, dtype=dest.dtype))
                    loaded_fused_parts.add((layer_id, component))
                    continue
            if name in params:
                loader = getattr(params[name], "weight_loader", default_weight_loader)
                loader(params[name], tensor)
                loaded.add(name)
            elif name in buffers:
                buffers[name].copy_(tensor.to(buffers[name].device))
                loaded.add(name)
            else:
                raise KeyError(f"Unknown micro checkpoint tensor: {name}")
        required = {name for name in params if name != "lm_head.weight"}
        if self.fused_load:
            expected_parts = {(i, p) for i in range(self.cfg.n_layers)
                              for p in ("w_gate", "w_up", "router1", "router2")}
            if loaded_fused_parts != expected_parts:
                raise ValueError(f"Missing fused A/B input weights: {sorted(expected_parts - loaded_fused_parts)[:8]}")
            loaded.update(f"layers.{i}.ffn.input_and_route_weight" for i in range(self.cfg.n_layers))
        if self.native:
            required = {name for name in required if ".ffn.experts." not in name}
        missing = required - loaded
        if missing:
            raise ValueError(f"Missing micro weights: {sorted(missing)[:8]}")
        if self.native:
            expected = self.cfg.n_layers * self.cfg.n_experts * 3
            if len(loaded_experts) != expected:
                raise ValueError(f"Expected {expected} native expert matrices, got {len(loaded_experts)}")
            for layer in self.layers:
                if layer.ffn.page_slots:
                    layer.ffn.finish_loading_pages()
            if self.layers[0].ffn.page_slots and os.environ.get("MICRO_PAGED_PRECOPY") == "1":
                self.enable_paged_precopy()
            self._report_memory_diag()
            return
        source = (self.layers[0].ffn.input_and_route_weight if self.fused_load else
                  self.layers[0].ffn.w_gate.weight)
        device, dtype = source.device, source.dtype
        host_candidates = self.layers[0].ffn.blocks1.device.type == "cpu"
        del source
        install_policy(self, "two", dtype, policy=self.ab_policy)
        for layer in self.layers:
            layer.ffn.to(device)
        if device.type == "cuda" and os.environ.get("MICRO_AB_EMPTY_CACHE_AFTER_LOAD") == "1":
            # The loader's parameter table still owns the FFN modules replaced
            # by install_policy. Release those references before returning the
            # temporary allocator blocks to CUDA for the serving process.
            import gc

            params.clear()
            buffers.clear()
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        if host_candidates and device.type == "cuda":
            print("micro loaded A/B candidate weights directly on the host", flush=True)
        self._report_memory_diag()

    def _report_memory_diag(self):
        if os.environ.get("MICRO_MEMORY_DIAG") != "1" or not torch.cuda.is_available():
            return
        groups = {"ffn": 0, "other": 0}
        seen = set()
        for name, tensor in (*self.named_parameters(), *self.named_buffers()):
            if tensor.device.type != "cuda" or tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            groups["ffn" if ".ffn." in name else "other"] += tensor.numel() * tensor.element_size()
        print("micro memory diag", {
            "kind": "native" if self.native else "ab",
            "ffn_tensor_mib": round(groups["ffn"] / 1048576, 3),
            "other_tensor_mib": round(groups["other"] / 1048576, 3),
            "allocated_mib": round(torch.cuda.memory_allocated() / 1048576, 3),
            "reserved_mib": round(torch.cuda.memory_reserved() / 1048576, 3),
        }, flush=True)

    def enable_paged_precopy(self):
        device = self.layers[0].ffn.router.weight.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for previous, following in zip(self.layers[:-1], self.layers[1:]):
                prev, target = previous.ffn, following.ffn
                prev.next_paged = weakref.ref(target)
                prev.copy_stream = stream
                # Initialize the stream's GEMM workspace before CUDA capture.
                target.router(target.router.weight.new_zeros((1, self.cfg.d_model)))
        torch.cuda.current_stream(device).wait_stream(stream)


EntryClass = MicroComposedForCausalLM
