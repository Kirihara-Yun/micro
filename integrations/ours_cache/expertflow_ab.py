"""Reference A/B adapter for ExpertFlow's GPU expert cache.

Each routed candidate matrix becomes one ExpertFlow cache unit. A and B routes
are both computed from the layer input, so B can be prefetched exactly while
stage A executes. This adapter favors correctness; the serving path uses the
vectorized mapped-hot kernels instead of Python per-candidate staging.
"""

from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from expertflow.expert_cache import ExpertFlowExpertCache
from model import _router_top1, _swiglu


class MatrixSlot(nn.Module):
    def __init__(self, width: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.register_buffer("weight", torch.empty((width, width), dtype=dtype, device=device))
        self.storage = self.weight.untyped_storage()


class CandidateECE:
    def __init__(self, layers, layout: np.ndarray, dtype: torch.dtype, device: torch.device):
        first = layers[0].ffn
        self.groups = first.cfg.n_groups
        self.candidates = first.cfg.n_candidates
        self.width = first.cfg.group_dim
        self.num_layers = len(layers)
        self.num_keys = 2 * self.groups * self.candidates
        if layout.shape[0] != self.num_layers:
            raise ValueError("Hot layout and model layer counts differ")
        tables = [torch.stack((layer.ffn.blocks1.detach(), layer.ffn.blocks2.detach()))
                  .to(dtype=dtype, device="cpu") for layer in layers]
        self.bank = torch.stack(tables).contiguous().pin_memory()
        self.block_bytes = self.width * self.width * torch.empty((), dtype=dtype).element_size()
        self.hot = [[int(key) for key in row if key >= 0] for row in layout]
        if any(not keys or len(keys) != len(set(keys)) or
               min(keys) < 0 or max(keys) >= self.num_keys for keys in self.hot):
            raise ValueError("Invalid hot candidate layout")
        self.cache = ExpertFlowExpertCache(
            lambda: MatrixSlot(self.width, dtype, device),
            main_size=sum(map(len, self.hot)),
            offload_size=self.num_layers * self.num_keys,
            buffer_size=1,
            num_layer=self.num_layers,
        )
        bank_storage = self.bank.untyped_storage()
        for layer, keys in enumerate(self.hot):
            for key in keys:
                begin = (layer * self.num_keys + key) * self.block_bytes
                self.cache.add_expert_storage((layer, key),
                                              bank_storage[begin:begin + self.block_bytes],
                                              eviction_group=layer, offload=False)
        for layer, keys in enumerate(self.hot):
            hot = set(keys)
            for key in range(self.num_keys):
                if key in hot:
                    continue
                begin = (layer * self.num_keys + key) * self.block_bytes
                self.cache.add_expert_storage((layer, key),
                                              bank_storage[begin:begin + self.block_bytes],
                                              eviction_group=layer, offload=True)

    def keys_for(self, stage: int, ids: torch.Tensor):
        host_ids = ids.detach().cpu().tolist()
        positions = OrderedDict()
        for batch, sequence in enumerate(host_ids):
            for token, groups in enumerate(sequence):
                for group, candidate in enumerate(groups):
                    key = (stage * self.groups + group) * self.candidates + candidate
                    positions.setdefault(key, []).append((batch, token, group))
        return positions

    def select(self, layer: int, stage: int, ids: torch.Tensor):
        positions = self.keys_for(stage, ids)
        selected = torch.empty((*ids.shape, self.width, self.width),
                               dtype=self.bank.dtype, device=ids.device)
        # A prefill may request more distinct matrices than the layer has GPU
        # slots. Consume one candidate at a time; its selected copies remain
        # valid even if the cache immediately reuses that slot for another key.
        for key, destinations in positions.items():
            for _, module in self.cache.load_experts((layer, key)):
                for batch, token, group in destinations:
                    selected[batch, token, group].copy_(module.weight)
        return selected

    def prefetch_one(self, layer: int, stage: int, ids: torch.Tensor):
        required = {(layer, key) for key in self.keys_for(stage, ids)}
        group = self.cache.group_infos[layer]
        to_load = [self.cache.registered_experts[uid] for uid in required
                   if self.cache.registered_experts[uid].offloaded]
        to_evict = [info for info in group.expert_in_gpu() if info.uid not in required]
        with torch.cuda.stream(self.cache.prefetch_stream):
            while to_load and to_evict:
                self.cache._swap(to_load.pop(), to_evict.pop())
                self.cache.prefetch_swaps += 1
            event = torch.cuda.Event()
            event.record()
            self.cache.event_queue[layer] = event

    def stats(self):
        cache = self.cache
        return {"h2d_bytes": cache.h2d_bytes, "d2h_bytes": cache.d2h_bytes,
                "prefetch_swaps": cache.prefetch_swaps,
                "num_accesses": cache.num_accesses, "num_misses": cache.num_misses,
                "hit_rate": cache.get_hit_rate()}


class ExpertFlowABFFN(nn.Module):
    def __init__(self, original, cache: CandidateECE, layer: int, *, prefetch_b: bool):
        super().__init__()
        self.cfg = original.cfg
        self.w_gate = original.w_gate
        self.w_up = original.w_up
        self.w_out = original.w_out
        self.router1 = original.router1
        self.router2 = original.router2
        self.register_buffer("swap_idx", original.swap_idx.detach().clone())
        self.cache = cache
        self.layer = layer
        self.prefetch_b = prefetch_b

    def forward(self, x: torch.Tensor):
        batch, sequence, _ = x.shape
        groups, width, candidates = (self.cfg.n_groups, self.cfg.group_dim,
                                     self.cfg.n_candidates)
        first_logits = self.router1(x).view(batch, sequence, groups, candidates)
        second_logits = self.router2(x).view(batch, sequence, groups, candidates)
        first_prob, first_ids = _router_top1(first_logits, self.cfg.router_temp)
        second_prob, second_ids = _router_top1(second_logits, self.cfg.router_temp)
        hidden = _swiglu(self.w_gate(x), self.w_up(x)).view(batch, sequence, groups, width)

        first_weights = self.cache.select(self.layer, 0, first_ids)
        if self.prefetch_b:
            self.cache.prefetch_one(self.layer, 1, second_ids)
        hidden = torch.einsum("bsgi,bsgio->bsgo", hidden, first_weights)
        hidden = hidden * first_prob.gather(-1, first_ids.unsqueeze(-1)).to(hidden.dtype)
        hidden = hidden.flatten(-2).index_select(-1, self.swap_idx).view(
            batch, sequence, groups, width)

        second_weights = self.cache.select(self.layer, 1, second_ids)
        hidden = torch.einsum("bsgi,bsgio->bsgo", hidden, second_weights)
        hidden = hidden * second_prob.gather(-1, second_ids.unsqueeze(-1)).to(hidden.dtype)
        return self.w_out(hidden.flatten(-2))


def install_expertflow_ab(model, layout, *, prefetch_b: bool, dtype: torch.dtype,
                          device: torch.device):
    cache = CandidateECE(model.layers, layout, dtype, device)
    for index, layer in enumerate(model.layers):
        layer.ffn = ExpertFlowABFFN(layer.ffn, cache, index, prefetch_b=prefetch_b)
    return cache
