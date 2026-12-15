"""Causal model with one attention path for training, prefill and decode."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_reference import CausalTransformerReference, Top1MoEReference
from model import TwoStageFFN, _router_top1, _swiglu


class Top1MoE(Top1MoEReference):
    def forward(self, x):
        if x.numel() != x.size(-1):
            return super().forward(x)
        probabilities, ids = _router_top1(self.router(x), self.cfg.router_temp)
        index = ids.reshape(1)
        gate = self.gate.index_select(0, index).squeeze(0)
        up = self.up.index_select(0, index).squeeze(0)
        down = self.down.index_select(0, index).squeeze(0)
        weight = probabilities.gather(-1, ids.unsqueeze(-1)) * self.cfg.moe_gate_scale
        return ((_swiglu(x @ gate, x @ up) @ down) * weight).to(x.dtype)


class TwoStageParallelFFN(TwoStageFFN):
    """Same A/B parameters and routes, with two independent conditional paths."""

    def forward(self, x):
        batch, length, _ = x.shape
        hidden = _swiglu(self.w_gate(x), self.w_up(x))
        hidden = hidden.reshape(batch, length, self.cfg.n_groups, self.cfg.group_dim)
        first = self._stage(hidden, x, self.blocks1, self.router1)
        permuted = hidden.flatten(-2).index_select(-1, self.swap_idx).reshape_as(hidden)
        second = self._stage(permuted, x, self.blocks2, self.router2)
        return self.w_out((first.index_select(-1, self.swap_idx) + second) * 0.5)


class TwoStageSharedAFFN(TwoStageFFN):
    """Trainable shared A transform followed by routed B and channel exchange."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks1 = nn.Parameter(torch.empty(cfg.n_groups, cfg.group_dim, cfg.group_dim))
        self.router1 = None

    def forward(self, x):
        batch, length, _ = x.shape
        hidden = _swiglu(self.w_gate(x), self.w_up(x))
        hidden = hidden.reshape(batch, length, self.cfg.n_groups, self.cfg.group_dim)
        first = torch.einsum("bsgi,gio->bsgo", hidden, self.blocks1)
        exchanged = first.flatten(-2).index_select(-1, self.swap_idx).reshape_as(first)
        second = self._stage(exchanged, x, self.blocks2, self.router2)
        return self.w_out(second)


class TwoStageRoutedSharedAFFN(TwoStageFFN):
    """Keep the 16-way A router and gate, but share the A matrix within each group."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks1 = nn.Parameter(torch.empty(cfg.n_groups, cfg.group_dim, cfg.group_dim))

    def forward(self, x):
        batch, length, _ = x.shape
        hidden = _swiglu(self.w_gate(x), self.w_up(x))
        hidden = hidden.reshape(batch, length, self.cfg.n_groups, self.cfg.group_dim)
        logits = self.router1(x).reshape(batch, length, self.cfg.n_groups, self.cfg.n_candidates)
        probabilities, ids = _router_top1(logits, self.cfg.router_temp)
        weight = probabilities.gather(-1, ids.unsqueeze(-1))
        first = torch.einsum("bsgi,gio->bsgo", hidden, self.blocks1) * weight
        exchanged = first.flatten(-2).index_select(-1, self.swap_idx).reshape_as(first)
        second = self._stage(exchanged, x, self.blocks2, self.router2)
        return self.w_out(second)


class TwoStageFourAFFN(TwoStageFFN):
    """Four routed, GPU-resident A choices and full conditional B table."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks1 = nn.Parameter(torch.empty(cfg.n_groups, 4, cfg.group_dim, cfg.group_dim))
        self.router1 = nn.Linear(cfg.d_model, cfg.n_groups * 4, bias=False)

    def _stage(self, h, x, blocks, router):
        batch, length = h.shape[:2]
        groups, candidates = blocks.shape[:2]
        logits = router(x).reshape(batch, length, groups, candidates)
        probabilities, ids = _router_top1(logits, self.cfg.router_temp)
        selected = blocks[torch.arange(groups, device=x.device)[None, None, :], ids]
        result = torch.einsum("bsgi,bsgio->bsgo", h, selected)
        weight = probabilities.gather(-1, ids.unsqueeze(-1))
        return (result * weight).flatten(-2)


class CausalTransformer(CausalTransformerReference):
    def __init__(self, cfg, kind):
        no_swap = kind == "two_no_swap"
        parallel = kind == "two_parallel"
        shared_a = kind == "two_shared_a"
        routed_shared_a = kind == "two_routed_shared_a"
        four_a = kind == "two_a4"
        if no_swap or parallel or shared_a or routed_shared_a or four_a:
            kind = "two"
        super().__init__(cfg, kind)
        # Isolate shared backbone initialization from the size of the FFN.
        generator = torch.Generator().manual_seed(cfg.seed)
        with torch.no_grad():
            for layer in self.layers:
                nn.init.xavier_uniform_(layer.attn.in_proj_weight, generator=generator)
                nn.init.kaiming_uniform_(
                    layer.attn.out_proj.weight, a=math.sqrt(5), generator=generator
                )
        if kind == "moe":
            for layer in self.layers:
                top1 = Top1MoE(cfg)
                top1.load_state_dict(layer.ffn.state_dict())
                layer.ffn = top1
        if parallel:
            for layer in self.layers:
                ffn = TwoStageParallelFFN(cfg)
                ffn.load_state_dict(layer.ffn.state_dict())
                layer.ffn = ffn
        if shared_a:
            for layer in self.layers:
                layer.ffn = TwoStageSharedAFFN(cfg)
        if routed_shared_a:
            for layer in self.layers:
                layer.ffn = TwoStageRoutedSharedAFFN(cfg)
        if four_a:
            for layer in self.layers:
                layer.ffn = TwoStageFourAFFN(cfg)
        if kind in ("single", "two"):
            # Keep each initial block near identity and preserve top-1 router
            # gradients. Multiplying by the candidate count offsets uniform p.
            for layer in self.layers:
                ffn = layer.ffn
                identity = torch.eye(cfg.group_dim)
                with torch.no_grad():
                    tables = (ffn.blocks,) if kind == "single" else (ffn.blocks1, ffn.blocks2)
                    routers = (ffn.router,) if kind == "single" else (ffn.router1, ffn.router2)
                    for table, router in zip(tables, routers):
                        table.normal_(std=0.02 / math.sqrt(cfg.group_dim))
                        a_scale = 1 if shared_a else (4 if four_a else cfg.n_candidates)
                        table.add_(identity).mul_(
                            a_scale if kind == "two" and table is ffn.blocks1 else cfg.n_candidates)
                        if router is not None:
                            router.weight.mul_(0.1)
                    if no_swap:
                        # Retain the same index_select and change only its mapping.
                        ffn.swap_idx.copy_(torch.arange(cfg.d_model, device=ffn.swap_idx.device))

    def forward(self, ids, cache=None):
        """Return logits. A supplied cache is updated in-place after the forward."""
        length = ids.size(1)
        offset = 0 if cache is None else cache.length
        end = offset + length
        if length == 0 or end > self.position.num_embeddings:
            raise ValueError("Input and cached prefix must fit the configured context")
        if cache is not None and (
            torch.is_grad_enabled() or self.training or cache.capacity < end
        ):
            raise ValueError("KV cache requires eval/no-grad and sufficient capacity")
        x = self.tok(ids) + self.position(torch.arange(offset, end, device=ids.device))
        for index, layer in enumerate(self.layers):
            attn = layer.attn
            h = layer.norm1(x)
            q, k, v = (
                t.reshape(ids.size(0), length, attn.num_heads, attn.head_dim).transpose(1, 2)
                for t in F.linear(h, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
            )
            if cache is not None:
                k, v = cache.store(index, offset, end, k, v)
            mask = None
            if offset and length > 1:
                # SDPA bool masks use True for visible positions.
                mask = ~self.causal_mask[offset:end, :end]
            heads = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=(offset == 0 and length > 1)
            )
            x = x + attn.out_proj(heads.transpose(1, 2).reshape_as(h))
            x = x + layer.ffn(layer.norm2(x))
        if cache is not None:
            cache.length = end
        return self.lm_head(self.norm(x))


class KVCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.length = 0
        self.layers = {}

    def store(self, index, start, end, k, v):
        if index not in self.layers:
            shape = (*k.shape[:2], self.capacity, k.shape[-1])
            self.layers[index] = (k.new_empty(shape), v.new_empty(shape))
        keys, values = self.layers[index]
        keys[..., start:end, :].copy_(k)
        values[..., start:end, :].copy_(v)
        return keys[..., :end, :], values[..., :end, :]
