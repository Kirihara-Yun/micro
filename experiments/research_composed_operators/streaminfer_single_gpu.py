"""Exact one-token A/B queue executor using a StreamInfer-inspired layer policy."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from model import _swiglu
from model_v2 import KVCache
from streaminfer_policy import DefragPolicy


@dataclass
class Request:
    token: torch.Tensor
    cache: KVCache
    x: torch.Tensor | None = None
    ffn_input: torch.Tensor | None = None
    h: torch.Tensor | None = None
    output: torch.Tensor | None = None


class SingleGPUQueueExecutor:
    def __init__(self, model, *, policy=None):
        if any(not hasattr(layer.ffn, "blocks2") for layer in model.layers):
            raise ValueError("This executor currently supports the two-stage FFN")
        self.model = model
        self.layers = len(model.layers)
        self.policy = policy or DefragPolicy(self.layers)

    def _attention(self, layer_index, requests):
        model = self.model
        layer = model.layers[layer_index]
        attn = layer.attn
        for request in requests:
            offset = request.cache.length
            if layer_index == 0:
                request.x = model.tok(request.token) + model.position(
                    torch.tensor([offset], device=request.token.device))
            x = request.x
            h = layer.norm1(x)
            q, k, v = (t.reshape(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                       for t in F.linear(h, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1))
            k, v = request.cache.store(layer_index, offset, offset + 1, k, v)
            heads = F.scaled_dot_product_attention(q, k, v)
            request.x = x + attn.out_proj(heads.transpose(1, 2).reshape_as(h))
            request.ffn_input = layer.norm2(request.x)

    def _stage(self, layer_index, stage, requests):
        ffn = self.model.layers[layer_index].ffn
        x = torch.cat([request.ffn_input for request in requests], dim=0)
        if stage == 0:
            h = _swiglu(ffn.w_gate(x), ffn.w_up(x))
            h = h.view(len(requests), 1, ffn.cfg.n_groups, ffn.cfg.group_dim)
            out = ffn._stage(h, x, ffn.blocks1, ffn.router1)
        else:
            h = torch.cat([request.h for request in requests], dim=0)
            h = h.index_select(-1, ffn.swap_idx)
            h = h.view(len(requests), 1, ffn.cfg.n_groups, ffn.cfg.group_dim)
            out = ffn.w_out(ffn._stage(h, x, ffn.blocks2, ffn.router2))
        for request, value in zip(requests, out.split(1, dim=0)):
            if stage == 0:
                request.h = value
            else:
                request.x = request.x + value
                request.h = None
                request.ffn_input = None

    @torch.inference_mode()
    def step(self, requests):
        if not requests:
            return []
        queues = [[] for _ in range(3 * self.layers)]
        queues[0] = list(requests)
        for request in requests:
            request.output = None
        while any(queues):
            node = self.policy.choose([len(queue) for queue in queues])
            batch, queues[node] = queues[node], []
            layer, stage = divmod(node, 3)
            if stage == 0:
                self._attention(layer, batch)
            else:
                self._stage(layer, stage - 1, batch)
            if node + 1 < len(queues):
                queues[node + 1].extend(batch)
            else:
                for request in batch:
                    request.cache.length += 1
                    request.output = self.model.lm_head(self.model.norm(request.x))
        return [request.output for request in requests]
