"""A/B decoder with a route carried from B_l to A_(l+1).

Both routed matrix tables and all dense projections are the same as `two`.
Only the source of the A route changes after the first layer. The B route is
known before B executes, so the next layer can issue its A delivery early.
"""

import torch
import torch.nn.functional as F

from model import _router_top1, _swiglu
from model_v2 import CausalTransformer


def forward_carry_ffn(ffn, x, carried):
    batch, length, _ = x.shape
    groups, width, candidates = ffn.cfg.n_groups, ffn.cfg.group_dim, ffn.cfg.n_candidates
    if carried is None:
        a_logits = ffn.router1(x).view(batch, length, groups, candidates)
        a_probs, a_ids = _router_top1(a_logits, ffn.cfg.router_temp)
        a_weight = a_probs.gather(-1, a_ids.unsqueeze(-1))
    else:
        a_ids, a_weight = carried

    b_logits = ffn.router2(x).view(batch, length, groups, candidates)
    b_probs, b_ids = _router_top1(b_logits, ffn.cfg.router_temp)
    b_weight = b_probs.gather(-1, b_ids.unsqueeze(-1))
    hidden = _swiglu(ffn.w_gate(x), ffn.w_up(x)).view(batch, length, groups, width)
    group_ids = torch.arange(groups, device=x.device)[None, None, :]
    a = ffn.blocks1[group_ids, a_ids]
    hidden = torch.einsum("bsgi,bsgio->bsgo", hidden, a) * a_weight.to(hidden.dtype)
    hidden = hidden.flatten(-2).index_select(-1, ffn.swap_idx).view(batch, length, groups, width)
    b = ffn.blocks2[group_ids, b_ids]
    hidden = torch.einsum("bsgi,bsgio->bsgo", hidden, b) * b_weight.to(hidden.dtype)
    return ffn.w_out(hidden.flatten(-2)), (b_ids, b_weight)


class VerticalTransformer(CausalTransformer):
    def __init__(self, cfg, kind):
        if kind not in ("two", "two_vertical_carry", "two_vertical_shared_a",
                        "two_vertical_carry_shared_a"):
            raise ValueError(f"Unsupported vertical study kind: {kind}")
        super().__init__(cfg, "two")
        self.vertical_kind = kind
        if "shared_a" in kind:
            for index in range(1, cfg.n_layers, 2):
                self.layers[index].ffn.blocks1 = self.layers[index - 1].ffn.blocks1

    def forward(self, ids, cache=None):
        if self.vertical_kind in ("two", "two_vertical_shared_a"):
            return super().forward(ids, cache)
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
        carried = None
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
                mask = ~self.causal_mask[offset:end, :end]
            heads = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=(offset == 0 and length > 1)
            )
            x = x + attn.out_proj(heads.transpose(1, 2).reshape_as(h))
            output, carried = forward_carry_ffn(layer.ffn, layer.norm2(x), carried)
            x = x + output
        if cache is not None:
            cache.length = end
        return self.lm_head(self.norm(x))
