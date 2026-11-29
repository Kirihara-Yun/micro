"""SGLang attention and scheduler adapter for a micro two-stage checkpoint."""

import os
import sys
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
from execution_runtime import RoutedFFN  # noqa: E402
from model import ModelConfig, TwoStageFFN  # noqa: E402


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


class MicroBlock(nn.Module):
    def __init__(self, cfg, layer_id):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.attn = MicroAttention(cfg, layer_id)
        self.ffn = TwoStageFFN(cfg)

    def forward(self, x, forward_batch):
        x = x + self.attn(self.norm1(x), forward_batch)
        return x + self.ffn(self.norm2(x).unsqueeze(1)).squeeze(1)


class MicroComposedForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        if quant_config is not None:
            raise ValueError("micro checkpoint currently requires BF16/FP16 weights")
        cfg = _micro_config(config)
        if cfg.d_model != cfg.n_groups * cfg.group_dim:
            raise ValueError("d_model must equal n_groups * group_dim")
        self.config = config
        self.tok = VocabParallelEmbedding(cfg.vocab_size, cfg.d_model)
        self.position = nn.Embedding(cfg.context, cfg.d_model)
        self.layers = nn.ModuleList(MicroBlock(cfg, i) for i in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = self.tok
        self.logits_processor = LogitsProcessor(config)

    def forward(self, input_ids, positions, forward_batch):
        x = self.tok(input_ids) + self.position(positions)
        for layer in self.layers:
            x = layer(x, forward_batch)
        return self.logits_processor(input_ids, self.norm(x), self.lm_head, forward_batch)

    def load_weights(self, weights):
        params = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())
        loaded = set()
        for name, tensor in weights:
            if name == "lm_head.weight":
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
        missing = required - loaded
        if missing:
            raise ValueError(f"Missing micro weights: {sorted(missing)[:8]}")
        policy = os.environ.get("MICRO_SGLANG_POLICY", "mapped-pull")
        for layer in self.layers:
            device = layer.ffn.blocks1.device
            layer.ffn = RoutedFFN(layer.ffn, policy, layer.ffn.blocks1.dtype).to(device)


EntryClass = MicroComposedForCausalLM
