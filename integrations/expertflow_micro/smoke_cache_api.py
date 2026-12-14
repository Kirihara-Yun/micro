"""Exercise ExpertFlow's Mixtral KV-cache path without loading large weights."""

import os

import torch
import torch.distributed as dist
from fairscale.nn.model_parallel.initialize import initialize_model_parallel
from transformers.models.mixtral.configuration_mixtral import MixtralConfig

from expertflow.models.mixtral import MixtralForCausalLM


def main() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29671")
    dist.init_process_group("gloo", rank=0, world_size=1)
    initialize_model_parallel(1)
    config = MixtralConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=2,
        max_position_embeddings=128,
    )
    config._attn_implementation = "eager"
    model = MixtralForCausalLM(config).eval()
    with torch.inference_mode():
        first = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=True)
        second = model(
            input_ids=torch.tensor([[4]]),
            attention_mask=torch.ones((1, 4), dtype=torch.long),
            past_key_values=first.past_key_values,
            use_cache=True,
        )
    assert first.logits.shape == (1, 3, 128)
    assert second.logits.shape == (1, 1, 128)
    print("Mixtral cache API smoke passed")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
