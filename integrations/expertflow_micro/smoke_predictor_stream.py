"""Check the online Mixtral RPP stream and its separate KV cache."""

import argparse

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from expertflow.generate_mixtral import launch_predict
from expertflow.predictor import load_predictor_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--predictor-path", required=True)
    args = parser.parse_args()
    sample = load_from_disk(args.dataset_path)[0]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer([sample["prompt_text"]], return_tensors="pt", padding=True)
    input_ids = inputs.input_ids.cuda()
    mask = inputs.attention_mask.cuda()
    decode_ids = torch.tensor(sample["decode_ids"][:3], device="cuda")
    predictor = load_predictor_model(
        args.predictor_path,
        num_moe_layers=32,
        num_experts_per_layer=8,
        num_experts_per_token=2,
    ).bfloat16().cuda().eval()
    stream = torch.cuda.Stream()
    cache = None
    encoder = None
    for step in range(3):
        output = launch_predict(
            predictor, input_ids, decode_ids[step].view(1, 1), mask, cache, encoder, stream
        )
        cache = output.past_key_values
        if encoder is None:
            encoder = BaseModelOutput(last_hidden_state=output.encoder_last_hidden_state)
        logits = output.logits.reshape(1, 1, 32, 8)
        routes = logits.topk(2, dim=-1).indices[:, 0]
        pattern = torch.nn.functional.one_hot(routes, num_classes=8).sum((0, 2))
        assert pattern.shape == (32, 8)
        print(f"step={step} active={int(pattern.sum())}", flush=True)
    print("online predictor stream smoke passed")


if __name__ == "__main__":
    main()
