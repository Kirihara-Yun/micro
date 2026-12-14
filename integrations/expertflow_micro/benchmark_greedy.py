"""Measure actual greedy Mixtral generation with ExpertFlow's offload cache.

The predictor sees a token only after Mixtral has produced it. This avoids the
future-token availability in the published teacher-forced benchmark.
"""

import argparse
import hashlib
import json
import random
import statistics
import time

import torch
from transformers import AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--predictor-path", required=True)
    parser.add_argument("--mode", choices=("baseline", "no_prefetch", "online_predict"), required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--offload-size", type=int, default=4)
    parser.add_argument("--prompt-selection", choices=("first", "diverse"), default="first")
    return parser.parse_args()


def select_prompt_indices(dataset, count: int, selection: str) -> list[int]:
    if selection == "first":
        return list(range(count))
    selected = []
    seen = set()
    for index in random.Random(20261214).sample(range(len(dataset)), len(dataset)):
        prompt = dataset[index]["prompt_text"].strip()
        if len(prompt) < 40 or prompt in seen:
            continue
        selected.append(index)
        seen.add(prompt)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only found {len(selected)} distinct nontrivial prompts")
    return selected


def predict_route(
    predictor: torch.nn.Module,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    token: torch.Tensor,
    predictor_past,
    predictor_encoder,
) -> tuple[torch.Tensor, object, BaseModelOutput]:
    prediction = predictor(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        decoder_input_ids=token,
        past_key_values=predictor_past,
        encoder_outputs=predictor_encoder,
        use_cache=True,
    )
    if predictor_encoder is None:
        predictor_encoder = BaseModelOutput(
            last_hidden_state=prediction.encoder_last_hidden_state,
            hidden_states=prediction.encoder_hidden_states,
            attentions=prediction.encoder_attentions,
        )
    batch = prompt_ids.shape[0]
    route_ids = prediction.logits.reshape(batch, 1, 32, 8).topk(2, dim=-1).indices[:, 0]
    pattern = torch.nn.functional.one_hot(route_ids, num_classes=8).sum(dim=(0, 2)).clamp_max_(1)
    return pattern, prediction.past_key_values, predictor_encoder


def generate_batch(
    model: torch.nn.Module,
    cache_engine,
    predictor: torch.nn.Module,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    new_tokens: int,
    online_predict: bool,
) -> dict:
    mask = prompt_mask
    tokens = prompt_ids
    past = None
    predictor_past = None
    predictor_encoder = None
    generated = []
    ready_times = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for step in range(new_tokens):
            outputs = model(
                input_ids=tokens,
                attention_mask=mask,
                past_key_values=past,
                output_router_logits=True,
                use_cache=True,
            )
            next_token = outputs.logits[:, -1].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            ready_times.append(time.perf_counter())
            generated.append(next_token)
            past = outputs.past_key_values
            if step + 1 == new_tokens:
                break
            mask = torch.cat((mask, torch.ones_like(next_token)), dim=-1)
            if online_predict:
                pattern, predictor_past, predictor_encoder = predict_route(
                    predictor,
                    prompt_ids,
                    prompt_mask,
                    next_token,
                    predictor_past,
                    predictor_encoder,
                )
                cache_engine.prefetch(pattern)
            tokens = next_token
    output_ids = torch.cat(generated, dim=1).cpu().contiguous()
    token_bytes = output_ids.numpy().tobytes()
    tpot_ms = [(right - left) * 1000 for left, right in zip(ready_times, ready_times[1:])]
    return {
        "ttft_ms": (ready_times[0] - start) * 1000,
        "tpot_p50_ms": statistics.median(tpot_ms) if tpot_ms else None,
        "tpot_ms": tpot_ms,
        "completion_ms": (ready_times[-1] - start) * 1000,
        "output_sha256": hashlib.sha256(token_bytes).hexdigest(),
        "first_output_ids": output_ids[:, 0].tolist(),
    }


def main() -> None:
    import fairscale.nn.model_parallel.initialize as fs_init

    from expertflow.benchmark_utils import load_benchmark_dataset
    from expertflow.build_model import build_offload_model
    from expertflow.predictor import load_predictor_model
    from expertflow.utils import init_distributed_mode

    args = parse_args()
    if args.num_batches < 2:
        raise ValueError("Use at least two batches so the first can warm the cache")
    init_distributed_mode()
    fs_init.initialize_model_parallel(torch.distributed.get_world_size())
    torch.manual_seed(1234)
    device = torch.device(f"cuda:{torch.distributed.get_rank()}")
    dataset = load_benchmark_dataset(args.dataset_path)
    indices = select_prompt_indices(dataset, args.batch_size * args.num_batches, args.prompt_selection)
    print("MICRO_GREEDY_PROMPTS " + json.dumps({"indices": indices, "selection": args.prompt_selection}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    predictor = load_predictor_model(
        args.predictor_path,
        num_moe_layers=32,
        num_experts_per_layer=8,
        num_experts_per_token=2,
    ).bfloat16().to(device).eval()
    model, cache_engine = build_offload_model(
        offload_per_layer=args.offload_size,
        state_path=args.model_path,
        model_name="mistralai/Mixtral-8x7B-Instruct-v0.1",
        is_baseline=args.mode == "baseline",
    )
    model = model.bfloat16().to(device).eval()
    records = []
    for batch in range(args.num_batches):
        texts = [dataset[index]["prompt_text"] for index in indices[batch * args.batch_size : (batch + 1) * args.batch_size]]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, return_attention_mask=True)
        record = generate_batch(
            model,
            cache_engine,
            predictor,
            encoded.input_ids.to(device),
            encoded.attention_mask.to(device),
            args.new_tokens,
            args.mode == "online_predict",
        )
        record["batch"] = batch
        records.append(record)
        print("MICRO_GREEDY_BATCH " + json.dumps(record), flush=True)
    warmed = records[1:]
    completion_s = sum(record["completion_ms"] for record in warmed) / 1000
    summary = {
        "mode": args.mode,
        "prompt_selection": args.prompt_selection,
        "batch_size": args.batch_size,
        "new_tokens": args.new_tokens,
        "warmed_batches": len(warmed),
        "ttft_p50_ms": statistics.median(record["ttft_ms"] for record in warmed),
        "tpot_p50_ms": statistics.median(value for record in warmed for value in record["tpot_ms"]),
        "throughput_tok_s": len(warmed) * args.batch_size * args.new_tokens / completion_s,
        "peak_gpu_gb": torch.cuda.max_memory_reserved(device) / 1024**3,
        "hit_rate": cache_engine.get_hit_rate(),
        "h2d_bytes": cache_engine.h2d_bytes,
        "d2h_bytes": cache_engine.d2h_bytes,
        "prefetch_swaps": getattr(cache_engine, "prefetch_swaps", 0),
        "num_accesses": cache_engine.num_accesses,
        "num_misses": cache_engine.num_misses,
        "output_sha256": [record["output_sha256"] for record in records],
    }
    print("MICRO_GREEDY_SUMMARY " + json.dumps(summary), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
