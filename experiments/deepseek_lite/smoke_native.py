"""Run a short native DeepSeek-V2-Lite decode and record memory and output."""

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", type=int, default=8)
    args = p.parse_args()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).eval().cuda()
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    ids = tokenizer("The future of sparse AI systems is", return_tensors="pt").input_ids.cuda()
    with torch.inference_mode():
        start_decode = time.perf_counter()
        output = model.generate(ids, max_new_tokens=args.tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        done = time.perf_counter()
    print(json.dumps({"model": args.model, "prompt_tokens": ids.shape[1],
                      "new_tokens": output.shape[1] - ids.shape[1],
                      "load_s": loaded - start, "decode_s": done - start_decode,
                      "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "generated_ids": output[0, ids.shape[1]:].tolist(),
                      "text": tokenizer.decode(output[0, ids.shape[1]:])}), flush=True)


if __name__ == "__main__":
    main()
