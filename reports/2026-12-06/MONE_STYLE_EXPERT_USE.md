# DeepSeek-V2-Lite: one selected expert's parameter use and delivery cost

The Motivation slide now follows one real routed expert call rather than a B-candidate route trace. We measured the official DeepSeek-V2-Lite BF16 checkpoint on one A100. The text came from this repository's FineWeb-Edu validation split (`val.npy`, 5,695 packed GPT-2-tokenized rows). We deterministically decoded 64 spaced rows with the cached GPT-2 tokenizer and evaluated 8,128 DeepSeek-token targets. The source `val.npy` SHA256 is `7380e73206904faa0c9fb8f242bb9b298c770c7445c0fd44593dc5fb679c66a9b`; the sampled text SHA256 is `a8d60ff497681d84e7f96e15046d8c4611dea39dc831f7fab418ccd908ef70e3`.

## Actual routed event

Layer 13 routed one sampled token to expert 0. Its expert contains 1,408 SwiGLU neurons and three BF16 matrices: gate, up, and down, each **5.5 MiB**, totaling **16.5 MiB**. Sorting that event's `|SiLU(W_gate x)|` values within the expert gives:

| Highest-magnitude neurons retained | Share of absolute gate magnitude |
| ---: | ---: |
| 10% | 41.5% |
| 30% | 67.4% |
| 50% | 80.8% |

Across 256 routed rows sampled at each profiled layer, the median gate-magnitude share retained at 50% was 76.6% (layer 1), 80.1% (layer 13), and 85.5% (layer 26). This measures unequal contribution **inside an expert that the model actually selected**.

## Whole-model ablation on held-out text

For each routed expert, we kept the neurons with largest `|SiLU(W_gate x)|` and masked the rest without retraining. The same 8,128 target tokens were scored at every ratio.

| Retained neurons | NLL | Increase from full |
| ---: | ---: | ---: |
| 100% | 2.7181 | 0 |
| 70% | 2.7247 | +0.0066 |
| 50% | 2.7649 | +0.0469 |
| 30% | 2.9200 | +0.2020 |
| 20% | 3.0190 | +0.3010 |
| Random 30% control | 5.5146 | +2.7965 |

The 50% point is the clearest result for this checkpoint and validation set. The 30% point remains substantially better than random selection but has a noticeable quality cost. It should not be described as “no loss.”

## Delivery microbenchmark

Layer 13 expert 0 was copied from pinned CPU memory to an A100 over PCIe, with 30 warmups and 200 measured copies. Times are CUDA-event P50. The prepacked-subset rows keep the full gate matrix and only the matching fractions of up rows and down columns.

| Payload | Bytes | H2D P50 | CPU gather + pin P50 |
| --- | ---: | ---: | ---: |
| Full expert | 16.5 MiB | 0.737 ms | — |
| Prepacked top 70% | 13.2 MiB | 0.628 ms | 8.25 ms |
| Prepacked top 50% | 11.0 MiB | 0.515 ms | 6.22 ms |
| Prepacked top 30% | 8.8 MiB | 0.437 ms | 3.95 ms |

The 50% payload is 33.3% smaller and its isolated H2D copy is 30.1% shorter than the full expert. Computing a per-token neuron selection and packing it on the CPU took 6.22 ms in this simple implementation, so directly gathering a new sparse expert every token would erase the copy saving. This is why the A/B direction investigates **prestructured, route-addressable parameters** rather than treating dynamic pruning as an offload implementation.

The copy timings are a parameter-delivery microbenchmark, not TTFT or TPOT. The one-event histogram is an illustration from a genuine routed event; the 64-text ablation and 256-row layer profiles supply broader evidence. Raw data: `mone_neuron_probe_fineweb64.json`, `one_neuron_event_fineweb.json`, and `expert_transfer_v2_lite_l13_e0.json`. Scripts: `experiments/deepseek_lite/mone_neuron_probe.py`, `capture_one_neuron_event.py`, and `measure_expert_transfer.py`.
