# Stage-aware hot placement screen, 2026-12-15

Using the trained 12-layer `two` model's disjoint four-request calibration and held-out greedy decode traces, we kept the total number of GPU candidate-matrix slots fixed and ranked calibration accesses with a B/A priority ratio. The held-out count deduplicates repeated use of the same matrix across the four concurrent requests at each layer and position. This is a transfer-demand replay, not a TPOT measurement. Each matrix is 128 KiB BF16.

| Total GPU slots | B/A priority | Held-out A misses | Held-out B misses | Total cold bytes |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1338 | 1293 | 344.9 MB |
| 512 | 2 | 1581 | **1030** | **342.2 MB** |
| 768 | 1 | 723 | 574 | **170.0 MB** |
| 768 | 2 | 802 | **523** | 173.7 MB |
| 1024 | 1 or 2 | 349 | 382 | 95.8 MB |
| 1704 (current) | 1 or 2 | 236 | 237 | 62.0 MB |

At 512 slots, prioritizing B cuts its held-out misses by 20.3% and raises A misses by 18.2%; the total cold bytes fall only 0.8%. At 768 slots, B misses fall 8.9% while total cold bytes rise 2.2%. At 1024/1704 slots the priorities select the same matrices, because the calibration trace contains only 936 distinct layer-candidate keys. The 1704-slot layout already contains every calibration key and incurs misses only on held-out keys that calibration never observed.

The proposed vertical carry gives A a longer transfer window than B. That makes a B-prioritized layout plausible at tighter GPU budgets, but the replay does not establish a speed gain. The 96 GPU-hour training family can test this with a trained carried model; the serving comparison must hold model weights, prompts, and GPU bytes fixed while changing only the layout.

Code: `experiments/vertical_ours/fit_stage_aware_layout.py`. Raw screens: `ours_expertflow/stage_aware_layout_{512,768,1024,screen}.json`.
