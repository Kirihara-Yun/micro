# ExpertFlow mechanisms in `ours`

The production `ours` path is `MICRO_SGLANG_POLICY=mapped-hot-fused-input` in the SGLang integration. ExpertFlow's useful cache mechanisms are already implemented there. The A100 serving harness in `run_ours_kt_paged.sh` uses that path; the delivered A100 source was checked on 2026-12-15 and has the same code paths listed below.

| ExpertFlow mechanism | `ours` implementation | Status |
| --- | --- | --- |
| Keep an authoritative CPU copy of all routed weights | `RoutedFFN` creates the full BF16 `bank` on CPU, pins it, and separately creates `hot_bank` / `hot_slots` on GPU (`execution_runtime.py`, `RoutedFFN.__init__`) | Active in production |
| Evict without writing weights back to CPU | The full CPU `bank` remains immutable. `select_mapped_hot` reads either `hot_bank` or the mapped pinned bank into stage buffers; the serving path contains no GPU-to-CPU expert copy (`mapped_hot_extension.cu`, `select_mapped_hot`) | Active in production |
| Overlap delivery with useful computation | Both A and B routes are obtained from the same layer input before stage A; `RoutedFFN.forward` issues selected-weight work on `copy_stream`, records events, then waits only at the corresponding stage | Active in production |
| Reuse GPU workspace across layers | `SharedMappedStaging` owns reusable stage buffers; the SGLang launcher sets `MICRO_AB_SHARED_STAGING=4` | Active in production |

The standalone `expertflow_ab.py` adapter was a correctness probe. It copies candidates one at a time through ExpertFlow's Python cache API and is slower than its own no-prefetch mode when B prefetch is enabled. It is **not** part of the serving runtime. The trained-checkpoint parity, transfer, and timing results are in `reports/2026-12-15/ours_expertflow/STATUS.md`.

No additional ExpertFlow runtime layer is needed for these four mechanisms. A dynamic replacement policy would be a separate optimization: the current static GPU layout is trained-route calibrated, and its held-out replay is in `reports/2026-12-15/ours_expertflow/replay_global142.json`. The replay shows possible transfer savings at this capacity, but the complete A100 prototype did not turn extra cache management into lower TPOT. Keep `ours` on its vectorized mapped-hot serving path while pursuing the model and offload experiments.
