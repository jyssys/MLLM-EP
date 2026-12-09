# Evidence catalog

Read the [advisor brief](ADVISOR.md) and the [Korean report](../../reports/sd_pdv_phase2_runtime_and_motivation_summary.md) first.

| Artifact | Contents |
|---|---|
| `online.csv` | Same-run serving metrics. Separate output-token gaps from positive burst gaps. |
| `heldout_by_start.csv`, `heldout_paired_effects.json` | Three independent DFlash starts per workload. Do not pool start percentiles. |
| `finite_cohort_ranks.csv` | Registered rankings for the independent starts. These do not estimate sustained capacity. |
| `profiles.csv`, `profiles.json` | Whole-cohort observer gates, stage shares, device busy fractions, and measured peer bytes. A kernel-only capture does not measure DMA. |
| `native_correctness.csv`, `state_audit_*.json` | Token ID agreement, accepted-prefix checks, and cancellation on greedy requests. The first state audit includes the failed PD/V startup. Read its completed retry separately. |
| `fixed_work_replay.csv` | Isolated and colocated CUDA-event windows. These measurements are not live request latency. |
| `runtime_diagnostics.csv`, `runtime_diagnostics.json` | Native queues, sampled memory, JIT warnings, and NIXL counters. |
| `counts.json`, `cohort_inventory.csv` | Numbers of arms and requests. The observer and correctness cohorts are separate from uncapped serving cohorts. |
| `reservations.csv`, `reservation_total.json` | Physical GPU reservations, CPU affinity, exact launch commands, exit status, and GPU-hours. |
| `burner_restoration.json` | Approved burner ownership and fresh token generation on GPUs 0–7 after the final lease. |
| `raw_index.json` | Paths, sizes, and hashes of the retained manifests, request receipts, logs, and device data on the experiment host. |
| `cases.json`, [figures](figures/) | Matched advisor case inputs, PNG, vector PDF, and an actual device timeline in HTML. |

The raw root is `/home/esjung/external/sd-pdv-phase2-20261210`. The Git artifact set contains summaries and short device excerpts. It does not contain model weights or the full profiler buffers.
