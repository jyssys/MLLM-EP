# Compositional acceleration

For each drafter, four cells identify the interaction on the same Target, workload, request trace and GPU pair. They are Aggregated AR, Aggregated SD, PD AR and PD SD. DP2 has two full local replicas and dispatches to the worker with fewer outstanding requests. PD has one Prefill worker and one Decode worker connected through native NIXL. Every controlled Dense worker physically allocates 19,181 Target blocks. Each runtime consumes the cache bytes needed for its additional draft layers.

For a positive-valued latency metric (M), conditional SD speedup is (M(Agg,AR)/M(Agg,SD)) in Aggregated Serving and (M(PD,AR)/M(PD,SD)) in PD. Retention divides the second speedup by the first. The PD contrast is (M(Agg,AR)/M(PD,AR)) with AR and (M(Agg,SD)/M(PD,SD)) with SD. Goodput uses the inverse direction and requires four nonzero cells to define the ratio.

The analyzer reports the four absolute cell values and both SD changes in milliseconds. A retention below 1 measures a weaker relative SD effect in PD. It constitutes acceleration loss only when the Aggregated SD arm actually accelerates the metric. The multiplicative reference is the PD AR metric divided by the Aggregated SD speedup. Its interpretation is descriptive because the architecture also changes the stage capacity and batch formation.

Paired request differences preserve request identity and use scheduled arrival as the shared start. The tail of these per-request differences describes a different statistic from the difference between two independently ranked p95s. For complete factorial cells, a circular moving-block bootstrap resamples common arrival positions across all four arms with 400 replicates and block size 8 at N128, 16 at N512. The intervals characterize within-trace variation. Independent server restarts and Natural EOS supply separate evidence.

## Primary factorial reference

| Drafter and fixed workload | Offered QPS | E2E speedup given Agg | E2E speedup given PD | Retention | Paired block 95% interval |
|---|---:|---:|---:|---:|---:|
| EAGLE3, 16K/128 | 1.850 | 1.601× | 0.895× | 0.559 | [0.468, 0.755] |
| DFlash, 16K/128 | 1.850 | 1.235× | 0.891× | 0.721 | [0.545, 0.908] |
| EAGLE3, 16K/16 | 1.850 | 0.984× | 0.801× | 0.814 | [0.746, 0.896] |
| DFlash, 16K/16 | 1.850 | 0.978× | 0.818× | 0.836 | [0.701, 0.892] |
| EAGLE3, 4K/256 | 5.912 | 1.955× | 1.863× | 0.953 | [0.863, 1.072] |
| DFlash, 4K/256 | 5.912 | 2.189× | 2.143× | 0.979 | [0.862, 1.048] |

The 16K/128 cell loses both drafters' Aggregated E2E acceleration while retaining a large absolute Decode gain. At Fixed16, both architectures show lower E2E speed with both drafters, and the slowdown is larger in PD. At 4K/256, both architectures gain from both drafters. The point estimates and within-trace intervals are consistent with substantial retention.

## Independent restarts

Each of the two key workloads has three complete six-arm N128 comparisons. The second and third restarts rotate the arm order. The directional findings remain stable even though the magnitude of the Agg DFlash gain varies.

| Workload | Drafter | E2E retention, starts 1 / 2 / 3 | PD E2E p95 change over the three starts |
|---|---|---|---|
| 16K/128, 1.85 QPS | EAGLE3 | 0.559 / 0.600 / 0.560 | +10.7% to +11.8% |
| 16K/128, 1.85 QPS | DFlash | 0.721 / 0.585 / 0.589 | +11.8% to +12.4% |
| 4K/256, 5.912 QPS | EAGLE3 | 0.953 / 0.931 / 0.930 | −45.4% to −46.3% |
| 4K/256, 5.912 QPS | DFlash | 0.979 / 0.944 / 0.962 | −53.3% to −53.5% |

Every within-trace E2E retention interval at 16K/128 excludes 1. Every interval at 4K/256 includes 1. Both speculative PD arms attain 384/384 absolute Decode SLO over the three shorter-context starts. Relative positive-gap change spans −1.1% to +3.7% for EAGLE3 and +1.5% to +5.2% for DFlash in that workload.

## Effective DFlash budget control

Native DFlash reserves parallel-draft slots inside the nominal batch budget. The normalized comparison gives DFlash the same 8,192 effective Target tokens on its Prefill and Agg workers while preserving identical Target cache pages. PD's D worker retains its original configuration. At 16K/Fixed128 the normalized Agg E2E speedup is 1.508×. PD reaches 1.014× with the native budget flag and 1.031× with both the flag and context-only preparation. E2E retention is 0.672 [0.608, 0.866] and 0.684 [0.620, 0.881]. At 4K/Fixed256 the corresponding retention is 0.977 and 0.956, with both intervals including 1. Both the reversal and the relative-retention question are therefore needed to characterize composition. [Native budget and context controls](pd_sd_bottleneck_attribution.md#controlled-dflash-target-scheduling-budget)
