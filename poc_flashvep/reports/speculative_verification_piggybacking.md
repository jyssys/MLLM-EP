# Marginal verification work in native mixed forwards

## Execution contract

The Qwen3 worker first obtains real draft proposals and the first committed seed from the native speculator, then materializes exactly the original target prefix into the native paged cache. An independent document supplies an identical warmed prefill prefix across paired arms. The target runner executes the original weights, causal positions and KV slots with its native graph selector and sampler. The measurements preserve the draft model's trained width. The physical sub-block comparisons use prefixes of the proposals already produced by that width.

| Arm | Work |
|---|---|
| M0 | Fixed prefill rows |
| M1 | AR decode only |
| M2 | Verification only |
| M3 | Fixed prefill rows plus AR |
| M4 | Fixed prefill rows plus verification |
| F3 | AR rows replace an equal number of prefill rows |
| F4 | Verification rows replace an equal number of prefill rows |

The study records medians of paired differences across shuffled repeats. The target-plus-sampler costs include packing, native masks and CUDA execution for that arm. Draft generation costs come from the independent native serving traces. Standalone graph replay, joint eager or piecewise dispatch and their padding appear in the raw receipt.

## Initial matched witness

MEASURED_PHYSICAL on Qwen3-8B BF16 with EAGLE3 K3, one H200, four decode requests, 4,096 context tokens and four target queries per request. Four shuffled repeats used the same legal prefill and decode state. The replay matched the native first-token seed on all four decode prefixes.

| Baseline prefill rows | Verification alone (ms) | Adding verification (ms) | Adding AR (ms) | Replacing prefill with verification at the same total (ms) | M2/M4 greedy sequences |
|---:|---:|---:|---:|---:|---:|
| 256 | 6.705 | 3.334 | 2.995 | +2.446 | 16/16 |
| 1,024 | 6.866 | 2.617 | 3.660 | +2.342 | 16/16 |

The native mixed path already paid roughly 50% and 38% of the standalone target-and-sampler cost when verification rows were added to these two prefills. Verification displaced 16 prefill rows in the fixed-cap control and still increased time. This explains why comparing the marginal GPU cost at fixed prefill size and comparing throughput at a constrained total budget can lead to different conclusions.

## Full EAGLE3 matrix

The native full-width matrix measured 105 shapes across 4K, 16K and 32K decode contexts. Native mixed verification had a lower marginal cost than standalone verification in 99 shapes. The median marginal-to-standalone ratio was 45.1% at 4K, 65.0% at 16K and 84.2% at 32K. The affordable resident batch ranges differ across contexts. At matched B8 and P1,024, the ratio rose from 59.1% to 84.5% to 92.1%. Attention to the independent decode KV remains work when rows share the target's linear layers.

At a fixed total row count, replacing prefill rows with verification made the measured target-and-sampler interval longer in 98 of the 104 feasible shapes. The 6,104 paired greedy verification outcomes agreed within their recorded shapes and prefixes. These results qualify the effect in the stock mixed path and quantify its sensitivity to the workload geometry.

In repeated windows at P1,024 and B4, the EAGLE3 mixed arm used 18.5%, 21.1% and 24.1% DRAM bandwidth by NVML GPM at 4K, 16K and 32K. Standalone verification used 54.0%, 61.7% and 67.0%. Mixed Tensor Core activity was 69.4%, 69.2% and 66.4%. These timing windows passed their bracketed checks. The system restricts raw performance counters to administrators, so the reported measurements are DRAM bandwidth activity and Tensor Core utilization.

## DFlash and operator attribution

The full-width DFlash matrix also measured 105 shapes. The native mixed marginal cost was below the standalone counterpart in 93 shapes. The median ratio rose from 62.6% at 4K to 78.9% at 16K and 83.8% at 32K. In the EAGLE3 and DFlash matrices, the source of the context effect remains visible at fixed P1,024 and B8.

| Decoder | 4K marginal / standalone | 16K marginal / standalone | 32K marginal / standalone | Slower at fixed total |
|---|---:|---:|---:|---:|
| EAGLE3 width 4 | 59.1% | 84.5% | 92.1% | 98/104 |
| DFlash width 16 | 66.5% | 70.1% | 86.3% | 87/95 |

DFlash agreed on all 6,104 paired greedy outcomes in the full-width native replays. The guarded EAGLE3 eager probe at 16K/P1,024/B8 sampled three target layers. Summed layer medians showed FFN time of 1.356 ms for prefill, 0.285 ms for verified rows alone and 1.511 ms combined. The same attention intervals were 0.948, 0.559 and 1.616 ms. The FFN work can share the existing GEMM efficiently. Attention over the additional decode KV accounts for the larger incremental cost in this probe. The eager measurement passed the 3.4% guard and covers the three sampled layers.

## Secondary MoE physical probe

The Qwen3-30B-A3B BF16 EAGLE3 K1 probe used native paged KV and two verification rows per request. The marginal mixed target and sampler cost was below standalone verification in all 18 feasible long-context shapes. All 468 paired verification results agreed. At P1024 and B8, the 4K KV case cost 3.464 ms at the margin versus 9.661 ms standalone. The 16K KV case cost 6.152 versus 12.636 ms. Replacing prefill rows at fixed total budget added 2.315 and 6.854 ms in those two cells. This reproduces the native reuse effect with a different target and drafter geometry. The secondary MoE DFlash online control uses multiple KV groups. The physical replay here covers AR and EAGLE3.

In the sampled 16K/P1024/B8 MoE layers, the prefill-only, verify-only and mixed attention scopes were 0.882, 0.569 and 1.420 ms. The corresponding outer FFN scopes were 1.372, 1.369 and 1.223 ms, including router and experts. The nested router medians were 0.030, 0.102 and 0.030 ms, and the expert medians were 1.355, 1.303 and 1.205 ms. The operator observer shifted 14.08%, so the breakdown is DIAGNOSTIC. Figure 8 displays the nested scope samples with the residual outer-FFN estimate floored at zero.
