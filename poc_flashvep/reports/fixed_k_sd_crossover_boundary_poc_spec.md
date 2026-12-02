# Fixed-width speculative serving architecture boundary

This study tests whether changes in speculation efficiency within one fixed checkpoint and proposal width can change the best serving architecture. A usable crossover must persist through queue carry-over and independent replay. The previous width sweep and the first controlled DFlash feasibility crossover motivate this study. The inverse-order replay in that study lost the crossover. [Previous final report](speculation_aware_elastic_final_summary.md), [Previous fixed-width experiment](sd_fixed_k_temporal_motivation.md)

## Execution contract

The primary system uses Qwen3-8B BF16 with thinking disabled and a DFlash block of 16 containing 15 proposals. The secondary system keeps EAGLE3 at width 3. Within a comparison, the verifier, drafter, precision, request identities, scheduled arrival times, generation contract, and selected H200 set stay fixed. APC is disabled unless a separate control enables it. The runtime uses CUDA graphs and FLASH_ATTN. Packed HND NIXL and effective target budgets must be verified from the worker receipt. DFlash reserves rows from its nominal token budget. The runner compensates for those rows and uses the context-only producer for online PD.

DP4 with phase-aware prefill and fixed chunk caps, the available PD ratios, and a static 1P1D plus DP2 hybrid give the four-GPU reference arms. Smaller and larger GPU sets are separate comparisons. The fixed-width held-out controls hold the output budget constant and use original unpadded prompt tokens. They use forced length for mechanism isolation. Source-ordered evaluation allows EOS. Its synthetic Poisson arrivals are fixed across architectures. A chronological replay of chat sessions uses original conversation prefixes without executing historical or generated tool calls.

## Registered outcomes

The absolute objective requires TPOT at most 33 ms, every observed positive delivery gap at most 34 ms, and at least 95% decode attainment over all offered requests. A 5 s TTFT threshold defines joint attainment and goodput. Report E2E p95 among absolute-feasible arms and joint goodput independently. Report no feasible architecture when all arms miss the gate. Compare relative TPOT p95 and positive gap p99 with the strongest qualifying PD reference at the matching point. Report both 5% bounds and the attainment differences. Bootstrap paired requests in contiguous arrival-order blocks and show uncertainty at a feasibility boundary. The observed SLO rate and its confidence interval answer separate questions.

Record latency rank, SLO feasibility, and goodput crossovers separately. A latency rank crossover requires both compared arms to qualify in each stratum. Feasibility depends on the actual stall threshold as well as TPOT. Arrival-bin winner selection uses identical offered IDs across arms and is a retrospective comparison of continuously running static arms. Transition overhead, admission gaps, and counterfactual queue evolution are needed before it can support a switching claim.

## Search and verification

1. Profile original document, conversation, and code prompts with a document-disjoint calibration split. Keep EOS, shortened proposals, padding, and ordinary full-width rounds in separate counts. Use held-out prompts to test the calibrated domain labels. Match prompt lengths in 512-token bands and report the observed residuals.
2. Estimate the independent producer capacity and remote-KV decoder service curves at several concurrent batch sizes. Screen a small identical-QPS matrix around the resulting four-GPU allocation boundaries. Keep screening rows, failures, and non-crossing cells.
3. If a crossover appears, rerun in independent engine processes with forward, reversed, and permuted stratum orders and independent arrival seeds. Replay selected strata from an empty queue. Compare request-level stalls with engine retirement, remote-KV waiting, and active request occupancy. Apply the 5% observer guard to measured tail metrics and total wall time.
4. Replay source-ordered long-context natural EOS at the most relevant measured boundary. Report all 1, 5, 10, 30, 60, 120, and 300 s windows. Separate chronological chat history from task transitions constructed for the experiment. Use the latter for interpretable stress tests.
5. Compare against the strongest static reference and a conventional policy supplied with measured service rates. Promote an online controller only when a causal fixed-width policy has evidence of persistent state, validated switching cost, and at least 10% additional E2E or goodput headroom. Keep any future-aware comparison offline.

Each result states the generation contract, GPU budget, observation status, and applicable correctness limit. A warm admission path switch, a cold process restart, and in-place worker reallocation are distinct mechanisms.
