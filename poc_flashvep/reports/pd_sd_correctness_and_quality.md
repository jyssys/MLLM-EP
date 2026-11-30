# Generation correctness and task quality

All serving configurations use the original BF16 Target, identical prompt token IDs and temperature zero. Fixed outputs ignore EOS until the specified count. Natural runs use the original Target EOS IDs and enforce the same safety cap within each trace. Exact-sequence parity compares the same request within a drafter/placement factorial and repeats Native AR across independent restarts. The first differing index is zero-based.

Initial online full-sequence agreement with the matching AR is shown below. The two AR placements agree on 91/128 at 16K and 78/128 at 4K. First disagreements at position zero also occur between AR placements, before any speculative accepted continuation.

| Workload | Agg EAGLE3 | Agg DFlash | PD EAGLE3 | PD DFlash |
|---|---|---|---|---|
| 16K/Fixed128 | 94/128 | 90/128 | 91/128 | 95/128 |
| 4K/Fixed256 | 78/128 | 81/128 | 86/128 | 78/128 |

Against the first native run, the two independent AR restarts yield the following exact-sequence agreements. None of their first disagreements occurs at output token zero.

| Workload | Agg AR, starts 2 / 3 | PD AR, starts 2 / 3 |
|---|---|---|
| 16K/Fixed128 | 121/128, 122/128 | 108/128, 111/128 |
| 4K/Fixed256 | 95/128, 95/128 | 101/128, 99/128 |

The speculative comparison has more full-sequence disagreements than these same-placement AR repeats. The AR controls establish ordinary numerical sensitivity. The measured gap with speculation requires the prefix witness and task scores before judging correctness.

The causal-prefix witness replays the same original prompt and all tokens preceding selected first disagreements. It records the Target's top-two margin in serial and shared batch deployments with the same runtime. A second replay starts one token earlier and marks whether the regenerated common token agrees. The results characterize numeric sensitivity at that prefix and show which online outputs are reproducible under the tested geometry.

The matched-prefix replay covers 16 first divergences, four for each placement and drafter. Across AR, EAGLE3 and DFlash, each one-token top-two margin is 0 to 0.5 logit units. AR and EAGLE3 change their top token between serial and packed execution for 4/16 prefixes. DFlash's two one-token geometries match for 16/16. Fourteen positions are after the first output token. Every two-token replay agrees on the preceding shared token. At the DFlash Agg example's position 4, AR has an exact returned tie between IDs 12089 and 16851 and selects 12089. DFlash selects 16851 with a 0.25 margin after the same leading context. This reproduces that online difference and supports BF16 shape sensitivity as a contributor. Evidence is `CORRECTNESS_ONLY`.

The witness uses the original Target with the tested learned SD paths. Full P/D layerwise KV equality, independent differential tests of every rollback mode, and population task-quality non-inferiority remain `NOT_RUN`. The observed near-ties and AR geometry changes explain part of the numerical discrepancies. Exact generation equivalence across all modes remains unresolved.

Natural quality uses the official LongBench QA F1 and summary Rouge metrics, exact GSM8K answer extraction, and invocation of the original HumanEval tests. It uses matched request IDs and counts failures in each score denominator. The code cohort uses a disclosed completion extraction from the chat output and executes each tested candidate in a disposable namespace. Paired score intervals describe the finite evaluation sample. [LongBench metrics](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py), [GSM8K evaluation source](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c), [HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf)

## Task scores on the original Natural cohorts

| Placement and task | N | AR | EAGLE3 | DFlash |
|---|---:|---:|---:|---:|
| Agg LongBench observed mixture, mean points | 64 | 41.75 | 41.10 | 41.71 |
| PD LongBench observed mixture, mean points | 64 | 41.34 | 41.39 | 42.14 |
| Agg GovReport, Rouge points | 32 | 33.40 | 33.95 | 33.44 |
| PD GovReport, Rouge points | 32 | 33.26 | 33.94 | 33.52 |
| Agg GSM8K, % correct | 64 | 79.69 | 81.25 | 82.81 |
| PD GSM8K, % correct | 64 | 81.25 | 84.38 | 82.81 |
| Agg HumanEval, pass@1 % | 32 | 62.50 | 62.50 | 62.50 |
| PD HumanEval, pass@1 % | 32 | 62.50 | 62.50 | 62.50 |

For the PD LongBench mixture, the paired EAGLE3 change is +0.05 points with a within-sample interval of [−0.22, +0.36]. DFlash gives +0.79 points with [−0.25, +2.72]. The aggregate means and matched 20/32 HumanEval results show comparable observed quality on these subsets. The scoped scores do not resolve exact Target path agreement or establish population-level non-inferiority. The raw quality artifact includes per-dataset scores and paired differences.
