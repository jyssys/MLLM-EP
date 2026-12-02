# Online serving evaluation

## Matched native operating points

All six rows replay the first clean bracket of the same 128 prompts and arrival offsets, on two H200s with Qwen3-8B BF16, offered QPS 1.85 and a mixed prefill budget of 128 prompt rows. The output-only control changes the fixed token budget while keeping all input token IDs and arrivals. Positive gap p99 uses positive client delivery gaps. The Decode gate uses each request's maximum gap together with TPOT. Joint goodput counts actual joint passes per measured cohort second. Each arm completes all 128 offers. These are `MEASURED_ONLINE`.

| Decoder / output | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR / 128 | 5.479 | 8.495 | 10.880 | 6.548 | 128 / 102 | 220.577 | 1.373 |
| EAGLE3 K3 / 128 | 2.088 | 5.658 | 13.618 | 2.666 | 127 / 127 | 228.949 | 1.775 |
| DFlash K15 / 128 | 2.114 | 5.741 | 12.803 | 2.642 | 128 / 128 | 228.891 | 1.788 |
| AR / 512 | 21.969 | 11.077 | 15.777 | 27.119 | 123 / 23 | 683.450 | 0.240 |
| EAGLE3 K3 / 512 | 15.455 | 5.979 | 14.946 | 18.031 | 127 / 25 | 747.876 | 0.285 |
| DFlash K15 / 512 | 12.962 | 6.064 | 15.091 | 14.940 | 124 / 29 | 777.021 | 0.344 |

The 512-output cohort is a finite pressure point. The last requests in that cohort arrive and are served with accumulated prompt work. The point can expose a capacity mismatch, while sustained serving capacity requires a separate experiment. The phase cohorts use guarded native observations separately from this clean online table. [Guarded phase data](sd_phase_straggler_discovery.md#multicard-link-to-the-capped-state)

## Matched four-worker scale replay

The 512-offer 16K/128 trace at QPS 3.70 replays the frozen inputs in independent DP4 processes with the same native phase budget. Every clean arm completes all 512 requests. Qwen3-8B BF16, GPU count, target cache and arrivals match. [Guarded four-worker retirements](sd_phase_straggler_discovery.md#four-worker-original-order-replay)

| Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR | 3.433 | 8.727 | 12.857 | 4.504 | 511 / 511 | 438.6 | 3.419 |
| EAGLE3 K3 | 1.498 | 5.529 | 13.489 | 1.999 | 505 / 505 | 442.4 | 3.409 |
| DFlash K15 | 1.398 | 5.697 | 14.362 | 1.908 | 504 / 504 | 442.4 | 3.402 |

Both speculators materially reduce TTFT and E2E while keeping absolute decode attainment above 95%. Joint goodput varies by under 0.5% across the three clean runs. Positive gap p99 and the all-offered pass counts retain the corresponding differences in delivery protection. The prompt pool is repeated here, distinct from the original-order WildChat holdout below.

## Exact packed-PD service controls

With identical offsets, inputs, output limits, and two H200 devices, packed PD uses 1P1D and retains the corrected target budget and the existing DFlash producer query-elision control. The clean packed-DFlash rows below use all 128 offers. The 128-output phase-aware serving point has better TTFT and E2E, while packed PD produces lower TPOT. At output 512, packed PD preserves decode service and removes the large prefill queue observed under aggregate phase 128.

| DFlash K15 fixed output | Architecture | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | Packed 1P1D | 3.582 | 4.416 | 13.070 | 3.948 | 127 / 127 | 227.2 | 1.761 |
| 512 | Packed 1P1D | 3.631 | 4.914 | 27.395 | 5.338 | 128 / 128 | 897.2 | 1.752 |
| 512 | Aggregate bounded drain | 12.541 | 5.893 | 15.408 | 14.452 | 122 / 26 | 783.1 | 0.311 |

The packed 512 arm's largest positive observed gap is 31.979 ms. It passes the absolute gap requirement on every request. The aggregate 512 control has a lower pooled p99 and a much lower all-offered joint rate. This is the strongest reason to keep the absolute and relative decode tests separate. The detailed per-policy measurements cover mixed budgets and deadlines under the same offers. [Native admission controls](sd_completion_aware_admission.md)

At output 128 the exact packed AR replay achieves TTFT/E2E p95 3.313/4.069 s, TPOT p95 5.987 ms, gap p99 15.578 ms, and 128/128 joint passes at 1.773 req/s. The first AR bounded replay has similar TTFT, 4.423 s E2E, 8.779 ms TPOT p95, 13.425 ms gap p99 and 127/128 passes. AR's bounded control improves on aggregate phase 128, with worse E2E and TPOT than this packed baseline. The packed EAGLE3 arm reaches 4.535 s E2E, 4.331 ms TPOT p95 and 128/128 joint passes. Its separate aggregate phase-128 replay gives 2.583 s E2E, 5.560 ms TPOT p95 and 127/128. These clean controls benchmark actual architecture choices without changing width within the selected method.

### Four-H200 DFlash placement controls

Three packed PD splits replay the original document/conversation mixture at fixed output 512, identical 128 offers and APC off. They use the same calibrated target capacity and corrected target scheduling budget as the aggregate runs. Each uses an independent process and every request completes.

| QPS / GPU split | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 / max (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.019 / 1P3D | 1.230 | 4.447 | 10.603 / 140.423 | 3.166 | 124 / 124 | 1,073.6 | 2.031 |
| 2.019 / 2P2D | 0.638 | 4.751 | 12.776 / 49.614 | 2.914 | 124 / 124 | 1,074.0 | 2.032 |
| 2.019 / 3P1D | 0.630 | 7.017 | 22.978 / 46.843 | 3.995 | 108 / 108 | 1,065.8 | 1.756 |
| 3.20 / 1P3D | 2.951 | 4.542 | 12.374 / 29.323 | 4.792 | 128 / 128 | 1,566.9 | 3.060 |
| 3.20 / 2P2D | 0.748 | 5.443 | 19.138 / 29.656 | 3.367 | 128 / 128 | 1,655.6 | 3.234 |
| 3.20 / 3P1D | 0.680 | 11.903 | 35.315 / 63.612 | 6.689 | 36 / 36 | 1,596.1 | 0.877 |

Among these packed splits, 2P2D has the best E2E and joint goodput subject to the absolute decode gate at both rates. At QPS 3.20 the paired aggregate arm gives 2.044 s TTFT p95, 6.063 ms TPOT p95, 14.531 ms positive gap p99, 4.560 s E2E p95, 1,635.3 output tokens/s and 3.194 joint req/s. All offers pass both SLOs in these 2P2D and paired aggregate cohorts. Pairing lowers pooled gap p99 by 24.1% relative to the 2P2D arm, increases TPOT p95 11.4% and increases E2E p95 35.4%. The paired E2E p95 difference is +1.192 s with a 95% interval of [+0.899,+1.695] s at QPS 3.20. At QPS 2.019 the difference is +0.848 s [+0.478,+1.256], and four fewer requests pass the joint SLO under pairing. The packed 3P1D's fast TTFT has a much lower decode attainment. [Four-worker Pareto](../sd_phase_straggler_discovery/results/figures/16b_four_gpu_pareto.png), [Placement and cohort protection](sd_completion_aware_placement.md#same-width-dp4-completion-test)

## Held-out long-context natural generation

Four H200 DFlash K15 replicas run the next 512 unselected WildChat prompts in source order, disjoint from the 1,750-prompt predecessor slice. EOS is enabled with a 1,024-token budget. The clean run spans 551.7 seconds. Offered QPS is 0.95, realized arrivals 0.932 req/s, median input 11,808 tokens, p95 input 25,643 and median output 938. It completes all 512. TTFT and E2E p95 are 1.667 and 6.274 s. TPOT p95 is 5.152 ms, positive gap p99 is 12.568 ms, and maximum positive gap is 166.408 ms. All-offered decode attainment is 483/512, joint is 482/512, output throughput is 692.0 tokens/s and joint goodput is 0.874 req/s. The clean result directly demonstrates that a small pooled p99 can coexist with an absolute attainment miss on longer natural outputs. The same-token observer localizes the corresponding stall pathway separately. [Output path](sd_output_delivery_attribution.md)

The first 128 prompts of that same holdout were replayed in a new DP4 process with the same width and original order. Higher offered load raises clean output throughput and worsens each latency tail. Both rows below complete all offers. The first clean run at QPS 0.95 gives 120/128 decode passes and its clean repeat gives 125. The same counts at QPS 1.90 are 117 and 114. These repeats keep the occasional max-gap failure visible.

| Held-out WildChat N128 | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| QPS 0.95, first clean | 1.455 | 4.67 | 11.42 | 5.955 | 120 / 120 | 611.3 | 0.822 |
| QPS 1.90, first clean | 2.492 | 5.94 | 16.56 | 7.342 | 117 / 117 | 1,228.7 | 1.597 |

The respective phase captures have 6.75% and 9.06% maximum observer drift. Their small-active cap-bound shares of 4.63% and 32.16% stay `DIAGNOSTIC`. The guarded original-order GovReport phases and the N512 WildChat delivery joins supply the qualified natural observations. [Natural phase evidence](sd_phase_straggler_discovery.md#four-worker-original-order-replay)

## Eligibility and fairness accounting

Goodput and SLO attainment keep the full offered population as denominator. Percentile latency comparisons use requests that produced a valid stream. Paired intervals use original offered order and moving blocks of eight requests. The study separately retains maximum observed gaps, relative tail protection, per-request SLO gains and losses, and TTFT by arrival quartile. The DP4 matched placement trace has independently assigned low- and high-yield cohorts, for which the same metrics are reduced separately. A phase or routing speedup needs both absolute and relative decode checks. [Evaluation contract](sd_phase_straggler_poc_spec.md#comparators-and-promotion)

## Original-order GovReport quality and output agreement

The DP4 natural-EOS cohort scores the same 128 outputs against their dataset references with ROUGE F-measure and Porter stemming. All configured methods complete every request. The AR repeat uses the clean replay after the observer in the same running process. Agreement matches complete token sequences against the first clean AR replay. These data are `CORRECTNESS_ONLY`.

| Arm | Exact sequence matches | ROUGE-1 | ROUGE-2 | ROUGE-L | Paired ROUGE-L difference and 95% interval |
|---|---:|---:|---:|---:|---:|
| AR anchor | 128/128 | 51.710 | 16.897 | 21.075 | — |
| AR same-engine repeat | 73/128 | 51.848 | 17.074 | 21.176 | +0.101 [−0.061, +0.236] |
| EAGLE3 K3 | 26/128 | 51.603 | 16.901 | 21.027 | −0.048 [−0.196, +0.154] |
| DFlash K15 | 1/128 | 51.411 | 16.802 | 21.089 | +0.014 [−0.157, +0.221] |

The scores use a 0–100 scale. The first divergences among mismatches appear around token 217 in the AR replay, 176 for EAGLE3, and 133 for DFlash at the median. The near-equal mean ROUGE-L scores coexist with large changes in exact sequence agreement. The experiment has no prespecified ROUGE noninferiority margin. The reference comparison supports a bounded task-quality finding for this dataset and leaves full output equivalence unresolved.

Eight actual first divergences from the GovReport AR/DFlash comparison were replayed on the same common prefixes. Both observed token choices are the top two logits in all eight cases in each shape, with top-one/top-two margins of 0–0.25. The three teacher-forced shapes select the same top token for each prefix. That choice agrees with the original AR output on two prefixes and the original DFlash output on six. The tested logits indicate near ties and leave the cause of the original rank differences open. An additional ordered 16K batch-two DFlash comparison obtains matching starting state on three decoder-only/mixed pairs and gives 0/3 equal canonical continuation digests. The corresponding ordered EAGLE3 probe at 32K batch one gives 3/3 equal. Those isolated sequence results and the native-repeat table keep exact generation equivalence unqualified. [Matched-state native replay](sd_lost_prefill_opportunity.md#physical-counterfactual)

The eight additional first divergences from the GovReport AR/EAGLE3 comparison also have both observed choices in the top two at all three replay shapes. The single-token and verification-only top-two margins are 0–0.125. The mixed verification range is 0–0.25. In one case the top-ranked token switches in the mixed geometry at the same common prefix, giving native evidence of shape sensitivity for that specific divergence. The exact and task-quality results remain scoped to the tested requests.
