# Bottleneck attribution

The 16K/128 QPS 1.85 comparison exposes the PD EAGLE3 loss. The study pairs each complete request across the native arms and divides the client path at the P submission, P response, D submission, first D delivery and final completion. It independently subtracts Prometheus lifecycle counters for each worker. Each lifecycle interval covers the runtime's named state. CUDA phases and network completion may overlap within these intervals.

## Long-context reference

| Observed stage or interval | AR | EAGLE3 | DFlash | Evidence |
|---|---:|---:|---:|---|
| P waiting time, engine mean (ms) | 796.1 | 1,486.0 | 1,441.0 | MEASURED_ONLINE |
| P prefill phase, engine mean (ms) | 749.0 | 793.1 | 906.6 | MEASURED_ONLINE |
| D first-token latency, engine mean (ms) | 56.7 | 52.8 | 59.6 | MEASURED_ONLINE |
| D decode phase, engine mean (ms) | 770.3 | 415.8 | 399.3 | MEASURED_ONLINE |
| NIXL payload (MiB per transfer) | 2,304 | 2,368 | 2,624 | MEASURED_ONLINE |
| NIXL transfer duration (ms per transfer) | 15.73 | 13.79 | 16.51 | MEASURED_ONLINE |
| NIXL post duration (ms per transfer) | 8.04 | 6.22 | 8.27 | MEASURED_ONLINE |

The paired median EAGLE3 change is +790.2 ms in the P HTTP interval, −5.8 ms from D submission to first delivery, and −369.6 ms from first delivery to stream completion. The DFlash values are +855.7, +2.1, and −397.7 ms. P-side service and its queue dominate the observed cost on this trace. DFlash transfers 320 MiB more than AR per request and adds about 0.78 ms to mean reported NIXL duration. EAGLE3's mean transfer duration decreases despite the additional 64 MiB. The D engine's EAGLE3 counter records 7,822 speculative rounds, 23,466 scheduled proposals and 8,569 accepted tokens. DFlash's accepted-to-scheduled fraction is 9.0% on the same trace, compared with EAGLE3's 36.5%. Scheduled positions may include padding near initialization and sequence limits.

Substituting only the greater positive P HTTP interval with the same request's AR observation would reduce E2E p95 by 20.3% for EAGLE3 and 21.5% for DFlash. The equivalent D first-token substitution changes the reported tails by 0.0% and 0.3%. These are `OFFLINE_ORACLE` values with observed queues and all other intervals frozen. They locate the excess on this trace.

The same-prompt Fixed16 experiment preserves almost the same P-HTTP penalty at +773.4 ms paired median. Its D first-delivery interval adds +24.7 ms, and post-first generation adds +13.9 ms. At 4K/Fixed256, the median P-HTTP increment is only +8.9 ms and post-first generation saves 1,173.8 ms. These same-request decompositions explain the sign change across the two operating regions without subtracting unrelated tail percentiles.

Both 16K output controls realize 1.8015 requests/s from the same scheduled trace. Dividing delivered tokens after the first by native verification-round counts gives 1.48/1.48 tokens for EAGLE3/DFlash at Fixed16 and 2.08/2.31 at Fixed128. At 4K/Fixed256 it gives 2.72/4.11. This effective ratio includes corrections, capped final groups and any non-verifying deliveries after initialization. The short contract leaves fewer opportunities for accepted continuation and increases the fraction of the stream spent in startup, partial groups and round stalls.

## Commit cadence and native execution scopes

At matched Target capacity, the resident extra P-side weights are 1.904 GiB for EAGLE3 and 1.953 GiB for DFlash. Cache allocation per worker is 42.146/43.316/47.999 GiB for AR/EAGLE3/DFlash, respectively. A qualified 4K/Fixed256 EAGLE3 P capture records 96 MiB of median auxiliary Target output per measured Forward and 4.52 ms in the enclosing draft scope. The 16K EAGLE3 and DFlash captures record 192 and 250 MiB, with median enclosing draft scopes 9.80 and 4.34 ms. DFlash context KV projection is 1.51 ms within its enclosing scope. Both 16K captures fail the observer guard and remain `DIAGNOSTIC`. The model uses these auxiliary tensors locally. The measured NIXL payload comes from registered KV layers.

At 4K/Fixed256, the qualified Aggregated AR profile records engine inter-commit p99 of 66.6–68.5 ms across its replicas. The qualified Aggregated EAGLE3 profile records 91.2–92.6 ms and 25 Target steps that contain both long prefill rows and a verification group. Its client-observed stall therefore has a matching server-side signal under these conditions. The isolated 4K B1 D step already shows a TPOT-to-gap trade-off in the absence of competing aggregated requests. The two controls locate contributors in both ordinary speculative round execution and shared scheduling.

The qualified PD EAGLE3 4K profile records 10.59 ms D engine inter-commit p99. Its median Target verification Forward is 5.19 ms and draft scope 0.87 ms. A Target step with reserved verification rows executes the verification geometry even when the async Scheduler holds CPU-side placeholder IDs. The monitor reads the worker's resolved geometry and the engine's accepted counts as separate fields. Rejection cost remains within the measured sample scope.

On those qualified 4K PD runs, sampled median P/D SM utilization is 39.1%/71.3% under AR and 47.4%/72.1% under EAGLE3. D Tensor utilization is 6.4% and 6.3%, and D DRAM utilization is 64.3% and 60.9%. These are hardware sampling fractions. The joint kernel window and absolute HBM traffic require separate evidence.

At 4K/Fixed256, EAGLE3 accepts 20,893 of 36,063 scheduled proposals across 12,021 rounds. DFlash accepts 25,418 of 119,100 across 7,940 rounds. That is 1.74 and 3.20 accepted proposals per measured round. At 16K/Fixed128 the corresponding values fall to 1.10 and 1.35. Delivered token counts also include corrected, bonus and initial tokens and are capped at the fixed output budget. Separate correction and rollback GPU timings are `NOT_RUN`. Sampling CUDA scopes and native rejected counts remain available.

## Qualified single-request Prefill scopes and effective Target budget

The independent P experiment admits one active request, uses the same FA3 Backend, and schedules original 4K and 16K prompts. All six observed cells pass the 5% observer guard, with maximum deviation from each clean bracket between 0.24% and 2.69%. The table gives CUDA event medians per actual query chunk. The DFlash context projection is inside the draft scope.

| Prompt | Mode | Query rows | Target Forward (ms) | Enclosing draft (ms) | Context KV projection (ms) |
|---|---|---:|---:|---:|---:|
| 4K | AR | 4,096 | 93.38 | — | — |
| 4K | EAGLE3 | 4,096 | 93.93 | 4.46 | — |
| 4K | DFlash | 4,096 | 92.91 | 3.13 | 0.97 |
| 16K | AR | 8,192 | 247.99 | — | — |
| 16K | EAGLE3 | 8,192 | 248.77 | 9.77 | — |
| 16K | DFlash | 8,178 | 244.28 | 5.04 | 1.86 |
| 16K | DFlash | 28 | 6.38 | 1.30 | 0.07 |

The 16K DFlash producer executes two 8,178-row chunks and a 28-row tail in the isolated P experiment. AR and EAGLE3 execute two 8,192-row chunks. The installed scheduler reserves 14 additional slots per supported sequence for block-16 DFlash. In the controlled Online arms with 128 maximum sequences, the same nominal batch-token limit of 8,192 yields 6,400 effective scheduled Target rows for DFlash. Serial EAGLE3 and AR keep 8,192 rows. The realized query difference is a documented native runtime policy and provides a distinct causal lever from the cost of processing learned hidden features. [vLLM schedule-budget derivation](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/config/vllm.py#L1562), [speculator slot calculation](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/config/speculative.py#L1195)

## Controlled transfer layout

The same 128 requests, HND layout, Target blocks, Backend and GPU pair were rerun with native cross-layer packing disabled. The measured payload remains 2,304/2,368/2,624 MiB for AR/EAGLE3/DFlash. The change isolates the effect of packing the same actual cached layers.

| Decoding | Descriptors per transfer, packed → unpacked | Transfer mean (ms), packed → unpacked | Paired median D submit to first delivery increase | E2E p95 change |
|---|---:|---:|---:|---:|
| AR | 747 → 31,757 | 15.73 → 132.62 | +135.0 ms | +12.0% |
| EAGLE3 | 780 → 27,081 | 13.79 → 113.58 | +131.4 ms | +7.7% |
| DFlash | 780 → 31,796 | 16.51 → 132.13 | +128.6 ms | +7.6% |

Packing removes a material connector cost across all decoders. The long-context acceleration loss survives with packing already enabled. The measured near-equal change in D first delivery across the three controls attributes the unpacked penalty mainly to general PD transfer setup and completion.

## Controlled EAGLE3 proposal width on Prefill

The native P worker was restarted with K1 while D retained K3. Target page count, packed transport and the request trace were preserved. At 16K/128 the paired median P HTTP interval improves 39.6 ms and mean P waiting improves 26.5 ms. E2E p95 improves 1.48% relative to P-K3/D-K3, remaining about 10.1% above PD AR. All 128 requests pass the absolute Decode SLO. The same intervention improves E2E p95 by 0.28% at 4K/256. The width change therefore addresses a small part of the long-context loss on the tested runtime and leaves the learned Prefill path active.

The long-context joint CUPTI window records P/D kernel busy fractions 72.8% and 55.5% at N24. Its 13.8% maximum observer deviation exceeds the 5% guard, so those figures remain `DIAGNOSTIC`. The queue attribution uses clean client paths and native lifecycle counters. The qualified 4K window supplies the commit-cadence measurements.

## Controlled DFlash context-only preparation on Prefill

A narrow producer-only intervention on the pinned vLLM V1 runner retains its native Target hidden features, DFlash fusion, context slot mapping, context KV projection and KV write. It omits the subsequent P-side draft query pass and sampling for the internal one-token probe. The native D remains responsible for every delivered verified token. It retains the stock drafter, cache layout, CUDA graphs, 19,181 Target blocks and 2,624-MiB packed transfer per 16K request. This reproduces the principle of the existing upstream context-only path for causal attribution.

| 16K/128, 1.85 QPS, N128 | Stock DFlash | P context only | Change |
|---|---:|---:|---:|
| P lifecycle Prefill mean | 906.62 ms | 900.16 ms | −6.46 ms |
| P engine queue mean | 1,440.99 ms | 1,328.02 ms | −112.97 ms |
| Paired P HTTP interval p50 | — | — | −138.48 ms |
| TTFT p95 | 4.162 s | 4.005 s | −3.76% |
| E2E p95 | 4.563 s | 4.392 s | −3.74% |
| TPOT p95 | 4.492 ms | 4.573 ms | +1.80% |
| Positive gap p99 | 13.099 ms | 12.996 ms | −0.79% |
| Decode SLO | 126/128 | 128/128 | +2 requests |

The three unmodified DFlash starts span 4.531–4.577 s E2E p95. The intervention recovers about 34% of the original E2E p95 excess over PD AR. The resulting E2E p95 remains 8.1% above PD AR. The paired D submission-to-first interval changes by −0.24 ms at the median. At 4K/256, the P HTTP interval improves by 2.85 ms at the median and E2E p95 improves 0.20%. This establishes one removable P-only cost with load-dependent queue amplification. Exact outputs match stock DFlash on 121/128 and 95/128 in the long and short cells. Stock restart agreement ranges from 119–121/128 and 95–96/128. All first tokens match stock in both cells.

The same P intervention at N512 lowers E2E p95 from 17.782 to 16.748 s (−5.81%) and paired P HTTP p50 by 536.92 ms. D submission-to-first changes by −0.64 ms at the paired median. Stock and intervention each complete 511/512 requests, with the same occurrence disconnecting before the P response in both. Its cause remains unresolved. All 511 jointly completed first tokens agree and 458/511 exact sequences agree. Absolute Decode attainment is 510/512 on each arm. Joint goodput rises from 0.603 to 0.613 req/s against PD AR's 0.977. The intervention preserves the same measured placement effect at a longer finite queueing horizon.

## Controlled DFlash Target scheduling budget

In the measured receipts, P configured at 9,984 batch tokens obtains exactly 8,192 scheduled Target tokens. D retains its original limit and 6,400 effective rows. The two workers retain full/partial graphs, Packed NIXL, 19,181 Target pages each, and the same drafter, output contract and physical H200 pair. This is a native configuration control for the documented reservation. A fourth cell crosses the matched budget with context-only producer work.

| PD DFlash at 16K/128, 1.85 QPS | P scheduled Target rows | P queue mean (ms) | TTFT p95 (s) | TPOT p95 (ms) | E2E p95 (s) | Decode SLO | Joint goodput |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 6,400 | 1,440.99 | 4.162 | 4.492 | 4.563 | 126/128 | 1.743 |
| Context only | 6,400 | 1,328.02 | 4.005 | 4.573 | 4.392 | 128/128 | 1.772 |
| Matched Target budget | 8,192 | 1,098.33 | 3.617 | 4.439 | 4.007 | 128/128 | 1.774 |
| Matched Target budget and context only | 8,192 | 1,037.4 | 3.572 | 4.383 | 3.940 | 128/128 | 1.774 |

The stock flag reduces paired P HTTP time by 480.2 ms and E2E p95 by 12.18%. P mean prefill decreases from 906.62 to 772.39 ms and D submission-to-first changes by −3.1 ms at the paired median. Context-only adds another 1.67% E2E p95 reduction on top of the corrected budget. Together they recover 13.65% against stock and finish 3.05% below PD AR E2E p95. TTFT remains 7.9% higher than PD AR. The 4K/256 E2E changes from the same controls are −0.13% and +2.09%. This localizes the large effect to the long-context and loaded P execution region.

The same Target-budget normalization also improves Agg DFlash E2E p95 from 3.371 to 2.760 s. Its gain against Agg AR is 33.7%. The normalized PD gain against PD AR is 1.4%, or 3.0% with context-only. E2E retention after controls is 0.672 [0.608, 0.866] and 0.684 [0.620, 0.881]. The documented flag resolves the Dense DFlash E2E reversal at N128 and leaves a deficit in relative acceleration. The paired P HTTP excess against PD AR is still 281.5 ms after both controls. Replacing that stage offline on the same trace leaves a 9.6% E2E p95 reduction under frozen queueing and downstream work, labeled `OFFLINE_ORACLE`. The original 21.5% DFlash reference includes costs that are already recovered by the measured controls. [Factorial contrasts](pd_sd_compositional_acceleration.md)

All first tokens match stock DFlash across the two 16K PD interventions. Their exact sequence agreements are 118/128 and 117/128. Shape changes and finite numerical differences remain in scope for correctness. [Correctness and quality](pd_sd_correctness_and_quality.md)

The independent N512 native budget replay completes 512/512. The same configuration change reduces E2E p95 26.1% from 17.782 to 13.138 s and TTFT p95 26.6%. On 511 paired completions the P HTTP median falls 2.278 s, D submission-to-first changes by −3.0 ms, and post-first generation changes by +0.49 ms. Mean P queue falls from 7.205 to 5.009 s. PD AR reaches 10.851 s E2E p95 and a 3.688-s mean P queue on the same arrival trace. The corrected arm retains a 21.1% E2E p95 penalty relative to PD AR under this high-pressure realization, meets the absolute Decode SLO for all 512 requests, and improves joint goodput from 0.603 to 0.733 req/s against PD AR's 0.977. Measured normalized Agg for N512 is `NOT_RUN`.

## MoE Handoff control

At 2.3414 QPS, stock packed MoE AR and EAGLE3 transfer 1,536 and 1,568 MiB per 16K request using about 806 and 795 descriptors. Measured mean durations are 18.8 and 23.8 ms. Native DFlash's separate hybrid layout transfers 1,620 MiB, uses about 9,623 descriptors and takes 42.8 ms on average. The DFlash connector uses the multi-group path. Its P scheduler also reserves 768 draft slots, leaving 7,424 effective Target rows.

Disabling the uniform packing path in the same MoE AR and EAGLE3 configurations holds the byte payload constant and raises the observed mean transfer to 164.0 and 153.0 ms. Paired median D submission-to-first increases 194.4 and 172.2 ms. E2E p95 increases 32.3% and 25.9%, and absolute Decode SLO drops from 128/128 in both to 7/128 and 2/128. This test establishes the importance of native packing on this model. The hybrid DFlash path is intermediate in descriptor count and service time. The residual DFlash P queue and Decode deltas retain multiple contributors. A budget-matched MoE DFlash control is `NOT_RUN`.

## Same four-GPU allocation intervention

Nine Dense arms use the same four H200s, 19,181 Target pages per worker, stock nominal batch budgets, and a paired N128 16K/128 trace at 3.70 offered QPS. Every arm completes 128/128. The table changes only the stock allocation inside a given decoder. Worker P queue means are weighted by their native request counts.

| Placement | Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Mean P queue (ms) | Decode SLO | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DP4 | AR | 1.008 | 14.70 | 179.66 | 2.764 | — | 53/128 | 1.452 |
| DP4 | EAGLE3 | 1.519 | 12.33 | 247.46 | 2.582 | — | 77/128 | 2.119 |
| DP4 | DFlash | 1.613 | 13.34 | 210.21 | 2.943 | — | 80/128 | 2.203 |
| 2P2D | AR | 1.893 | 6.04 | 12.80 | 2.635 | 231.2 | 126/128 | 3.442 |
| 2P2D | EAGLE3 | 2.314 | 4.38 | 12.43 | 2.672 | 460.0 | 125/128 | 3.432 |
| 2P2D | DFlash | 2.355 | 4.69 | 13.18 | 2.727 | 445.8 | 126/128 | 3.461 |
| 3P1D | AR | 1.085 | 10.04 | 29.14 | 2.313 | 6.4 | 110/128 | 3.005 |
| 3P1D | EAGLE3 | 1.163 | 5.09 | 27.64 | 1.695 | 11.4 | 119/128 | 3.270 |
| 3P1D | DFlash | 1.197 | 5.28 | 28.33 | 1.622 | 10.3 | 121/128 | 3.323 |

Reallocating one Decode GPU to Prefill reduces E2E p95 by 12.2% for AR, 36.6% for EAGLE3 and 40.5% for DFlash. It nearly eliminates the P queue in this replay and transfers pressure to the sole D worker. EAGLE3's E2E retention relative to DP4 becomes 1.275 [1.075, 1.926]. DFlash's retention is 1.518 [1.087, 1.988], with DP4 DFlash slightly slower than DP4 AR. The 3P1D configuration amplifies the EAGLE3 E2E gain and makes DFlash beneficial within that placement. Both 3P1D SD arms improve Decode attainment over 3P1D AR. Their absolute attainment stays below 95% and their joint goodput falls relative to 2P2D SD. This measures a causal trade-off from static stage provisioning, with known overlap with existing rate matching. [Prior work](pd_sd_composability_prior_work.md)

## Alternate runtime attribution

At SGLang's 16K/128 point, P's native mean queue observation is 1.026/1.902/1.329 s for AR/EAGLE3/DFlash. The 4K/256 queue means round to zero. These lifecycles independently associate larger P waiting with the EAGLE3 loss. This study uses no alternate-runtime intervention to separately allocate those increments to feature materialization, scheduling, or transfer. Its EAGLE3 checkpoint also differs from the vLLM checkpoint. [SGLang factorial](pd_sd_generic_phenomenon_discovery.md#independent-sglang-and-smg-factorial)

SGLang reports 2,304/2,368/2,624 MiB per 16K completion, computed from the sender's dispatched KV indices. Its NIXL transfer timer is first chunk submission to completion acknowledgement, which can include the following Prefill chunk and polling. The corresponding 506/534/515 ms means are lifecycle durations. The vLLM transfer durations in this report have a different start boundary. [SGLang transfer metric implementation](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/disaggregation/common/conn.py)
