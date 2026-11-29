# Deflection and speculation on the same Decode GPU

## Open-loop serving contract

Native vLLM 0.26.0 used Qwen3-8B BF16 on H200 GPU5/6, with CUDA Graph, FA3, NIXL HND, 48 GiB configured KV per process, B8192/S128, APC off, and independent P and D SSE processing. The original 16K calibration completed 128/128 at 1.973 requests/s with P alone. The main rates are 1.85 and 2.60 requests/s for 16K. The latter is an overloaded finite cohort. Mixed Natural EOS uses its own frozen trace at 2.30 requests/s. Independent requests on two aggregate replicas serve as the placement control. All long-input serving measurements include actual NIXL Handoff and admission.

The initial P-only outer shell logged a parse error after its child completed. The owned GPU epoch records completion and 128 valid calibration responses. The current launcher passes Bash syntax validation.

The FIFO control grants one P credit, uses a minimum backlog of two to steal only unissued work, and reserves D for the entire local stream. Native D submits at most one outstanding request under that policy. The dedicated D reader preserves actual token delivery times and groups. An initial D-only draft configuration failed its NIXL KV-layer handshake, so the follow-up applied the same speculative configuration on both P and D.

| Native arm | Execution and KV ownership |
|---|---|
| Native PD | P generates the Target prompt state. D imports it and generates with the original Target. |
| PD plus Qwen3-0.6B on D only | Startup succeeded. All warmup requests failed at the NIXL KV-layer handshake because D exposed additional draft cache layers. |
| PD plus explicit drafts on both workers | Both workers use the same draft model and hand off the real page groups. P also runs the small model and the configured 48 GiB supports 196,608 slots, compared with 349,520 on the Target-only reference. The worker disclosed that packed cross-layer caches were not allocated, so this run includes the actual slower transport. |
| First-block candidate | D owns a separate, same-GPU Qwen3-0.6B worker. It prepares at most one block and publishes proposals keyed by prompt IDs and first-token guess. A native custom proposer submits them for Target verification. Draft KV remains local to the small-model worker. |

The physical one-shot path uses the current Target seed to decide whether the prepared suffix is legal. The native implementation delegates validation of continuation tokens to vLLM. If a Native Handoff is ready, the sidecar receives a local cancellation signal and the controller waits for actual retirement. A 1,024-token prefill chunk and a single draft decode step are the cancellation boundaries. Native TTFT includes any wait. The simple hybrid gives FIFO the D opportunities on short output budgets and makes early drafting available on longer budgets. It uses the output budget known at admission.

The physical P1 and P2 arms isolate earlier prompt preparation and earlier first-block generation with the same small model. The fixed online early-only arm is the static first-block reference. It starts a bounded block on an eligible idle D without also enabling deflection. Adaptive admission shares those same limits with FIFO. A causal first-token agreement check gates the proposals. A learned acceptance predictor, branching trees and multi-block state import are NOT_RUN after the weak one-shot increment.

The calendar reconstruction assumes actual future P HTTP finish times and future D HTTP-request-free intervals. It packs measured four-proposal quantum lengths without double-counting time and carries the OFFLINE_ORACLE label. The calendar can support candidate screening, while a causal scheduler sees only present and past readiness.

## Observed placement constraints

At 1.85 offered requests/s and 16K input, Native D was HTTP-request-free for 55.9% of the central Fixed16 interval. There were 102 gaps long enough for 150 ms of work. Fixed128 at the same load left just 0.7% request-free time with one such gap. The original short-output point met the absolute Decode reference on 128/128 requests. The long-output point met it on 6/128, with 72.42 ms p99 positive delivery gaps. This constrains the proposed long-output policy, even though the larger output budget leaves more theoretical opportunity for token verification.

The explicit draft model on both P and D was a runnable comparison. At 16K/16 and QPS 1.85 its TTFT p95 was 12.022 s, TPOT p95 10.79 ms, and positive delivery gap p99 28.85 ms. Qwen3 Native AR measured 3.463 s, 4.93 ms, and 6.24 ms respectively. The explicit pair consumed more P compute and used a larger, unpacked handoff. Its D logs reported 4,096 MiB per representative 16K cache transfer. Hiding only D-side work in a different runtime cannot be assigned this entire gap as a gain.

| N128 mode | TTFT p95 s | TPOT p95 ms | Positive delivery gap p99 ms | Decode SLO | Joint goodput req/s | D-local |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16 × 16K at 2.60, AR | 16.496 | 4.740 | 6.183 | 128/128 | 0.402 | 0 |
| Fixed16 × 16K at 2.60, FIFO | 3.283 | 4.076 | 6.268 | 128/128 | 2.503 | 40 |
| Fixed16 × 16K at 1.85, AR | 3.463 | 4.928 | 6.237 | 128/128 | 1.784 | 0 |
| Fixed16 × 16K at 1.85, FIFO | 1.864 | 4.074 | 6.182 | 128/128 | 1.795 | 25 |
| Fixed128 × 16K at 1.85, AR | 3.592 | 7.888 | 72.421 | 6/128 | 0.083 | 0 |
| Fixed128 × 16K at 1.85, FIFO | 41.033 | 5.507 | 6.148 | 128/128 | 0.158 | 0 |
| Length-controlled inputs with Natural EOS, AR | 1.087 | 7.162 | 29.504 | 100/128 | 1.750 | 0 |
| Length-controlled inputs with Natural EOS, FIFO | 1.828 | 5.222 | 6.006 | 128/128 | 2.239 | 5 |

At 2.60 QPS, FIFO reduced TTFT p95 by 80.1% under finite overload. At 1.85 QPS the reduction was 46.2% and total joint goodput barely changed. The same cap and P-credit policy at Fixed128 isolated token delivery by delaying complete requests, with no D-local prefill. The Natural EOS result measures termination on controlled inputs. It cannot by itself qualify original-document task quality.

The median-cost offline calendar placed 102/102 and 72/72 eligible short-output draft quanta at 1.85 and 2.60 QPS. For Fixed128 it placed 1/102. These are future-aware packings on the observed trajectory. Real drafting can change the trajectory, and a successful placement still needs accepted proposals.

The N64 Fixed16/QPS 2.60 V2 control recorded clean P/D SM activity of 90.63–90.98% / 10.66–11.13% with the NVML sampler. P averaged 6.69–6.71 waiting requests at about 9% KV occupancy, and D capacity waiting was zero in sampled intervals. Delivered service was 1.865–1.870 requests/s, close to the separate 1.973 requests/s P reference, and both clean arms met the Decode SLO on 64/64. In the paired CUPTI run, P/D kernel busy ratios were 92.62%/16.19%, and P active during D kernel inactivity was 77.39%. That kernel result is **DIAGNOSTIC**. The 5% observer guard failed at a maximum 25.72% change, despite intact clock markers and exact output parity.

## Stronger speculation control

EAGLE3 ran on both NIXL workers with the pinned Red Hat speculator and its three-token proposal budget. The effective cache capacity was 340,064 tokens at the same 48 GiB configured allocation. This tested pretrained EAGLE3 supplies a substantially stronger baseline than comparing only to the explicit 0.6B path. [Pinned EAGLE3 model](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/08610ffa01dd9f16731fe8f627b85905b6aa51c4)

| EAGLE3 N128 arm | TTFT p95 s | TPOT p95 ms | Positive delivery gap p99 ms | Decode SLO | Joint goodput req/s | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16 × 16K at 1.85 | 4.434 | 3.789 | 7.967 | 128/128 | 1.779 | 18.5% |
| Fixed16 × 16K at 2.60, FIFO | 3.576 | 4.510 | 8.305 | 128/128 | 2.490 | 18.4% |
| Fixed128 × 16K at 1.85 | 4.444 | 4.915 | 28.060 | 60/128 | 0.830 | 36.4% |
| Fixed128 × 16K at 1.85, FIFO | 8.794 | 3.909 | 7.163 | 128/128 | 0.519 | 36.5% |
| Length-controlled inputs with Natural EOS, FIFO | 1.342 | 4.448 | 7.957 | 128/128 | 2.239 | 32.6% |

Short-output EAGLE3 lowers ordinary TPOT at near load and increases the p99 delivery gap by 27.7% relative to Native V2. At high load EAGLE3 with FIFO is slower on TTFT, TPOT and delivery gaps than AR with FIFO in the measured Fixed16 cohort. At Fixed128 the joint policy reaches the absolute Decode SLO and reduces the extreme full-stream FIFO queue, with higher TTFT than the unisolated Native V2 reference. That is a service-level trade-off. Some SSE deliveries coalesce up to eight tokens, which is why the report uses positive delivery-chunk gaps in addition to the token-interval distribution.

Aggregated DP2 on the same two GPUs completed the Fixed16/QPS 2.60 cohort with 1.258 s TTFT p95, 132.93 ms TPOT p95 and 299.49 ms delivery-chunk p99. Only 64/128 met the absolute Decode SLO. At Fixed128/QPS 1.85 its TTFT p95 was 1.188 s and 44/128 passed Decode. The placement control reduces TTFT sharply under those conditions, with a large isolation cost.

## End-to-end first-block smoke

The custom proposer worked with a physically packed Target-only handoff in vLLM V1 on both workers. The small-model worker was on the same D GPU as Target Decode, and the consumed block was verified by the original Target. vLLM disabled asynchronous scheduling for the custom proposer. The no-draft cap1 control uses the same Custom Proposer configuration with no prepared blocks.

| V1 packed N24, 16K at 1.85 QPS | TTFT p95 s | E2E p95 s | TPOT p95 ms | Positive gap p99 ms | Absolute Decode SLO | D drafts used |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16, cap1 control | 2.388 | 2.495 | 9.226 | 14.498 | 24/24 | 0 |
| Fixed16, first-block early | 2.323 | 2.477 | 10.153 | 15.957 | 24/24 | 0 |
| Fixed128, first-block early | 7.881 | 8.732 | 6.788 | 7.519 | 24/24 | 1 |

Fixed16 submitted four draft jobs and finished three before their Target prefill completed. All three seeds disagreed with the current Target seed. Fixed128 submitted two jobs, both finished early, and one block submitted four continuation tokens that the Target accepted. Native D reservations rejected 20/24 and 22/24 opportunities for the two early cohorts. The short-output smoke failed the relative 5% protection guard. Initial draft kernels had a cold-start outlier, which motivates a separate warm, larger matched run.

## Warm N128 first-block comparison

Both arms have the same packed HND handoff, D Custom Proposer and cap1 protection. Before the measured runs the sidecar executed representative contexts, then retired their KV and discarded their publications.

| Same-engine comparison | TTFT p95 ms | E2E p95 ms | TPOT p95 ms | Positive gap p99 ms | Decode SLO | Joint goodput req/s |
|---|---:|---:|---:|---:|---:|---:|
| 16K/16 QPS 1.85, cap1 | 5,912 | 6,008 | 9.687 | 15.446 | 128/128 | 1.101 |
| 16K/16 QPS 1.85, first-block early | 5,937 | 6,075 | 9.684 | 15.521 | 128/128 | 1.113 |
| 4K/16 QPS 5.50, cap1 | 440.4 | 531.3 | 7.940 | 10.553 | 128/128 | 5.343 |
| 4K/16 QPS 5.50, first-block early | 420.5 | 515.4 | 7.876 | 10.351 | 128/128 | 5.340 |

The shorter prompts give the strongest measured online signal so far. TTFT p95 fell 4.5%, E2E p95 fell 3.0%, both decode tails stayed within the matched guard, and joint goodput stayed flat. The sidecar ran 21 times and the Target accepted 32 draft tokens. At 16K it ran four times and the Target accepted five draft tokens. Full outputs matched the corresponding cap1 controls on 128/128 for both workloads. This is a real implementation witness under one restart and does not reach the incremental gate.

At 16K/64 and 1.85 QPS, the same-engine FIFO and adaptive arms each completed eight D-local requests. The adaptive arm additionally ran four draft jobs and the Target accepted eight draft tokens. TTFT p95 changed from 4.226 to 4.116 s and E2E p95 from 4.635 to 4.524 s, a 2.4% E2E reduction. Both measured 1.778 joint-goodput requests/s and passed 128/128 absolute Decode requests. TPOT p95 changed from 6.802 to 6.704 ms and positive gap p99 from 7.844 to 7.665 ms against matched FIFO. This shows both uses of the same D in one open-loop workload. Placement differed on 14/128 requests, and the TTFT change accounts for most of the cohort-level E2E change. The measured increment stays below 10–15%, with no isolated causal estimate for draft verification.

At 16K/128 and 1.85 QPS the four matched arms had TTFT p95 46.39–46.64 s and passed the absolute Decode SLO 128/128. Full-stream cap1 made Decode the admission bottleneck and queued complete requests. FIFO transferred zero requests. Early-only and the hybrid each committed four speculative tokens across the entire cohort. The adaptive E2E p95 was 47.423 s against same-engine FIFO's 47.480 s, with 0.142 joint-goodput requests/s in both. This operating point supplies no useful switching case.

On the length-controlled Natural EOS cohort, FIFO and adaptive each deflected five complete requests. The adaptive policy started 20 drafts, used 10 blocks, and accepted 18 of 38 submitted tokens. E2E p95 was 2.275 s versus FIFO's 2.259 s, and each measured 2.241 joint-goodput requests/s. Absolute Decode passed 128/128 and full output matched 128/128. The 16K/64 hybrid matched 125/128 full outputs against its matched FIFO. Those differences were retained in the correctness results.

An independent verbatim LongBench N64 restart used original, unextended source prompts, Natural EOS and QPS 2.0. Median output was 9.5 tokens. Early-only submitted eight proposals and the hybrid submitted 12. The Target accepted zero in both. The hybrid measured 2.815 s E2E p95 and 1.959 joint-goodput requests/s against FIFO's 2.812 s and 1.960 requests/s. All arms met absolute Decode on 64/64. The publisher's task metrics averaged 41.0095 for the matched cap1 and early-only arms and 41.0429 for both FIFO and adaptive. Full output equality against the matched cap1 was 64/64 for early-only and 62/64 for FIFO and adaptive. The same finite original-task run gives no incremental Natural EOS benefit.

## Packed Native control

The final comparison includes stock vLLM V1 AR with cross-layer HND pages. The worker receipt verified the allocation on both P and D. AR retained 349,520 Target tokens at 48 GiB per GPU. The first-block candidate also uses packed Target pages and disables stock asynchronous scheduling through the custom proposer. The separate same-D worker adds 1.11 GiB of weights and 1.78 GiB of measured extra peak allocation at 16K. Its allocator reserved up to 3.59 GiB including weights and workspace, and the D Target retained 349,520 slots in the 48 GiB setting. The matched first-block comparison isolates the proposals under that runtime. The stock packed controls expose the integration cost.

| Packed V1 AR, N128 | TTFT p95 s | E2E p95 s | TPOT p95 ms | Positive delivery gap p99 ms | Decode SLO | Joint goodput req/s | D-local |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K/16, QPS 1.85 | 3.347 | 3.407 | 4.511 | 6.158 | 128/128 | 1.789 | 0 |
| 16K/16, QPS 1.85, FIFO | 1.683 | 1.744 | 4.107 | 6.050 | 128/128 | 1.798 | 27 |
| 16K/16, QPS 2.60 | 16.181 | 16.240 | 4.906 | 6.139 | 128/128 | 0.404 | 0 |
| 16K/16, QPS 2.60, FIFO | 2.327 | 2.388 | 4.792 | 6.206 | 128/128 | 2.508 | 40 |
| 16K/128, QPS 1.85 | 3.370 | 4.130 | 6.012 | 18.332 | 128/128 | 1.771 | 0 |
| 16K/128, QPS 1.85, FIFO | 29.641 | 30.340 | 5.507 | 6.084 | 128/128 | 0.216 | 0 |
| Controlled Natural EOS, QPS 2.30 | 0.953 | 1.350 | 5.654 | 10.814 | 128/128 | 2.242 | 0 |
| Controlled Natural EOS, QPS 2.30, FIFO | 1.441 | 1.656 | 5.222 | 5.874 | 128/128 | 2.242 | 8 |

Under the finite 16K/16 overload, packed FIFO reduced TTFT p95 by 85.6%, with a 1.1% larger p99 positive delivery gap and 128/128 absolute Decode SLO. It is a strong deflection-only baseline. At the 16K/128 near-capacity point, stock AR passed all 128 absolute Decode checks and had 4.130 s E2E p95. The adaptive prototype measured 47.423 s on the same workload. Long requests leave just 0.9% of the central stock D interval request-free, compared with 73.1% on the 16K/16 near-capacity run. The observations are HTTP intervals. The V1 packed representative 2.25 GiB handoff used 736 descriptors and averaged 16.817 ms in the logged receive path, versus 25,371 and 155.761 ms in the V2 unpacked snapshot. Runtime scheduling and packing both changed, so the full latency difference is not assigned to either one alone.

When both mechanisms ran at Fixed64, their eight deflections moved 131,072 input tokens onto D. All four extra drafts produced a block before their Target P completion, and two were used. The early sidecar spent 65,536 tokens of draft prefill to produce eight accepted tokens. In the Natural EOS replay 14 of 20 jobs published before P finished, 10 blocks were used, and three jobs were cancelled. The maximum measured D drain wait there was 11.3 ms. The prototype reserves D whenever requests are outstanding or waiting for its broker. It does not rely on a prediction of future queue or GPU state.

## Packed ordinary speculation with and without FIFO

Unmodified n-gram speculation on D used four speculative tokens, native prompt lookup, and the same 349,520 Target slots. The mixed-runner V2 P/V1 D attempt failed the NIXL compatibility hash check. With V1 on both workers, cache layout was physically packed and no extra draft layer groups were required. Acceptance at Fixed128 was 50.1% without FIFO and 50.4% with FIFO.

| Packed V1 n-gram, N128 | TTFT p95 s | E2E p95 s | TPOT p95 ms | Positive delivery gap p99 ms | Decode SLO | Joint goodput req/s | D-local |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K/16, QPS 1.85 | 3.365 | 3.453 | 8.945 | 15.748 | 128/128 | 1.787 | 0 |
| 16K/16, QPS 1.85, FIFO | 1.659 | 1.700 | 8.506 | 14.739 | 128/128 | 1.796 | 27 |
| 16K/16, QPS 2.60 | 16.186 | 16.286 | 9.066 | 15.910 | 128/128 | 0.404 | 0 |
| 16K/16, QPS 2.60, FIFO | 2.063 | 2.106 | 7.918 | 14.480 | 128/128 | 2.507 | 40 |
| 16K/128, QPS 1.85 | 3.388 | 3.732 | 5.931 | 15.826 | 128/128 | 1.775 | 0 |
| 16K/128, QPS 1.85, FIFO | 3.231 | 3.498 | 5.484 | 8.795 | 128/128 | 1.774 | 12 |
| Controlled Natural EOS, QPS 2.30 | 0.952 | 1.377 | 8.677 | 16.154 | 128/128 | 2.242 | 0 |
| Controlled Natural EOS, QPS 2.30, FIFO | 1.171 | 1.332 | 7.706 | 13.230 | 128/128 | 2.240 | 9 |

Fixed128 at 1.85 QPS exposed real complementarity between the two existing mechanisms. Long AR left about 0.9% of the central interval HTTP-request-free and AR FIFO deflected zero requests. Ordinary lookup speculation increased it to 20.3%, with 29 gaps at least 150 ms. FIFO plus lookup speculation then completed 12 deflections and 196,608 D-local original input tokens. E2E p95 was 15.3% lower than packed AR and 6.3% lower than packed n-gram alone. Goodput stayed effectively flat. One and two-engine placement and speculative verification change BF16 query shapes. Full output agreement against packed AR was 91/128 for n-gram alone and 96/128 for n-gram with FIFO, including 8/12 of the D-local requests in the latter. The result supplies a strong latency baseline on this trace. Quality noninferiority for this configuration is unverified.

At Fixed16 high load, n-gram plus FIFO was faster on E2E than packed AR FIFO, with a p99 delivery gap of 14.480 ms versus 6.206 ms. It passed the absolute reference and failed the relative stall guard. Fast ordinary decoding can release D for prefill in the long-output regime, while the same speculation policy has an isolation cost in the short-output regime.

The Fixed128 n-gram-only proxy gaps had p50 138 ms and p95 220 ms, with one gap of at least 500 ms. The elapsed time for D-local prefill is longer than most natural gaps. The full-stream FIFO can hold a subsequent handoff, so completed deflections measure the policy's net effect with waiting included. The optimistic first-block calendar placed 21 of 102 draft jobs using median GPU cost and 16 using p95 costs under this faster ordinary decoder. Those are OFFLINE_ORACLE placements. A first block saves only the speculative work it replaces and competes with the strong ready-made n-gram proposal.

Pretrained EAGLE3 also ran with physically packed V1 pages, 37 cache layer groups and 340,064 slots on each GPU. On the same Fixed128/QPS 1.85 trace, EAGLE3 plus FIFO completed 13 deflections and improved EAGLE3-only E2E p95 by 3.4%. Its 4.052 ms TPOT p95 and 7.948 ms positive-gap p99 give another actual decode-protected point. The n-gram combination had lower TTFT and E2E p95 at comparable goodput.

| Packed V1 EAGLE3, N128 | TTFT p95 s | E2E p95 s | TPOT p95 ms | Positive delivery gap p99 ms | Decode SLO | Joint goodput req/s | D-local |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K/16, QPS 2.60 | 18.150 | 18.208 | 6.322 | 12.917 | 128/128 | 0.377 | 0 |
| 16K/16, QPS 2.60, FIFO | 2.389 | 2.454 | 5.580 | 11.727 | 128/128 | 2.499 | 42 |
| 16K/128, QPS 1.85 | 4.098 | 4.502 | 4.237 | 10.765 | 128/128 | 1.771 | 0 |
| 16K/128, QPS 1.85, FIFO | 4.058 | 4.351 | 4.052 | 7.948 | 128/128 | 1.774 | 13 |

The packed Native, n-gram and EAGLE3 runs make the control crossover measurable. On both Fixed16 points, short-output FIFO with stock AR protects the stock chunk tail. At Fixed128, outright deflection on stock AR supplies no useful work, while speculation plus FIFO shortens E2E and lowers the decode tail compared with the corresponding speculation-only engine. The current early-draft hybrid is **NO_GO_INCREMENTAL**. The only two simultaneous mechanisms in its Fixed64 witness added a small increment with different placements and no goodput increase. A multi-block production switch and a candidate N512 qualification were NOT_RUN after this gate.

## APC-on repeat

Two separate packed-V1 1P/1D launches with APC enabled replayed the same 16K/64 N128 at QPS 1.85. Both arms primed the same requests and used the same sidecar residency and broker. P served 11.0% of queried local prefix tokens from its cache in FIFO and 10.2% in the adaptive arm. D served 10.9% in both.

| APC on | TTFT p95 s | E2E p95 s | TPOT p95 ms | Positive gap p99 ms | Decode SLO | Joint goodput req/s | D-local |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched FIFO | 3.950 | 4.359 | 6.679 | 7.467 | 127/128 | 1.761 | 6 |
| Adaptive FIFO plus early | 3.929 | 4.347 | 6.720 | 7.488 | 128/128 | 1.775 | 6 |

The adaptive run started six drafts and the original Target committed four accepted tokens. The E2E p95 increment was −0.28% and relative TPOT and chunk p99 stayed within the matched guard. Output agreed on 127/128 and placement on 120/128. This independently started cache-enabled replay again misses the 10–15% gate.

[TPOT Pareto](../disaggregated_hybrid_inference_discovery/figures/05_pd_online_pareto_tpot.png) · [Delivery-chunk Pareto](../disaggregated_hybrid_inference_discovery/figures/05_pd_online_pareto_chunk.png) · [Scenario ablation](../disaggregated_hybrid_inference_discovery/figures/11_policy_ablation.png)
