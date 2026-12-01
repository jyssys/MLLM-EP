# Speculation and retiring pure-prefill work

## Asymmetric end-to-end response

The same 16K/128, 1.85 req/s N128 schedule ran with AR and with EAGLE3 width 3 on H200 GPU5–6. The phase-aware DP2 policy remained 8,192 target rows for pure steps and 128 prefill rows plus runnable decode rows in mixed steps. Packed 1P1D retained the same model and target capacity.

| Architecture | AR E2E p95 (s) | EAGLE3 E2E p95 (s) | Relative change | AR decode passes | EAGLE3 decode passes |
|---|---:|---:|---:|---:|---:|
| Phase-aware Agg DP2 | 6.344 | 2.450 | -61.4% | 128/128 | 127/128 |
| Packed PD 1P1D | 4.085 | 4.546 | +11.3% | 128/128 | 128/128 |

The architecture ranking changes when speculation is enabled. This controlled AR intervention changes the decode mechanism itself. The separate width and natural-yield comparisons test whether the ranking changes within the same drafter.

The parent study found more large pure-prefill rows after shortening AR output from 128 to 64. That intervention changed the requested output budget, and the parent SD scheduler traces exceeded the 5% observer threshold. The current retirement counter holds the output contract fixed, measures original prompt rows and emitted verification tokens, and checks the same service without the counter on either side. [Parent phase-aware intervention](https://github.com/jyssys/MLLM-EP/blob/651532fda0c6519ff316b8ad17fe3f7e03d07117/poc_flashvep/reports/chunked_prefill_sd_interference_discovery.md)

## Stage-specific online response

The online engine counters separate pending time, scheduled prefill and decode. Reported means are pooled across requests within each relevant role. Mean phase times are independent measurements of each stage. The client-visible tail comparisons use the actual timestamped streams.

| Decode configuration | Agg queue mean (ms) | Agg prefill phase mean (ms) | Agg decode phase mean (ms) | PD P queue mean (ms) | PD P prefill phase mean (ms) | PD D decode phase mean (ms) |
|---|---:|---:|---:|---:|---:|---:|
| AR | 2410.8 | 1068.8 | 1057.6 | 812.8 | 751.0 | 766.9 |
| EAGLE3 K1 | 202.4 | 828.8 | 597.3 | 1482.2 | 793.1 | 468.3 |
| EAGLE3 K3 | 134.3 | 792.5 | 498.5 | 1477.8 | 792.8 | 416.1 |
| EAGLE3 K5 | 212.9 | 855.1 | 535.4 | 1576.8 | 796.4 | 442.1 |

EAGLE3 width 3 roughly halved the mean decode phase on both architectures. The aggregated queue fell sharply. On PD the producer queue grew and the producer prefill phase increased slightly. This reflects the two architectures responding differently to the same change of decoder. Width 5 increased the native round yield over width 3 and completed the decode phase more slowly in both architectures.



## Qualified retirement counters at the same output contract

The observer counts original prompt positions in native retired scheduler steps and counts the actual client-bound tokens from verified rounds. It validates equality of engine and client output totals. A pure step contains prompt work only. A large pure step retires more than 128 prompt rows. Span timings use the host clock from first schedule to the last pure retirement. They include scheduler and execution latency.

| Decoder | Verified tokens per round | Prompt rows in large pure steps | Mixed steps | Observer max shift | Evidence |
|---|---:|---:|---:|---:|---|
| ar K0 | — | 16.65% | 6,824 | 2.80% | TRACE_ANALYSIS |
| eagle3 K1 | 1.673 | 67.00% | 2,703 | 4.61% | TRACE_ANALYSIS |
| eagle3 K3 | 2.078 | 73.28% | 2,189 | 4.19% | TRACE_ANALYSIS |
| eagle3 K5 | 2.145 | 74.37% | 2,099 | 2.53% | TRACE_ANALYSIS |
| dflash K15 | 2.328 | 78.10% | 1,794 | 3.53% | TRACE_ANALYSIS |

All five DP2 captures use the same first 64 scheduled requests with 16K input, 128 output, 1.85 req/s, and APC off. Changing EAGLE3 from width 1 to 3 increased actual committed tokens per verification from 1.673 to 2.078 and increased large pure prefill share by 6.28 percentage points. The number of mixed steps fell by 19.0%. Enabling DFlash also produced a larger share of pure prefill than AR. These effects hold under the observer guard on the measured scheduler. The wider EAGLE3 width 5 still incurred higher mean decode service time than width 3 in the independent clean N128 runs. Committed tokens per round and time per committed token are separate costs.

The width intervention changes proposal work and verification geometry as well as decode duration. The retirement counters quantify the change in pure execution under a fixed workload and chunking policy. The P-only and D-only probes help attribute the indirect service effect.

Across the two replicas, large pure steps increase from 73 in AR to 113, 124 and 120 for EAGLE3 K1, K3 and K5, and 118 for DFlash. Median pure spans rise from about 18 ms on each AR worker to 386–398 ms on EAGLE3 K3. On those K3 replicas the engine inter-commit p99 is 11.02–11.65 ms. Packed PD K3 records 11.44 ms in its separate N128 bracket. Client delivery gaps and scheduler retirement gaps use different observation points. The PD K5 scheduler probe shifts one guard metric by 6.23% and is diagnostic. Its clean online runs remain separate evidence.


## Independent phase cost

The P-only probe processes 40 original prompts at a saturated offer. The one-token output is the producer probe. The D-only probe stages original KV with the native producer, then completes a fixed-output burst through packed NIXL. The first rate includes handoff. The post-first rate uses the observed first-to-last delivery span and the number of additional delivered tokens. These are finite physical service observations.

| Decoder | P-only 4K req/s | P-only 8K req/s | P-only 16K req/s | D 16K/128 B4 all-in tokens/s | D B4 post-first tokens/s | D B4 decode pass |
|---|---:|---:|---:|---:|---:|---:|
| ar K0 | 9.782 | 4.532 | 1.974 | 468.75 | 564.08 | 4/4 |
| eagle3 K1 | 9.439 | 4.370 | 1.906 | 581.64 | 783.83 | 4/4 |
| eagle3 K3 | 9.395 | 4.356 | 1.903 | 596.81 | 793.91 | 4/4 |
| eagle3 K5 | 9.375 | 4.346 | 1.901 | 569.37 | 723.44 | 4/4 |
| dflash K15 | 9.543 | 4.433 | 1.937 | 539.65 | 740.91 | 4/4 |

At 16K, width-3 EAGLE3 increased the four-request post-first decode rate by 40.7% over AR. The independent P-only reference fell by 3.6%. At 1.85 offered req/s the P reference lies close to the offered arrival rate. Standalone D service gains can coexist with a longer producer queue in a fixed PD split. Higher burst sizes can have higher physical token throughput and miss the per-request stall SLO.

The independent DFlash context-only producer follow-up keeps the actual 8,192-row target budget and measures 9.582, 4.446 and 1.941 req/s at 4K, 8K and 16K respectively. The scope uses native producer state preparation with query execution omitted through the verified context-only contract. The improvements over the earlier P-only reference are 0.2–0.4%. The calibrated models use the context-only control.

## Queueing at the 8K crossover

At 4.30 offered req/s, the native accepted-plus-target yield moves from 1.756 to 2.526 on Agg and from 1.741 to 2.521 on packed PD. In the same 128-request controls, the first aggregate replica's mean queue time drops from 1,929 to 203 ms as K1 changes to K3. Its mean prefill phase drops from 507 to 468 ms and decode from 565 to 418 ms. The PD producer's mean queue stays near 656 ms and its prefill time near 433 ms. The PD decoder's mean decode phase nonetheless improves from 449 to 338 ms. At 4.10 req/s the same direction appears, with mean Agg R0 queue time falling from 1,429 to 160 ms while the PD producer moves from 264 to 268 ms. The clean engine means identify where the architecture response differs. These stage means and the separate retirement counters describe different observation points.

## Pure prefill at fixed width

For DFlash K15 DP2, the four controlled 16K/128 blocks measure the relation below with a 3.56% maximum observer shift. The counts use original prompt positions and actual verifier retirements. Higher-yield blocks have fewer active client decode requests and a greater large-pure row share. Each block carries the actual arrival variation and the preceding work in the same trace.

| 60-second block | Committed tokens per verification | Mean active decode count | Prompt rows retired in large pure steps | Draft scope mean (ms) | Verifier-containing target scope mean (ms) |
|---|---:|---:|---:|---:|---:|
| 0–60 | 2.023 | 1.002 | 68.2% | 1.368 | 7.040 |
| 60–120 | 2.795 | 0.790 | 78.5% | 1.346 | 6.885 |
| 120–180 | 1.975 | 0.920 | 72.6% | 1.332 | 6.644 |
| 180–240 | 2.756 | 0.563 | 86.6% | 1.335 | 6.267 |

In the ordered N704 ShareGPT replay, EAGLE3 K3 and DFlash K15 DP2 retire 10.52% and 20.00% of prompt rows in large pure steps over the arrival horizon. Both observers pass the 5% guard. The proportions are workload-dependent and include short original prompts and natural EOS. The matched controlled EAGLE3 8K/128 profile shows a similar direction in the large-pure percentages with an over-threshold observer shift. Its clean E2E and queueing results carry the clean run's evidence level. [Fixed-width shifts and observer outcomes](sd_fixed_k_temporal_motivation.md)
