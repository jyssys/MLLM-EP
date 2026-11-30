# PD–SD phenomenon discovery

The primary measurements use the same two H200s, Qwen3-8B BF16, 19,181 Target KV pages per worker, APC off and 128 scheduled requests per cell. Each cell counts all submitted requests for SLO attainment. Latency percentiles describe completed requests. Identical request IDs, prompts and unit Poisson arrivals are verified across the output-only controls.

## Long context and 128 output tokens

The original 16K/128 workload at 1.85 QPS reproduces the Decode gain and E2E loss for both EAGLE3 and DFlash in PD. All six cells completed 128 requests. Evidence is `MEASURED_ONLINE`.

| Arm | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode SLO | Joint goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| Agg AR | 1.180 | 26.548 | 266.876 | 4.162 | 45/128 | 0.627 |
| Agg EAGLE3 | 1.118 | 15.530 | 291.816 | 2.600 | 66/128 | 0.922 |
| Agg DFlash | 1.300 | 17.928 | 219.823 | 3.371 | 67/128 | 0.936 |
| PD AR | 3.311 | 5.988 | 16.521 | 4.064 | 128/128 | 1.772 |
| PD EAGLE3 | 4.169 | 4.243 | 11.362 | 4.543 | 128/128 | 1.771 |
| PD DFlash | 4.162 | 4.492 | 13.099 | 4.563 | 126/128 | 1.743 |

PD with AR lowers TPOT p95 by 77.4% and positive gap p99 by 93.8% relative to Agg AR in this cell. EAGLE3 lowers TPOT p95 by 41.5% in Agg and 29.1% in PD. DFlash lowers it by 32.5% in Agg and 25.0% in PD. Agg EAGLE3 and DFlash reduce E2E p95 by 37.5% and 19.0%, while PD EAGLE3 and DFlash increase it by 11.8% and 12.3%. PD retains much higher absolute Decode attainment. PD EAGLE3 and DFlash move joint goodput by −0.1% and −1.6% from PD AR.

## Output-only and shorter-context controls

At the same 16K and 1.85 QPS, changing the output cap from 128 to 16 removes the PD Decode gain for both drafters. The three PD arms attain 128/128 absolute Decode SLO in the Fixed16 trace. TPOT p95 rises from 4.805 to 6.147 ms with EAGLE3 and to 6.052 ms with DFlash. Positive gap p99 rises from 6.236 to 12.565 and 11.581 ms. Both Agg arms also lose their E2E gain at Fixed16.

At 4K/Fixed256 and 5.912 QPS, PD E2E p95 falls from 2.230 to 1.197 s with EAGLE3 and to 1.040 s with DFlash. The corresponding Agg speculative values are 1.410 and 1.259 s. Within PD, TPOT p95 falls from 7.282 to 3.326 and 2.935 ms. Positive gap p99 changes from 12.710 to 12.567 and 12.903 ms. Both PD speculative arms complete all 128 requests under the absolute Decode SLO. Joint goodput is 5.604 and 5.609 req/s. This is a complementary acceleration cell for serving latency and attainment. Task quality is qualified separately.

Agg EAGLE3 at 16K/128 illustrates a stall trade-off within the same underlying model. TPOT p95 improves from 26.548 to 15.530 ms and all-token ITL p99 falls from 263.136 to 201.124 ms. The positive delivery-chunk gap p99 instead rises from 266.876 to 291.816 ms. Aggregated 4K/256 shows an even wider measurement separation, where the 13.334-ms all-token p99 and 96.973-ms positive gap p99 refer to the same speculative run.

## Six matched Dense comparisons

Relative changes below compare each SD arm to PD AR on the same trace. Positive latency changes indicate an increase. The E2E retention column also conditions on the matched Agg arm.

| Input / Output | Offered QPS | Drafter | TTFT p95 | TPOT p95 | Positive gap p99 | E2E p95 | E2E retention |
|---|---:|---|---:|---:|---:|---:|---:|
| 16K/128 | 1.850 | EAGLE3 | +25.9% | −29.1% | −31.2% | +11.8% | 0.559 |
| 16K/128 | 1.850 | DFlash | +25.7% | −25.0% | −20.7% | +12.3% | 0.721 |
| 16K/16 | 1.850 | EAGLE3 | +24.6% | +27.9% | +101.5% | +24.8% | 0.814 |
| 16K/16 | 1.850 | DFlash | +22.2% | +25.9% | +85.7% | +22.2% | 0.836 |
| 16K/16 | 2.600 | EAGLE3 | +13.5% | +46.6% | +107.1% | +13.5% | 0.829 |
| 16K/16 | 2.600 | DFlash | +13.9% | +47.8% | +92.5% | +13.8% | 0.807 |
| 4K/128 | 5.912 | EAGLE3 | +8.7% | −52.0% | +0.9% | −34.8% | 0.867 |
| 4K/128 | 5.912 | DFlash | +15.1% | −55.5% | +5.7% | −39.7% | 0.864 |
| 4K/128 | 8.868 | EAGLE3 | +21.9% | −53.3% | −4.1% | −23.2% | 0.715 |
| 4K/128 | 8.868 | DFlash | +26.6% | −56.0% | +0.3% | −26.3% | 0.692 |
| 4K/256 | 5.912 | EAGLE3 | +7.9% | −54.3% | −1.1% | −46.3% | 0.953 |
| 4K/256 | 5.912 | DFlash | +7.2% | −59.7% | +1.5% | −53.3% | 0.979 |

## Original tasks with EOS enabled

All six cells completed each original Natural cohort. LongBench includes document QA and summarization with an 8.5-token overall median and a long generation tail. The separate GovReport cohort exercises naturally long output at about 512–544 median emitted tokens. GSM8K and HumanEval use independent domains and preserve the official questions and function prefixes. Published accuracy is evaluated separately from latency.

| Workload | Offered QPS | N | Median input tokens | PD AR / EAGLE3 / DFlash E2E p95 (s) | EAGLE3 / DFlash E2E retention | PD AR / EAGLE3 / DFlash Decode pass |
|---|---:|---:|---:|---|---|---|
| LongBench mixture | 1.1 | 64 | 10,889 | 3.315 / 2.508 / 2.413 | 0.912 / 0.972 | 64 / 62 / 62 |
| GovReport | 1.1 | 32 | 9,318 | 7.781 / 4.807 / 5.237 | 1.047 / 0.975 | 12 / 30 / 23 |
| GSM8K | 4.0 | 64 | 82 | 2.428 / 1.147 / 0.563 | 0.979 / 1.024 | 64 / 64 / 64 |
| HumanEval | 4.0 | 32 | 149 | 1.016 / 0.355 / 0.267 | 1.892 / 1.001 | 32 / 32 / 32 |

Every Natural E2E retention interval includes 1. The studies therefore establish E2E acceleration in these observed Natural cohorts and retain uncertainty about amplification or loss relative to Aggregated SD. In GSM8K, the PD DFlash TPOT p95 improves 70.5%, while its positive gap p99 increases 43.8% from 6.48 to 9.32 ms. The paired absolute Decode SLO remains 64/64. HumanEval gives a single EAGLE3 TTFT improvement from 102.78 to 99.17 ms while both speculative arms increase the positive gap.

## Qwen3-30B-A3B on the same two H200s

All 24 MoE cells complete 128/128 requests. Each worker uses a 48-GiB physical cache budget and native kernel and cache-group selection. The practical byte budget gives 524,288/513,584/476,686 effective tokens per worker for AR/EAGLE3/DFlash. DFlash uses its checkpoint's native block eight and a sliding-window draft cache. [Cache layout audit](pd_sd_runtime_support_audit.md)

| Workload | Decoder | Agg E2E p95 (s) | PD TTFT p95 (s) | PD TPOT p95 (ms) | PD E2E p95 (s) | PD Decode pass | E2E retention |
|---|---|---:|---:|---:|---:|---:|---:|
| 16K/128, 1.85 QPS | AR | 2.560 | 1.655 | 5.151 | 2.303 | 128/128 | — |
| 16K/128, 1.85 QPS | EAGLE3 | 3.675 | 1.784 | 10.546 | 3.101 | 120/128 | 1.067 |
| 16K/128, 1.85 QPS | DFlash | 2.674 | 1.876 | 6.835 | 2.587 | 70/128 | 0.930 |
| 16K/128, 2.3414 QPS | AR | 3.734 | 2.776 | 5.210 | 3.431 | 128/128 | — |
| 16K/128, 2.3414 QPS | EAGLE3 | 4.942 | 3.213 | 10.818 | 4.518 | 128/128 | 1.005 |
| 16K/128, 2.3414 QPS | DFlash | 3.311 | 3.355 | 7.011 | 4.071 | 22/128 | 0.747 |
| 4K/256, 6.0 QPS | AR | 4.200 | 0.349 | 14.762 | 4.070 | 128/128 | — |
| 4K/256, 6.0 QPS | EAGLE3 | 2.745 | 0.559 | 13.880 | 3.865 | 97/128 | 0.688 |
| 4K/256, 6.0 QPS | DFlash | 3.061 | 0.437 | 11.873 | 3.427 | 97/128 | 0.866 |

EAGLE3 accepts about 2.3–2.4% of scheduled long-context proposals in both placements and roughly doubles PD TPOT p95. E2E rises in both placements. The DFlash near-capacity E2E retention interval is [0.619, 0.834]. DFlash reduces Agg E2E p95 by 11.3% and increases PD E2E p95 by 18.6%. Here PD also loses TPOT and stalls. Its PD P queue rises from 687 to 1,037 ms mean and its native D-side NIXL transfer from 18.8 to 42.8 ms mean per completion. The loss in E2E acceleration therefore recurs across models in tested conditions, with different observed Decode and Handoff contributors.

At 4K/128 and 6.0 QPS, all PD EAGLE3 requests meet the Decode SLO and E2E p95 falls 29.4%. DFlash E2E p95 falls 17.5%, with 120/128 Decode attainment. At 4K/256, both drafters lose some of their Agg acceleration in PD and each passes 97/128 absolute Decode SLO. Joint goodput falls from 5.200 to 4.138 or 4.106 req/s despite the E2E speedup. The Qwen3-8B 4K/256 attainment therefore has narrower scope than the E2E benefit alone.

The independent MoE calibration selects EAGLE3 K1. It improves over K3 on the paired N128 16K/128 replays. At 1.85 QPS, Agg E2E p95 is 3.214 s and PD E2E p95 is 2.615 s, with 127/128 Decode passes on PD. At 2.3414 QPS, Agg E2E p95 is 4.180 s and PD E2E p95 is 3.932 s, with 128/128 Decode passes on PD. Relative to AR, both configurations still lose E2E speed at their tested 16K rates. PD TPOT p95 is 6.958 and 7.186 ms, compared with AR's 5.151 and 5.210 ms. K1 makes the size of the penalty smaller and retains the long-context conclusion for this learned head. [Selection calibration](pd_sd_stage_capacity_calibration.md#qwen3-30b-a3b-stage-calibration)

## Input, output and load boundaries on Qwen3-8B

All 48 additional controlled grid cells complete N128. The table reports each drafter's PD E2E p95 change against the matched AR and the corresponding E2E retention relative to Agg. All comparisons use the same realized arrival trace within their row.

| Input / output | Offered QPS | PD EAGLE3 E2E change | PD DFlash E2E change | Retention EAGLE3 / DFlash |
|---|---:|---:|---:|---|
| 1K/128 | 1.85 | −38.5% | −39.4% | 0.869 / 0.838 |
| 4K/128 | 1.85 | −34.9% | −42.9% | 0.970 / 0.943 |
| 8K/128 | 1.85 | −29.6% | −28.0% | 0.908 / 0.889 |
| 16K/128 | 0.80 | −12.9% | −12.0% | 1.011 / 1.007 |
| 16K/128 | 1.85 | +11.8% | +12.3% | 0.559 / 0.721 |
| 16K/128 | 2.60 | +10.1% | +11.4% | 0.667 / 0.687 |
| 16K/64 | 1.85 | +24.1% | +23.6% | 0.722 / 0.730 |
| 32K/128 | 0.80 | +26.9% | +25.9% | 0.660 / 0.714 |
| 4K/512 | 5.912 | −59.8% | −61.8% | 1.033 / 0.936 |

At 16K/128 the loss emerges as load increases, with near-capacity loss at 1.85 QPS and an overloaded stress point at 2.60 QPS. The 0.80-QPS control retains E2E speedup for both drafters. It also raises TTFT p95 by 5.1% and 10.6%. The 4K/512 EAGLE3 point estimate exceeds 1, with paired interval [0.977, 1.097]. The lower-load 16K estimates also include 1. These cells establish favorable composition and leave amplification uncertain.

## Prefix reuse and practical tuning

The matched 16K/128 hotset has 64 occurrences of 12 distinct source prompts at 1.85 offered QPS. With APC enabled, measured P hits account for 87.4% of input tokens. PD E2E p95 is 1.965/1.535/1.514 s for AR/EAGLE3/DFlash and the two SD changes are −21.9% and −22.9%. With APC disabled on the same trace, E2E p95 is 3.592/3.609/3.735 s. With low effective reuse on the standard replay (about 8.5% P hits), the stock APC-on PD E2E gain again disappears. The hotset shows that sufficient cache reuse can move the serving pipeline into the beneficial regime. It retains absolute Decode outcomes of 59/59/61 of 64, respectively, and the retention intervals include 1.

The practical comparison fixes the same two physical devices and allows 0.90 memory fraction. Independent 24-request calibration over batch-token settings 4,096/8,192/16,384 selects 4,096 for Agg AR, 16,384 for Agg EAGLE3 and DFlash, and 8,192 for every PD mode. Actual practical cache capacity is 675,568–798,592 tokens per worker. At 16K/128 the tuned Agg E2E p95 is 4.128/2.827/3.428 s, while tuned PD is 4.072/4.561/4.530 s. Retention is 0.611 [0.474, 0.785] and 0.747 [0.552, 0.935]. At 4K/256 tuned PD E2E p95 is 2.211/1.211/1.046 s with 128/128 absolute Decode SLO for all three. The two core Dense directions survive this practical tuning. The separate 60%-of-finite-capacity screen realizes 5.53–5.76 QPS for PD and 7.89–8.66 QPS for Agg. These rates serve as per-arm capacity-relative controls.

## N512 and realized overload

The new Poisson trace replays four occurrences of each of the 128 input rows with APC off. Its 1.85 offered QPS realizes 1.936 QPS, near the standalone AR P reference and above the two learned-SD finite P references. Every arm submits all 512 requests. Stock DFlash PD has one P HTTP disconnect before its response. The other five native cells complete all requests. Latency percentiles use completed streams and SLO denominators retain the failure.

| 16K/Fixed128 | Agg E2E p95 (s) | PD TTFT p95 (s) | PD TPOT p95 (ms) | PD E2E p95 (s) | PD Decode pass | PD joint goodput |
|---|---:|---:|---:|---:|---:|---:|
| AR | 5.907 | 10.091 | 6.020 | 10.851 | 510/512 | 0.977 |
| EAGLE3 | 5.006 | 16.380 | 4.280 | 16.728 | 511/512 | 0.611 |
| DFlash | 4.879 | 17.435 | 4.480 | 17.782 | 510/512 | 0.603 |

The finite high-pressure trace reproduces both drafters' TPOT gain and E2E loss. E2E p95 rises 54.2% and 63.9% in PD, while both Agg drafters improve it. EAGLE3 E2E retention is 0.550 [0.488, 0.619]. The completed-stream DFlash retention is 0.504 and lacks the complete-cohort paired interval. Median TTFT in the last arrival quartile is 5.19×/8.72×/9.00× the first arrival quartile for PD AR/EAGLE3/DFlash. This preserves the direction of the N128 finding and demonstrates queue growth in this realization. [Frozen trace and measurement contract](pd_sd_composability_poc_spec.md)

## FlashInfer Target backend control

All six arms complete N64 on the same 16K/128 and 1.85-QPS prefix of the primary trace. The learned modes use their supported FA3 drafter path with a FlashInfer Target. This changes runtime behavior beyond the Target attention kernels.

| Decoder | Agg E2E p95 (s) | PD E2E p95 (s) | PD TPOT p95 (ms) | PD positive gap p99 (ms) | PD Decode pass | PD mean NIXL duration (ms) |
|---|---:|---:|---:|---:|---:|---:|
| AR | 4.601 | 4.752 | 6.462 | 16.186 | 64/64 | 15.95 |
| EAGLE3 | 4.578 | 5.851 | 10.972 | 142.143 | 4/64 | 120.20 |
| DFlash | 5.571 | 5.887 | 12.524 | 157.522 | 4/64 | 141.00 |

All three preserve 19,181 Target blocks. AR obtains full/partial CUDA graph mode and a uniform packed transfer. EAGLE3 and DFlash obtain piecewise graphs and no uniform packed connector tensor. The observed transfer and graph changes accompany a larger Decode penalty under this supported configuration. `RUNTIME_SPECIFIC_LIMITATION` applies to the installed mixed-backend execution path. This comparison leaves the isolated FlashInfer attention-kernel effect unresolved.

## Independent SGLang and SMG factorial

The same Qwen3-8B Target, H200 pair, prompt and arrival files run through SGLang 0.5.23 and SMG 1.15.0. Target capacity remains 306,896 tokens per worker and radix reuse is disabled. The released DFlash checkpoint is identical to the vLLM one. EAGLE3 uses the compatible DCore checkpoint. All twelve cells complete 128/128. The aggregate modes use the same SMG HTTP endpoint as PD. [Runtime and versions](pd_sd_runtime_support_audit.md)

| Workload | Decoder | Agg E2E p95 (s) | PD TTFT p95 (s) | PD TPOT p95 (ms) | PD positive gap p99 (ms) | PD E2E p95 (s) | PD Decode SLO |
|---|---|---:|---:|---:|---:|---:|---:|
| 16K/128, 1.85 QPS | AR | 4.528 | 3.686 | 6.186 | 12.087 | 4.465 | 128/128 |
| 16K/128, 1.85 QPS | EAGLE3 | 2.734 | 4.730 | 3.123 | 15.278 | 4.999 | 128/128 |
| 16K/128, 1.85 QPS | DFlash | 4.353 | 4.053 | 4.702 | 14.842 | 4.453 | 128/128 |
| 4K/256, 5.912 QPS | AR | 2.949 | 0.376 | 9.989 | 12.893 | 2.851 | 105/128 |
| 4K/256, 5.912 QPS | EAGLE3 | 2.377 | 0.454 | 3.233 | 13.238 | 1.155 | 128/128 |
| 4K/256, 5.912 QPS | DFlash | 1.632 | 0.351 | 3.142 | 14.274 | 1.061 | 128/128 |

At 16K/128, EAGLE3's TPOT p95 improves 49.5%. Its PD E2E p95 rises 12.0% while Agg improves 39.6%. Retention is 0.539 [0.422, 0.767]. Its PD positive gap p99 rises 26.4% and joint goodput falls from 1.772 to 1.714 req/s. DFlash shows nearly unchanged PD E2E p95 with retention 0.964 [0.736, 1.193] and an actual TPOT gain of 24.0%. This second runtime reproduces the EAGLE3 interaction at the same request trace and shows a different DFlash outcome with the same trained DFlash checkpoint.

At 4K/256, both SD modes amplify their Aggregated E2E advantage, with retention 1.990 [1.457, 2.232] for EAGLE3 and 1.487 [1.026, 1.815] for DFlash. PD joint goodput improves from 4.386 to 5.596 and 5.616 req/s. DFlash also improves TTFT p95 from 375.88 to 350.80 ms while the observed positive gap rises 10.7%. This is an N128 TTFT gain with a measured stall trade-off. The alternate runtime has one restart per arm.
