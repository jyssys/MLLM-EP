# Online Pareto and same-SLO comparisons

## First full matched cohorts

All arms below use the same Qwen3-8B BF16 checkpoint, two H200 GPUs, 19,181 target KV pages per worker, identical frozen prompt rows, and vLLM 0.26.0 with FA3. The aggregated caps came from the N64 sweep. The disaggregated DFlash reference has an effective 8,192-row P cap and independently fixed D settings. Context-only P retains the original context KV. The measurements include all queueing and transfer for each served request.

The 16K/128 trace realized 1.801 req/s and the 4K/256 trace realized 5.757 req/s. The registered offered rates were 1.85 and 5.912 req/s. Reported values are MEASURED_ONLINE. Sources are the completed `matched-*` and `reference-*` receipts in the [raw archive](../chunked_prefill_sd_coexecution/results/raw.manifest.json).


### 16K input and 128 output

| Mode | Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Aggregator C128 | AR | 4.793 | 8.238 | 10.756 | 5.830 | 128/128 | 1.733 |
| Aggregator C128 | EAGLE3 | 7.171 | 5.426 | 11.401 | 7.621 | 128/128 | 0.665 |
| Aggregator C128 | DFlash | 10.582 | 5.699 | 10.827 | 11.036 | 128/128 | 0.369 |
| PD | AR | 3.274 | 6.007 | 15.450 | 4.026 | 127/128 | 1.758 |
| PD | EAGLE3 | 4.153 | 4.267 | 12.491 | 4.534 | 127/128 | 1.759 |
| PD context-only P | DFlash | 3.588 | 4.429 | 12.616 | 3.934 | 128/128 | 1.776 |
| PD | DFlash | 3.645 | 4.551 | 12.842 | 4.036 | 128/128 | 1.774 |

### 4K input and 256 output

| Mode | Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Aggregator C256 | AR | 0.387 | 8.707 | 15.598 | 2.504 | 128/128 | 5.395 |
| Aggregator C256 | EAGLE3 | 0.371 | 4.116 | 14.978 | 1.324 | 128/128 | 5.581 |
| Aggregator C256 | DFlash | 0.517 | 3.835 | 15.442 | 1.234 | 128/128 | 5.595 |
| PD | AR | 0.381 | 7.281 | 12.637 | 2.221 | 128/128 | 5.385 |
| PD | EAGLE3 | 0.444 | 3.380 | 12.598 | 1.188 | 128/128 | 5.609 |
| PD context-only P | DFlash | 0.389 | 2.954 | 12.736 | 1.043 | 128/128 | 5.614 |
| PD | DFlash | 0.399 | 3.020 | 12.895 | 1.064 | 128/128 | 5.610 |

On 4K/256, all three C256 aggregated arms passed the absolute decode SLO for 128/128 requests. EAGLE3 and DFlash reduced E2E p95 by 47.1% and 50.7% versus the identical-cap AR arm. Their joint goodput was within 0.6% of the strongest new PD reference. Relative to context-only PD DFlash, aggregated EAGLE3 delivered a 4.8% lower TTFT with a 17.6% higher p99 positive gap and a 26.9% higher E2E p95. Aggregated DFlash had a higher TTFT, gap, and E2E p95 in this cell. Both SD arms failed relative decode noninferiority against that PD reference.

On 16K/128, the tight C128 settings protected decode in the first full cohorts. Speculation pushed the TTFT out of the joint SLO for many requests. The goodput fell from 1.733 req/s for AR to 0.665 for EAGLE3 and 0.369 for DFlash. Context-only PD DFlash maintained 128/128 and 1.776 req/s. This is the primary small-chunk cost reversal to explain.

## Independent offered-load ladder

The fixed-cap ladder isolates offered load within each length pair. The long DP2 arms all used C128. At 0.925 req/s, EAGLE3 and DFlash cut E2E p95 from 2.882 s for AR to 2.469 and 2.548 s, with 128/128 decode passes across all three arms. The same fixed settings produced 5.918 s for AR, 7.667 s for EAGLE3 and 11.074 s for DFlash at 1.85 req/s. At 2.60 req/s, E2E p95 exceeded 20 s in all three arms, with joint goodput below 0.34 req/s. Decode attainment remained high as the prefill queue accumulated. The last-versus-first arrival-quartile median TTFT increase at 2.60 was 16.11 s for AR and 22.08 s for DFlash. Passing the decode SLO in that finite high-load cell only qualifies decode during the run.

The short DP2 ladder used C256. All three arms passed 128/128 at every tested offered rate from 2.956 to 8.868 req/s. At the upper point, E2E p95 was 3.387, 1.752 and 1.959 s for AR, EAGLE3 and DFlash, with positive gap p99 of 18.0, 16.8 and 17.0 ms. Joint goodput was 7.720, 8.159 and 8.087 req/s. This cell shows better completion latency and a modest finite-cohort goodput increase under the same deadline. More offered load is needed to determine the boundary of that operating region.

The stock PD ladder with corrected DFlash target capacity passed 128/128 at the highest tested short rate. With the same realized 8.635 req/s, its DFlash arm achieved 1.469 s E2E p95, 13.655 ms positive gap p99 and 8.197 req/s joint goodput. The long PD ladder passed 128/128 for all decoders at 2.60 offered req/s. Last-versus-first median TTFT increased by 13.46 to 15.38 s. The long-rate endpoint thus includes both measurements of decode isolation and evidence of prefill overload.

## Current native fixed-cap controls

vLLM 0.34.0 Model Runner V2 resolved the target cap independently of its drafter workspace. These are the lowest-E2E ordinary fixed-cap aggregated cells that passed the decode gate in each workload. Model, GPUs, request traces and 19,181 target pages per device are the same as in the earlier cohorts.

| Input/output | Decoder | Target cap | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16K/128 | AR | 128 | 4.585 | 8.140 | 11.373 | 5.614 | 128/128 | 1.754 |
| 16K/128 | EAGLE3 | 256 | 2.373 | 7.721 | 18.386 | 3.056 | 124/128 | 1.728 |
| 16K/128 | DFlash | 256 | 2.284 | 8.074 | 17.623 | 2.793 | 125/128 | 1.741 |
| 4K/256 | AR | 256 | 0.388 | 9.165 | 18.156 | 2.620 | 128/128 | 5.382 |
| 4K/256 | EAGLE3 | 256 | 0.415 | 4.161 | 16.963 | 1.327 | 128/128 | 5.594 |
| 4K/256 | DFlash | 256 | 0.510 | 3.843 | 17.030 | 1.300 | 128/128 | 5.591 |

At 16K/128, the C256 AR arm passed for 117/128 and missed the 95% attainment gate. The C256 native EAGLE3 and DFlash arms met it. The change in feasible target caps helped close the aggregated E2E gap in this released runtime. It coincided with a higher positive-gap p99 than the C128 AR control and lower joint goodput. Native EAGLE3 adaptive verification at C256 returned 123/128 decode passes and a 3.055 s E2E p95. At C8192 the current AR arm still recorded 265.71 ms positive gap p99 in the long workload.

### PD layout and transport controls

The v0.34.0 connector required a NIXL upgrade. NIXL 1.5.2 supplied the native CUDA 13 path. The new physical cache layout alias `HND` resolved to layer-major `LBHNC`. A second EAGLE3 cohort explicitly used `BLHNC`. The worker recorded the block-major allocation on both devices. The current GQA connector still registered layer pages individually. Its whole packed-row registration branch requires an MLA region. The equivalent GQA transfer stayed efficient in the v0.26.0 reference. [NIXL 1.5.2 distribution](https://pypi.org/project/nixl/1.5.2/), [vLLM connector source](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py)

| EAGLE3 PD, 16K/128 | GiB per transfer | Mean descriptors | Mean transfer (ms) | Positive gap p99 (ms) | Decode pass |
|---|---:|---:|---:|---:|---:|
| v0.26.0 packed | 2.312 | 783.0 | 15.43 | 12.491 | 127/128 |
| v0.34.0 layer-major | 2.312 | 28,687.4 | 117.31 | 26.96 | 65/128 |
| v0.34.0 block-major | 2.312 | 37,888.0 | 155.34 | 133.18 | 48/128 |

Transfer telemetry excludes warmup and covers 128 transfers in each row. The two v0.34.0 PD configurations are runtime controls. The v0.26.0 packed configuration remains the qualified PD comparator for this model. A win over the current connector regression alone would overstate aggregated co-execution.

## Phase-aware prefill cap

The phase-aware control allows 8,192 target rows when no decoder is live. With live decode and prefill work, it sets the target budget to 128 plus the estimated runnable decode rows, bounded by 8,192. Active decode is scheduled first. The generic policy applies unchanged to all three decoders. These are the matching v0.34.0 DP2 cohorts at 16K/128, 1.85 offered req/s, N128.

| Decoder | Native adaptive verification | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR | — | 4.967 | 8.321 | 11.614 | 6.011 | 128/128 | 1.680 |
| EAGLE3 | Off | 1.935 | 5.668 | 16.477 | 2.474 | 128/128 | 1.789 |
| EAGLE3 | On | 1.930 | 5.723 | 16.069 | 2.517 | 126/128 | 1.759 |
| DFlash | Off | 1.979 | 5.784 | 16.396 | 2.514 | 127/128 | 1.775 |
| DFlash | On | 2.009 | 5.645 | 16.781 | 2.491 | 128/128 | 1.788 |

Using the existing phase-aware policy with EAGLE3 reduced E2E p95 by 19.0% relative to fixed-cap C256 EAGLE3 in the same runtime. DFlash with native adaptive verification was 10.8% faster than the passing ordinary C256 DFlash control. Compared with the strongest qualified packed PD DFlash result in this workload, EAGLE3 achieved 46.1% lower TTFT p95 and 37.1% lower E2E p95. Its TPOT p95 and positive gap p99 were 28.0% and 30.6% higher. All 128 requests passed the absolute decode SLO. The measured joint goodput increase was under 1%. The short workload retained a lower E2E p95 with tuned fixed C256 than with this particular phase-aware cap.

### Independent v0.26.0 restarts

The same phase-aware EAGLE3 operating point was repeated in three independent v0.26.0 processes at the same 16K/128 and 1.85 offered req/s. This runtime preserves the original scheduler and permits a direct comparison against its packed PD DFlash reference.

| Run | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---:|---:|---:|---:|---:|---:|
| Agg EAGLE3 phase-aware 1 | 1.938 | 5.571 | 12.853 | 2.449 | 127/128 | 1.775 |
| Agg EAGLE3 phase-aware 2 | 2.041 | 5.553 | 13.175 | 2.553 | 127/128 | 1.775 |
| Agg EAGLE3 phase-aware 3 | 2.015 | 5.483 | 12.471 | 2.469 | 127/128 | 1.775 |
| PD DFlash packed with context-only P | 3.588 | 4.429 | 12.616 | 3.934 | 128/128 | 1.776 |

The repeated E2E p95 reduction was 35.1–37.7%. Positive gap p99 stayed within a 5% increase of the packed reference in these three repeats. TPOT p95 was 23.8–25.8% higher. The three EAGLE3 cohorts each had one client gap above 34 ms. Their failing request gaps reached 37.35–38.94 ms while their TPOT remained under 33 ms.

The long N512 trace realized 1.737 req/s for all four arms under the 1.85 req/s offered contract. It uses the same 128 prompt identities four times with APC disabled and a new Poisson sequence.

| 16K/128 N512 arm | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---:|---:|---:|---:|---:|---:|
| Agg EAGLE3 phase-aware | 2.166 | 5.834 | 13.358 | 2.691 | 507/512 | 1.718 |
| Agg C256 DFlash with context-only query skip | 2.390 | 8.063 | 17.635 | 3.086 | 493/512 | 1.669 |
| Agg C256 native DFlash | 2.508 | 8.209 | 17.693 | 3.244 | 495/512 | 1.676 |
| Packed PD DFlash with context-only P | 3.778 | 4.463 | 13.123 | 4.186 | 509/512 | 1.720 |

The EAGLE3 arm reduced E2E p95 by 35.7% and TTFT p95 by 42.7% versus packed PD DFlash. TPOT p95 increased by 30.7%, exceeding the relative decode protection margin. The positive gap p99 increase was 1.8%. The EAGLE3 arm completed all requests and the packed PD arm completed 511. A server disconnect counts against the packed PD denominator. Joint goodput was nearly equal. For the 511 jointly completed requests, the paired median E2E change was −0.587 s and the paired mean bootstrap interval was −0.946 to −0.625 s.

At C256, context-only DFlash query skipping lowered E2E p95 by 4.9% in N512 and increased it by 4.8% in the associated N128 restart. Both C256 controls passed 120/128 in that shorter cohort, below the absolute decode requirement. The much larger C128 effect was measured under its own cap and workload.

### Persistence on 4K/256

The fixed-C256 DP2 arms repeated the short E2E gain in three N128 restarts. All 128 requests in all three restarts passed the absolute decode SLO for AR, EAGLE3 and DFlash. E2E p95 ranges were 2.504–2.520 s, 1.318–1.330 s, and 1.228–1.256 s, respectively. Context-only packed PD DFlash ranged from 1.043 to 1.059 s with 124–128 decode passes.

The N512 trace preserves the same workload and budgets, with a distinct Poisson trace over four repetitions of the 128 prompt identities and APC disabled. Offered load was 5.912 req/s and realized load was 5.552 req/s. All four arms completed 512/512 and passed the absolute decode SLO for every request.

| N512 arm | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Joint goodput |
|---|---:|---:|---:|---:|---:|
| Agg C256 AR | 0.397 | 8.785 | 15.178 | 2.521 | 5.468 |
| Agg C256 EAGLE3 | 0.401 | 3.988 | 14.613 | 1.288 | 5.516 |
| Agg C256 DFlash | 0.483 | 3.630 | 14.949 | 1.263 | 5.517 |
| Packed PD DFlash with context-only P | 0.499 | 2.966 | 12.754 | 1.107 | 5.520 |

E2E p95 dropped 48.9% with EAGLE3 and 49.9% with DFlash against the matched aggregated AR. The packed PD arm led the E2E, TPOT, stall and goodput measures in this N512 cell. The aggregation results give a separate TTFT advantage at this output size and offered rate.
