# Bounded completion before further prefill

The admission control asks whether removing the small mixed prompt work near the end of a decoder can release a large prefill window soon enough to cover the cost of deferred prompt rows. The intervention runs with a fixed target, drafter, proposal width, and aggregate worker placement.

The control uses a causal output-budget bound. It acts once on an already-generating singleton with up to 16 tokens left in its configured budget and ready prompt work. It requests a zero prompt budget for up to three native scheduler decisions during a 24 ms interval, then resumes its normal phase rule. In natural serving, the true remaining output length and EOS are unknown. The control has no early-rejection or output-termination modification. Candidate evidence requires inspecting actual executed rows and all original offers.

The comparison retains the existing phase-128 baseline, a phase-64 reference known to protect stall latency on DFlash, and a profiled deadline policy where a cost surface is available. The deadline policy uses the native measured mixed cost table and the oldest active decoder's previous commit. It admits the largest calibrated chunk fitting the available interval, reserves 4 ms for delivery and limits continuous zero-prefill scheduling to 150 ms. It follows the SLOWeave principle on this speculative runtime. Its calibrated context coverage and fallback behavior need reporting with the outcome. [Deadline and method definitions](sd_phase_straggler_poc_spec.md#comparators-and-promotion)

Measure the native decode completion for the matched request, visible deferral for the affected prefill, and subsequent pure work. An earlier decoder finish can leave more prompt work unfinished. The physical paired replay charges that work. The online comparison measures TTFT and E2E from the same scheduled arrivals, the final all-offered decode and joint attainments, and actual client gaps. [Physical opportunity definition](sd_lost_prefill_opportunity.md)

## Trace screen at the fixed causal threshold

On the untouched phase-128 baseline, count the first cap-bound singleton step with at most 16 output-budget tokens left. Count up to its first three eligible decisions within 24 ms. Record naturally occurring completion within 24 ms and the original prompt rows at those decisions. This screen accounts for how often the proposed intervention can act. Its scheduled time is the original overlap, before any physical saving or delayed-work charge.

| DP2, QPS 1.85, N128 | Eligible requests | Completed within 24 ms | Originally scheduled prompt rows | Recorded worker occupancy in the screened steps |
|---|---:|---:|---:|---:|
| AR 16K/128 | 120 | 0 | 46,080 | 3.250 s |
| DFlash K15 16K/128 | 72 | 14 | 24,576 | 1.954 s |
| DFlash K15 16K/512 output-only control | 32 | 14 | 9,472 | 0.852 s |

The long DFlash control has the highest overall low-active cap occupancy of the three. Its bounded completion trigger can address much less of that time. This separates the prevalence of the phase state from the coverage of the proposed intervention. The counts come from guarded baselines and do not estimate the intervention's realized TTFT or E2E gain.

## Native fixed-budget bounds

The three clean references use DFlash K15, 2 H200, the same 16K prefixes and arrival offsets, and the same corrected 8,192-row native target budget. Phase 64 and 256 change only the mixed prompt limit. Stock leaves the scheduler's native aggregate budget active. All 128 offers complete per row. These are `MEASURED_ONLINE`.

| Output / policy | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 / phase 64 | 2.255 | 4.904 | 13.986 | 2.676 | 128 / 128 | 228.90 | 1.788 |
| 128 / phase 256 | 1.973 | 8.406 | 18.709 | 2.687 | 109 / 109 | 228.93 | 1.523 |
| 128 / stock | 1.205 | 16.285 | 287.870 | 2.753 | 72 / 72 | 228.93 | 1.006 |
| 512 / phase 64 | 26.125 | 5.060 | 11.540 | 27.346 | 127 / 21 | 667.65 | 0.214 |
| 512 / phase 256 | 4.497 | 8.746 | 27.207 | 8.002 | 25 / 25 | 895.16 | 0.341 |
| 512 / stock | 1.337 | 11.836 | 286.865 | 6.727 | 25 / 25 | 904.02 | 0.345 |

At fixed 512, phase 256 gains substantial prompt throughput relative to phase 128 and loses absolute Decode protection. Its pooled positive-gap p99 is below 34 ms. The per-request maximum still crosses the gate on most offers. Faster TTFT and better tokens/s therefore leave little additional SLO goodput at this operating point. The adaptive reference tests whether geometry and observed decode slack can support a better trade-off. [Clean phase-128 reference](sd_phase_straggler_online_evaluation.md#matched-native-operating-points)

## Profiled deadline admission and routing together

The 4 ms reserve reference uses the prior same-state physical cost surface for each decoder to choose native mixed caps. It implements the published deadline-aware principle in the pinned runtime. The controller can fall back to 128 rows when the live contexts or decoder count exceed the profiled bands. The joint DFlash reference additionally gives the existing remaining-service router actual stream progress.

| Decoder / output / policy | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Joint goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| AR / 128 / deadline | 2.697 | 14.599 | 23.621 | 4.502 | 49 / 49 | 0.683 |
| EAGLE3 K3 / 128 / deadline | 1.926 | 8.280 | 18.617 | 2.662 | 96 / 96 | 1.341 |
| DFlash K15 / 128 / deadline | 1.997 | 8.707 | 18.667 | 2.667 | 107 / 107 | 1.495 |
| DFlash K15 / 128 / deadline and service time | 2.203 | 8.551 | 18.608 | 2.889 | 107 / 107 | 1.495 |
| DFlash K15 / 512 / deadline | 6.037 | 7.780 | 22.246 | 8.761 | 50 / 41 | 0.543 |
| DFlash K15 / 512 / deadline and service time | 5.699 | 7.652 | 22.861 | 8.470 | 61 / 45 | 0.596 |

In the guarded DFlash 512 observer, the controller chooses a mixed budget of 128, 256 and 512 on 2,716, 6,280 and 5 measured decisions, respectively. The actual corresponding prompt work is 347,920, 1,607,408 and 2,560 rows. At 128 output, it chooses 256 on 3,226 and 512 on 26 measured decisions. Both DFlash traces pass the observer guard at 4.66% and 1.68%. The EAGLE3 trace passes at 2.26%. AR's state measurements shift by 5.48% and remain diagnostic. All table entries are clean `MEASURED_ONLINE`. The joint existing control exceeds the fixed-cap future-layout replay's 0.473 req/s and passes the decode gate on 61/128.

The conservative 16 ms reserve uses the same deadline predictor and keeps the registered client stall limit at 34 ms. The separate DP4 controls combine both reserve values with the existing domain-calibrated service-time router on the exact fixed-512 mix used in placement. Each row completes 128 requests.

| Deployment / offered QPS / output / reserve | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Output tok/s | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| DP2 / 1.85 / 128 / 16 ms | 1.930 | 8.193 | 18.505 | 2.642 | 109 / 109 | 229.0 | 1.523 |
| DP2 / 1.85 / 512 / 16 ms | 10.411 | 6.448 | 18.882 | 12.403 | 80 / 17 | 802.8 | 0.208 |
| DP4 + service / 2.019 / 512 / 4 ms | 0.685 | 5.298 | 23.184 | 3.200 | 76 / 76 | 1,072.6 | 1.244 |
| DP4 + service / 2.019 / 512 / 16 ms | 0.795 | 5.188 | 15.429 | 3.130 | 118 / 118 | 1,072.8 | 1.932 |
| DP4 + service / 3.20 / 512 / 4 ms | 1.195 | 6.173 | 25.549 | 3.920 | 64 / 64 | 1,648.3 | 1.610 |
| DP4 + service / 3.20 / 512 / 16 ms | 1.145 | 5.782 | 17.306 | 4.008 | 118 / 118 | 1,647.5 | 2.966 |

The reserve increases decode attainment in these tested profiles. At DP2 output 512 it slows prompt delivery enough to reduce joint goodput. Both DP4 conservative runs still miss the 95% decode gate. The best observed packed PD splits for the same offers supply the qualified comparison. The collector clocks show one way downstream delays can use up the reserved margin. [Packed controls](sd_phase_straggler_online_evaluation.md#four-h200-dflash-placement-controls), [Matched output clocks](sd_output_delivery_attribution.md#deadline-and-routing-pressure)

## Bounded-drain intervention

In the clean DFlash 512 trial, bounded drain changes TTFT p95 from 12.962 to 12.541 s, E2E from 14.940 to 14.452 s, TPOT from 6.064 to 5.893 ms, and positive gap p99 from 15.091 to 15.408 ms. Decode passes decrease from 124 to 122 and joint passes from 29 to 26. Joint goodput decreases from 0.344 to 0.311 req/s. With 128 output, E2E increases from 2.642 to 2.724 s and both arms pass every offer. The observed changes fall short of the promotion thresholds, with reduced joint service at the pressure point.

The guarded 512 trace issues 80 zero-budget requests for an aggregate 0.747 worker-seconds of exclusive occupancy. Seventy-eight execute actual decode-only steps with zero prompt rows. The other two contain 32 prompt rows total and zero decode rows. The pinned scheduler can skip an asynchronously completed output budget while adopting prompt work when its prefill queue is capacity-bound. Requested zero budgets and actual decode-only execution are reported separately. Thirty-one distinct decoders and 31 prompt heads appear in the executed intervention. Their matched observed differences have median −25.5 ms decode residence and −12.8 ms head TTFT. The respective p95 differences are +133.0 and +995.0 ms. These selected subsets reflect the queue state that activated each intervention. The paired clean full cohort gives the serving outcome.

The DFlash 128 bracket shows 193 actual decode-only decisions from 195 requested and 32 prompt rows in the other two decisions. Its 10.49% observer drift makes the state and selected-request effects diagnostic. The clean serving rows independently complete all offers. [Native cost of moving prompt rows](sd_lost_prefill_opportunity.md#physical-counterfactual)

On the exact 16K/128 trace, EAGLE3's bounded control moves E2E p95 from 2.666 to 2.586 s and preserves 127/128 decode and joint passes. Its guarded trace issues and executes 234 decode-only steps, with selected medians of −6.54 ms decode residence and +8.57 ms head TTFT. DFlash and EAGLE3 full token agreement with their respective native clean anchors is 107/128 at output 128 and 78/128 for DFlash at output 512. The corresponding within-control repeats agree in 111/128, 111/128 and 71/128. The A/A and candidate comparisons both show substantial output sensitivity.

AR has a larger generic response. On the same 16K/128 offers, bounded drain moves E2E p95 from 6.548 to 4.423 s (−32.4%, paired 95% interval −2.862 to −1.728 s), TTFT from 5.479 to 3.317 s, and joint passes from 102 to 127. Its pooled positive-gap p99 rises from 10.880 to 13.425 ms (+23.4%), and decode passes move from 128 to 127. The state trace passes its 5% guard, executes 192 decode-only steps, and raises the large pure share from 7.76% to 35.08%. The selected decoders' median residence increases 28.66 ms and the selected ready heads' TTFT decreases 2.249 s. The changed queue and overlap pattern affect different requests over many subsequent iterations. This guard-passing result gives a generic negative control for SD specificity. Its strict decode tail and exact output comparison remain open issues for any reuse as a method.

An independent restart of bounded AR reproduces the queue effect with a qualified 4.79% observer shift. It performs 201 actual decode-only decisions with zero prompt rows and gives 34.62% large pure prompt work. The clean repeated process has 4.367–4.370 s E2E p95 and 125–128 joint passes across the brackets. The other same-trace native controls use 16K/128, H200 DP2, QPS 1.85 and 128 completed offers.

| AR policy / clean bracket | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode / joint passes | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|
| Phase 64 | 9.168 | 7.249 | 11.531 | 9.931 | 128 / 40 | 0.505 |
| Phase 256 | 2.740 | 14.597 | 24.663 | 4.559 | 41 / 41 | 0.571 |
| Profiled deadline, 16 ms reserve | 5.465 | 8.574 | 12.865 | 6.530 | 126 / 106 | 1.426 |
| Independent bounded, first clean | 3.257 | 8.791 | 13.684 | 4.370 | 125 / 125 | 1.740 |
| Independent bounded, later clean | 3.253 | 8.814 | 13.565 | 4.367 | 128 / 128 | 1.782 |
| Packed AR 1P1D | 3.313 | 5.987 | 15.578 | 4.069 | 128 / 128 | 1.773 |

The larger phase chunk and tight deadline have poor client stall attainment even at lower E2E p95. The independent bounded effect improves AR over phase 128. Its best observed joint goodput is within 1% of packed AR, with higher E2E and TPOT. Relative gap protection against phase 128 still fails. This confines the replicated AR benefit to a weaker aggregate baseline and to this controlled queue. [Packed and aggregate serving endpoints](sd_phase_straggler_online_evaluation.md#exact-packed-pd-service-controls)
