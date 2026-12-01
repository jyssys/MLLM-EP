# Same-drafter architecture crossover

## Registered primary comparison

EAGLE3 widths 1, 3 and 5 use the same Qwen3-8B BF16 target, draft checkpoint, 16K/128 frozen prompt and output contract, and 1.85 req/s Poisson schedule. The independent restarts use H200 GPU5–6, FA3, CUDA graphs, and 19,181 target pages on every worker. Both PD endpoints use packed NIXL. The listed round yield is the native accepted count plus one target token per verification, before any final-round truncation. The separate retirement counter measures exact committed tokens.

| Width | Path | Native round yield | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Agg DP2 phase-aware | 1.669 | 2.159 | 5.904 | 11.681 | 2.766 | 127/128 | 1.775 |
| 1 | Packed 1P1D | 1.664 | 4.112 | 4.259 | 10.049 | 4.552 | 128/128 | 1.772 |
| 3 | Agg DP2 phase-aware | 2.114 | 1.980 | 5.456 | 12.602 | 2.450 | 127/128 | 1.774 |
| 3 | Packed 1P1D | 2.095 | 4.141 | 4.227 | 10.828 | 4.546 | 128/128 | 1.771 |
| 5 | Agg DP2 phase-aware | 2.153 | 2.309 | 5.962 | 13.185 | 2.866 | 127/128 | 1.774 |
| 5 | Packed 1P1D | 2.135 | 4.227 | 4.486 | 13.262 | 4.687 | 128/128 | 1.770 |

Every width retained the faster aggregated E2E p95 and the lower packed-PD TPOT p95. Both paths met the absolute decode attainment gate in all six arms. The shorter E2E is a separate operating point from relative decode noninferiority. The paired E2E p95 differences below use contiguous-arrival bootstrap blocks.

| Width | Agg minus PD E2E p95 (s) | Paired 95% interval (s) | Full greedy sequences equal |
|---:|---:|---:|---:|
| 1 | -1.786 | [-2.137, -1.076] | 90/128 |
| 3 | -2.096 | [-2.441, -1.398] | 88/128 |
| 5 | -1.821 | [-2.202, -1.193] | 91/128 |

The same prompt IDs, input lengths, requested outputs, and relative scheduled arrival timestamps match in the paired ledgers. Complete-sequence differences remain subject to the existing BF16 batch-geometry sensitivity and a separate correctness check.

The same four-way arrival-block resampling measures how this architecture gap changes with speculation. AR gives an Agg-minus-PD difference of +2.258 s. EAGLE3 K3 changes the gap by −4.354 s, with a paired interval of [−4.996, −3.411] s. Increasing EAGLE3 K1 to K3 changes the gap by −0.309 s [−0.612, −0.042] s. At K5 it widens again by +0.275 s [+0.001, +0.483] s. K3's better service cost has a different effect on each architecture. K1 and K5 retain the same E2E ordering as K3 in this shape.

We also measured P K1 with D K3 and D K5 without changing the resolved target budget. Packed PD E2E p95 reached 4.509 s and 4.528 s, respectively, with both decode passes at 128/128. This improves the corresponding original PD E2E by 0.8% and 3.4% and preserves the architecture ordering.

## Expanded load and length screen

The independent N64 restarts change one shape or load at a time and use common arrivals in each architecture pair. This table shows `Agg − PD` E2E p95, in milliseconds, for the same EAGLE3 checkpoint and width. The 32K and high-load cells measure a finite cohort with queueing. They provide no continuous stability guarantee.

| Input and output | Offered req/s | K1 | K3 | K5 |
|---|---:|---:|---:|---:|
| 16K/128 | 0.925 | -250 | -273 | -331 |
| 16K/128 | 2.314 | -3,226 | -4,102 | -3,744 |
| 16K/256 | 1.850 | +3,007 | +1,342 | +2,094 |
| 32K/128 | 0.925 | -15,854 | -15,970 | -15,830 |
| 8K/128 | 2.300 | +125 | +60 | +97 |
| 8K/128 | 3.700 | +546 | -61 | +27 |

All listed pairs meet the 95% absolute decode gate. At the 8K, 3.70 req/s boundary the K1 interval is [+433, +743] ms and the K3 interval is [−259, +189] ms. K5's interval is [−244, +194] ms. The sign change in the point estimates motivates the independent 8K repeats and held-out requests. The longer output at 16K/256 changes the preferred architecture uniformly across widths. At 32K, producer queueing dominates the very large gap, and both architectures can miss the joint TTFT requirement despite passing the decode gate.

The two independent N128 repeats at 8K/128 and 3.70 req/s give K1 gaps of +672 and +668 ms, against K3 gaps of +63 and +86 ms. The change from K1 to K3 narrows the PD advantage by 609 and 582 ms. Its paired 95% intervals are [−794, −436] and [−815, −412] ms. The second 64 source IDs, served in new cohorts outside the N64 pilot, favor PD by 170 and 96 ms at K1 and favor Agg by 88 and 68 ms at K3. Both K3 intervals contain zero. The extra P K1/D K3 control leaves an Agg-minus-PD gap of +56 ms in N128 and −61 ms in those 64 requests. These results establish an effect on the size of the advantage. The K3 latency winner remains uncertain.

The ordinary fixed C512 aggregate controls attain 1.502 s (K1) and 1.319 s (K3) E2E p95 in the full 128-request cohort. Their respective 121/128 and 117/128 decode passes miss the absolute gate. On the second 64 source IDs both pass 64/64 and finish in 1.272 s and 1.114 s. This cap improves E2E in both held-out width settings with higher TPOT and delivery gaps. The apparent held-out architecture crossover is sensitive to the available aggregate controls.

At the two higher offers the full N128 cohorts show a latency-rank crossover between EAGLE3 widths while every tested path meets the absolute Decode SLO. The target cap is 8,192 for both architectures and the Agg mixed-prefill allowance is 128. Intervals use the same request identities at each width and arrival rate.

| Offered req/s | Width | Agg E2E p95 (s) | Packed PD E2E p95 (s) | Agg minus PD paired interval (s) | Agg / PD decode pass |
|---:|---:|---:|---:|---:|---:|
| 4.10 | 1 | 3.450 | 1.996 | [+1.167, +1.777] | 128 / 126 |
| 4.10 | 3 | 1.550 | 1.911 | [−0.540, −0.115] | 127 / 128 |
| 4.30 | 1 | 4.342 | 2.452 | [+1.534, +2.174] | 128 / 128 |
| 4.30 | 3 | 1.705 | 2.321 | [−0.906, −0.352] | 128 / 128 |

At K3, Agg's E2E advantage is 18.9% and 26.6% at the two offers. Its TPOT p95 is higher by approximately 24% and 23%, respectively. Relative decode protection therefore fails both K3 comparisons against PD despite absolute attainment. At 4.30, joint goodput is 4.134 req/s in Agg and 4.087 req/s in PD, an increase of 1.1%. At K1 the same architecture comparison favors PD by 0.316 req/s. The realized offers are 3.993 and 4.187 req/s. These findings justify independently replaying the crossover and evaluating strong fixed chunk caps and independent P K1/D K3.

## Crossover replication and fixed-chunk control

The independent restarts reproduce the crossover for phase-aware Agg. At 4.10 req/s we reuse the same trace in reversed arm order. At 4.30 we use the same 128 original request identities with an independent Poisson trace, seed 20261204. The seed was selected by the realized arrival range before model runs. The new realized rate is 4.169 req/s. All reported phase-aware and PD arms pass the absolute decode gate.

| Offered req/s | EAGLE3 width | Phase-aware Agg E2E p95 (s) | Packed PD (s) | Phase-aware minus PD paired interval (s) | Fixed C256 Agg (s) | C256 decode pass |
|---:|---:|---:|---:|---:|---:|---:|
| 4.10 | 1 | 3.463 | 1.987 | [+1.238, +1.825] | 1.806 | 128/128 |
| 4.10 | 3 | 1.536 | 1.899 | [−0.520, −0.106] | 1.499 | 128/128 |
| 4.30 | 1 | 3.590 | 2.274 | [+0.729, +1.686] | 1.919 | 128/128 |
| 4.30 | 3 | 1.926 | 2.171 | [−0.323, −0.033] | 1.772 | 128/128 |

The fixed C256 aggregate path has lower E2E point estimates than PD at both widths and offers. A strong conventional cap removes the absolute-SLO E2E ranking reversal from the best tested configuration choice. The C256 K1 TPOT p95 is 6.61–6.97 ms versus 3.94–3.98 ms in packed PD. The corresponding K3 comparison is 5.71–5.77 ms versus 3.42–3.55 ms. Thus neither aggregate policy's latency advantage proves relative decode protection. The EAGLE3 configuration changes the response of a fixed architecture pair and the outcome is policy-dependent.

All four fixed C512 comparisons miss the 95% gate with 114–121 of 128 requests passing. The tuned packed producer at K1 with D K3 produces 1.897 and 2.119 s E2E p95 at the two offers and passes for 127/128 and 128/128. This control does not change the static ranking against fixed C256.

## Natural variation within a checkpoint

An independent PD retirement trace ranks completed requests by verified output per round inside each source domain. The faster and slower groups contain 16 original requests per domain. Each 64-request group is repeated twice, with the prefix cache disabled. Each architecture uses the same original requests within a group. Both groups have the same 16K/128 contract, 128 scheduled arrivals, domain balance and Poisson offsets.

At 1.85 offered and 1.883 realized req/s, EAGLE3 K3's faster group reaches a native round yield of 2.406 in Agg and 2.435 in PD. The slower group reaches 1.874 and 1.840. Agg E2E p95 changes from 5.451 to 4.187 s with the faster group. PD changes from 8.922 to 8.934 s. All four arms pass the absolute decode requirement. The Agg-minus-PD E2E difference is −3.471 s [−3.987, −2.597] in the slower group and −4.747 s [−5.280, −3.558] in the faster group. Agg also leads in the lower-offer point estimates by 0.216 and 0.506 s, respectively. The slower, lower-offer interval includes zero. This is evidence of an asymmetric response at one fixed drafter width. The natural prompt grouping balances domain and length while retaining original content differences.

DFlash's native round yield moves from 2.005 to 2.846 in Agg and from 1.975 to 2.911 in PD, at the trained block size. Agg E2E p95 falls from 5.592 to 4.008 s and PD falls from 8.286 to 8.018 s. Both groups on both paths pass the absolute decode requirement. The E2E gap changes from −2.695 s [−3.090, −1.868] to −4.010 s [−4.692, −2.697]. At 0.925 offered req/s the point estimates still favor Agg for both groups. The lower-yield interval contains zero. The direction of the asymmetric response therefore agrees across the two drafters at the higher offered rate in this workload.

EAGLE3's separate saturated producer runs at 16K serve 1.894 and 1.899 req/s in the slower and faster groups, a 0.25% difference. Mean prefill times are 823.5 and 821.4 ms. The sharply different Agg E2E response accompanies similar isolated producer costs in this comparison.


## DFlash matched target budgets

The first DFlash PD epoch supplied an 8,192 configured decoder budget. The native reservation of 1,792 rows resolved to 6,400 on that endpoint. The original epoch remains a diagnostic budget sensitivity. The registered rerun sets both endpoints to 9,984 configured rows and verifies 8,192 resolved target rows, 19,181 target pages and packed transfer on the PD endpoints. Its paired DP2 restart has the same resolved budget. DFlash uses the pinned block-16 drafter and all 15 supported proposals throughout.

| Trace | Path | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---|---:|---:|---:|---:|---:|---:|
| long | dp | 1.946 | 5.744 | 13.121 | 2.432 | 128/128 | 1.789 |
| long | pd | 3.580 | 4.449 | 13.306 | 3.950 | 127/128 | 1.761 |
| long64 | dp | 1.342 | 5.738 | 14.571 | 1.567 | 128/128 | 1.794 |
| long64 | pd | 3.627 | 4.740 | 10.326 | 3.809 | 128/128 | 1.780 |
| short | dp | 0.738 | 3.425 | 13.603 | 1.449 | 128/128 | 5.596 |
| short | pd | 0.388 | 2.985 | 12.709 | 1.040 | 128/128 | 5.608 |

## Tuned short-input aggregated control

The frozen 4K/256 workload uses 5.912 offered req/s and N128. The aggregated C256 control is the prior best fixed-cap operating point. The paired PD control uses its independent 8,192-row cap. These are independently optimized architectures with the same drafter checkpoint and requested width.

| Decoder | Width | Architecture | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Joint goodput |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| ar | 0 | dp | 0.370 | 8.838 | 15.484 | 2.528 | 128/128 | 5.395 |
| ar | 0 | pd | 0.384 | 7.297 | 12.249 | 2.223 | 128/128 | 5.386 |
| dflash | 15 | dp | 0.502 | 3.698 | 14.712 | 1.232 | 128/128 | 5.599 |
| dflash | 15 | pd | 0.388 | 2.985 | 12.709 | 1.040 | 128/128 | 5.608 |
| eagle3 | 1 | dp | 0.346 | 5.221 | 14.696 | 1.568 | 128/128 | 5.534 |
| eagle3 | 1 | pd | 0.440 | 4.244 | 12.112 | 1.474 | 128/128 | 5.536 |
| eagle3 | 3 | dp | 0.376 | 4.102 | 14.810 | 1.326 | 128/128 | 5.582 |
| eagle3 | 3 | pd | 0.414 | 3.408 | 12.687 | 1.200 | 128/128 | 5.606 |
| eagle3 | 5 | dp | 0.636 | 5.240 | 18.217 | 1.719 | 128/128 | 5.560 |
| eagle3 | 5 | pd | 0.411 | 3.463 | 13.218 | 1.192 | 128/128 | 5.661 |
