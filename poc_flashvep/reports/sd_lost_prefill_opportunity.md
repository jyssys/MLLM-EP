# Prefill opportunity and recoverable cost

## Overlap with the actual request wait

For each completed request, the reduction intersects its worker submission-to-first-commit interval with exclusive scheduler intervals that contain one or two live decoders, leave prompt work queued and reach the configured mixed cap. Where head-of-line identity was captured, it also measures the restricted time with that specific request at the head. The broad intersection includes time the request spends behind other prefills. Both are descriptive quantities from the unchanged queue.

| Guarded DP1 replay | Median share of TTFT overlapping saturated one/two-decoder steps | Same share among the highest-TTFT decile |
|---|---:|---:|
| AR 16K/128, QPS 0.925 | 98.03% | 98.22% |
| EAGLE3 K3 16K/128, QPS 0.925 | 54.49% | 66.75% |
| DFlash K15 document/512, QPS 0.85 | 21.47% | 14.26% |
| EAGLE3 K3 document/512, QPS 0.85 | 41.88% | 15.16% |
| DFlash K15 natural WildChat, QPS 0.50 | 51.84% | 41.92% |

On the DFlash document trace, 48 of 64 offered requests have some directly identified head-of-line exposure. Median direct head exposure among the highest-TTFT decile is 1.98% of TTFT. Their total overlap is larger because requests also wait behind prefills. On natural WildChat, all offers pass the joint SLO, even though some submissions overlap the restricted regime. Queue context and the amount of work that must still execute determine the opportunity. [Trial identities and scheduler counts](sd_phase_straggler_discovery.md)

## Physical counterfactual

The matched native replay holds the prefill cursor and the active decoders' committed prefix and proposals fixed. The three branches run normal mixed work, decode alone with the prompt still pending, and pure prefill with the decoder released. Every branch recreates original target and drafter state through native execution. Measured step time includes output materialization and next-proposal generation when present. Compare the difference between small mixed and decode-only with the cost of processing the deferred prompt rows in a later pure chunk. The pure 8,064/8,192 comparison measures the 128-row margin directly, alongside the average per-128 cost of a full pure chunk. Report paired shape-dependent differences before projecting workload gains. [Physical reproduction](../sd_phase_straggler_discovery/README.md#reproducing-the-phase-straggler-study)

The DFlash pilot uses Qwen3-8B BF16 on one H200, a 16K resident decoder and a real prefill request at a 4,096-row cursor. Fully matched native wall-time medians are 8.706 ms for decode alone, 10.852 ms with 128 prompt rows, and 26.634 ms with 512 prompt rows. Pure prefill takes 250.584 ms for 8,064 and 255.409 ms for 8,192 rows. The two paired repetitions preserve the decoder's starting prefix and proposal IDs and produce the same decoded tokens in the decode-only and mixed shapes.

Skipping the 128 rows saves 2.095–2.198 ms in the current iteration. Paying for those rows at the measured average rate of the larger pure chunk costs 3.958–4.023 ms. The net per-step cost of deferral at this shape is 1.761–1.929 ms. The direct pure marginal comparison has the same sign in both pilot pairs. The scope guard's maximum shift is 3.12%. Target and next-draft medians move from 5.866 and 1.332 ms to 7.996 and 1.423 ms when adding 128 prompt rows. The target contribution dominates the incremental cost in this measured pilot. Full shape repeats and native online admission determine the remaining scope of the result.

### Full DFlash wall-time comparison

These are medians of four matched native pairs per context and decoder count. Positive net time favors moving 128 prompt rows to a later pure chunk.

| Decoder context / batch | Added time of mixed 128 | Direct pure 128-row margin | Net time against direct margin | Net time against pure average |
|---|---:|---:|---:|---:|
| 16K / 1 | 2.224 ms | 4.007 ms | −1.844 ms | −1.804 ms |
| 16K / 2 | 3.363 ms | 6.779 ms | −3.425 ms | −0.667 ms |
| 32K / 1 | 2.819 ms | 2.379 ms | +0.298 ms | −1.152 ms |
| 32K / 2 | 2.506 ms | 4.461 ms | −1.955 ms | −1.454 ms |

All starting decoder prefixes and proposals match within their respective physical pairs. At 16K batch one, two scoped shapes exceed the 5% overhead guard, so their CUDA event results remain `DIAGNOSTIC`. The comparison above uses clean wall time. The smallest positive direct-margin signal is confined to 32K batch one and changes sign under the measured average pure processing cost. Decoder completion and prompt waiting still need the paired online test.

### EAGLE3 wall-time comparison

Across the same four shapes, EAGLE3 charges 2.179–2.949 ms to add 128 mixed prompt rows. The measured average cost of those rows in the larger pure chunk is 4.002–4.100 ms. Paired net time against the average is negative in all four shapes, ranging from −1.912 to −1.151 ms. The direct 8,064/8,192 margin is close to zero at 32K batch one, creating a positive point estimate of 2.799 ms under that comparator only. The earlier digest difference at that shape is from a capture without canonical request order. A repeat from the same native prefixes matches the per-decoder ordered continuation in all three decoder-only/mixed pairs. The mixed-cost savings after deferring all work remain limited in the tested configurations.

### AR control and deadline slack

Native AR charges 2.074–3.104 ms to add the same mixed work across the four registered shapes. The observed all-in average pure cost per 128 rows is 3.883–3.948 ms. All 16 native decode-only/mixed pairs have equal ordered AR continuation digests. As in the speculative modes, deferral loses time at all four shapes when charged the average pure cost. The direct marginal comparator gives one small positive case at 32K batch two, with +0.924 ms paired median. These narrow marginal effects motivate measuring whole-queue performance before assigning a benefit.

The same-state DFlash data show room for a conventional mixed-chunk control. At 16K batch one, 128, 256 and 512 mixed prompt rows take 10.96, 15.60 and 27.49 ms in the native whole-step medians. The 512-row cost rises to 34.70 ms at 32K batch two. A scheduler that chooses a chunk from measured shape and deadline can use the differences across operating points. The 34 ms service gate still applies to the actual client-observed gaps. [Admission reference](sd_completion_aware_admission.md)

### Sampled online GPU scopes

An independent 16K/128, QPS 1.85, N128 DP2 DFlash replay samples one iteration in 64 and device counters without the HTTP queue poll. The observer qualifies at 2.22%. The two replicas provide 25/32 linked target measurements for one-decoder steps and 32/21 for one decoder mixed with 128 prompt rows. Per-replica median target CUDA time rises from 5.544/5.524 to 8.311/7.383 ms. Median next-draft time rises from 1.277/1.265 to 1.373/1.360 ms. The incremental work appears chiefly in the target scope at this shape. Three 8,192-row pure forwards are sampled, with target CUDA time 204.7–269.0 ms. The earlier stride-32 device-and-scope run exceeds the guard at 11.62% and is retained as `DIAGNOSTIC`.

Across the two observed devices, cohort-weighted SM activity is 62.22–68.57%, tensor activity 35.43–40.40%, and DRAM bandwidth activity 28.52–30.64%. These NVML GPM values cover the cohort window. Per-phase schedule-to-retire shares come from a separate host ledger. Exact per-state GPU active fractions and recoverable kernel time remain unmeasured. [Guarded phase definition](sd_phase_straggler_poc_spec.md#phase-state-and-opportunity)
