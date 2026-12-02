# When one decoder limits prefill

## A matched 16K/128 control

Qwen3-8B BF16 runs on one H200 with the same 64 fixed-length prompts, arrival offsets, 0.925 offered req/s and identical phase-aware target budgets. The scheduler observes real unscheduled prompt rows remaining in the runnable and waiting queues. The observer separates a decoder that has already emitted output from a request that has just crossed its prefill cursor.

| Decode arm | One decoder and saturated mixed limit as share of worker wall | Same share with emitted output | Prompt rows in pure steps above 128 | TTFT p95 | Joint SLO passes |
|---|---:|---:|---:|---:|---:|
| AR | 80.24% | 79.73% | 11.85% | 8.997 s | 28/64 |
| EAGLE3 K3 | 39.30% | 38.72% | 65.70% | 4.046 s | 60/64 |
| DFlash K15 | 35.91% | 35.36% | 69.72% | 3.864 s | 63/64 |

All three rows use `TRACE_ANALYSIS` in matched replay. The largest latency changes between each observer and the mean of its two clean brackets are 0.45% for AR, 0.61% for EAGLE3 and 2.39% for DFlash. Decode SLO attainment is 64/64, 62/64 and 64/64, with all requests completing. The EAGLE3 arm emits 2.101 tokens per full verification round, before terminal, padded or truncated rounds. The initial DFlash capture records 35.69% singleton saturation but shifts the positive-gap p99 by 6.26%. The reported DFlash row uses an independent restart with a simpler recorder. Both raw captures are preserved.

The singleton state and its cap saturation exist with ordinary AR. Both speculative decoders shorten the residence and change which prompt chunks can be scheduled. The share of prompt rows served by larger pure iterations rises by 53.85 percentage points with EAGLE3 and 57.87 with DFlash. Their positive-gap p99 also rises from AR's 10.82 ms to 13.52 and 14.40 ms. This demonstrates a serving interaction under the existing policy. The percentage of time spent in that state does not determine the time recoverable through rescheduling.

## Output length and natural traffic controls

At fixed output 512, two independent document and repository-issue cohorts use nearly matched input-length distributions. AR spends about 66% of worker wall time in iterations with at least three active decoders and ready prompt work in both cohorts. Singleton cap saturation is about 4%. The same decoder can therefore exhibit very different bottlenecks under a different occupancy regime. The AR comparison at 512 does not show a material state difference between the two content groups.

On the matched low-yield document cohort, the guarded EAGLE3 replay moves much more worker time into the one- and two-decoder cap-bound states. Their combined share is 31.87%, compared with 9.34% for AR. The overall TTFT p95 drops from 7.181 to 6.436 s. Both pass decode SLO on all 64 offers, while the joint passes move from 48 to 50. In the 128-output control, EAGLE3 decreases singleton pressure. The difference in direction motivates checking exact output-only and multicard replays. Pure prefill opportunity and absolute TTFT remain separate endpoints.

The same fixed512 document cohort with DFlash averages 1.945 emitted tokens per full round across requests, close to EAGLE3 at 1.948. Mean engine decode residence is 2.883 s for DFlash and 2.500 s for EAGLE3. DFlash has 24.85% combined singleton and pair cap-bound occupancy and 36/64 joint passes. These are realized residence and output metrics. They motivate separately measuring the target and drafter time on the same resident states. The high-yield DFlash observer changes the positive-gap tail beyond the 5% guard and remains `DIAGNOSTIC`.

The first original-order WildChat slice has natural EOS and 0.50 offered req/s. All three native arms complete 64/64 with joint SLO. In AR, about 64% of worker wall time is recorded inside scheduler intervals without unscheduled ready prefill. Active generation in this state contributes zero waiting-prefill opportunity.

| Decode arm | One/two-decoder saturated share | Prompt rows in pure chunks ≥4,096 | TTFT p95 | E2E p95 |
|---|---:|---:|---:|---:|
| AR | 8.39% | 12.00% | 1.040 s | 8.460 s |
| EAGLE3 K3 | 12.71% | 30.72% | 1.137 s | 4.638 s |
| DFlash K15 | 12.05% | 38.79% | 1.242 s | 4.287 s |

These natural replicas pass the observer guard with maximum shifts of 2.00%, 1.41% and 1.69%. On this low-load trace, greater pure prefill work coexists with higher TTFT p95 and faster completion. This limits treating pure prompt rows as a direct serving objective. [State definitions and guard](sd_phase_straggler_poc_spec.md)

## Multicard link to the capped state

At QPS 1.85 on two H200s, the N128 fixed 16K/128 DFlash replay records 24.41% singleton cap-bound occupancy. The observer shift is 3.92%. Pure steps with at least 4,096 rows process 75.44% of all scheduled prompt rows. All 128 offered requests pass both SLOs. This establishes recurring queue-specific restriction at two GPUs under a configuration with full joint SLO attainment.

The output-only control keeps all 128 original prompt IDs, 16K input lengths, arrival offsets, offered QPS, target and DFlash K15. Raising the fixed output limit from 128 to 512 increases singleton and pair cap-bound occupancy to 47.57% and 36.80% of total worker wall time. Pure chunks of at least 4,096 rows then account for 15.58% of prompt rows. TTFT p95 rises from 1.976 to 13.323 s. Decode SLO stays at 128/128 and joint SLO falls from 128/128 to 30/128. The longer-output observer's maximum shift is 1.45%. This finite load point isolates the output-length effect from drafter, prompt and input differences. It identifies a pressure region for comparing native chunking and completion-aware controls.

The AR output-only control moves one- and two-decoder cap-bound occupancy from 86.04% to 5.27%. Iterations with at least three resident decoders and ready prompt work occupy 86.28% of worker wall at output 512, compared with 1.46% in DFlash. EAGLE3 K3 moves one- and two-decoder cap-bound occupancy from 27.43% to 85.70%, and its pure ≥4,096 share falls from 71.76% to 4.58%. All six observations pass the guard. The fixed-width speculative path strongly changes which active-count regime receives the waiting prefills. Long output can hold the prompt limit through many parallel decoders in AR or persist through one or two decoders with speculation.

### Fixed-width yield contrast on two GPUs

The 512-output document and conversation traces are selected by independent calibration and matched by input length, with input medians around 9.6K. Both use QPS 1.15, N128, DFlash K15 and physical DP2. An independent matched-pool P-only calibration reports 34,878 tokens/s for documents and 34,768 for conversations. The traffic domains differ, and the measured prefill rates are close in that calibration. [Matched pools and stage experiment](sd_architecture_capacity_boundary.md)

| Prior yield group | Mean full-round tokens per request | Mean engine decode residence | Singleton/pair cap-bound share | Prompt rows in pure chunks ≥4,096 | TTFT p95 | E2E p95 |
|---|---:|---:|---:|---:|---:|---:|
| Low, documents | 2.033 | 2.131 s | 12.82% / 10.36% | 32.15% | 1.531 s | 4.377 s |
| High, conversations | 2.581 | 1.827 s | 12.64% / 8.15% | 39.65% | 1.604 s | 4.262 s |

The higher-yield group has 26.95% more tokens per full round and 14.27% shorter mean engine decode residence. The saturated small-batch condition changes by 2.39 percentage points, and pure prefill rows increase by 7.50 points. E2E p95 improves 2.63%, while TTFT p95 increases by 73 ms. All 256 offers pass both SLOs. The guard shifts are 1.47% and 0.91%. The association between the first eight full rounds of each request and the remaining engine time is −0.124 for documents and −0.196 for conversations. Those early yields provide a weak individual ordering signal in these two fixed-output cohorts.

### Four-worker original-order replay

On the first 128 original-order WildChat prompts at QPS 0.95, the DFlash DP4 replay spends 2.46% of worker wall time in saturated one- or two-decoder states. Pure chunks with at least 4,096 rows process 79.81% of prompt work. TTFT p95 is 1.055 s, E2E p95 is 4.756 s and both attainments are 126/128. The guard shift is 0.73%. On original-order GovReport at the same load, the corresponding pressure and pure shares are 2.49% and 78.30%, with TTFT and E2E p95 of 1.119 s and 4.528 s. All 128 offers pass both SLOs and the observer shift is 2.33%. These are low offered rates per replica.

The three GovReport configurations use the same prompts, natural EOS and offsets. All pass the observer guard. The absolute output lengths and sequences can differ, so the fixed-output comparison is the shape-matched control.

| DP4 GovReport, QPS 0.95 | One/two-decoder cap-bound time | Pure ≥4,096 prompt rows | TTFT p95 | E2E p95 | Decode / joint passes |
|---|---:|---:|---:|---:|---:|
| AR | 6.54% | 55.92% | 1.294 s | 6.832 s | 127 / 127 |
| EAGLE3 K3 | 2.29% | 78.82% | 1.065 s | 4.518 s | 127 / 127 |
| DFlash K15 | 2.49% | 78.30% | 1.119 s | 4.528 s | 128 / 128 |

At fixed 16K/128 and QPS 3.70, the first N128 DP4 DFlash trace has a 12.71% TTFT p95 observer shift and is retained as `DIAGNOSTIC` for its state measurements. The DFlash DP4 conversation group at fixed output 512 and QPS 2.019 passes its observer guard (0.90%). It has mean full-round yield 2.625, saturated singleton/pair share 16.46%, pure ≥4,096 share 51.41%, and TTFT/E2E p95 1.133/3.549 s. The companion document group's state capture shifts by 9.98% and is diagnostic. Its clean requests are retained independently. These two captures cannot establish a guarded four-worker yield contrast.

The independent N512 DFlash process at fixed 16K/128 and QPS 3.70 passes the guard at 2.02%. Saturated one/two-decoder occupancy is 17.64% and pure ≥4,096 processes 80.16% of prompt rows. The clean anchor completes 512 and passes both SLOs on 504, with TTFT p95 1.398 s, E2E p95 1.908 s and joint goodput 3.402 req/s. In the guarded trace, 226 of 227 qualifying final releases are followed by a large pure prefill. The four worker ledgers contain 152, 141, 121 and 98 terminal completions. This independent execution confirms the immediate transition on four replicas within the fixed-length workload.

| Observed DP4 worker | Terminal commits | Median first-to-terminal commit (ms) | Large pure next / eligible final releases | Median prompt rows/s, pre-release → next |
|---|---:|---:|---:|---:|
| R0 | 152 | 462.9 | 97/98 | 6,513 → 29,753 |
| R1 | 141 | 450.4 | 70/70 | 6,520 → 30,017 |
| R2 | 121 | 459.2 | 39/39 | 6,686 → 30,716 |
| R3 | 98 | 425.3 | 20/20 | 6,221 → 28,528 |

Median wait to the next scheduler decision is 0.0377–0.0384 ms across the four workers. The one observed decision below 4,096 rows on R0 has 4,080 ready rows at that next decision and executes all 4,080 as pure prefill.

The same N512 offers and 16K/128 contract at QPS 3.70 were replayed with fresh AR and EAGLE3 K3 processes. All three observers qualify. The workload and phase gate match, and the three decoders produce different cap-bound occupancy and pure-prompt fractions.

| DP4 decoder | Observer shift | One/two-decoder capped occupancy | Pure ≥4,096 prompt rows | Large pure after final / eligible | Large pure after nonfinal / eligible | Median rows/s before / after final |
|---|---:|---:|---:|---:|---:|---:|
| AR | 3.30% | 72.30% | 21.87% | 74/74 | 0/25 | 6.94K / 31.11K |
| EAGLE3 K3 | 2.47% | 19.05% | 78.62% | 239/239 | 0/0 | 6.76K / 28.68K |
| DFlash K15 | 2.02% | 17.64% | 80.16% | 226/227 | 0/0 | 6.50K / 29.96K |

Across these fixed-output observations, speculative decoding increases how often the worker can use a large prompt batch. Once the final active decoder retires, the same release occurs with AR. The speculative N512 observations have zero eligible nonfinal retirements. The 512-output DP2 test supplies 78 DFlash nonfinal retirements under the same readiness rule. [Clean N512 serving endpoints](sd_phase_straggler_online_evaluation.md#matched-four-worker-scale-replay)

## The final decode exposes a different request's prefill

The retirement test starts at an actual capped step with at least 4,096 unscheduled eligible prompt rows left after that step. It then joins a terminating decoder to the next scheduler decision on the same worker. It separates releases that leave zero decoders from retirements that leave another already-generating request. All rows below use `TRACE_ANALYSIS` from a two-H200 replay at QPS 1.85.

| Fixed input/output | Decoder | Final releases followed by ≥4,096 pure rows | Final releases with a sole pending prefill before and after | Large pure after nonfinal retirement | Median prefill row rate before / after final release |
|---|---|---:|---:|---:|---:|
| 16K/128 | AR | 4/4 | 3 | 0/1 | 7.14K / 29.88K rows/s |
| 16K/128 | EAGLE3 K3 | 72/72 | 43 | 0/1 | 6.63K / 28.29K rows/s |
| 16K/128 | DFlash K15 | 70/70 | 44 | 0/0 | 6.37K / 29.41K rows/s |
| 16K/512 | AR | 0/0 | 0 | 0/1 | — |
| 16K/512 | EAGLE3 K3 | 3/3 | 2 | 0/93 | 7.55K / 31.37K rows/s |
| 16K/512 | DFlash K15 | 27/27 | 1 | 0/78 | 6.04K / 31.84K rows/s |

In the DFlash 512 control, a terminal commit that leaves another decoder produces 5.75K → 5.84K median prompt rows/s and no large next prefill across 78 observed decisions. The final terminal commit leads to a large next prefill in 27 eligible decisions, with a median 0.04 ms from retirement to scheduling. The increase in row rate concerns a different ready prompt on the same worker. The timed service includes whole schedule-to-retirement latency. It describes the current phase rule and provides an endpoint for paired physical tests. The 16K/128 AR row confirms the mechanism exists with deterministic one-token commits. Speculation changes how often the worker reaches the transition and which requests overlap it.

The table conditions on substantial prompt work. Final completions with no waiting prompt create no recorded opportunity. The eligible count and prefill rates do not measure a counterfactual change in TTFT or goodput. [Same-state measured costs](sd_lost_prefill_opportunity.md#physical-counterfactual)

At 16K/512 in the guarded DP2 replay, time from the start of a cap-bound singleton episode to its decoder's final commit has p50/p95 of 2.680/3.953 s for AR (6 episodes), 1.392/2.437 s for EAGLE3 (103), and 1.098/2.847 s for DFlash (113). On output 128 the corresponding p50s are 1.088, 0.531 and 0.447 s across 120, 77 and 73 episodes. A request can have more than one restricted episode. The counted remaining wall time may extend past the capped interval. [Observed worker intervals](../sd_phase_straggler_discovery/results/figures/02_singleton_episodes.png)
