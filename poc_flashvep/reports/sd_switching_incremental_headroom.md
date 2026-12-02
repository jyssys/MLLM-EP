# Fixed-width switching headroom

## Strong existing controls

TaiChi tunes the number of prefill-heavy and decode-heavy instances and their independent chunk sizes. It schedules across both classes using request latency slack. This provides a broader workload-aware control than a length threshold. Libra chooses token-boundary splits with a global scheduler and forms local SLO-aware batches from independently scheduled micro-requests. It includes cross-instance KV movement. [TaiChi](https://arxiv.org/html/2508.01989), [Libra](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra)

FluidPD uses phase pressure to select bounded prefill offload for transient imbalance and in-place role changes for sustained imbalance. Dynamo already accounts for accepted tokens per forward in load- and throughput-based capacity estimates when its runtime provides that signal. Its conditional disaggregation router supports effective prompt-length and prefill-load policies with a destination KV-capacity guard. A policy built on these signals needs incremental evidence against measured service rates. The campaign uses the available runtime reference arms. It reserves `NOT_RUN` for the official deployments of these external systems. [FluidPD v2](https://arxiv.org/html/2610.06917v2), [Dynamo Planner](https://docs.nvidia.com/dynamo/v1.6.2/knowledge-base/modular-components/planner/overview), [Dynamo Conditional Disaggregation](https://docs.nvidia.com/dynamo/v1.6.2/advanced-customizations/conditional-disaggregation)

DOPD adjusts the P/D ratio with load monitoring and historical demand. LAPS-SD already uses changes in acceptance during generation to estimate service and schedule speculative requests. The interpretable SD latency model accounts for acceptance, output length, and effective serving batch size. The late-code versus document contrast in this study motivates measuring those inputs at fixed width. A new execution policy still needs to exceed service-rate and yield-aware estimates. [DOPD](https://arxiv.org/abs/2511.20982v3), [LAPS-SD](https://ijcai.org/proceedings/2025/951), [Interpretable SD latency model](https://arxiv.org/abs/2605.15051)

The merged SGLang role-switching API retains a role-independent KV pool and rebuilds role-specific queues after draining. It provides a direct reference for P↔D role reassignment. Cache-induced metastability is a separate route to persistent states in multi-turn PD. APC-off replay controls prefix reuse and keeps the result specific to that cache contract. [SGLang role switching](https://github.com/sgl-project/sglang/pull/28403), [When Cache Pressure Becomes a Trap](https://arxiv.org/abs/2611.02543)

## Cost contract

The preceding campaign measured a median 0.721 s DFlash K15 resident Agg→PD admission-path switch and 1.331 s in reverse. The paired EAGLE3 K3 medians are 0.690 and 1.333 s. These are drained path changes on a resident pair. The independently measured EAGLE3 cold changes took 66–71 s. A four-GPU worker role change entails its own connector, cache, and drain state and needs a separate validation. [Previous switching receipts](sd_architecture_switching_cost.md)

Arrival-window comparisons first preserve static queue state and per-request outcomes in each arm. A retrospective per-window label can describe the persistence of the best measured arm. A performance claim for an online selector also needs queue evolution, admission loss, decision delay, output continuity, and the appropriate physical switch cost. A score produced by combining the minimum p95 from separate runs has no serving interpretation.

## Measured-history bounds on WildChat

DP4 phase64 attains 1,692 joint SLO successes in the 1,750-request clean replay. A request-by-request envelope across the two static histories can select a joint success for 1,713, an increase of 1.24%. Even all 1,750 successes would add 3.43% in count on the same offered horizon. The hypothetical minimum completed latency for each request has E2E p95 of 6.155 s versus 7.023 s for the strongest static DP4. This is a more generous offline latency bound because it selects with complete future outcomes and separate static queue histories.

Using the strongest measured static DP4 as the reference, two isolated 60 s windows favor 1P3D by at least 10% in E2E with the full relative protection requirements. They start at 600 s and 1,560 s. The corresponding round-trip charge is 6.455 s and 2.689 s when the previous resident charges are screened against the observed last completion of carried requests on the static histories. Without an observation delay this leaves 53.545 s and 57.311 s of their retrospective windows. Waiting one 60 s window to identify a change leaves no usable interval in either case. The screen uses the larger of the previous direction-specific resident charge and the corresponding recorded drain debt to avoid counting the same drain twice. A live transition would also change the blocked admissions and later queues. Four-GPU live role switching and in-flight migration are `NOT_RUN`.

## Service-rate control

The measured-history policy uses the trailing completed cohort and the recent delivery rate per active decoder. The augmented policy adds the most recent closed intervals of native commit yield. Both make each forecast using records available at least one second before the decision. Because the packed PD observer completes one extra request, the paired comparison uses clean native log intervals for yield on both arms. Each policy sees the matching past of both static replays. A single live layout would have less information about the unselected arm.

| Decision window | Common decisions | Service-rate hits | Service-rate plus yield hits | Best static DP4 hits | Mean E2E regret service / augmented |
|---:|---:|---:|---:|---:|---:|
| 30 s | 45 | 27 | 27 | 31 | 236 / 230 ms |
| 60 s | 24 | 12 | 12 | 13 | 389 / 389 ms |
| 120 s | 11 | 4 | 4 | 5 | 317 / 317 ms |
| 300 s | 4 | 1 | 1 | 2 | 836 / 836 ms |

The best fixed DP4 is chosen retrospectively from the two layouts over the full WildChat replay. The independently calibrated fixed 1P3D reference hits 14, 11, 6, and 2 decisions at the same respective widths. The two history-based policies select an absolute-feasible layout on the same number of common decisions at each width. Mean latency regret uses common decisions on which both chosen layouts actually meet the absolute gate, with sample counts of 44, 22, 10, and 4. The 30 s mean regret change is about 6 ms.

On GovReport, the 30, 60, and 300 s winner hits are identical for the two history policies. At 120 s the yield feature changes 10/13 hits to 11/13 and lowers peer-feasible mean E2E regret from 96 to 13 ms on 12 decisions. The independent fixed 1P3D reference hits 12/13 at that width. The full-history goodput leader DP4 passes 1,730 joint requests. The recorded envelope adds 16, or 0.92%. These two workloads show little incremental yield information beyond the service-rate history and strongest fixed placements. The official TaiChi, Libra, FluidPD, and Dynamo deployments and an online controller are `NOT_RUN`.
