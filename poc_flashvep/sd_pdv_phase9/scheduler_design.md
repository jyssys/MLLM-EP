# Phase IX scheduler design

## Execution contract

SASS changes the batch that the installed vLLM scheduler builds. It does
not change draft weights, verification, rejection, sampling, or output
delivery. It does not change K. It uses Model Runner V2 and keeps the
configured CUDA Graph mode.

The scheduler reads the installed `Scheduler.schedule` method. It checks
the source hash before it inserts control points. The control points act
before native KV allocation. They limit scheduled tokens and prompt
positions separately. They do not change the static graph vocabulary.
Native ready checks, NIXL loads, KV allocation, and stop logic stay in
the original method. The Graph PV/D class keeps the original Greedy
request gate. The default path with no observation uses the original
scheduler class.

The running queue can change order within one scheduling call. The
original order resumes after the call. The change does not run when KV
usage reaches 90%. The pinned allocator can still preempt a request.
Measure preemptions before attributing a latency change to priority.

The independent prompt cap counts prompt positions, not all rows in
the forward pass. A new NIXL receiver can allocate remote KV without
consuming prompt compute. An eligible verify request retains its usual
allocation and speculative length. The optional verify cap defers whole
running requests. It does not change the draft configuration.
Report scheduled proposal rows and generation query rows separately.
Generation query rows can include a correction anchor or replay.
The runner can add graph padding outside these scheduler counts.

## Online information

The input state includes arrival, first and last commit, and current
progress. The scheduler sees engine commits, not future tokens or
client delivery timestamps. It updates progress from completed rounds.
It distinguishes accepted draft tokens from committed output tokens.
It sets an initial accepted-prefix prior before serving.

The deadline combines a maximum gap and a cumulative TPOT allowance.
S4 and S5 assume one token of progress for the next commit. S6 uses
predicted progress. Larger predicted progress never extends the maximum
gap. The per-gap deadline is a control target. The evaluation computes
the actual per-request positive-gap p95.

S5 estimates dispatch-to-result time from previous completed batches.
S6 also uses the current predicted verify rows. This is a prediction of
host-observed service. It does not decompose physical Draft and Verify
time. The policy predicts the cost of admitted prompt work from previous
batches. It chooses from discrete prompt budgets. Guard turns reserve
prompt service when the oldest prompt waits or consecutive turns omit it.
The native KV and memory constraints can still delay a request.

| Arm | Runtime control |
|---|---|
| S0 default | Unmodified scheduler and original static cap. |
| S1 static global | Tune the configured global cap on development inputs. |
| S2 static prefill | Hold the configured global cap and limit aggregate prompt positions. |
| S3 load | Use waiting and ready counts. Do not use commit progress. |
| S4 deadline | Use commit age and cumulative deadline. Use the same priority and cap mechanisms. |
| S5 aggregate | Add measured batch cost. Do not forecast speculative progress. |
| S6 SASS | Forecast progress and cost from ready work and past commits. |

Use `no_progress`, `no_acceptance`, `no_adaptive`, `no_priority`, and
`global` for the registered ablations. Use `separate` for a prompt-only
and generation-only control with prompt aging. A wait inside the remote
Draft call stays inside that runtime. The scheduler does not infer remote
worker readiness from an idle host.

## Evaluation lock

Development data choose static caps and scheduler settings. Final
LongBench inputs use previously unused source IDs and prompt hashes.
The locked arrival schedule contains no serving outcomes. The deployment
selector must record its choices before reading any held-out output.

Use the 90% joint SLO threshold. Compare all offered requests. Require
test-lane Target AR equality and check cancellation separately. Report
ordinary Graph results apart from batch-invariant correctness. The
promotion guard allows no more than 5% regression in TTFT p95, E2E p95,
or committed-token throughput against the applicable strong control.
Report TPOT p95 and burst-gap p95 separately. A throughput or streaming
trade-off alone does not establish the SD-specific contribution.

No event in the scheduler JSON log is a GPU kernel interval. Still
images and HTML show only observed actions. Report observer overhead
and Clean-to-clean drift before assigning a physical evidence label.
The optional CUDA observer samples matching batches on the Target
stream. It reads elapsed events only after both events report ready.
This records an execute-model stream span, not a GPU kernel sum or
the duration of remote Draft coordination. Missing samples stay blank.

## Nearby work

- [Reservoir](https://arxiv.org/abs/2612.10091) uses cumulative deadline
  slack for chunked prefill. Cumulative deadlines are not new here.
- [VelServe](https://arxiv.org/abs/2611.18392) uses measured iteration
  tails to control how much prefill work shares a decode step.
- [ForeSpark](https://arxiv.org/abs/2611.13442) allocates Draft and
  Verify work for parallel drafting. SASS keeps K fixed.

SASS is a working name. The contribution test is incremental online
benefit from speculative progress at otherwise matched controls.
