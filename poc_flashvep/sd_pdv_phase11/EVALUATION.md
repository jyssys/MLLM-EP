# Evaluation contract

Use the later H0–H10 names in the specification. Use one fixed deployment
for each main QPS curve. Report load-aware selection separately.
Do not mix phases, physical budgets, or SLO contracts.

Use BF16, CUDA Graph, Chunked Prefill, and APC off. Each common-platform
worker uses a global cap of 8,192 batched tokens. Keep the H8 and H9 tuning
data and candidate space equal. Include the strongest measured development
homogeneous baseline. Match ordered requests, caps, arrival seeds, and GPUs.

Use TTFT 2 seconds, TPOT 10 ms/token, and a 100 ms positive burst-gap p95.
Use a 5-second TTFT for the mixed and 16K-input protocols. Keep the E2E
deadline of 5 seconds plus 33 ms times the allowed output count.
Require normal completion and 90% joint attainment.
The conventional 5-second, 33 ms/token and 150 ms contract is a separate score.

Label arrival windows below 180 seconds as screening. For capacity,
require all requests to complete normally. Use the central 20%–85%
of the arrival window. Require achieved rate at least 93% of the
scheduled rate in that interval. The backlog slope limit is the larger
of 0.10 requests/s and 5% of the scheduled rate. Use all independent
starts for a measured QPS point. Report brackets and do not interpolate.
On LongBench, include the lowest registered load as a sustained point
for the four full curves. This gives the TP arm the same chance to
establish a low-load bracket. The additional queue-only arm runs a
predeclared subset of the same sustained points.

When an independent start can still use at least 80 minutes of wall-clock
budget, refine a LongBench bracket of four or more QPS. Promote at most
one already registered short load nearest the midpoint to a sustained
test. Use the planned grid, not its short-run outcomes. Keep the original
deployment. The added point has one sustained measurement unless another
independent sustained start also measures it.

Use exact batch-invariant Greedy output parity against same-TP Target AR.
Check the AR reference with independent starts. Report any AR instability
separately. Exercise every Prefill–DV pair. Check Natural EOS, full fixed
length, and cancellation followed by replay. This does not prove
stochastic exactness or identify every device state transition.

Bootstrap source documents within each run. Retain all requests from a
sampled document. Use 1,000 draws for latency-tail intervals. Use 2,000
draws for paired mean differences and the attainment interval. The
goodput interval uses the observed run duration. Keep independent start
variation separate. Compare latency and goodput at the same offered QPS.
Apply the 5% TTFT, E2E, and token-throughput safeguards before claiming
a performance gain. Hold environment and correctness failures out of ranks.

Select adaptive candidates from development only. Prefer an SLO-feasible
candidate that meets the safeguards against the best eligible homogeneous
arm on the same development trace. Record a best-effort choice if no
adaptive candidate meets both conditions. Apply the same rule to H8 and
H9. The held-out result must still pass the safeguards.
