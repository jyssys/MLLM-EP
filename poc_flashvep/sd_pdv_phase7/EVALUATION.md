# Phase VII measurement contract

## Track A: physical completion and coordination

- A1 records physical transfer service when the collector can identify it.
  A missing peer-copy endpoint does not show that no transfer occurred.
- A2 records the two narrow host messages. It uses the Phase VI boundary.
- A3 identifies extra work at the remote boundary. The analysis counts
  remote packet preparation, encoding, transport, and reply materialization
  only between physical work on the two ends. It gives priority to visible
  common GPU work for the same request.
- A4 is the observed wait. It can include earlier GPU work, synchronization,
  dispatch, or queueing. Do not assign the whole interval to A3.

The extractor aligns device clocks to the common host clock. It requires a
request and batch link. The position comparison matches the two Verify
positions and proposal counts. It then requires the same observed Draft
and Verify batch shapes. It does not assert the same proposal token IDs.
The first Native handoff round can differ. The strict whole-request
comparison retains that difference.

The matched-edge sum excludes unmatched rounds. The remote-only sum can
include more rounds. It still requires a physical boundary on both ends.
The observed noncommon gap on those edges is an accounting ceiling for
that subset. It is not a causal estimate of the full-request overhead.

Each device profile requires Clean/Profile/Clean, a 5% overhead and drift
gate, complete requests, full-token equality, and no record loss.
The paired profile also checks both client closure values. TTFT and E2E
closure must have median relative error at most 2% and p95 at most 5%.
Report residual separately. Common GPU work has a different clock and
interpretation from an exposed host wait.

## Track B: forecast, lock, then serve

The optimizer chooses a native topology under the registered GPU budget.
Independent worker count and TP degree are separate. The registry excludes
unqualified paths. A path with an extended context needs its own gate.

- M0 uses declared input and output estimates, arrival characteristics,
  topology, and budget.
- M1 adds aggregate DV work and historical generation throughput. The
  throughput quantile is a proxy for capacity. It is not a measured limit.
- M2 models round costs and progress. It predicts accepted prefixes from
  prior requests. It divides round-equivalent work by expected committed
  progress. It does not equate accepted Draft tokens with output tokens.
- M3 uses observed held-out acceptance only after the evaluation.
  It is an information oracle. It never selects a live deployment.

The latency learner compares a regularized regression and a local blend
on preselected development scenarios. It uses the same learner class and
data budgets for M0, M1, and M2. Correlated historical request residuals
produce joint SLO estimates. Independent marginal probabilities are
not multiplied. The model estimates the arrival-to-drain interval.

At ordinary selection time, the optimizer requires predicted attainment
at least 90%. Within 5% in predicted goodput, it prefers a sufficient
empirical lower band. It then chooses the lowest predicted TTFT p95.
The band is an error tolerance, not a statistical coverage guarantee.
If the point estimates fail the threshold, return no feasible
configuration. Record and run the best effort separately.

## Data boundaries

History A contains controlled low-load calibration probes. History B
uses online load histories including matched calibration banks. History C
uses a separate 90:10 source partition. The source comparison uses the
same development validation rows and equal cohort counts when available.
The main fit can use both B and C. It does not use the test portion of C.

The final partition checks document fingerprints, canonical source IDs,
and exact prompt hashes. Historical serving roots supply bank metadata
for the exclusion audit. A forbidden source in history stops extraction.
Pressure repeats do not create independent documents. The main test uses
no future output length, latency, or acceptance as a feature.

## Online scoring

The base SLO requires TTFT at most 5 s, TPOT at most 33 ms/token, a
request's positive burst-gap p95 at most 150 ms, and normal completion.
The E2E deadline is 5 s plus 33 ms per allowed output token. Every offered
request stays in the denominator. Goodput divides satisfied requests by
the time from first scheduled arrival through drain.

The held-out oracle chooses only from measured native candidates. If
one expected start or candidate is absent, mark the oracle limited.
An aggregate TP or external comparison does not add GPUs beyond the
case budget. Evidence from different output or arrival contracts stays
separate. Report repeat variation independently of prompt repetitions.

Offline threshold re-scoring holds the original E2E rule fixed. It is not
serving under a new configuration. Cases with a modified SLO input to the
optimizer remain separate from post-run threshold re-scoring.
