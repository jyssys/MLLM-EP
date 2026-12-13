# Static worker and K selection

Every main candidate uses P/DV. One TP1 worker occupies one physical GPU.
Each stage receives at least one worker. The sum equals the fixed budget.
DFlash and EAGLE3 use separate candidate sets. K must be supported and
the measured execution must pass the full-output Greedy gate.

C7 uses the Phase VII M1 capacity and latency model. It ranks every allowed
worker ratio for every allowed K. C8 starts from the same M1 fit and the
same training rows. It replaces part of the tail forecast with an empirical
round-based forecast. The cap, memory policy, and candidate set do not change.

The empirical forecast uses historical cohorts that match the method, K,
and ratio. The neighbor weights depend on available input length, load,
arrival statistics, and a predicted acceptance-prefix distribution. The
prefix distribution comes from earlier requests. The model does not receive
the evaluated requests' acceptance, latency, or eventual output length.

For each historical request, divide exposed generation duration by the
engine-reported round count. This gives a serving interval per round. It
includes queueing and output costs. It is not a physical Draft or Verify
duration. Divide the same round count by the number of output transitions.
In the forecast, multiply the interval by this round rate. This preserves
their joint variation instead of multiplying two independent pass rates.
The M1 median provides the central cost to which the intervals are scaled.
The model retains each sample's relation to its streaming gap. Missing
progress uses the aggregate forecast, not an assumed passing outcome.

The prospective joint SLO estimate mixes 65% empirical risk and 35% M1 risk.
Use M1 when the same configuration has too little matched history or the
request is outside the calibrated region. Log that fallback. A model without
the progress distribution uses a constant median round rate. A model without
the acceptance distribution does not match neighbors by their prefix
histogram. A model without the tail stage is the same joint M1 control.

Discard candidates with less than 90% predicted joint attainment. Within 5%
of the best feasible goodput, choose the lower predicted TPOT p95. Use TTFT p95
to resolve the next tie. Report a best effort choice separately when nothing
is predicted feasible. The sequential policies make each first decision in
the common M1 model before optimizing the second variable.
