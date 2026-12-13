# Worker allocation method

One Prefill or DV worker uses one physical GPU in the main search.
All workers use the same target checkpoint and one draft algorithm.
At least one GPU serves Prefill and one serves DV. The K of each DV
worker stays fixed until that worker exits. Do not label this allocation
as dynamic K or runtime migration.

Use the same History A, B, and C cohorts for H8 and H9. The shared model
uses the Phase VII M1 estimates of Prefill demand. Historical tokens per
second per DV worker estimate aggregate capacity. This is a planning
proxy. It is not measured saturation capacity.

H8 compares K pools with aggregate service demand and current backlog.
H9 also uses class-specific progress, observed round intervals, and
streaming tails. H9 may prefer a K when the worker queue permits it.
A growing queue can override that preference. Past accepted tokens
and actual committed output tokens are different counters.

Use matched measured development runs to select each worker composition
and freeze it before held-out serving. Historical estimates drive online
routing and a separate offline composition analysis. A fixed-configuration
curve is not evidence for a history-only deployment selector.
If the experiment finds no heterogeneous headroom,
retain the strongest homogeneous result and limit further model changes.
An offline measured oracle does not represent a deployed selector.
