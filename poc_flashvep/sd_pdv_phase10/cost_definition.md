# Load-dependent execution boundaries

Use the [Phase VIII definition](../sd_pdv_phase8/cost_definition.md).
The blue series is initial exposed KV handoff. The red series is the
recurrent non-compute D/V transition boundary. The latter includes
non-kernel work within the measured dependency intervals. It is not
identified remote-only communication. Never add normal verification
or drafting GPU work to that boundary.

Show request means with document-group confidence intervals. Record the
input bank, physical GPU set, graph and token cap, observer qualification,
and coverage at each point. A diagnostic point is not a qualified point.
Do not connect either to an unmeasured point.

Report the engine's speculative round count separately from events with
physical cycle coverage. For a matched sample, a change in cumulative
boundary can reflect a change in covered cycles, boundary per covered
cycle, or both. The decomposition is an identity, not causal attribution.

Report GPU idleness as a conditional fraction with its denominator.
Reserve the term kernel-active for trace evidence. A sampled NVML
utilization measure is not a kernel-active fraction.

The pinned Phase VIII physical observer gate uses TTFT, TPOT, and E2E p95,
plus committed-token throughput. Separately record Clean/Profile/Clean
changes in the p95 across requests of their positive burst-gap p95.
Passing the physical gate does not qualify an altered streaming tail.
