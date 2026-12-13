# Communication cost contract

Reuse [the Phase VIII cost definitions](../sd_pdv_phase8/cost_definition.md).
The blue curve measures initial exposed KV handoff. The red curve measures
the recurrent non-compute D/V transition boundary. The gross boundary is
not the identified remote-only cost. Exclude normal Verify and Draft compute.

The 3-GPU sweep changes offered QPS on the pinned LongBench bank. Register
the capture window before a run starts. Use narrow activity sets and
vary window duration at higher load. Retain frame coverage and the
completed request count. Use the Phase VIII Clean/Profile/Clean 5% gate
and exact token checks. Report the separate burst-gap observer diagnostic.

Clock and coverage failure leave an unqualified point. A blank point has
no qualified physical result. Do not substitute a host-only boundary
for the GPU-defined boundary. Sampled NVML utilization is not a
kernel-active fraction.

The independent component table uses two gates. A host-only P/DV
probe measures `kv_scheduler_ready - kv_need` on the host monotonic
clock, the same definition as the paired KV metric. It does not
measure Target or Draft GPU work. A separate PV/D component still
needs the full physical observer gate and same-TP Target AR parity.
Do not classify a component as qualified from the serving observer
test alone. Keep component-only points out of the paired curve.
