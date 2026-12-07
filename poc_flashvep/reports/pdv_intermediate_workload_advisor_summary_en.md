# When does Verification placement matter?

Verification placement matters when the Search, batch shape, and competing GPU work make it matter. A 40–60% share of request time is neither a necessary nor a sufficient condition.

## What the measurements establish

**The five archived Host shares reconcile.** The shares are 9.6%, 97.2%, 5.7%, 92.7%, and 16.0% in the original M1–M5 order. They are not GPU service shares. ThinkPRM-14B generated median critiques of 1,607 and 1,545 tokens per candidate. A separate verdict and Native queueing also contributed to the slower trial.

**Small Host shares can conceal material GPU demand.** Qwen3-8B and a 7B scoring PRM ran Beam 8 at 1.65 req/s. On two H100s, V was 10.67% of exposed Host time and 33.22% of kernel-active GPU-seconds. A separate 25-second capture on three H100s measured P 11.72%, D 56.05%, and V 32.23%. The matched 41 arrivals passed the 5% observer gate. These numbers measure kernel activity, not SM efficiency.

**Context changes the useful batch range.** Scoring reached 172.3 candidates/s at typical width 64. Long contexts reached about 21 candidates/s at width 4. Raising that width to 64 increased wave p95 from 197.5 to 3,103.4 ms without improving throughput. These Native closed-wave measurements do not establish sustainable capacity.

## Controls that limit the claim

**The balanced candidates did not qualify.** Natural ThinkPRM-1.5B BoN2 had a 49.33% Host V share and verified 222/256 requests within 30 seconds. The separate released-API analogue reached 56.87% and verified 231/256 requests within the deadline. That analogue met non-inferiority against self-consistency. It did not meet the −3 point rule against the scoring PRM: −0.39 points [95% CI −3.13, +2.34]. Scoring met the reverse non-inferiority rule. Its p95 was 10.914 s versus 30.921 s for ThinkPRM.

**Decode can limit the work that reaches Verification.** At 1.95 req/s, P/DV showed 3.72% Host V share, while PV/D showed 29.12%. P/DV had a Native D queue of 5,046 ms and a final p95 of 148.26 s. PV/D had 18.98 ms and 18.94 s. This was a 512-request development comparison. A small V queue alone did not identify the bottleneck.

**A dedicated GPU has an opportunity cost.** With BoN4 at 2.50 req/s, both V pooling and PD/V verified 512/512 requests within 30 seconds. PD/V increased final p95 from 14.37 to 15.21 s. Neither arm met the 95% interactive Decode threshold.

**Placement is not selector novelty.** Prior live 4GPU work found a 37.9% p95 reduction and a 2.7% correct verified goodput gain. A preselected Hybrid baseline chose that deployment. In the new matched-work replay, changing feedback changed tails but not the best placement.

## Research direction

Use a physical demand measurement, batch curves, and sustained queues. Preserve the Search and quality contract. Compare against tuned aggregate, preselected Hybrid, and a strong TriInfer-style baseline. Test whether recurring Verify → Search feedback and growing verification contexts improve decisions at the same profiling cost.
