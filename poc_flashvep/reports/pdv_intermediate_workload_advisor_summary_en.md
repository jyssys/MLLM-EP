# When does Verification placement matter?

Verification placement matters when the Search, batch shape, and competing GPU work make it matter. A 40–60% share of request time is neither a necessary nor a sufficient condition.

## What the measurements establish

**The five archived Host shares reconcile.** The shares are 9.6%, 97.2%, 5.7%, 92.7%, and 16.0% in the original M1–M5 order. They are not GPU service shares. ThinkPRM-14B generated median critiques of 1,607 and 1,545 tokens per candidate. A separate verdict and Native queueing also contributed to the slower trial.

**Small Host shares can conceal material GPU demand.** Qwen3-8B and a 7B scoring PRM ran Beam 8 at 1.65 req/s. On two H100s, V was 10.67% of exposed Host time and 33.22% of kernel-active GPU-seconds. A separate 25-second capture on three H100s measured P 11.72%, D 56.05%, and V 32.23%. The matched 41 arrivals passed the 5% observer gate. These numbers measure kernel activity, not SM efficiency.

**Context changes the useful batch range.** Scoring reached 172.3 candidates/s at typical width 64. Long contexts reached about 21 candidates/s at width 4. Raising that width to 64 increased wave p95 from 197.5 to 3,103.4 ms without improving throughput. These Native closed-wave measurements do not establish sustainable capacity.

**Beam8 gains accuracy over CoT.** On 256 different problems, the same Beam8 policy gained 5.86 points [95% CI +1.56, +10.16] over CoT. Beam8 did not meet non-inferiority against self-consistency 8 or scoring BoN8. This panel did not measure physical demand.

## Controls that limit the claim

**The balanced Host cases are real motivation examples.** The native ThinkPRM API cases measured 56.87% and 43.79% Host V share. The 8,192-token case answered 196/256 problems correctly. Scoring answered 197/256. The paired difference was −0.39 points [95% CI −3.13, +2.34]. It did not meet the prespecified −3-point non-inferiority rule. That result does not prove accuracy loss. The 8,192-token case verified 231/256 requests within 30 seconds. The 2,048-token case verified 256/256 but answered 191 correctly. We report these observations without a qualified physical share.

**Decode can limit the work that reaches Verification.** At 1.95 req/s, P/DV showed 3.72% Host V share, while PV/D showed 29.12%. P/DV had a Native D queue of 5,046 ms and a final p95 of 148.26 s. PV/D had 18.98 ms and 18.94 s. This was a 512-request development comparison. A small V queue alone did not identify the bottleneck.

**Placement helps Beam4 but not BoN4 in this latency comparison.** At 2.50 req/s, PD/V reduced Beam4 p95 by 42.7% relative to tuned Agg V Pool across three starts. Correct verified goodput increased 5.0%. Quality passed non-inferiority: −0.38 points [95% CI −1.56, +0.84]. In one BoN4 start, PD/V increased p95 from 14.37 to 15.21 s. Neither search met the 95% interactive Decode threshold in these comparisons.

**Less verification reduced the placement gain.** In the 4GPU long test, Hybrid reduced p95 by 38.56% at interval 1 and 2.85% at interval 4. At interval 4, placement preserved accuracy and added 0.58% correct verified goodput. This one-start test does not establish selector novelty.

## Research direction

Use a physical demand measurement, batch curves, and sustained queues. Preserve the Search and quality contract. Compare against tuned aggregate, preselected Hybrid, and a strong TriInfer-style baseline. Test whether recurring Verify → Search feedback and growing verification contexts improve decisions at the same profiling cost.
