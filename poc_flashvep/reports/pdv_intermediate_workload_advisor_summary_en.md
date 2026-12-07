# When does Verification placement matter?

The most direct motivation is a difference between **time exposed to a request** and **GPU capacity consumed by Verification**. An exposed time share of 40–60% is not a prerequisite for placement optimization. It is also not sufficient evidence for a dedicated GPU.

## What the measurements establish

**The five archived shares reconcile.** The reanalysis reproduces 9.6%, 97.2%, 5.7%, 92.7%, and 16.0% in the original M1–M5 order. These are Host critical-path shares. They are not GPU service shares. The two original 14B ThinkPRM trials produced median critiques of 1,607 and 1,545 tokens per candidate. Multiple critiques and a separate verdict request contributed to the exposed cost. The slower trial also had more Native Verification queueing. A smaller critique budget does not necessarily preserve a verdict.

**A scoring verifier can consume material capacity even when its exposed path is short.** Qwen3-8B and Qwen2.5-Math-PRM-7B ran Semantic Beam 8 at 1.65 req/s on two H100s. All 128 requests completed valid verification. Verification was 10.67% of mean exposed Host time and 33.22% of measured two-GPU kernel-active seconds. The capture passed Clean/Profile/Clean with at most 2.70% timing change and no dropped records. The two GPUs overlapped for 37.49 of 86.95 seconds. The measurement does not separate Prefill from Decode within the generator GPU. It does not claim a physical share for a colocated GPU.

**Context changes the useful batch range.** In the 7B scoring verifier, typical contexts reached 172.3 candidates/s at submitted width 64. Long contexts reached about 21 candidates/s at width 4. Increasing the long-context width from 4 to 64 increased wave p95 from 197.5 to 3,103.4 ms without improving throughput. These are Native closed-wave measurements. They are not sustainable end-to-end capacities.

## Controls that limit the claim

**A balanced Host share can conceal invalid verification.** On 256 new problems, natural ThinkPRM-1.5B BoN2 had a 49.33% exposed share. It verified 222/256 requests within 30 seconds. Its accuracy was 193/256. The scoring BoN2 control verified 256/256 and answered 196 correctly. The paired accuracy CI was [−3.52, +1.17] percentage points. It did not meet the prespecified −3-point non-inferiority criterion.

**The next decision depends on live quality and placement, not on an attractive share.** The released ThinkPRM API termination rule gave 56.87% exposed Verification share; 231/256 requests verified within 30 seconds. It returned a score for all 256 requests. Of 512 candidate Critiques, 39 reached the configured cap. The released API can score a capped critique. It does not make it a natural completion.

**A feedback effect is not yet a new placement rule.** At identical frozen work, releasing known generator inputs ahead of some scores increased aggregate V-group p95 from 6.104 to 9.810 s. On PD/V it remained near 3.92 s. Both modes preferred PD/V in this 16-request replay. This tests a mechanism, not live reasoning quality or a new placement optimum.

**Prior live evidence justifies a placement study, not a selector claim.** A previous three-start 4GPU comparison found that 2PD/2V reduced final p95 by 37.9% against Agg DP4. Deadline completion goodput increased by 10.6%; correct verified goodput increased by 2.7%. The fixed Hybrid baseline selected the same deployment. The placement gain is not an optimizer gain.

**A dedicated V GPU also has an opportunity cost.** At 2.50 req/s on two H100s, a 512-request BoN4 run completed all verification within 30 s on both co-resident V pooling and PD/V. PD/V increased final p95 from 14.37 to 15.21 s. The paired quality lower bound was −2.08 points across 192 unique problems. Decode passed on more requests with PD/V, but neither arm met the 95% interactive threshold. This is a single-start counterexample to a universal dedicated V policy.

## Research direction

Use online batch and capacity evidence to decide whether to route V independently on the same GPUs or reserve a V GPU. Preserve the same Search and quality contract. Compare against a tuned aggregate and fixed Hybrid. Keep the stronger TriInfer-style baseline. The PDV-specific question is whether repeated Verify → Search feedback and growing verification contexts improve decisions beyond such baselines at the same profiling cost.
