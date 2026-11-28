# Decode idle measured-cost oracle

**NOT_RUN.** N64 lifecycle guard failed. Clean-before 64/64, profile 63/64, clean-after 64/64.

The profile recorded Server disconnected (1).
The maximum paired Observer change was 39.96% against the 5% guard.

| Collector | Exported kernels | Dropped | Invalid |
|---|---:|---:|---:|
| P0 | 52,479 | 0 | 0 |
| D0 | 888,048 | 0 | 0 |

The oracle requires complete Native D request lifetimes and matched output sequences. The separate N128 run contributes no windows. All work-budget and scheduling estimates remain unmeasured.

## Reproduction

~~~bash
python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.idle_oracle \
  --epoch ../h200_moe_idle_runs/pd-observer-light --physical poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery/results/expert_ab_physical/measurements/expert_trials.jsonl.gz \
  --physical-workload 16384x16-n24.json \
  --out /tmp/moe-idle-oracle-replay.json --report /tmp/moe-idle-oracle-replay.md
~~~
