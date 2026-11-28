# Native MoE PD figures

- **Stage references.** P-only shows nine finite 24-request measurements, including 4K–32K fixed inputs and one unmodified variable-length cohort. B16,384 at 16K reached 42,134 prompt tokens/s. D imported physically prepared 16K K/V and produced 64 tokens per request. Submitted batch eight met the absolute Decode SLO on 24/24 requests at 4.908 req/s. Batch 16 reached 5.477 completed req/s with 35/48 meeting the SLO. D timing begins before D submission and includes the import. [Stage Capacity](native_stage_capacity.svg)
- **Input × output × offered QPS.** The irregular grid contains all 22 clean `pd-sweep` cohorts, including the two N8 smoke runs and Fixed32/64/128. The left and right marker halves show P and D SM activity. The outline encodes the 95% request-level Decode SLO criterion. Verbatim inputs retain their varying original lengths. The instrumented geometry run is listed in the data and omitted from the clean plot. [Full measured grid](native_pd_full_operating_grid.svg)
- **Shared time.** The clean N128 16K/Fixed16 run at 3.215 req/s provides a 36.566-second central window. P and D NVML GPM SM active averaged 94.71% and 8.07% over the same window. The plot draws actual sample intervals and sampled capacity-wait counts. The clock-aligned kernel trace and deadlines have separate evidence. [Shared-time SM and queues](native_pd_shared_sm_timeline.svg)

The data JSON records exact plotted values and the raw receipt hashes. [Plotted data](native_capacity_figure_data.json) · [Source](../../native_capacity_figures.py)

Run from the worktree root with Matplotlib and the campaign raw directory available.

```bash
study=poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery
python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.native_capacity_figures \
  --raw-root ../h200_moe_idle_runs --out "$study/results/figures"
```
