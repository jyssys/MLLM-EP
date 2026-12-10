# Advisor figures: SD-PDV Phase III

Each figure uses measured data. PNG and vector PDF files use the same data.
The selection file identifies the source for each panel. A gray timeline lane
means that the excerpt contains no recorded kernel on that GPU. It does not
establish why the GPU was idle.
The single-weight panel uses roles only on the corresponding device.
Other includes kernels with a conflicting host range and device role.

1. **Physical separation and kernel-level overlap.** Actual excerpts for
   Native P/DV, sequential PV/D, duplicated-weight PV/D, and single-weight
   PV/D. These excerpts are not workload-wide averages. The separate HTML
   viewer exposes the attributed request IDs.
   [PNG](artifacts/figures/fig1_actual_kernel_timelines.png) ·
   [PDF](artifacts/figures/fig1_actual_kernel_timelines.pdf) ·
   [HTML](artifacts/figures/device_timeline.html)
2. **Measured overlap and effective batch size.** Qualified captures only.
   Distinct-request overlap requires active Draft and Verify kernels on
   different GPUs. The bars use three denominators: capture window, Draft
   active time, and Verify active time. Committed tokens and attributed
   Target forward counts use the same wall-clock window.
   [PNG](artifacts/figures/fig2_overlap_and_batching.png) ·
   [PDF](artifacts/figures/fig2_overlap_and_batching.pdf)
3. **GPU demand in speculative configurations.** Qualified and diagnostic
   captures use separate panels. Stacks use exclusive GPU kernel-active time.
   Other includes mixed and unclassified kernels. The chart does not show host
   critical-path shares.
   [PNG](artifacts/figures/fig3_stage_demand.png) ·
   [PDF](artifacts/figures/fig3_stage_demand.pdf)
4. **Matched two-GPU online serving.** The two panels show K5 with 4K/256
   tokens and K8 with 1K/512 tokens. Bars use the median of independent server
   starts. Dots show individual starts. Each start offers 128 requests.
   [K5 PNG](artifacts/figures/fig4_online.png) ·
   [K5 PDF](artifacts/figures/fig4_online.pdf) ·
   [K8 PNG](artifacts/figures/fig4b_online_draft_heavy.png) ·
   [K8 PDF](artifacts/figures/fig4b_online_draft_heavy.pdf)
5. **Target scheduling.** DFlash K15 uses natural end-of-sequence behavior
   and the same arrival trace for the policies. Default scheduling uses Native
   mixed batching. It is not a separate new batching policy.
   [PNG](artifacts/figures/fig5_scheduling.png) ·
   [PDF](artifacts/figures/fig5_scheduling.pdf)
6. **Device work and host dispatch.** The device bars and host dispatch bars
   use different axes. Do not add them to obtain latency. A diagnostic peer
   capture does not qualify a production communication cost.
   [PNG](artifacts/figures/fig6_bottlenecks.png) ·
   [PDF](artifacts/figures/fig6_bottlenecks.pdf)
7. **Sustained serving.** Use measured load points only. The completion-rate
   and backlog panels use 30% to 95% of the arrival window. SLO goodput includes
   drain. The low-load snapshot control uses N256. The high-load controls use
   N512. Do not infer throughput or a crossover between the dots.
   [PNG](artifacts/figures/fig7_sustained.png) ·
   [PDF](artifacts/figures/fig7_sustained.pdf)

No 3GPU or 4GPU Worker Allocation figure is included. The 2GPU performance
promotion gate controls that optional experiment.
