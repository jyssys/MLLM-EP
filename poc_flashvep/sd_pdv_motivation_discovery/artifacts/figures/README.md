# Figure captions

- **Figure 1.** Logical stage order. Box lengths are illustrative. Native speculative producers can also perform draft setup.
- **Figure 2.** Exclusive GPU kernel time from CUPTI. Hatched bars are diagnostic. Empty rows have no valid stage attribution. Mixed and other activity remain separate from P, D, and V.
- **Figure 2b.** Host-observed request boundaries. The first-token interval can include queueing, KV handoff, and processing on the target. The bars do not represent physical GPU service.
- **Figure 3.** P plus independent Draft with fixed replay work. The ratios compare colocated p95 with the mean of the before and after p95 values. V pairs have no isolated measurement.
- **Figures 4–6.** Favorable and unfavorable placement hypotheses. The panels mark the missing evidence. They show no estimated performance.
- **Figure 7.** EAGLE3 K5 on two H100s. Each dot is one independent N128 start. The bars and horizontal lines mark medians. Offered rates are 2 req/s for 16K/128 and 4 req/s for 1K/512.
- **Figure 7b.** Draft work and accepted fraction in the K sweep. Each bar uses actual vLLM counters. No acceptance category implies a GPU demand fraction.
- **Figure 7c.** Actual DFlash K15 acceptance groups. Low is below 10%. High is at least 25%. Each group uses its observed acceptance. It does not use a forced rejection rate.
- **Timeline.** Actual device activity from a diagnostic EAGLE3 capture. A request filter highlights batch membership. It does not allocate shared kernels to individual requests.
