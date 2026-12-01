# Bounded follow-up on the PD EAGLE3 producer

The P-side cost in the parent study remains a separate control for the aggregated investigation. The parent N128 experiment saw +790.2 ms P HTTP p50 and +689.9 ms mean P queue when EAGLE3 was enabled. The representative 8,192-row chunk contained a 9.77 ms draft scope. Changing the native EAGLE3 producer from K3 to K1 reduced E2E p95 by 1.48% with K3 kept on the decoder. [Parent bottleneck measurements](https://github.com/jyssys/MLLM-EP/blob/f8c174bdfc639cb97557fbfba002e61164667e6f/poc_flashvep/reports/pd_sd_bottleneck_attribution.md)

The fresh matched reference cells preserve packed NIXL, 19,181 pages and the same original weights. At 16K/128 and offered 1.85 req/s, EAGLE3 delivered 4.267 ms TPOT p95 versus 6.007 ms for AR, while TTFT p95 was 4.153 s versus 3.274 s and E2E p95 was 4.534 s versus 4.026 s. Both had 127/128 decode passes in this restart. This repeats the original trade-off at the request level. The P-only control isolates the current target forward, required auxiliary feature fusion and draft work.

The resolved-budget DFlash reference removes its old P budget confound. Retaining context projection while omitting the producer-only query yielded 3.934 s E2E p95 versus 4.036 s with the query in the long cell, and 1.043 s versus 1.064 s in the short cell. These are bounded producer controls. The aggregated investigation addresses prefill and verification within a shared worker.

## Fresh producer-only control

Each configuration served the same 32 requests at 1.10 offered req/s on GPU5 with one live prefill, an 8,192-row target cap and the original 16K prompt. The internal response is one probe token. Clean measurements bracketed the observer. The applied guard used arrival TTFT, E2E and wall time. This producer contract has no inter-token interval.

| Configuration | Target median per 8,192 rows (ms) | Draft scope median (ms) | Nested fusion median (ms) | Auxiliary tensor size | Max guard shift |
|---|---:|---:|---:|---:|---:|
| AR | 247.375 | — | — | — | 0.21% |
| EAGLE3 K3 | 248.465 | 9.708 | 1.181 | 192 MiB | 0.43% |
| EAGLE3 K1 | 249.834 | 9.172 | 1.173 | 192 MiB | 0.26% |

The auxiliary tensor size comes from the materialized model output buffers. Fusion is contained within the draft scope. The two clean brackets reported mean request prefill times of 500.66–502.25 ms for AR, 518.79–520.27 ms for EAGLE3 K3 and 518.13–520.37 ms for EAGLE3 K1. Width reduction saved 0.54 ms in the median draft scope at the matched shape. The feature payload stayed at 192 MiB.

**HOLD_PD_RESIDUAL.** The bounded follow-up supports an EAGLE3 producer cost of about 3.6% in this isolated prefill configuration. The narrower draft width has a small measured removable scope. The prior direct online intervention improved E2E p95 by 1.48%. The results leave the 10% promotion target unmet.
