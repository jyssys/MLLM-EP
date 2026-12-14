# SD-PDV Phase XII: Selective intra-GPU Draft–Verify overlap

This experiment tests whether resident Draft and Verify benefit from sharing one
H100. It holds the model revision, GPU budget, K, and worker admission contract
fixed. The experiment distinguishes physical overlap from serving performance.

- [Method](METHOD.md), [measurement contract](EVALUATION.md), and [runtime design](runtime_design.md)
- [Upstream baseline audit](UPSTREAM.md)
- [Final report](../reports/sd_pdv_phase12_selective_intra_gpu_dv_overlap_summary.md)
- [Measured figures](results/figures/index.html) and [artifact manifest](results/artifact_manifest.json)

## Reproduce and inspect

The archive is `/home/esjung/external/sd-pdv-phase12-20261214`. The `plans` and
`jobs` folders store the exact GPU commands and source receipts. Every start has
a separate `leases` record or a recorded failure before reservation. The
`runs` directory contains the matched Native cohorts, replay timing, CUPTI
records, KV checks, and variant results.

Use the recorded pinned Python environment. Run `analyze --raw <archive> --out
<new-dir>` for the full measured tables. Run `closeout --raw <archive> --tables
<new-dir>` to score the promotion gate. Run `plotting --tables <new-dir>` for
the PNG and PDF figures. Call these entry points with
`python -m poc_flashvep.sd_pdv_phase12.<module>`.

Use `campaign run` to lease specific GPUs and restore the approved burner after
each scope. Do not terminate the checkpoint processes. Use `scope verify` to
verify new token progress. The burner log and new receipts live outside Git.

The public kernel CSV contains the plotted excerpt. The archive contains the
full event table and the original traces. The report separates clean Native
serving, qualified offline replay, and diagnostic experiments. A skipped arm
does not have a zero performance value.
