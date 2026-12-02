# Fixed-width serving boundary reproduction

The campaign uses the existing native serving launcher, GPU lease, packed NIXL setup, and model snapshots from the previous SD study. The detailed contract is in the [experiment specification](../reports/fixed_k_sd_crossover_boundary_poc_spec.md). `campaign_environment.json` in the evidence records the software versions, checkpoint revisions and file hashes, GPU topology, and dataset revisions.

## Freeze original inputs

Use the `sources/` filenames in `campaign_environment.json` and the workload inventories inside the archive. The source files are resolved at their recorded revisions. The existing LongBench zip and prompt templates reside under `h200_eada_runs/longbench`. `datasets.py` uses Polars 1.36.1 for local Parquet reads. The public input receipts include source IDs, prompt hashes, seeds, length bounds, and generation contracts. A fresh replay rebuilds the original prompt IDs with the recorded tokenizer.

```bash
server=/home1/irteam/MLLM_PD
run_root="$server/h200_fixed_k_boundary_runs"
study=poc_flashvep/fixed_k_sd_crossover_boundary
py="$server/mllm_epd_runtime_env/bin/python"
export PYTHONDONTWRITEBYTECODE=1

PYTHONPATH=/tmp/fixed-k-boundary-data-deps "$py" -m poc_flashvep.fixed_k_sd_crossover_boundary.datasets \
    --server "$server" --root "$run_root" --extra
PYTHONPATH=/tmp/fixed-k-boundary-data-deps "$py" -m poc_flashvep.fixed_k_sd_crossover_boundary.datasets \
    --server "$server" --root "$run_root"
```

Use `--govreport-train --limit-per-source 10800` for the long document pool, `--sessions` for the WildChat shards, and `--agentic` for the benchmark sessions. The archive of command plans and matching receipts records the exact source counts, order, and caps for each replay. Rebuild the selected workload with those receipts before running its plan.

## Replay and analyze

Run the shell commands from this study's worktree. A fresh replicate uses a new raw root and records a new lease. The matrix plans use absolute input paths. Point those paths at the freshly rebuilt frozen inputs. `matrix.py` deliberately runs one lease at a time on the chosen GPUs. The existing keepalive runs the verified burners on idle devices.

```bash
export PDSD_RUN_ROOT="$run_root"
bash "$study/campaign.sh" capacity dflash "$run_root/workloads/calibration/docs-issues-8k16k-out512"
python -m poc_flashvep.fixed_k_sd_crossover_boundary.matrix run \
    --root "$run_root" --plan "$run_root/screen-dflash-plan.json"
python -m poc_flashvep.fixed_k_sd_crossover_boundary.evidence \
    --root "$run_root" --out "$run_root/analysis"
python -m poc_flashvep.fixed_k_sd_crossover_boundary.figures \
    --analysis "$run_root/analysis" --out "$run_root/figures"
```

The full local request and verification ledgers retain token IDs. The GitHub archive keeps timings, counters, EOS flags, and sequence hashes. The checksum manifest identifies both the archived members and corresponding full local records. The phase outcome summaries compare matched requests across separate static serving runs. Reproducing those summaries from raw completion tokens requires either the local workspace archive or newly replayed ledgers.

The archived plan JSONs record the exact case names, source paths, offering rates, sequence limits, and GPU ordering. The natural holdout plans record the calibration that selected each final offering rate. Initial calibration and screening used the baseline checkout at `56edc2cda617b338d1a2e5544d6c97ceab886c12`. The later matrix runs use the serving driver in this study's worktree and include its path in their controller receipts.

The checked archive also contains reduced analysis JSONs for regenerating the figures with Matplotlib. The figure generator produces panels only when their required evidence exists. The study findings and outcome labels are in the [final report](../reports/fixed_k_sd_crossover_boundary_final_summary.md).
