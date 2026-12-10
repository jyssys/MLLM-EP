# Reproduce the Phase III comparisons

Run the commands from the Phase III worktree. Use the pinned vLLM V2
environment and the registered GPU pair. The model revisions are in
[`config.py`](../sd_pdv_motivation_discovery/config.py). The evaluation
contract and lock files specify the workloads, arrival seeds, and SLO.
Use a new output directory and unused ports. Do not write over the recorded runs.

## Source records

- [`artifacts/reservations.csv`](artifacts/reservations.csv) contains the
  complete scoped launch commands, GPU IDs, CPU affinity, and reservations.
- [`artifacts/raw_index.json`](artifacts/raw_index.json) identifies the raw
  receipts and their SHA-256 digests on the experiment host.
- Each run's `invocation.json` records the arguments, source hashes, manifest
  digests, and observer settings. Each arm's `plan.json` records the exact
  Native server commands and physical UUIDs.
- The pinned Phase II collector build is described in its
  [README](../sd_pdv_phase2/README.md). The matched profiles use the previous
  CUPTI kernel collector at
  `/home/esjung/external/sd-pdv-phase2-20261210/build/sd2_kernel.so`.
- Development evidence uses Phase I and Phase II manifests. Final comparisons
  use the distinct `heldout` manifests in the Phase III raw root.
  [`artifacts/manifest_audit.json`](artifacts/manifest_audit.json) records
  overlaps by source record. No raw prompts or model weights are in this branch.

## Matched online repeats

The following examples use the same registered workload and replay plan.
Only run them with an approved GPU reservation. The scope helper restores the
approved burner after the experiment process exits.

```bash
phase3_raw=/home/esjung/external/sd-pdv-phase3-20261210
phase3_repro="$(mktemp -d /home/esjung/external/sd-pdv-phase3-repro.XXXXXXXX)"
phase3_native=/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/bin/python
phase3_analysis=/home/esjung/.venvs/looped-pd-abc/bin/python
phase3_code=poc_flashvep/sd_pdv_phase3
phase3_scope=poc_flashvep/pdv_dense_motivation/gpu_scope.py
phase3_base=/home/esjung/MLLM-EP-github

"$phase3_analysis" -B "$phase3_scope" --base "$phase3_base" \
  --registry "$phase3_raw/gpu_locks" --receipt "$phase3_repro/w1.lease.json" \
  --gpus 2,3 --after-burner --wait 240 -- taskset -c 40-79 \
  "$phase3_native" -B -m poc_flashvep.sd_pdv_phase3.reproduce \
  --lock "$phase3_code/w1_confirmation.json" --gpus 2,3 \
  --pools "$phase3_raw/heldout" --out "$phase3_repro/runs" --port 27000
```

For W2 use `w2_confirmation.json`, GPUs `6,7`, CPU affinity `136-175`, and a
different receipt and port range. The locks each include three N128 starts and
one N512 start. Run the supplemental Native PD AR N512 arms with the exact
settings in [`long_baseline_extension.json`](long_baseline_extension.json)
and the ledger rows `w1_n512_native_pd_ar` and `w2_n512_native_pd_ar`.
Do not tune the registered configurations using the N128 or N512 results.

The original W1 start s1 used a different scheduler source hash.
Its evidence remains in the raw root. On the same GPU pair, use
[`w1_same_source_s4.json`](w1_same_source_s4.json) for the added independent
start. The confirmatory W1 repeat set uses s2, s3, and s4.

## Rebuild the analysis and figures

```bash
phase3_out="$phase3_repro/analysis"
"$phase3_analysis" -B -m poc_flashvep.sd_pdv_phase3.reporting \
  --runs "$phase3_raw/runs" --out "$phase3_out"
"$phase3_analysis" -B -m poc_flashvep.sd_pdv_phase3.confirm_analysis \
  --online "$phase3_out/online.csv" \
  --locks "$phase3_code/w1_confirmation.json" "$phase3_code/w2_confirmation.json" \
  --extensions "$phase3_code/w1_same_source_s4.json" \
  --out "$phase3_out"
"$phase3_analysis" -B -m poc_flashvep.sd_pdv_phase3.tables --artifacts "$phase3_out"
"$phase3_analysis" -B -m poc_flashvep.sd_pdv_phase3.figures \
  --selection "$phase3_code/figures_selection.json" \
  --profiles poc_flashvep/sd_pdv_phase2/artifacts/profiles.json \
    "$phase3_code/artifacts/physical.json" \
  --online "$phase3_out/online.csv" --out "$phase3_out/figures"
```

Recalculate the physical captures with the same analysis environment:

```bash
"$phase3_analysis" -B -m poc_flashvep.sd_pdv_phase3.overlap \
  --runs "$phase3_raw/runs" --out "$phase3_out/physical.json"
```

The command scans profiled arms and writes summary statistics and trace
excerpts. The analyst can inspect full GPU records locally. A diagnostic
capture does not become an online performance result.
