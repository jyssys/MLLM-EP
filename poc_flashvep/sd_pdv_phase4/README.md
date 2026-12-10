# SD-PDV Phase IV

Read [the frozen evaluation contract](EVALUATION.md) before opening a new
comparison. Treat Agg as a registered architecture. Use the Phase II
sequential PV/D or the Phase III asynchronous version selected on development
data. Do not make a two-GPU win a prerequisite for three- or four-GPU tests.

The campaign extends pinned vLLM V2. It does not add a different proposer or
sampler. `serve.py` records the physical mapping, source hashes and manifest
hashes. `batch.py` executes a registered plan within the approved GPU lease.

- `multi_draft.py`: One Target, multiple Native Drafts. Each request keeps
  its assigned Draft and its persistent KV. The Target batches one Draft lane
  at a time. It does not imply simultaneous execution across the Draft GPUs.
- `shared_draft.py`: Independent Target engines connect to one Draft process.
  The process loads one Native Draft checkpoint plus required Target
  embedding and head parameters. It offsets each Target's logical page range
  into a disjoint physical range. The queue can combine ready batches. The
  synchronous per-Target proxy keeps the Native target-side sampler. The
  lossless CPU path and CUDA IPC paths are different transports. The optional
  mapped controls keep exported buffers. One uses an interprocess event.
  The other uses the blocking packed-control transfer as its sender fence.
  The actor reports cumulative host processing time and payload bytes, not GPU
  active time or link bandwidth.
- `2pd_1v` and `3pd_1v`: The experiment maps a request to its NIXL
  producer. It copies any required remote prefix pages to the correct
  Draft cache once. This adds a measured setup copy and does not remove
  the producer's native Draft initialization.
- Names ending in `_replicas` have private Draft model copies, even when
  they share one physical GPU. These layouts do not prove a shared Draft.

All new pool paths are Greedy and text-only. The experiment does not validate
stochastic exactness. Start with an AR control and capped Stage correctness
cohorts. Check all physical roles, concurrent completions and cancellations
before treating a path as a performance candidate.

Example invocation inside an approved two-GPU lease:

```bash
"$PHASE4_NATIVE_PYTHON" -B -m poc_flashvep.sd_pdv_phase4.serve \
  --gpus 4,5 --method eagle3 --k 5 --layouts agg,pd,pv_d,pd_v \
  --pools "$PHASE4_PROMPT_POOLS" --split screen --workloads w1:0.85 \
  --n 64 --warm 12 --port 23000 --seed 430127 \
  --cache "$PHASE4_CACHE_ROOT" --out "$PHASE4_NEW_OUTPUT"
```

The lease must match the physical devices in the command. The output must
be a new path. Do not attach these workers to TTS-PDV's checkpoint or ports.
Use `--cap 64 --batch-invariant` and the matched AR configuration for the
correctness test. Without the diagnostic cap, the recorded output contract
comes from each registered workload. APC remains off for core controls.

For physical measurements, pass `--profile cupti --activity-lib` with the
pinned Phase II collector and one workload. Use a fixed trace window after
warm-up. Run the prior 5% observer and clean-drift gate with `physical.py`.
The optional deferred-stop worker freezes attribution at the declared
boundary and stops CUPTI after drain. All drift and record checks still
apply. The optional `--profile nsys` two-GPU Native control uses the same
fixed window. Run `nsight_activity.py` on a complete Nsight arm before
`physical.py`. CUDA correlation, UUIDs, clock anchors and the same observer
gate are required. An absent graph-node trace is not a zero demand.
`region.py` emits matched tables. `figures.py` reads those tables and
never interpolates unmeasured cells.

For an aggregate review, use the campaign's raw root and a new output path.
Run the following from the repository root with the pinned analysis Python.

```bash
"$PHASE4_ANALYSIS_PYTHON" -B -m poc_flashvep.sd_pdv_phase4.registered \
  --plans "$PHASE4_RAW/plans" --combine "$PHASE4_RAW/comparison_assembly.json" \
  --out "$PHASE4_REVIEW/comparison_registry.json"
"$PHASE4_ANALYSIS_PYTHON" -B -m poc_flashvep.sd_pdv_phase4.region \
  --runs "$PHASE4_RAW/runs" --comparisons "$PHASE4_REVIEW/comparison_registry.json" \
  --runtime-gates "$PHASE4_RAW/runtime_gates.json" --out "$PHASE4_REVIEW"
"$PHASE4_ANALYSIS_PYTHON" -B -m poc_flashvep.sd_pdv_phase4.contrasts \
  --online "$PHASE4_REVIEW/online.csv" --out "$PHASE4_REVIEW"
"$PHASE4_ANALYSIS_PYTHON" -B -m poc_flashvep.sd_pdv_phase4.physical \
  --runs "$PHASE4_RAW/runs" --out "$PHASE4_PHYSICAL"
"$PHASE4_ANALYSIS_PYTHON" -B -m poc_flashvep.sd_pdv_phase4.figures \
  --online "$PHASE4_REVIEW/online.csv" --regions "$PHASE4_REVIEW/regions.csv" \
  --queue "$PHASE4_REVIEW/queue.csv" --profiles "$PHASE4_PHYSICAL/profiles.json" \
  --replays "$PHASE4_PHYSICAL/replays.json" \
  --runtime-telemetry "$PHASE4_PHYSICAL/runtime_receipts.json" \
  --cases "$PHASE4_CASES" --out "$PHASE4_FIGURES"
```

Raw model checkpoints and GPU traces remain in the campaign archive.
Commit the code, manifests or manifest fingerprints, compact tables,
figures, evidence labels and receipts. Use the exact raw paths in the
final report to reproduce a particular result.

The published artifact bundle has four entry points:

- `artifacts/tables/online.csv` holds per-cohort metrics and the explicit
  evidence scope. `regions.csv` and `repeat_regions.csv` hold the registered
  candidates and independent confirmation status.
- `artifacts/physical/profiles.csv` includes the observer gate, denominators
  and time units. `capture_failures.json` lists missing or unusable captures.
- `artifacts/plans/` and `artifacts/leases/` preserve commands, devices, CPU
  affinity and reservation time. Do not rerun into a completed output path.
- `artifacts/raw_index.jsonl` links to full evidence by relative path and
  SHA-256. Use the raw archive for request receipts and unabridged GPU traces.
