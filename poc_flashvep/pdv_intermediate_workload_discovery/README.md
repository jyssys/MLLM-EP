# Realistic intermediate verification workloads

This Native vLLM study measures verifier work, Search quality and placement separately. It reuses the project’s Native serving entry points. No independent serving engine is included.

The [specification](../reports/pdv_realistic_intermediate_verification_workload_spec.md) defines the quality, measurement and workload gates. The [measurement revalidation](../reports/pdv_verification_measurement_revalidation.md) identifies the historical source traces. The [stage measurements](../reports/pdv_stage_computational_batching_characterization.md) separate GPU activity, RPC latency and structural estimates.

## Artifact layout

- External run root on the research host: `/home/esjung/external/pdv-intermediate-verification-20261207`.
- `workloads/` contains the disjoint dataset manifests and their split receipts.
- `design/` contains the Native suite definitions and preregistered comparison receipts.
- `jobs/`, `leases/` and each run directory retain the exact commands, GPU UUIDs, Native server logs and raw request or kernel traces.
- The shared GPU lock registry is `/home/esjung/external/pdv-uncertainty-aware-20261207/gpu_locks`. The approved reservation guard owns all starts and stops and restores the Burner.

## Reproduce the analysis

Run these commands from this worktree. Use the project's Python environment with NumPy, Matplotlib and the Native client dependencies. Select new output paths. The commands do not change the evidence files.

```bash
MODULE=poc_flashvep.pdv_intermediate_workload_discovery
RUN_ROOT=/home/esjung/external/pdv-intermediate-verification-20261207
DENSE_RUN_ROOT=/home/esjung/external/pdv-dense-motivation-20261205
PDVI_RECON="$(mktemp -d /tmp/pdvi_reanalysis.XXXXXX)"

python -B -m "$MODULE.trace_audit" --dense-root "$DENSE_RUN_ROOT" \
  --out "$PDVI_RECON/five_raw.json"
python -B -m "$MODULE.collect" --root "$RUN_ROOT" \
  --out "$PDVI_RECON/summary.json"
python -B -m "$MODULE.device_series" \
  --receipt "$RUN_ROOT/pdvi_m1_device_s1/result.json" \
  --out "$PDVI_RECON/device_series.json"
python -B -m "$MODULE.device_series" \
  --receipt "$RUN_ROOT/pdvi_m1_full_window_device_s2/result.json" \
  --out "$PDVI_RECON/device_series_full.json"
python -B -m "$MODULE.feedback_audit" \
  --scope "$RUN_ROOT/pdvi_think15_feedback_replay_s1" \
  --out "$PDVI_RECON/feedback_fixed.json"
python -B -m "$MODULE.figures" --summary "$PDVI_RECON/summary.json" \
  --audit "$PDVI_RECON/five_raw.json" --out "$PDVI_RECON/figures" \
  --run-root "$RUN_ROOT" --timeline-run pdvi_m1_device_s1/native/profile \
  --queues pdvi_m1_logical_heldlong_s1 \
  --continuum pdvi_think15_tts_s1 --continuum /profile.json.gz \
  --quality pdvi_think15_qual_cal_s1 \
  --curve "$RUN_ROOT/pdvi_g8_phase_curve_s1/closed_wave_curves.json" \
  --curve "$RUN_ROOT/pdvi_prm_phase_curve_s1/closed_wave_curves.json" \
  --curve "$RUN_ROOT/pdvi_think15_phase_curve_s1/closed_wave_curves.json"
python -B -m "$MODULE.viewer" --root "$RUN_ROOT" \
  --summary "$PDVI_RECON/summary.json" \
  --out "$PDVI_RECON/pdv_intermediate_workload_interactive.html" \
  --run pdvi_m1_device_s1/native/profile --run pdvi_think15_tts_s1/gen_v/bon2 \
  --run pdvi_m1_full_window_device_s2/native/profile \
  --device-timeline "$PDVI_RECON/device_series.json" \
  --device-timeline "$PDVI_RECON/device_series_full.json"
python -B -m "$MODULE.advisor_pdf" \
  --source poc_flashvep/reports/pdv_intermediate_workload_advisor_summary_en.md \
  --out "$PDVI_RECON/pdv_intermediate_workload_advisor_1page.pdf"
python -B -m unittest "$MODULE.test_contracts"
```

The visualizations retain their source values as CSV. The viewer is self-contained. It shows the assigned GPU for each Host RPC and a separate CUPTI panel where a qualified kernel trace exists. No browser network request is required.

The figure files in this branch are the advisor release. The commands above generate a minimal reproduction. The evidence index records source paths, GPU scopes and code fingerprints for the full release.

## Evidence rules

- Host critical path measures exposed request time. It includes network and queueing time. Do not treat it as GPU service demand.
- Device activity is the union of observed kernel intervals on each physical GPU. Do not add overlapping intervals twice. Do not claim a physical phase share if activity cannot be assigned unambiguously.
- Native stage curves process fixed waves. They do not prove sustained Open-loop capacity.
- Fixed feedback replay retains future candidate lengths from the source trace. It is not live reasoning. The queue figures show outstanding RPCs and Native sequence waiting time separately.
- For parallel workflows, run the placement comparison on the same physical GPU set within each paired start. A separate server-start unit is not a new unique problem for accuracy.
