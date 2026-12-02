# Reproducing the phase straggler study

The [experiment contract](../reports/sd_phase_straggler_poc_spec.md) defines the SLOs, request states, calibration split and observability guard. The raw archive contains the exact JSON plans, hardware receipts, benchmark argv, input identities and hashes. Restore the native checkpoint and runtime directories recorded in `campaign_environment.json`. The fixed-width predecessor documents how to reconstruct the original WildChat, GovReport, document, repository issue and controlled serving ledgers. [Dataset reproduction](../fixed_k_sd_crossover_boundary/README.md)

Run from this worktree. Each epoch verifies the existing H200 burners, leases only its specified devices and restores those burners on exit. Each server uses the pinned speculative model and an identical target cache block count. Epoch names are unique within a raw root. A second independent restart uses a new epoch name. The archive's `*-receipts.jsonl` gives the checked workload SHA for each launch.

```bash
server=/home1/irteam/MLLM_PD
raw="$server/h200_sd_phase_straggler_runs"
study=poc_flashvep/sd_phase_straggler_discovery
module=poc_flashvep.sd_phase_straggler_discovery
export PYTHONDONTWRITEBYTECODE=1

python -m "$module.campaign" "$raw/dp1-pressure.json" "$raw"
python -m "$module.campaign" "$raw/dp2-pressure.json" "$raw"
python -m "$module.campaign" "$raw/dp4-pressure.json" "$raw"

bash "$study/run_physical.sh" native-state-dflash 5 dflash
bash "$study/run_physical.sh" native-state-eagle3 5 eagle3
bash "$study/run_physical.sh" native-state-ar 5 ar

python -m "$module.analyze" "$raw" "$raw/analysis/online.json"
python -m "$module.externality" "$raw" "$raw/analysis/online.json" "$raw/analysis/externality.json"
python -m "$module.physical_analysis" "$raw" "$raw/analysis"
python -m "$module.delivery_analysis" "$raw" "$raw/analysis/delivery.json"
python -m "$module.scope_analysis" "$raw" "$raw/analysis/online.json" "$raw/analysis/scopes.json"
python -m "$module.compare" "$raw" "$raw/analysis/online.json" "$raw/analysis/paired.json"
python -m "$module.figures" --analysis "$raw/analysis" --out "$raw/figures"
```

`--phase-pressure` adds one bracketed capture of the stock phase policy. `--delivery-clock` also captures engine-output processing, the SSE send boundary and aiohttp's response parser. It has a separate measured guard. `--phase-scope-stride 32` samples native operator durations. `--poll-gpu` adds selected NVML GPM counters in the observed window. Use `--timeline` with the analysis command when producing per-worker iteration plots. It expands the timing JSON and can be restricted to a subset with `--select`.

The profiled deadline arm uses `--phase-control deadline --phase-cost-table <calibration>` from the completed physical replay. The bounded intervention uses `--phase-control bounded-drain`. `--replica-routing service-time --service-cost-table <calibration>` uses measured stage costs and actual stream progress at the decision point. `route_costs.py` fits these inputs from an independent stage receipt and a guarded DP1 calibration. Each comparator uses the same open-loop offsets and original output budget. [Admission and placement definitions](../reports/sd_phase_straggler_poc_spec.md#comparators-and-promotion)

Rebuild the DP4 matched assignments from the original ordered document/conversation mix. `routing-baselines.json` contains the exact path and both offered rates. `placement_calibration_receipt.json` records the verified source hashes and prompt overlap with calibration. The assignment table checks the source SHA and cohort size before the server starts.

~~~bash
prior="$server/h200_fixed_k_boundary_runs"
mixed="$prior/workloads/wild-boundary/controlled/docs-chat-out512-seed261231-mixed.json"
python -m "$module.placement_control" "$mixed" "$raw/completion-placement-dp4.json" --replicas 4 --n 128
python -m "$module.route_costs" --stages "$prior/analysis/stage-wild.json" \
    --phase "$raw/analysis/pre-routing-calibration.json" --method dflash --by-stratum \
    --out "$raw/analysis/route-dflash-strata.json"
python -m "$module.campaign" "$raw/routing-baselines.json" "$raw"
python -m "$module.campaign" "$raw/admission-phase64.json" "$raw"
python -m "$module.campaign" "$raw/admission-deadline.json" "$raw"
python -m "$module.campaign" "$raw/admission-bounded-drain.json" "$raw"
python -m "$module.campaign" "$raw/delivery-controls.json" "$raw"
python -m "$module.campaign" "$raw/pressure-scope-lite.json" "$raw"
~~~

The last plan records the guard-passing stride-64 observer, repeated four-worker endpoints, packed 2P2D/3P1D/1P3D, the mean-service and deadline controls, and the native statistics contrast. Event-loop timing requires `--delivery-clock --delivery-loop-clock`. `--decode-no-log-stats` changes packed decode workers only, and `--aggregate-no-log-stats` changes the replicated frontend. All generated `*_command.json` receipts verify the effective native flags.

Re-evaluate the reference summaries with `rouge-score==0.1.2` and the recorded model and source versions. The score and token checks compare exact original request indices. The native teacher replay uses real common prefixes and the two observed next-token choices. It evaluates single-token, verification-only and mixed verification shapes at the same prefix.

~~~bash
quality=poc_flashvep.fixed_k_sd_crossover_boundary.quality
gov="$prior/workloads/natural/govreport-ordered-long.json"
ar="$raw/pressure-dp4-dense-dp-ar-k0/result"
eagle="$raw/pressure-dp4-dense-dp-eagle3-k3/result"
dflash="$raw/pressure-dp4-dense-dp-dflash-k15/result"

python -m "$quality" --trace "$gov" --sources "$prior/sources" \
    --model "$server/h200_resource_pd_runs/models/qwen3-8b" --sample 128 \
    --ledgers "$ar/govreport_clean_before/requests.jsonl" "$ar/govreport_clean_after/requests.jsonl" \
    "$eagle/govreport_clean_before/requests.jsonl" "$dflash/govreport_clean_before/requests.jsonl" \
    --out "$raw/analysis/govreport-quality.json"

python -m "$module.teacher_prefixes" --before "$ar/govreport_clean_before/requests.jsonl" \
    --after "$dflash/govreport_clean_before/requests.jsonl" --trace "$gov" --draft-tokens 15 \
    --out "$raw/workloads/replay-dflash-divergence.json"
PDSD_RUN_ROOT="$raw" bash poc_flashvep/chunked_prefill_sd_coexecution/run_physical.sh \
    replay-teacher-dflash dense dflash --divergence "$raw/workloads/replay-dflash-divergence.json"
~~~

The full input, target-output and draft token ledgers stay in the raw experiment directory on the host. A new same-token join and output comparison can use those full ledgers or an exact native replay. The archive contains the clocks, shapes, counts, output hashes, input receipts, figure input reductions, environment, commands and failures. Repack it with `python -m "$module.archive" --root "$raw" --out "$study/results"`. [Verified archive manifest](results/raw.manifest.json), [Rendered figures](results/figures/)
