# Six PDV placement motivation cases

This is a 2-GPU Native vLLM screening study. It does not change the Method IV selector.
One panel compares the same physical GPU pair, model revisions, prompts, Search budget and planned open-loop arrivals.
Panels can use different GPU pairs and different workloads. Do not infer a causal effect by subtracting panel values.

## Sources and eligibility

- Cases 1, 4 and 6 use the complete report text and tables from [MultiHiertt](https://aclanthology.org/2022.acl-long.454/). The source revision and manifest fingerprints are in the run evidence. No padding or gold-evidence filter is used.
- Cases 2 and 3 reuse matching four-placement Native traces from the earlier campaigns. No candidate result is replaced with one from a different workload.
- Case 5 repeats the comparison with ThinkPRM-1.5B and the later bounded critique plus separate verdict contract. The archived low-verification-completion controls remain in the CSV. The change does not isolate the effect of any single search or verifier setting.
- The 4.00 req/s Case 1 sensitivity keeps the original 2.50 req/s comparison as the primary panel. Both results are retained.

TTFT is the first internal token in a completed request. TPOT is pooled over completed internal candidate branches with at least two tokens.
Neither is a user-streaming metric. The p95 estimators do not invent timings for failed requests.
The table and the figures show completion and verification loss. An incomplete arm is not promoted as a service winner.
Warm and measurement-time JIT qualifications are retained per arm.
The regime labels are hypotheses. A long prompt or a high token count is not a physical GPU service-time measurement.

## Replay the analysis

```sh
python -B -m poc_flashvep.pdv_six_placement_motivation.analyze \
  --root "$PDVSIX_RUN_ROOT" --out "$PDVSIX_CSV"
python -B -m poc_flashvep.pdv_six_placement_motivation.figures \
  --csv "$PDVSIX_CSV" --out "$PDVSIX_FIGURES"
python -B -m poc_flashvep.pdv_six_placement_motivation.timeline \
  --out "$PDVSIX_TIMELINE" --data "$PDVSIX_TIMELINE_DATA"
```

The matched-source check compares the offer, Search contract, model revisions and physical devices.
The timeline uses the first eight completed and verified matching request indices in Case 2. Its marks are Host RPC intervals, not GPU kernels.
For the test command, invoke `node test_timeline.cjs` with the Chromium shell executable and the rendered dashboard path.
The benchmark launch commands and raw trace paths are archived with the receipts.
