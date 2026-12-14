# SD-PDV Phase XIII

Investigate structure that exists because Prefill and DV run on different workers. Use two physical H100s per serving test. Keep recurring Draft and Verify local to DV. Do not change model weights, steady-state K, or the 8192 token budget.

Read [Discovery](DISCOVERY.md), [Method](METHOD.md), [Evaluation](EVALUATION.md), and [Upstream](UPSTREAM.md).

Read [the report](../reports/sd_pdv_phase13_structural_alpha_discovery_summary.md) for the final verdict. The [candidate registry](CANDIDATE_REGISTRY.md) links the alternatives to their evidence.

The guarded campaign registers a maximum time for each GPU reservation. It only stops recognized burner sessions. It puts logs, profiles, and request arrays in `/home/esjung/external/sd-pdv-phase13-20261214/`. The public results contain summaries and bounded evidence rows.

Use the command from the corresponding `plans/*.json` in the archive. Use the recorded checkpoint and input hashes. Do not rerun with the same reservation name. The guard records the active physical GPU IDs and restores the burner after every reservation.

Use `python -B -m poc_flashvep.sd_pdv_phase13.release collect --out <new-directory>` to rebuild core evidence from the retained archive. Run the `plotting` module with that directory to render the observed figures.
