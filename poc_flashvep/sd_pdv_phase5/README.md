# SD-PDV Phase V

The experiment keeps the original Native V2 baseline and the Phase IV
worktree. New Runtime code is in this directory. Raw receipts are in
`/home/esjung/external/sd-pdv-phase5-20261211`.

## Runtime paths

- `native_tp.py` assigns disjoint physical GPUs to Native TP groups.
  More than one group is a deployment with independent Target replicas.
  `weight_audit.py` distinguishes per-rank Target and Draft parameter storage.
- `pipeline.py` extends the Phase III in-process runner. It retains a bounded
  ring of Draft inputs. It submits Draft work on a separate host thread.
- `actor_pipeline.py` keeps a persistent external Native Draft actor.
  It admits at most two outstanding Target cohorts. A ready message identifies
  the requests in one completed Draft transaction. The Target never uses the
  temporary proposal placeholder as a ready proposal. A cancelled request
  retains its pages until that transaction retires.
- `ready_wait.py` changes only the existing idle wait when a Draft reply is
  pending. It wakes on the ready datagram. It does not change arrival times.
- `shared_actor.py` separates FIFO, opportunistic and bounded collection.
  `peer_control.py` stages metadata on a persistent peer buffer and waits for
  the specific staging event. The underlying proposer and verifier are Native.
  The optional host-only reply avoids sending CPU proposal IDs to the
  Target device and back before the scheduler consumes them.
- `confirmation.py` pairs measured starts by physical GPU set, offered
  count, prompt order, arrival schedule and seed. Its timing summaries
  use the median and range across server starts, not pooled requests.

The event-aware path supports text Greedy requests. It does not establish
stochastic exactness. Static batch and memory knobs do not change the
registered output budget. See [EVALUATION](EVALUATION.md) for the gates and
[UPSTREAM](UPSTREAM.md) for the difference from the upstream projects.

## Reproduce a registered arm

Use the plan and its corresponding reservation receipt from the recorded
campaign. Check that the GPUs are currently available. The reservation
tool recognizes only the approved burner. It does not stop other work.

```bash
PHASE5_RAW=/home/esjung/external/sd-pdv-phase5-20261211
PHASE5_VLLM=/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/bin/python
PHASE5_LEDGER=/home/esjung/.venvs/looped-pd-abc/bin/python

"$PHASE5_VLLM" -B -m unittest poc_flashvep.sd_pdv_phase5.test_phase5
"$PHASE5_LEDGER" -B -m poc_flashvep.sd_pdv_phase5.review \
  --root "$PHASE5_RAW" --out "$PHASE5_RAW/review_new" --physical \
  --exclusions poc_flashvep/sd_pdv_phase5/artifacts_config/runtime_exclusions.json
```

The `plans/*.json` files specify exact offered requests, arrival seeds, GPU
IDs and controls. Each `plans/*.results.jsonl` records the realized command.
For a replay, register a fresh deadline and a new output path. Do not use
the expired campaign deadline or write into the original artifacts.
An arm's `phase5_source_sha256.json` identifies the code it loaded. Each
`plan.json` records its actual devices and Native server command. Read
`reference_invocation.json` instead for upstream probes. Those probes
are not input to the main serving comparison.

Use `figures.py` with the exported views and review directory. Its matched
panels check both the prompt order and the offered arrival schedule. It
does not interpolate unmeasured regions. Preserve the raw kernel traces
outside Git and use the receipt index to verify them.

The release includes the derived data needed to regenerate the published
panels without server logs or a GPU:

```bash
ARTIFACTS=poc_flashvep/sd_pdv_phase5/artifacts
REGISTRY=poc_flashvep/sd_pdv_phase5/artifacts_config
"$PHASE5_LEDGER" -B -m poc_flashvep.sd_pdv_phase5.confirmation \
  --analysis "$ARTIFACTS" --cells "$REGISTRY/matched_cells.json" --out /tmp/sd_pdv_phase5_confirmation
"$PHASE5_LEDGER" -B -m poc_flashvep.sd_pdv_phase5.figures \
  --analysis "$ARTIFACTS" --views "$REGISTRY/views.json" --out /tmp/sd_pdv_phase5_figures
```

The release contains the [evaluation tables and figures](artifacts/) and
the [Korean research report](../reports/sd_pdv_phase5_runtime_equalization_and_strong_baseline_summary.md).
Use the recorded exclusions when preparing comparative tables. Keep
the raw SLO metrics of excluded paths for failure analysis.
