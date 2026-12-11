# Phase VI measurements

This directory adds observers to the pinned Phase V runtime. It does not
add a scheduler. It does not modify the existing Native installation,
Phase V receipts, or the TTS-PDV checkpoint.

## Reproduction

Use the model snapshots and Native Python installation in the final
report. Reserve the exact physical GPU set before starting a plan.
The reservation tool rejects unknown GPU owners. It restores approved
burners after the owned experiment releases the GPUs.

The release records the plan, executed command, environment overrides,
prompt and arrival fingerprints, and source hashes. The raw run keeps
the invocation, worker plans, actual HTTP receipts, event records,
CUPTI CSV and range maps. Worker plan secrets remain local.

The harness can reproduce a selected run with the same experiment
entry point and arguments in `executed_invocations.jsonl`. Use a fresh
output directory and the recorded GPU set. Do not overwrite a receipt.
The observer accepts these modes:

- `--observer off`: Ordinary open-loop serving.
- `--observer host`: Full-request host accounting in Clean/Profile/Clean.
- `--observer cupti`: Warm steady-window device activity with paired cleans.

Use `--batch-invariant` only for the registered Greedy or observer
contract. Ordinary serving results remain separate. An injected delay
is diagnostic. It is not the cost of the natural transport.

The following CPU commands do not start inference workers:

```sh
python -B -m poc_flashvep.sd_pdv_phase6.review \
  --raw /path/to/raw --cases review_cases.json --out /path/to/review
python -B -m poc_flashvep.sd_pdv_phase6.evidence \
  --root /path/to/raw --out /path/to/tables \
  --qualifications online_qualifications.json --slo-sensitivity
python -B -m poc_flashvep.sd_pdv_phase6.figures \
  --inputs figure_inputs.json --out /path/to/figures
```

`review` joins only explicitly registered comparison arms. `evidence`
does not rank unregistered paths. SLO threshold sensitivity is an
offline calculation over request timings, not a new serving run.
The figures distinguish qualified data, diagnostics and conceptual
illustrations. See [EVALUATION.md](EVALUATION.md) for each time boundary.
