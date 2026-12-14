# Phase XI: Heterogeneous speculation in Native P/DV

This experiment gives each DV worker one fixed speculation length. A
request keeps its assigned DV worker until completion. Native NIXL sends
the Prefill KV descriptor. The request router does not change its contents.

Use an isolated worktree. Register each GPU command in an exclusive lease.
The lease uses the approved burner guard. It restores the burner when the
lease ends and does not interrupt a foreign or paused process.

The raw archive stores exact commands, source hashes, model revisions,
failed runs, request receipts, and the evaluation lock. Do not commit
checkpoints, prompt text, full token arrays, or upstream source to this branch.

See [Method](METHOD.md), [routing](routing_design.md), [evaluation](EVALUATION.md),
[physical costs](cost_definition.md), and [baseline audit](UPSTREAM.md).

The archive is `/home/esjung/external/sd-pdv-phase11-20261214`.
Use `launch` with the registered plans in `plans/`. The `stage`
entry point makes the input-time selection lock after its
correctness prerequisites finish. It does not use held-out results.
Use `controller` to detach a CPU-only stage or confirmation from an
interactive command session. Its receipts are in `controllers/`.
The `confirm` entry point repeats the pre-declared measured capacity
bracket with the same deployment and a different arrival seed.
The `loadaware` entry point uses the nearest development load to select
a configuration. It reports these selections separately from the fixed
deployment. It registers a serving contrast only when the selected
configuration changes.

Use `evaluation --raw <archive> --out <new-dir> --lock <selection-lock>`
for the serving tables. Repeat `--lock` for independent starts.
Use `motivation` for paired physical evidence. Use `components` for
separately qualified KV and D/V observations. Use `profiles` for class and
K summaries after serving analysis. Use `legacy_controls` for the Phase X
policy replay on the homogeneous development candidates. Use `startup` for
worker-reported graph and KV initialization times. Use `plotting` for PNG/PDF.
Pass `--phase8-tables` with the archived Phase VIII `tables_final/` directory
to update the load panel of the multi-factor figure. This step preserves
the Phase VIII source files and records their hashes.
Pass `--history` with the output directory from `history_analysis` to plot
the offline ranking of measured development candidates.
`release` writes the GPU ledger and raw SHA-256 inventory. It verifies
checkout preservation and eight-GPU fresh generation before publication.
