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
