# Phase X: SLO-oriented speculation-aware worker allocation

Run this study from a separate worktree at the Phase IX source pin. The
campaign uses Native P/DV with TP1 workers. The selector chooses a
prefill count, a DV count, and a supported K before the servers start.
It does not change vLLM scheduling or retune the token budget.

1. Use the installed Phase IX Python and runtime for Native arms.
2. Register the physical GPU sets and commands in the raw plans directory.
3. Run `launch` with a plan name. The existing GPU guard restores approved
   burners when a plan ends.
4. Use `records` to filter the earlier histories and load development
   measurements. Run `inputs` with the excluded source groups to seal new
   prompt banks.
5. Evaluate Target AR parity with `correctness`. Use `study` to fit the
   models and seal the choices. A held-out command with changed inputs,
   argument values, or source hashes fails before server launch.
6. Evaluate the measured choices against the locked alternatives.
   Keep physical evidence, reference reproductions, and offline results
   separate. Full prompt and output token arrays stay in the raw archive.

## Analysis entry points

Run each entry point with `python -m poc_flashvep.sd_pdv_phase10.NAME`.
Use a new output directory when repeating an analysis.

| Entry point | Input and output |
|---|---|
| `records`, `inputs`, `mixed` | Validated historical cohorts, disjoint document banks, and a two-length-class bank. |
| `correctness`, `headroom`, `study` | Full-sequence Target AR gates, matched development headroom, and immutable held-out decisions. |
| `heldout` | Locked serving receipts, paired start comparisons, model errors, and a measured-candidate oracle. |
| `architecture` | Fixed or development-tuned P/DV comparisons with Agg, and offline joint SLO sensitivity. |
| `motivation` | Qualified QPS cohorts from the Phase VIII physical accounting tools. |
| `external_eval` | Separate official-runtime, same-TP correctness, and common-platform evidence. |
| `plotting` | Qualified figures in PNG and vector PDF, with captions and an HTML index. |
| `release` | GPU reservations, reproduction arguments, source checksums, and checkout preservation. |
| `bundle` | Rebuild the Phase X tables and figures without launching a GPU run. |
| `publish` | Export prompt-free aggregate tables and figures from the analysis bundle. |

The external harnesses use `external`, `spectre`, and `swift`. Do not start
them outside a registered GPU lease. Their model, precision, transport, and
serving contracts can differ from the common platform.

The raw archive contains the registered lease plans and the exact command
receipts. To rebuild the analysis, give `bundle` the Phase X directory as
`--raw`, the historical Phase VII, VIII, and IX archive directories as
`--phase7`, `--phase8`, and `--phase9`, and `RAW/history_audit_initial`
as `--historical`. Use a new directory for `--out`. On the original host,
add `--with-preservation` to verify worktrees, the resume file, and the
recorded burner receipt. It does not change GPU or process state.

See [Method](METHOD.md), [Evaluation](EVALUATION.md), the
[cost definitions](cost_definition.md), and the [upstream audit](UPSTREAM.md).
