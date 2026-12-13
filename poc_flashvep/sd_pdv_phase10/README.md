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

See [Method](METHOD.md), [Evaluation](EVALUATION.md), the
[cost definitions](cost_definition.md), and the [upstream audit](UPSTREAM.md).
