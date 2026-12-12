# Phase IX: Speculation-aware streaming scheduling

See [the scheduler design](scheduler_design.md) for the execution and
evidence contracts. The raw experiments live outside Git. Use the
registered commands and GPU lease receipts for each matched run.

1. Run `inputs` with the original split manifests and the **actual**
   Phase VII fitted history files. Exclude both original source IDs and
   prompt hashes. Use a fresh destination.
2. Refit the frozen M1 model with `deployment --archive`. The script
   stops if a held-out prompt overlaps training or if coefficients differ.
3. Run development arms with `batch` and the approved GPU guard. The
   `serve` wrapper accepts both fixed and adaptive scheduling policies.
   Keep Batch-invariant correctness separate from timing.
4. Use `deployment --prior --raw --qualified` to choose from measured
   development candidates. Freeze command options and exact source
   hashes with `study_plan --stage core` and `locking --agenda`.
   This step reads no test outcomes. The optional secondary stage
   reads only the 2-GPU development cohorts and uses its own input lock.
5. Use `locking --emit` to generate the GPU plan for each locked arm.
   The serving wrapper refuses changes to the lock, inputs, source, or
   command. Preserve failed arms.
6. Run `evaluation`, `locking` without emit options, and `sensitivity`
   after execution. Pair runs by prompt, arrival, and GPU set first.
   Keep measured execution and the offline oracle separate.
7. Run `plotting` and `archive` with fresh output paths. The release
   omits raw prompts and generated token arrays.

Use `python -B -m unittest discover -s poc_flashvep/sd_pdv_phase9 -t .`
in the pinned vLLM environment. The runtime tests check the installed
scheduler source digest and the prompt-only guard with no free slots.
The other tests check the separation of candidate data and the held-out lock.
