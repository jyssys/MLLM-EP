# Phase II confirmation protocol

Freeze this protocol before the independent DFlash evaluation. The pilot records do not count as confirmation.

Use the new LongBench manifests under `sd-pdv-phase2-20261210/holdout`. These manifests exclude Phase I sources and Phase II screening sources. Use the first eight items for warm-up. Use the next 128 items in each matched start. Repeat server starts, not unique questions.

Keep DFlash K15, BF16, V2, the batch-invariant path, and the existing SLO. Use W4 (1,024/512) at 0.90 req/s and W6 (natural EOS) at 1.65 req/s. These offered rates are the screening rates. They do not represent the sustainable maximum capacity.

For each start, run Agg SD, P/DV, PV/D, and PD/V. Keep the same GPU pair and arrival seed across the four arms. Use seeds 762201, 762202, and 762203 for independent starts. Record the actual GPU and CPU affinity for each start.

Compare full token IDs against the matched Native SD output. Report exact agreement and any change in accepted or proposed work. Report the separate AR correctness controls. Do not promote an arm that fails the output contract.

Order placements by the predefined SLO goodput for the overall comparison. Use lower E2E p95 to resolve ties within 2%. Report TTFT and TPOT rankings separately. An improvement in one metric does not establish an overall crossover.

Require a 15% paired-median improvement in TPOT p95 or SLO goodput for promotion against the strongest matched Native SD arm. Reject a candidate that is more than 25% and more than 250 ms worse in TTFT p95. Also reject a candidate that loses more than 10% in E2E p95 or has a lower completion rate. Check the direct per-start results. Do not apply this promotion rule to isolated phase replay.

Do not count the same output as a new comparison if two labels use the same execution. Treat any later change in profile configuration, code, or selection rule as a new test.
