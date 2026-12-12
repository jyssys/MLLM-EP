# Phase VIII measurement campaign

This package extends measurement. It does not change the scheduler or
select a deployment. See [the cost contract](cost_definition.md).

## Data and execution

The raw archive is `/home/esjung/external/sd-pdv-phase8-20261212`.
Use the archive's GPU plans and receipts for the exact executed commands.
Every paired profile uses the same physical GPU reservation.
The reserved GPU set excludes the interrupted, approved burner.
Restore the burner when the reservation ends.

The runner uses Phase VI serving and the pinned Phase VII software.
The extended worker marks remote control packing and unpacking.
It does not add a synchronization call.
The peer-control observer uses the existing peer runner.
It does not change the tensor exchange.

The fixed-length bank uses the pinned LongBench-v2 inputs from Phase VII.
Discovery and confirmation use disjoint source groups.
Input variants keep the document head and original tail.
The bank retains both full source and cropped prompt hashes.
Do not publish the prompt or output tokens from the raw archive.

The Natural-EOS TP1 AR check keeps the original prompt and output cap.
`natural_reference --source PATH --warm N --out DIR` builds a unique-prompt
reference bank. The registered one-GPU run uses this bank after the load
and layouts are fixed. Use its tokens only for correctness. Its load and
queue state are not performance baselines for multi-GPU serving.

## Reproduce the analysis

Use a fresh destination for each command.

```sh
phase8_raw=/home/esjung/external/sd-pdv-phase8-20261212
phase8_output=$(mktemp -d)
python -B -m poc_flashvep.sd_pdv_phase8.review \
  --raw "$phase8_raw" --out "$phase8_output/accounted" --workers 3
python -B -m poc_flashvep.sd_pdv_phase8.correctness \
  --raw "$phase8_raw" --out "$phase8_output/correctness"
python -B -m poc_flashvep.sd_pdv_phase8.summary \
  --raw "$phase8_raw" --accounted "$phase8_output/accounted" \
  --correctness "$phase8_output/correctness/same_tp_reference.json" --require-target-ar \
  --representative confirm_bridge_1k1024_r2 \
  --interaction interaction_o128_low_short_capture interaction_o1024_low \
    interaction_o128_high interaction_o1024_high_short_capture \
  --factorial output_by_load_original interaction_o128_low interaction_o1024_low \
    interaction_o128_high interaction_o1024_high \
  --factorial output_by_near_capacity interaction_o128_q070 interaction_o1024_q070 \
    interaction_o128_high interaction_o1024_high_short_capture \
  --factorial input_by_output_fixed_pair sweep_in_i4k interaction_i4k_o1024 \
    sweep_in_i8k interaction_i8k_o1024_on_input_pair \
  --factorial k_by_load interaction_k7_q020 sweep_load_q020_short_retry \
    interaction_k7_q080 sweep_load_q080 \
  --out "$phase8_output/tables"
/home/esjung/.venvs/looped-pd-abc/bin/python -B -m poc_flashvep.sd_pdv_phase8.plotting \
  --results "$phase8_output/tables/results.json" \
  --accounted "$phase8_output/accounted" --out "$phase8_output/figures" \
  --representative confirm_bridge_1k1024_r2 --acceptance-run sweep_in_i8k
```

Pass the four registered run names to `summary --interaction`, in
short/low, long/low, short/high, long/high order.
Use `--factorial LABEL CELL_A0_B0 CELL_A1_B0 CELL_A0_B1 CELL_A1_B1`
for each registered secondary four-cell comparison. A missing or
non-qualified cell stays unmeasured.
Pass the frozen confirmation run to `plotting --representative`.
The plotter leaves unsupported estimates blank.
It does not impute a physical boundary for unobserved cycles.

Use `online_pair` for an ordinary-serving latency comparison. It requires
equal request positions, prompt hashes, and relative arrivals. This tool
does not use a GPU profile to explain ordinary-serving latency.
Use `--label` to distinguish the original, held-out and budget-change
comparisons in the release.

Use `attribution --accounted` for the physical account. It reports ratios
of paired sums with positive latency-gap denominators. Other requests,
including negative gaps, remain available in the full paired table.
Pass `--qualification` with the release receipt to apply the same-TP
Target AR gate to the attribution labels.

Use `archive --raw --tables --figures --out` to build a compact release.
It retains the raw file hashes and GPU use. Prompt and output token
payloads remain in the raw archive, not in the release.

Run the unit checks with
`python -B -m unittest poc_flashvep.sd_pdv_phase8.test_accounting`.
