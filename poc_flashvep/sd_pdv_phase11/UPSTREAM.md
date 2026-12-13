# Official and common-platform baseline audit

Preserve the environment and the failed checks from the
[Phase X audit](../sd_pdv_phase10/UPSTREAM.md). Use a separate diagnostic
scope if a check changes the backend, collective, or graph mode.
Do not place a correctness or environment hold in a speedup ranking.

| System | Sources | Starting point |
|---|---|---|
| MineDraft | [Paper](https://proceedings.mlr.press/v306/tang26w.html), [repository](https://github.com/electron-shaders/MineDraft) | Pin `272c8556797495fe9c9f6a3008337bcd5cc2d031`. The prior run used the official TP2 Target and separate Draft path. TETRIS ran in a reduced-sequence diagnostic. Graph and Target AR parity remain open. |
| StarSD | [Paper](https://arxiv.org/abs/2601.21622), [repository](https://github.com/NICE-HKU/StarSD) | Pin `3a661336ca123c273d983e2963e70b9c3dabc837`. The prior reproduction served 128 requests. Shared process ownership does not prove merged Draft batching. |
| SwiftSpec | [Paper](https://arxiv.org/abs/2506.11309), [repository](https://github.com/ByteDance-Seed/SwiftSpec) | Pin `d1697270050fb184d0b270f83592d30523ae64a0`. Reuse the converted AWQ checkpoints without changing the Phase X archive. A prior Draft rank failed after Graph capture. A single-query result does not measure multi-request capacity. |
| SPECTRE | [Paper](https://arxiv.org/abs/2605.08151), [public PR](https://github.com/sgl-project/sglang/pull/22272) | Preserve the PR pin. Score Main and Secondary services separately and count both in combined GPU use. Do not rank this result against a different single-service contract. |

The common platform has two TP families. Use pure Agg+TP and PV/D+TP.
Only compare equal physical budgets. Do not add Agg TP3 or TP5 to this
Qwen3-8B matrix. Keep TP4 on hold until independent same-TP Target AR
runs and the associated speculative path pass.

The pinned MineDraft tree has an MIT license. SwiftSpec and the
SGLang SPECTRE tree have Apache 2.0 licenses. The audited StarSD tree
has no license file. Do not redistribute that tree, its local patch,
or its weights. The campaign uses the existing private copies.

The SPECTRE pull request was closed when audited. The retained
reference is `1a8520879c53462b7ac1861d3aad7de4bf5860d4`.
It is not a released upstream SGLang baseline. Its source has a
Target TP communication path. That is not a TP correctness result.

StarSD assigns a communication thread to each Target client and
uses a shared inference engine. This does not show a merged Draft
forward. The SwiftSpec repository has a web demo and a single-query
benchmark. The campaign uses the local benchmark. It does not
expose the web demo or treat that demo as a qualified QPS sweep.
