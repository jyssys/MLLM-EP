# SD-PDV unified communication motivation

This package measures the one-time KV handoff in optimized Native P/DV and
the repeated Draft–Verification boundary in Graph PV/D. It does not select a
new deployment method. The three arms retain the same physical GPU budget,
matched prompts, open-loop arrivals, model revisions, K, BF16, TP1, CUDA Graph,
chunked prefill and an 8,192-token batch budget. APC is off.

- **A:** Phase XIII's Native P/DV with DFlash context-KV or EAGLE3 prefix-KV-only preparation.
- **B:** The existing direct, packed Graph PV/D. The Draft GPU looks up its local embeddings.
- **C:** The same Graph PV/D with the DFlash embedding matrix absent during
  timed serving. The PV GPU looks up one varying bonus token per request.
  Its vector travels in the existing feature frame. The Draft side keeps
  one constant mask vector, not a vocabulary matrix. Its local LM head remains.

C does not emulate a separate embedding RPC. It uses no added request message.
It is an ablation of the retained embedding matrix, not an optimization of B.
The native loader transiently creates the original replica at startup before the
ablation releases it. Report resident bytes separately from sampled peak VRAM.
EAGLE3 OFF is unsupported here. EAGLE3 would need its newly proposed autoregressive
token IDs before it could look up the next embeddings on the PV GPU.

## Reproduction

Use the pinned environment and the Phase VIII workload cache. See
[Phase XIII](../sd_pdv_phase13/README.md) and [Phase VIII](../sd_pdv_phase8/README.md).
Environment on the measurement host:

| Component | Version or revision |
|---|---|
| Target, Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| DFlash, z-lab/Qwen3-8B-DFlash-b16 | `9b41424b7109f9c5413454f481b09a82b85333f4` |
| EAGLE3, AngelSlim/Qwen3-8B_eagle3 | `9629dfce7a4a10564dd48d3e5485c3976095653c` |
| Runtime | vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1 |
| Device | H100 SXM 80 GB; NV18 between each tested GPU pair |

The raw root is `/home/esjung/external/sd-pdv-unified-motivation-20261215`.
The reservation wrapper is **host-specific**. Review its paths, inventory,
saved burner approvals, protected checkout and deadline before you use it.
Do not reuse the recorded epoch or GPU ownership state on a different server.

```bash
# CPU-only replay on a machine that has the raw archive.
python -B -m poc_flashvep.sd_pdv_unified_motivation.assemble \
  --raw /path/to/sd-pdv-unified-motivation-20261215 --out /path/to/new-tables
python -B -m poc_flashvep.sd_pdv_unified_motivation.figures /path/to/new-tables
```

On the original measurement host, `matrix freeze` records the workload hashes.
`matrix run --gpus 0,1 --cpus 0-23 --port 28100 --tag repeat primary:abc`
executes the three profile arms sequentially on one pair. Each lease is bounded,
cleans up its own processes, and restores the approved burner for its pair.
`primary:ar` executes the independent same-TP reference. `--observer off`
runs the general serving mode. The baseline and ablation switch uses
`serve --embedding on|off`. The captured launch arguments and source hashes
are in the raw run receipts. Use new output paths for assembly and plotting.

Use `matrix run --observer off --nvlink … primary:abc` for a companion clean
run with read-only, aggregate NVLink counters. It does not produce
request-attributed physical link counts. Use `--observer off
--verify-live-embedding … primary:c` to compare live OFF graph input rows
against lookup of the engine's actual token IDs. This check waits for results
and is never part of the timing comparison. `--nsight … primary:b` and
`--nsight … primary:c` collect the packed frame endpoints. The
`--nsight-graph-only … primary:a` collector captures NIXL device copies without
tracing every CUDA Graph node. The main comparison uses these traces only
after observer, output, endpoint and common-cohort checks.

Use separate compile caches for different draft models and K values. C's
static input buffer shape depends on K. The first K7 run shared a K15 cache
and hit an Inductor input-shape assertion.

## Evidence

[Cost definition](cost_definition.md) describes the layer and interval rules.
[Figures](figures/index.html) displays the selected results. The
[report](../reports/sd_pdv_unified_communication_motivation_summary.md) states
the verdict and the unmeasured items. `raw_traces/` contains redacted,
timestamp-only excerpts; the full traces and outputs remain in the raw archive.
