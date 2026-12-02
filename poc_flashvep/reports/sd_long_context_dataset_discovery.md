# Long-context speculative decoding datasets

## Measured calibration

Qwen3-8B BF16 served original prompts on two H200s with APC off and natural EOS. DFlash used its trained block of 16 and 15 proposals. EAGLE3 used width 3. The table reports the request-weighted mean of actual output tokens retired per verification round. It uses only requests with a recorded verification round. Ordinary full-width rounds, EOS, incomplete terminal rounds, shortened proposals, and padded rounds remain distinguishable in the retirement receipts. Exact token accounting supports the distributions. Timing comparisons also require the observer guard.

| Original prompt source | Median input | Calibration requests | DFlash yield | EAGLE3 yield | DFlash median output |
|---|---:|---:|---:|---:|---:|
| LongBench LCC | 5,040 | 24 | 3.262 | 2.245 | 128 |
| LongBench RepoBench-P | 6,089 | 24 | 3.083 | 2.311 | 128 |
| Agentic coding sessions | 6,057 | 24 | 3.299 | 2.550 | 75 |
| WildChat, original conversation prefixes | 8,412 | 24 | 3.443 | — | 947 |
| GovReport | 10,783 | 24 | 1.970 | 1.963 | 647 |
| LongBench QMSum | 10,689 | 24 | 1.756 | 1.932 | 96 |
| Agentic coding sessions | 10,979 | 24 | 2.760 | 2.381 | 73 |
| LongBench RepoBench-P | 12,817 | 24 | 2.390 | 2.041 | 128 |
| SWE-bench BM25 issues | 13,672 | 24 | 2.669 | 1.886 | 276 |
| Agentic coding sessions | 16,836 | 24 | 2.131 | 2.141 | 51 |
| LongBench RepoBench-P | 18,884 | 24 | 1.866 | 1.724 | 128 |
| GovReport | 19,135 | 24 | 1.739 | 1.700 | 702 |
| LongBench NarrativeQA | 32,980 | 24 | 1.202 | 1.210 | 10 |

SWE-bench issue prompts preserve an independent high-yield candidate for DFlash into the 8–16K range. Their request-level p5 to p95 range is 1.68 to 4.46 at 13.7K. GovReport at 10.8K ranges from 1.75 to 2.24. The pairing requires a length and output control because the original outputs differ in length and purpose. EAGLE3 does not show the same code-versus-document contrast on these prompts. LongBench RepoBench-P reaches the 128-token cap in at least half its pilot requests. NarrativeQA at 32K gives few verification rounds per request because legal natural outputs are short.

The DFlash contrast depends on generation depth. For repository issues, ordinary rounds starting after 256 or 512 delivered tokens commit 3.729 or 5.300 tokens on average. The corresponding GovReport values are 1.958 and 2.002. Before 128 outputs, the same four-GPU DP4 replay observes accepted-plus-seed yields near 1.96 in both length-matched sets. The late natural bins contain completions that survived to the given depth. Their values cannot separate a within-request change from the changing mix of surviving requests. Real long WildChat histories give a larger contrast even early in generation. The exact round counts validate the histograms for the WildChat pilot, and its timing trace misses the 5% guard.

GovReport documents and benchmark code prompts supply genuine long contexts. The inputs are encoded from their vetted source fields and original text. Accepted rows retain their complete prompt. A source exceeding the checkpoint limit is dropped. The target and DFlash both advertise 40,960 positions with no RoPE scaling. Results above 32K remain within that native limit. A 64K result would require a separate context-extension validation.

The agentic session prefixes show lower yield at longer input lengths with both drafters. Their median generations at about 17K input have 51 tokens, so this sample offers little evidence about high-yield long-output serving. All six measured agentic timing traces exceed the observer guard. Native retirement counts support their per-request and position-wise distributions.

## Expanded WildChat calibration

A second WildChat sample draws original conversation prefixes from the expanded source pool. The same 24 prompts in each context range run on each drafter. Both drafters show lower request-mean yield at longer context in this sample. Neither retains its highest yield in the 24K or 32K input band.

| Median input | Offered req/s | DFlash yield | EAGLE3 yield | DFlash median output | EAGLE3 median output |
|---:|---:|---:|---:|---:|---:|
| 11,197 | 3.394 | 3.000 | 2.172 | 1,024 | 1,024 |
| 19,141 | 1.985 | 2.059 | 1.749 | 887 | 857 |
| 27,909 | 1.362 | 1.689 | 1.600 | 481 | 548 |
| 35,662 | 1.066 | 1.529 | 1.491 | 538 | 559 |

The 11.2K timing traces exceed the 5% observer guard. The retirement histograms still reconcile actual token counts. Guards for the three longer context bands are within 1.02% for DFlash and 0.94% for EAGLE3. Across those bands the sampled DFlash draft CUDA scope averages 1.55–1.62 ms and the verification-containing target scope averages 9.73–11.09 ms. For EAGLE3 the corresponding ranges are 1.14–1.21 ms and 9.37–10.96 ms. The timed scopes can contain multiple requests and are sampled while the aggregate workers serve the original EOS-enabled cohorts. The ranges describe those workloads and their batch geometry.

## Frozen sources

| Source | Access and construction |
|---|---|
| LongBench | Published templates and original source order for Qasper, NarrativeQA, QMSum, GovReport, LCC, and RepoBench-P. [LongBench source](https://github.com/THUDM/LongBench), [dataset revision](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) |
| GovReport | The training mirrors and test reports supply original GAO and CRS documents. The one-page summary instruction is fixed. A stable document hash excludes calibration documents from the held-out pool. [Original dataset paper](https://aclanthology.org/2021.naacl-main.112/), [mirror revision](https://huggingface.co/datasets/ccdv/govreport-summarization/tree/4e21184e01ae8017e2c036e180fe5e541fef60a0) |
| SWE-bench BM25 | Original issue instructions and the published BM25 retrieval prompt for math, data science, plotting, and documentation repositories. The benchmark uses text-only inference. [Source dataset revision](https://huggingface.co/datasets/princeton-nlp/SWE-bench_bm25_13K/tree/eb1d4af35aa2ffd942a72b598f0e4ddf9cb90105) |
| WildChat | English conversation prefixes use the original turns and published response completion chronology. The final historical answer is withheld. The exposed replay clock uses new Poisson offsets. Five source shards give 3,055 held-out histories with 79 in 8–16K after filtering. [Original paper](https://arxiv.org/abs/2405.01470), [ODC-BY source revision](https://huggingface.co/datasets/allenai/WildChat-1M/tree/7d6490e462285cf85d91eabea0f9a954fbddcd1f) |
| Agentic coding sessions | Published benchmark-generated session prefixes from selected repositories, with historical turn order and the next answer withheld. The parent issue stays in one fold. The replay retains the published task/observation role encoding and opens no tool connections. [Source dataset revision](https://huggingface.co/datasets/thoughtworks/agentic-coding-trajectories/tree/cef72d1f4d0caabf85937adf8337a14b7522c782) |
| RepoCod | Evaluated the published direct prompts for length coverage. Only four inputs meet the 4K eligibility floor. The optional full-repository retrieval variant was outside the source-ordered screen. [RepoCod benchmark](https://lt-asset.github.io/REPOCOD/), [BSD-3-Clause-Clear dataset revision](https://huggingface.co/datasets/lt-asset/REPOCOD/tree/db68f259d85bdc5ea2b25c7a124b7b13a880c6f4) |
| SWE-chat | Public metadata and a cited revision are available. The session file returned HTTP 401 with the existing credentials. The human coding session experiment is `NOT_RUN` for this source. [SWE-chat paper](https://arxiv.org/abs/2604.20779), [source revision](https://huggingface.co/datasets/SALT-NLP/SWE-chat/tree/202b071f18e03c79df5a7287565ce2ebc5ee7756) |

The original GovReport dataset card specifies CC BY 4.0. The pinned GovReport mirror, LongBench, and SWE-bench BM25 cards have no machine-readable license field at the revisions used here. The agentic source describes its license as derivative and multi-source. The evidence archive carries source identifiers, lengths, and content hashes. Local replay inputs retain the original tokenized prompts. [GovReport license](https://huggingface.co/datasets/launch/gov_report/blob/main/README.md), [agentic source license](https://huggingface.co/datasets/thoughtworks/agentic-coding-trajectories/tree/cef72d1f4d0caabf85937adf8337a14b7522c782)

## Matched controls

GovReport and benign repository issues form the first fixed-output control. No observed held-out acceptance determines membership. The calibration cohort has 96 pairs. The screened cohort has 128 distinct prompt pairs. Both are matched in 512-token bands, with mean absolute length differences of 74 and 83 tokens respectively. The screened groups average 12,034 and 12,033 input tokens. Any fixed-output replay explicitly ignores EOS and uses the same output count for both groups. Natural EOS results are reported separately.

The GovReport train mirror supplies 6,577 held-out eligible prompts. Of these, 3,960 are at least 8K and 884 are at least 16K. This makes a source-ordered, long-duration replay possible without duplicating the same evaluation documents or sorting by yield. The agentic benchmark provides 1,028 held-out prefixes of at least 8K. Its session order represents the published replay, and its synthetic arrivals do not preserve real production timing.
