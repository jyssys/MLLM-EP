# Modality-aware speculative decoding with EPD

The Target is Qwen2.5-VL-7B-Instruct at `cc594898137f460bfe9f0759e9844b3ce807cfb5`. It retains its full original images, prompt, token order and MRoPE. GPU 4 executes an original copy of the Target vision tower, GPU 5 consumes the full projected embeddings and materializes the Target prompt KV, and GPU 6 imports the real KV and MRoPE offset. All model weights and GPU payloads use BF16. The physical runner uses Torch SDPA and two direct peer transfers. Its measurements do not imply Native vLLM CUDA IPC/NIXL online throughput.

The full-image and reduced-resolution drafts use the same BF16 Qwen2.5-VL-3B-Instruct checkpoint. Reduced resolution caps the input at 156,800 pixels per image before its ordinary processor, with size rounding still controlled by the model. The text-only draft uses BF16 Qwen2.5-0.5B-Instruct on the same question without the image placeholders. The draft-side host processor and any vision compute are measured in every candidate arm. Both vision and text drafters can prepare while the Target handles the original image. Target verification retains the original prompt and rolls back rejected rows.

The model configs expose different projected widths for the 7B Target and 3B draft, 3,584 and 2,048 respectively. This study runs their respective original feature paths. It makes no claim that a Target embedding can be used directly as a draft embedding. The evaluated reduction changes the Draft image resolution and Visual Token count together. An independent post-merger token compressor would be another arm. [Qwen2.5-VL-7B config](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json) · [Qwen2.5-VL-3B config](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json)

## Fixed16 physical screening

The workload contains four Main400 requests, one each from DocVQA, MP-DocVQA, Mantis-Eval and MMLongBench-Doc. Four additional original MMLongBench documents contain 40–60 images and about 24.5–30.3K Target tokens. Two A/A checks of the physically transferred image features against colocated full Vision produced the same first greedy token and 56/56 bitwise-identical Target KV tensors each.

| Very-long documents, N4 | Median TTFT ms | Median E2E ms | Draft visual tokens | Draft Vision + LM GPU intervals, ms | Draft acceptance | Commit gap p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| Target EPD AR | 2,831 | 3,534 | — | — | — | 72.8 |
| Full-image late | 2,848 | 6,107 | 24,640 | 1,675 + 502 | 78.2% | 2,951.9 |
| Full-image early | 3,121 | 4,002 | 24,640 | 1,904 + 480 | 78.2% | 303.0 |
| Reduced-resolution late | 2,870 | 4,595 | 8,544 | 544 + 151 | 75.0% | 1,538.3 |
| Reduced-resolution early | 2,946 | 3,809 | 8,544 | 600 + 151 | 75.0% | 552.7 |
| Text-only late | 2,791 | 3,403 | 0 | 0 + 47 | 57.4% | 278.9 |
| Text-only early | 2,805 | 3,737 | 0 | 0 + 92 | 57.4% | 286.5 |

Same-draft reduced resolution cut median vision tokens by 65.3% on these documents. In the early arms its median vision CUDA interval fell from 1,904 to 600 ms and the LM interval from 480 to 151 ms. Acceptance declined by 3.2 percentage points. Early preparation concealed much of the cost relative to full-image late drafting. Repeated proposal/verification cost and observed stalls remained above the Target AR reference. The very-long rows matched AR tokens 4/4 in each draft arm, and the mixed-source rows matched 3/4. These are small paired physical samples.

## One-shot and termination checks

An EOS-enabled screen with a 16-token cap initially gave paired E2E changes of −12.7% for reduced one-shot and −15.9% for same-VLM text-only on four very-long documents. Every Target sample in that cohort reached the 16-token cap. The results are cap-limited for those documents. The mixed source included an actual ten-token stop. Three of the four very-long AR references also had much longer decode times than nearby other arms that submitted zero proposals. That shape and run-order sensitivity makes the first estimate DIAGNOSTIC for gain attribution.

The follow-up warmed each original image/request shape and interleaved five arms across three deterministic shuffles. It compared AR, reduced-resolution and same-3B text-only one-shot, and a discard arm for each drafter. Discard pays the same host processing, encoder, prompt and proposal costs before continuing with AR. This controls the effect of merely running the second model on D. The Target retained the same full images and input order throughout.

| Four source prompts × three repeats | AR E2E p50, ms | Verify E2E p50, ms | Discard E2E p50, ms | Paired median change vs. discard | Accepted / proposed | Positive commit gap p99, verify / AR |
|---|---:|---:|---:|---:|---:|---:|
| Mixed, reduced visual | 1,095.59 | 1,063.73 | 1,108.82 | −2.15% | 27/48 | 25.98 / 13.74 ms |
| Mixed, same-model text | 1,095.59 | 1,051.65 | 1,108.76 | −1.74% | 24/24 | 23.23 / 13.74 ms |
| Very-long, reduced visual | 2,968.37 | 3,102.91 | 3,047.49 | +0.93% | 15/24 | 43.55 / 15.05 ms |
| Very-long, same-model text | 2,968.37 | 2,982.32 | 2,976.15 | −0.35% | 12/12 | 43.53 / 15.05 ms |

The candidate verified output matched warmed AR on 9/12 reduced and 11/12 same-model text mixed trials and on 12/12 very-long trials for both. The discard arms matched warmed AR on 11/12 mixed trials each, exposing baseline variation. Relative to its prepared-discard control, reduced visual matched 10/12 mixed outputs and 12/12 very-long. Same-model text matched 12/12 on both. These small shape repetitions do not qualify DocVQA or long-document quality.

Verdict **NO_GO_INCREMENTAL**. Cheaper visual preprocessing is reproducible. The largest E2E reduction in the warmed proposal-discard pairs was 2.15% at the median. The very-long path gave larger observed commit stalls even when verified tokens saved work. A separate post-merger token-subselection draft, intermediate feature adapter, online EPD Native Speculation and reference-model expansion were NOT_RUN after the physical screen. [Target and draft timeline](../disaggregated_hybrid_inference_discovery/figures/10_visual_timeline.png) · [Draft cost and acceptance](../disaggregated_hybrid_inference_discovery/figures/09_visual_cost_and_acceptance.png) · [Warmed proposal ablation](../disaggregated_hybrid_inference_discovery/figures/10b_visual_proposal_ablation.png)
