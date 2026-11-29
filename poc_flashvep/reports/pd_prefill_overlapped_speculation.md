# Prefill-overlapped speculation

**Physical finding.** Independent BF16 drafting can finish during the same request's Target prefill. The strongest initial candidate verifies one early block and then returns to AR. Repeated drafting after handoff was too expensive in the tested kernel harness.

## Matched physical experiment

The primary pair was Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218` and Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. All 151,669 assigned tokenizer IDs, special IDs, and chat templates agreed. Both models used BF16 and 151,936 projection rows. The original Target ran on both H200s. The small model was resident only on D. The physical FA3 adapter uses the installed vLLM FA3 kernel with the original Hugging Face Qwen3 model, one unpadded request and an allocated on-GPU cache. Its elapsed results belong to MEASURED_PHYSICAL. Native CUDA Graph/NIXL throughput belongs to the separate serving experiment.

| Input / output | Method, K=4 unless AR | TTFT p50 ms | E2E p50 ms | Paired median E2E change vs. AR | Commit gap p99 ms | Greedy match |
|---|---|---:|---:|---:|---:|---:|
| 16K / 16 | Target AR | 610.8 | 891.8 | — | 20.6 | Reference |
| 16K / 16 | Ordinary | 609.2 | 1096.3 | +22.5% | 202.0 | 6/6 |
| 16K / 16 | Early prefill | 609.1 | 973.3 | +8.7% | 91.9 | 6/6 |
| 16K / 16 | Early prefill and proposals | 609.6 | 914.4 | +2.2% | 93.0 | 6/6 |
| 16K / 16 | One-shot early | 610.4 | 858.0 | −4.1% | 20.6 | 6/6 |
| 16K / 128 | Target AR | 606.5 | 3001.6 | — | 20.2 | Reference |
| 16K / 128 | Ordinary | 607.3 | 3962.1 | +32.0% | 200.2 | 3/6 |
| 16K / 128 | Early prefill and proposals | 607.6 | 3781.3 | +26.1% | 92.5 | 3/6 |
| 16K / 128 | One-shot early | 608.5 | 2963.6 | −1.5% | 19.9 | 4/6 |
| 8K / 64 | Target AR | 274.2 | 1463.9 | — | 22.7 | Reference |
| 8K / 64 | One-shot early | 274.8 | 1405.1 | −4.1% | 19.6 | 4/6 |
| 4K / 64 | Target AR | 131.9 | 1317.4 | — | 21.2 | Reference |
| 4K / 64 | One-shot early | 154.6 | 1298.1 | −1.5% | 20.3 | 5/6 |

In 16K/16 the independent draft prefill took 123.5 ms, the first four proposals took another 58.0 ms, and the original Target prefill took 598.8 ms. D finished the proposal block a median 416.0 ms ahead of P. The real prompt KV peer copy was 2,415,919,104 bytes and took 11.2 ms in this direct-copy layout. The draft added about 1.11 GiB of weights and 1.75 GiB of reserved contiguous request KV for this input. These values exclude production paged allocator overhead and capacity policy.

The early seed matched on 4/6 16K prompts. One-shot K=4 accepted 12/16 continuation proposals among the four used blocks. K=8 accepted 13/32 and improved paired E2E by 4.2%. The other two requests returned to AR. Repeated blocks kept incurring autoregressive draft and verification costs. At 4K, the K=4 early block completed 21.7 ms after the Target prefill in the median case, and waiting for it violated the 5% TTFT budget.

Greedy verification uses the matched-prefix rule and commits a Target correction or bonus. BF16 block-vs-single query logits and Native A/A can differ. The output discrepancies in the table are retained in the qualification decision. Detailed raw event intervals, rollback records and token IDs are stored in the [evidence](../disaggregated_hybrid_inference_discovery/README.md).

## Larger fixed-output check

The N24 follow-up compared all requests for 16K/16 and 4K/16. It added a version that stops at a 1,024-token prefill boundary or a draft-token boundary when the Target prefill completes. The best 16K one-shot variants were within about 0.1% of paired AR median E2E. Only 8/24 first seeds agreed, and full output was identical on 24/24. The initially observed 4% improvement did not persist.

At 4K, unrestricted one-shot K4 improved paired median E2E by 8.93% at about 0.6% more median TTFT. Full output matched on 22/24. The bounded K16 variant stopped launching work when the Target completed, improved E2E by 8.62%, and increased median TTFT from 132.5 to 136.0 ms. The unrestricted K16 variant increased median TTFT to 248.5 ms and made E2E slower. Under the actual 4K cold prompt, draft budget and additional launch work become visible as soon as they exceed Target prefill. Teacher-forced witnesses included a tied top-two margin, and full output parity remains the stronger qualification criterion.

The kernel-only two-GPU capture recorded 137.7 ms of concurrent CUDA kernel intervals in one 16K physical request. This is **DIAGNOSTIC** because the profiling run changed E2E by up to 6.78% and the decode portion by up to 19.73%. The ordinary physical stage intervals and the separately measured online results retain their original classifications.

With Natural EOS on 12 length-controlled mixed inputs, median emitted length was 25 tokens. K4 one-shot changed paired median E2E by −0.16% and matched 11/12 outputs. K8 changed it by −0.76% and matched 10/12. K4 repeated early drafting increased paired median E2E by 21.43%, even though it was faster than ordinary drafting. At one first divergence, matched-prefix teacher replay found a 0.125 maximum absolute logit difference and a top-two margin that fell to a tie in block verification. Because replay did not reproduce every divergent trajectory, semantic qualification remains incomplete.

The Qwen3-30B-A3B secondary physical probe had a stronger short-output signal. At 16K/16, K4 one-shot reduced paired median E2E by 13.55%, with full output equality on 3/4. At 16K/128, K4 repeated early drafting reduced paired median E2E by 18.57% against physical AR and only 3.3% against matched ordinary drafting using arm medians. It matched 1/4 full outputs and showed 113.0 ms p99 commit gaps. This eager original-weight MoE screen does not establish speed or protection against native fused MoE serving. It does identify which part of the Dense result depends on the Target's decode cost.

[Physical timeline](../disaggregated_hybrid_inference_discovery/figures/01_pd_timeline.png) · [Cost breakdown](../disaggregated_hybrid_inference_discovery/figures/02_pd_stage_cost.png) · [Acceptance and E2E](../disaggregated_hybrid_inference_discovery/figures/03_pd_acceptance_and_e2e.png)
