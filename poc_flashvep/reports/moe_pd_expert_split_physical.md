# Physical whole-expert and within-expert row sharing

## Execution and comparison

The Qwen3-30B-A3B BF16 checkpoint has 128 experts per sparse layer, eight original assignments per token, hidden width 2,048, intermediate width 768, and 48 decoder layers. The experiment keeps one complete set of the selected layer's original expert weights on each of P and D. Weights stay resident throughout each arm. Allocation changes where an existing assignment executes and preserves its expert, activation, router probability and output position.

In **whole-expert** sharing, all rows sent to each selected expert execute on D. The 10%, 20%, 30%, 40%, and 50% grid is a fraction of expert IDs. The runner selects the experts with the highest observed assignment counts at each replay geometry and measures the distinct activation rows and original assignments that actually move.

In **within-expert row sharing**, the busiest observed experts can retain rows on P and execute other rows on D. The budget is the selected percentage of original top-eight assignments, with at most half of any expert's rows moved. The runner records the achieved budget because ceilings, small experts and the half-per-expert limit can make the requested fraction unattainable. This arm preserves weights and routing and uses the existing Triton invalid-expert map to omit an assignment on the other device.

The **whole-token** control splits a contiguous part of the same LM activation rows and runs every original assignment for those rows on D. It uses contiguous source views, the same native expert kernel and the same bidirectional peer DMA. Each expert-aware arm has a whole-token control with matched D assignments to the nearest full top-eight token.

The reference is the original vLLM unquantized fused_experts kernel on P with all expert weights and all routes. The faster eligible local eager or CUDA Graph replay supplies the kernel reference. The replay starts from immutable BF16 layer inputs and the exact fused_topk router output. The source can be an original native tensor capture or a first-layer physical reconstruction. The first-layer route uses the non-thinking frozen document token IDs, original checkpoint attention weights, and causal FA3 over the supplied context. Its data is a physical source probe and does not establish the background load of a live inference server.

### Physical dependency

~~~mermaid
flowchart LR
  X[Original post-attention activation and routes] --> Q[Pack D-owned token rows]
  X --> P[P runs retained expert assignments]
  Q -->|CUDA peer DMA including routing| D[D runs selected assignments]
  D -->|CUDA peer DMA| J[P joins weighted partials]
  P --> J
  J --> L[Next causal model work]
~~~

CUDA events and host elapsed time enclose packing, both actual cudaMemcpyPeerAsync transfers, both workers and output assembly. P and D use different streams and the merge waits for both branches. The overall makespan measures overlap directly. Per-stage enclosures are recorded as diagnostics. The local baseline includes the original fused expert kernels and their reduction. Route output is held identical across arms. The replay's separate setup timer includes current assignment-count selection and compaction indices. Its time is excluded from the frozen-plan physical makespan and would add cost to an online implementation.

Whole-expert and within-expert arms independently reduce BF16 partial outputs and add them in original token order. This changes floating-point reduction order. Native A/A must remain bitwise identical, all original routes must have exactly one owner and the probe freezes a relative L2 tolerance of 0.006 against the original output. Full-model greedy or task quality requires separate data.

Decode-geometry diagnostics run real original one-row expert input against the same resident D layer. A fixed FIFO stress case queues a next decode-geometry expert operation after work already submitted to D. The protected admission policy rejects active decode and insufficient estimated deadline. This scope can expose a non-preemptible D quantum and does not measure live-engine TPOT or ITL.

## H200 physical results

The fixture grid covered 18 batch-one geometries on two H200s, using one fixed-length document and one naturally long document without corpus extension. The natural document contained 16,845 tokens and supplied 8K and 16K causal contexts. The 16K fixed document had one corpus extension. There were 378 measured split arms with 14 samples each. The model's native P and D serving logs both selected unquantized Triton experts. CUDA Graph produced the fastest local control in all 18 geometries and matched the eager control bitwise. Each physical role held 1,207,959,552 bytes of resident original expert weights for the selected layer.

| P query rows | Workload | Native MoE p50 | Whole-expert A p50 | Within-expert B p50 | Fastest whole-token p50 |
|---:|---|---:|---:|---:|---:|
| 8,192 at 8K context | Fixed | 1.422 ms | 1.515 ms | 1.394 ms | 1.136 ms |
| 8,192 at 16K context | Fixed | 1.396 ms | 1.522 ms | 1.379 ms | 1.136 ms |
| 16,384 at 16K context | Fixed | 2.684 ms | 2.687 ms | 2.384 ms | 1.862 ms |
| 8,192 at 8K context | Natural | 1.481 ms | 1.577 ms | 1.394 ms | 1.141 ms |
| 8,192 at 16K context | Natural | 1.429 ms | 1.541 ms | 1.388 ms | 1.144 ms |
| 16,384 at 16K context | Natural | 2.679 ms | 2.602 ms | 2.370 ms | 1.800 ms |

At 16,384 rows, the fastest whole-expert A arm gained 2.9% on the natural input and lost 0.1% on the fixed input. Its D allocations covered 33.2% and 44.7% of original assignments on the fixed and natural inputs. Those assignments needed 79.4% and 85.5% of the input activation rows respectively, since a token can contain assignments to experts on both devices. Transfer plus return were 107.36 MB and 115.64 MB. The fastest A variants took 31.6% and 44.5% longer than their same-route-count whole-token peers.

At the same large geometry, within-expert B at a 40% assignment budget ran 57 and 65 experts on both devices. It reduced the isolated expert-path makespan 11.2% and 11.5% against Native. With just the measured common FA3, output projection, and post-attention normalization included, the corresponding block estimate drops to 4.6% and 4.8%. This denominator omits QKV, routing and the rest of end-to-end prefill. The dynamic route-compaction setup alone took 0.466 ms and 0.454 ms at the median, beyond the 0.300 ms and 0.309 ms kernel savings before scheduler costs. It is a separate diagnostic rather than a measured online critical path.

The equal 40%-assignment token control sent 6,554 activation rows. B sent 8,826 and 8,883 rows for the same assigned work, or 72.87 and 73.34 MB round trip versus 54.11 MB for the token control. B took 28.0% and 27.5% longer than those same-route-count controls. All splits at 128, 512 and 2,048 rows were slower than local Native. The large-query generic token control reduced isolated expert-path time by up to 32.8%, and this physical result leaves its full serving effect unmeasured.

All 378 arms preserved exact route ownership and passed the 0.006 relative L2 output gate. The maximum observed relative L2 error was 0.002700. The whole-expert and within-expert arms can differ bitwise due to the BF16 partial-sum order. The Q16K 40% generic control matched the monolithic result bitwise in both workloads.

The 30% fixed-geometry FIFO stress for whole-expert A put a next D expert op after a 2.189 ms D copy-and-compute enclosure, with 2.072 ms on the natural input. Within-expert B at 30% gave 1.127 ms and 1.137 ms. The admission model rejected an already active decode and the zero-slack upcoming cases. These are per-block controlled obstructions rather than measurements of full-model tail token latency.

**A and B both stop at NO_GO_INCREMENTAL for the tested runtime and model.** B shows an isolated compute benefit at the largest observed query size. The projected whole-block gain is below the 10–15% physical target, the dynamic plan has additional measured cost, and the matched generic control is stronger. These arms were not promoted to a full-model intervention or online comparison. Task-level quality, prediction of future D slack, and independent device allocations for these exact arms are **NOT_RUN**.

![Expert split and same-work generic comparison](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_expert_route_share.png)

The time-budget curves use the measured D stream enclosure from the first input copy through D expert completion. Each step counts the most original assignments among tested arms whose sampled p95 fits the budget. With 14 samples, this nearest-rank p95 equals the largest observed sample. The separately measured full path includes D→P return and P join. Deadline-safe online idle remains unmeasured. [Useful work by D budget](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_useful_work_d_budget.png) · [D enclosure data](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_ab_physical/d_enclosure.json) · [Assignment and payload distributions](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_assignment_and_transport_cost.png)

[Direction A report](moe_pd_expert_level_compute_split.md) · [Direction B report](moe_pd_intra_expert_token_split.md)

The A1 follow-up executes the exact frozen whole-expert groups serially on one H200. At Q16K it measured 2.652–2.655 ms monolithic and 3.446–3.461 ms for the full-row serial split before packing or any wire. The compact serial arm further separated row packing from group compute and combine. [Paired A0/A1 results](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_a1_local/summary.json)

[Reduced results](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_ab_physical/summary.json) · [Raw evidence and SHA256 receipts](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_ab_physical/provenance.json)

## Reproduction

The command requires an approved exclusive lease of exactly two accessible H200 devices. The raw run keeps immutable route tensors when requested and records the checkpoint, source, configuration and artifact SHA256s.

~~~bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../mllm_epd_runtime_env/bin/python \
  -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.expert_physical \
  --model ../h200_resource_pd_runs/models/qwen3-30b-a3b \
  --workload ../h200_moe_idle_runs/frozen/16384x16-n24.json \
  --workload ../h200_moe_idle_runs/frozen/longx16-n24.json \
  --out ../h200_moe_idle_runs/expert-layer0-reproduction \
  --context 8192 16384 --query 128 512 2048 8192 16384 --samples 14 --write-captures
python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.expert_reduce \
  ../h200_moe_idle_runs/expert-layer0-reproduction/expert_trials.jsonl \
  --summary /tmp/moe-expert-reproduction.json --plot /tmp/moe-expert-reproduction.png \
  --budget-data /tmp/moe-expert-d-enclosure.json --budget-plot /tmp/moe-expert-d-budget.png \
  --assignment-plot /tmp/moe-expert-assignment-cost.png
~~~

The A1 control uses one allocated H200 and the original immutable capture bundle from the A/B experiment.

~~~bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../mllm_epd_runtime_env/bin/python \
  -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.expert_local_serial \
  --model ../h200_resource_pd_runs/models/qwen3-30b-a3b \
  --captures ../h200_moe_idle_runs/expert-ab-physical/measurements/captures/manifest.json \
  --original poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery/results/expert_ab_physical/measurements/expert_trials.jsonl.gz \
  --out ../h200_moe_idle_runs/expert-a1-local-reproduction --samples 12
~~~
