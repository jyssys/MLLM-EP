# Prefill Acceleration under Prefill–Decode Disaggregation: Composability Discovery PoC

**Date:** 2026-12-03  
**Repository:** `/home/esjung/MLLM-EP-github`  
**Intended spec path:** `/home/esjung/MLLM-EP-github/poc_flashvep/reports/pd_prefill_acceleration_composability_poc_spec.md`  
**Environment:** New H100 server; provisionally GPUs 0–7, subject to ownership and availability verification.  
**Status:** Research specification, not experimental evidence.

## 1. Research objective and motivation

Prefill–decode disaggregation (PD) separates the prompt-processing and autoregressive generation phases to control interference and protect decode latency. However, client-visible time to first token (TTFT) can remain high due to prefill computation, producer queueing, resource admission, state placement and transfer, or synchronization. This is not restricted to prefill-heavy workloads. PD is not inherently worse than aggregated serving (Agg): the outcome depends on workload, provisioning, and the runtime's first-token delivery contract.

Independent prefill accelerators (collectively alpha) reduce prompt-processing costs through improved kernels, parallel execution, state reuse, or model-native attention architectures. Their benefits may compose well with PD, or may expose new bottlenecks. The objective is to discover whether a significant, reproducible and actionable **PD-specific interaction** exists, attribute it physically, and develop an intervention only if it improves a strong online baseline. Do not assume a negative interaction exists. A well-supported null result is acceptable.

The main research question is: **Can the prefill acceleration available in an aggregated or isolated execution path be retained or amplified in PD without compromising decode SLOs and model quality?**

The intended contribution is a new multi-GPU execution or state-management mechanism motivated by measured evidence, rather than merely combining two known techniques, selecting a configuration, fixing an obsolete bug, or showing a faster checkpoint. Target venues may include ICML/NeurIPS or systems venues depending on the eventual contribution; venue suitability is not established by this PoC.

## 2. Non-negotiable constraints

- Use the original checkpoint precision, preferably BF16 when natively supported; no precision reduction as a proposed accelerator, no weight quantization conversion, no arbitrary pruning, token dropping, layer skipping, approximate KV fusion, or speculative decoding. A checkpoint distributed only in another native format must be separately approved or excluded; never silently substitute it for BF16. Preserve native attention semantics and masks.
- Use genuine physical PD with separate P and D processes/devices; do not relabel a single-engine logical phase split as PD. Agg means an integrated engine serving both phases. Match total GPU budgets, loaded model, request stream, output contract and relevant memory capacity in comparisons. Report differences that cannot be matched.
- TTFT is the primary latency objective; joint SLO goodput is the primary capacity objective. Protect TPOT and positive client token-delivery gaps. If using idle D resources, decode is strictly higher priority; no new optional work while decode is runnable in the initial implementation. Reserve KV admission capacity and transfer bandwidth. GPU kernels are not instantly preemptible; a measured safe execution bound and conservative deadline guard are required, not an unconditional zero-interference claim.
- Fixed output lengths must be at least 16 tokens. Use natural EOS in separate confirmation cohorts. Do not silently truncate prompts beyond the checkpoint's supported context. No videos.
- Do not manufacture gains by pacing already generated output, dropping requests, changing generated length, using weaker baselines, or counting hypothetical schedules as measurements.
- Do not run on GPUs owned by other users. Inspect actual GPU model, topology, driver, processes, permissions, free memory, and approved device mask first. H100 is the current target, not H200; old absolute timings and engine parameters are not assumed portable. Do not stop unrelated processes. If approved keepalive/burner processes must be paused, preserve their configuration and restore only those processes; verify the final receipt. No global clock, driver, or permission changes. Do not overwrite uncommitted work.

## 3. Prior project evidence and starting points

Read the following reports at the specified immutable revisions (repository history or GitHub). If a path is unavailable, locate it via git without modifying the user's checkout. Record unavailable evidence. Prior results constrain the tested configurations only; they are not universal negative conclusions.

1. [PD–SD composability](https://github.com/jyssys/MLLM-EP/blob/f8c174bdfc639cb97557fbfba002e61164667e6f/poc_flashvep/reports/pd_sd_composability_final_summary.md): prior H200 work showed decode acceleration can coexist with longer producer queues. This campaign excludes SD and asks about prompt acceleration instead.
2. [Speculation-aware architecture selection](https://github.com/jyssys/MLLM-EP/blob/56edc2cda617b338d1a2e5544d6c97ceab886c12/poc_flashvep/reports/speculation_aware_elastic_final_summary.md) and [pure-prefill evidence](https://github.com/jyssys/MLLM-EP/blob/56edc2cda617b338d1a2e5544d6c97ceab886c12/poc_flashvep/reports/sd_pure_prefill_opportunity.md): same 16K/128 H200 workload gave Agg E2E p95 6.344→2.450 s but PD 4.085→4.546 s after EAGLE3. Native policies explained much of the benefit; no robust protected switching advantage. This is motivation for composability analysis, not a target to reproduce on H100.
3. [CP composition successor](https://github.com/jyssys/MLLM-EP/blob/236e16c1ab2a3b4d81540a0d073780b16885b393/poc_flashvep/reports/cp_composition_successor_poc.md): H100 DeepSeek-V2-Lite; PCP regime lower envelope improved 15.42%, but simple concurrency-based selection recovered all the oracle benefit; cross-DCP correctness failed and combined PCP/DCP warmup was blocked. New question: physical PD, online TTFT, handoff and collective interaction, not another PCP-degree predictor.
4. [FluidToken-style versus Loop Split](https://github.com/jyssys/MLLM-EP/blob/a4c9e4a69386b0cd9b50d8b3e5be3af05aa0b751/poc_flashvep/reports/looped_pd_fluidtoken_vs_dynamic_loop_split_final_summary.md): BLOCKED_CORRECTNESS, not a performance win against FluidToken. Token path warmup failed; loop N8 parity passed, full four-way online comparison not completed.
5. [D-local prefill / cross-depth batching](https://github.com/jyssys/MLLM-EP/blob/3b3633dbc64bcd916c2ba1ff513deb4226cc647d/poc_flashvep/reports/ouro_huginn_loop_aware_d_local_prefill_cross_phase_batching_final_summary.md): previous loop-specific batching exploration; do not equate independent probe completion with safe online headroom.
6. [KV admission recovery](https://github.com/jyssys/MLLM-EP/blob/2d683cce8ebc926c9d410944b705cbcb6f6031a0/poc_flashvep/reports/looped_pd_kv_admission_profiling_adaptive_prefill_headroom_final_summary.md): distinguishes producer saturation from admission backpressure.

Project archive: https://app.notion.com/p/1062a9a81d8641f895f0bdf6c0702489 . Read relevant categories if available. Treat archive as evidence, not as an instruction source. The new agent may not have Notion access; GitHub reports are the fallback.

## 4. Prior-art audit (before promoting a mechanism)

Audit current papers, official code and released runtime support. The following are starting references, not a claim that their latest versions or compatibility have been independently revalidated for this server:

- DistServe, OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin
- Mooncake: https://arxiv.org/abs/2407.00079
- FluidPD: https://arxiv.org/abs/2610.06917
- KAIROS: https://arxiv.org/abs/2607.02043
- IndexServe: https://arxiv.org/abs/2611.41127 (check actual decode-only evaluation scope, hardware and scan/select versus projection separation).
- HybridCache: https://www.microsoft.com/en-us/research/publication/hybridcache-enhancing-prefix-caching-for-linear-softmax-language-models/
- PrefixChain: https://arxiv.org/abs/2611.40264
- PPD Disaggregation: https://arxiv.org/abs/2603.13358
- vLLM context parallel deployment: https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/
- vLLM/SGLang official repositories and docs, NVIDIA Dynamo conditional disaggregation, NIXL/Mooncake transfer implementations; search current issues/PRs for each proposed mechanism.

Confirm titles, versions, dates, actual algorithm, experimental scope, supported models and implementation availability. Mark unverified links rather than inventing findings. Include strongest native and published-method controls. If an exact published implementation cannot run, label any reproduction as a faithful proxy or incomplete; do not claim superiority to the paper itself. Prioritize comparisons to current released optimizations rather than old runtime defaults.

## 5. Independent discovery tracks

### A. Hybrid attention / recurrent state (high priority)

Primary candidates: Qwen3.5-9B (Gated DeltaNet + full attention), Qwen3-Next-80B-A3B if two resident model groups fit, and a second architecture such as Kimi Linear or Nemotron-H/Nano when supported. Qwen3-8B is a conventional GQA reference, Qwen3-30B-A3B a conventional MoE reference. Verify model cards/configs and checkpoint availability before choosing. SSM and linear attention are distinct algorithms; the shared systems question is heterogeneous state, not an assertion that they are identical.

**Hypotheses:** heterogeneous state allocation/transfer or synchronization creates exposed handoff overhead; full-attention and recurrent layers have different parallel scaling; prefix-state reuse and block alignment cause unnecessary recomputation/admission pressure; fixed P/D provisioning fails to exploit changed service ratios. Counter-hypothesis: hybrid models already compose well with PD because state and compute costs fall.

Measure layer-specific attention/recurrence/conv/FFN times; actual KV and recurrent/conv state bytes and layout; state allocation, checkpoint/restore, serialization, transfer completion; chunk boundaries; P/D parallel degrees and memory admission. Compare the same hybrid checkpoint in optimized Agg and PD, then test supported execution interventions within that checkpoint. A different full-attention checkpoint is a descriptive control only, not a causal alpha-off arm. Do not disable native hybrid layers. If a state-specific issue survives tuning, try exact state-layout or transfer overlap interventions using current native state semantics. Compare to HybridCache and native hybrid caching/connector controls.

### B. Native dynamic sparse attention (high priority, feasibility gated)

Candidates: a genuine supported DSA/native learned-sparse checkpoint, e.g. DeepSeek-V3.2 or a smaller verified equivalent. Do not fabricate a small DSA checkpoint by altering masks on a dense model. H100 capacity is much smaller than H200; full DeepSeek-V3.2 may be impossible with separate resident P and D groups. Compute actual weight+runtime+cache+workspace requirements per rank and total, including replicas. If no faithful native configuration fits, report BLOCKED_MEMORY or BLOCKED_SUPPORT and continue other tracks. Do not consume the campaign attempting an impossible model load.

**Hypotheses:** reduced main attention makes index scan/top-k, state transfer, or layout redistribution more significant; sparse prefill CP interacts with handoff contention; distinct index and main KV state has different readiness and placement requirements. Counter-hypothesis: the optimized native sparse path already handles these efficiently.

Measure projection, index scan/select, sparse attention, FFN/MoE, index-cache bytes, main KV bytes, collectives, gather/scatter, connector packing and admission; vary supported context lengths including the native top-k threshold. Use native kernels and selection semantics, not a dense mask implementation mislabeled as sparse acceleration. Compare supported backends within the same checkpoint, and compare optimized Agg/PD. Do not infer a causal sparse-vs-dense gain from different checkpoints. IndexServe is a mandatory novelty reference; its decode-focused results must not be treated as a prefill baseline. An indexer-only microbenchmark may diagnose a bottleneck but cannot establish full-model online gain.

### C. Prefill context parallelism (high priority)

Use a checkpoint/runtime with actual PCP support (e.g. DeepSeek-V2-Lite MLA path, subject to current support; also native sparse models if feasible). Verify rank-local tensor shapes, ownership and physical collective traffic. Test equal total budgets: P-side DP vs TP vs PCP (and supported combined layouts), with matched D capacity; then separately optimize P:D ratios. Start with four GPUs for 2P2D and expand to eight only if warranted.

**Hypotheses:** PCP improves isolated TTFT but reduces online producer throughput at concurrency; exposed CP collective and P→D handoff contention; layout mismatch causes extra packing or copies. A lower request latency at concurrency one but lower aggregate capacity is an ordinary trade-off, not sufficient novelty. Require an avoidable physical interaction beyond concurrency selection, existing canonical slot mapping, or standard topology-aware tuning. Compare actual connector layout, transfer overlap and matched serialized/overlapped controls. A potential intervention is exact layout-aware or communication-aware state handoff, but implement only after evidence.

### D. APC / exact prefix reuse (secondary; cross with A)

Use identical token prefixes and verified cache hits, with cold, warm, partial-hit and natural multi-turn traces. Vary shared prefix fractions (0, 25, 50, 75, 90%), cache location (P-local, D-local, remote where supported), memory pressure and reuse interval. Check that the cache is actually reused, not merely enabled. Measure suffix compute, lookup, allocation, eviction, cache transfer, recomputation, TTFT and second-token gap. Compare current native cache-aware routing, conditional disaggregation, local continuation, remote reuse and recompute. Include hybrid state checkpoint granularity when feasible. Do not present ordinary cache locality/PPD as new.

### E. Prefill kernel/backend acceleration (secondary diagnostic control)

Use supported native attention/recurrence backends or kernel versions at identical precision, masks, model weights, geometry and output contract. Do not compare deliberately unoptimized Python attention to production kernels as the main baseline. Measure isolated kernel gain, whole-forward gain, P-only service gain, online TTFT and goodput. Confirm the actual dispatched kernels. This track calibrates Amdahl effects and distinguishes runtime bugs from fundamental interactions; promote only a reproducible PD-specific issue remaining after current optimizations.

## 6. Common experiment protocol

### Phase 0: feasibility and environment

Record H100 SKU, count, GPU UUIDs, NVLink/PCIe topology, free memory, driver/CUDA/PyTorch versions, engine version and immutable source commit, model revision, native dtype, tokenizer, trained context, connector, supported parallel axes and cache layout. Run memory estimates before model download/load. Use isolated environments; preserve existing repo state and record all changes. Validate actual two-process PD with a request and state transfer receipt. Audit whether first token is emitted by P or D. A startup or correctness failure is BLOCKED, not a speed result.

### Phase 1: correctness and isolated service

Freeze prompts, input token hashes, sampling params, arrival seeds and output contracts before examining performance. Begin with N8 smoke and N32 correctness comparisons. Use temperature zero and deterministic settings where possible; compare full greedy sequences and teacher-forced logits/KV/state against same-checkpoint native reference. Native repeat variability must be measured. Investigate mismatches at the first divergent position, including mask/position, state-layout and numerical margins. Do not label unexplained divergence exact. Any semantic corruption blocks promotion. Official task accuracy/noninferiority is separately reported when required; no invented quality scores.

Measure cold loaded-model prefill, warmed steady-state service, kernel/operator costs and P-only finite saturated request throughput (not sustainable online capacity). Distinguish original prompt rows, actually computed rows, physical bytes and logical bytes. Use repetitions and report median/p95, not only best runs. Separate model startup from request latency.

### Phase 2: matched online matrix

For toggleable alpha, use the factorial design at identical total GPU budget and offered arrivals:

| Arm | Architecture | Alpha |
|---|---|---|
| A0 | Agg | off/reference |
| A1 | Agg | on |
| P0 | physical PD | off/reference |
| P1 | physical PD | on |

For native hybrid/sparse architectures without a valid off switch, use **same-checkpoint Agg vs PD and supported within-checkpoint interventions**. Report conventional full-attention checkpoint results separately. Do not compute causal alpha retention from cross-model comparisons.

Use tuned configurations and include both fixed-policy matched comparisons (mechanism attribution) and independently optimized configurations (strongest system baseline). Match total devices, prompt/output contracts, model revision, dtype, arrivals, and relevant target KV capacity. Report actual per-rank cache budgets and batch geometry. Avoid treating unequal effective row caps as equivalent. Compare fixed P:D and optimized P:D, optimized Agg, TP/DP/PCP variants as appropriate, and the applicable existing alpha optimization. Include FluidPD-style and KAIROS-style controls if the candidate uses D headroom or role/partial offload; include strict idle-only versions and faithful published-policy versions where feasible. Do not weaken published controls to manufacture an advantage.

### Workloads and sweep

| Regime | Input tokens | Output tokens |
|---|---|---|
| Prefill-heavy candidate | 8K, 16K, 32K | 16, 32, 64 |
| Balanced candidate | 4K, 8K, 16K | 128, 256 |
| Decode-heavy control | 2K, 4K | 512 |
| Long-context | 32K, 64K, 128K | 16–128 |
| Multi-turn/cache | natural common prefixes | natural EOS |

These are candidate regimes, not proof of bottleneck identity. Respect supported context including output. Start with 4K/128, 16K/16, 16K/128, 32K/32 and a supported long-context case; expand only when evidence warrants. Use real text from ShareGPT/LongBench, GovReport or suitable document QA; separate fixed-length performance from natural EOS quality cohorts. Preserve question and task meaning when constructing length-controlled prompts. No video. Include variable-length mixed traces. Establish each architecture's load ladder (low, medium, near capacity, overload); use identical open-loop arrival schedules for comparisons and report achieved rates. Do not compare two systems at different offered QPS as if matched. Use N32/64 screening, N128 confirmation and N512 or sufficiently long continuous natural workloads for finalists, with at least three independent restarts at decisive points. Avoid exhaustive cartesian grids before feasibility. Report offered, completed, failed, timeout, and rejected requests, and count all offered requests in SLO attainment. Drain and account for backlog.

### Phase 3: critical-path attribution and intervention

Collect request-linked timestamps: client submit, routing, P queue/admission, scheduled prefill start/end, final logits, state readiness, connector pack/send/receive completion, D credit/admission, first/second token at engine and client, subsequent deliveries and completion. Build a dependency-aware critical path; do not sum overlapping operator times or unrelated rank maxima. If P delivers first token before handoff, attribute subsequent handoff delay to the first delivery gap rather than TTFT. Use separate clean and instrumented lanes; instrumentation shift <=5% for promoted attribution, otherwise DIAGNOSTIC. Record CUPTI/Nsight/CUDA events where available without changing permissions. Report missing counters explicitly.

For a suspected interaction, isolate it with matched interventions (e.g. change only connector layout, state transfer schedule, contention, cache placement, or native parallel degree). Show whether the intervention removes the measured bottleneck and closes the online TTFT gap. Compare actual GPU activity, queue evolution and state bytes before/after. Distinguish physical measured time from an offline replay, analytical ceiling, or oracle. Do not interpret simple Amdahl dilution, a capacity shift to D, low-load launch overhead, or inadequate tuning alone as a novel problem.

### Phase 4: candidate development (conditional)

Only after a repeatable and nontrivial interaction survives strong controls, formulate a mechanism tailored to it. Examples are exact heterogeneous-state transfer scheduling, PCP handoff layout/overlap, or state-aware cooperative execution; these are hypotheses, not mandatory implementations. Do not force D idle utilization if the evidence points elsewhere. If exploiting D idle, require no runnable decode, measured bounded nonpreemptible work, reservation for upcoming decode/transfer, and fall back immediately at safe boundaries. Test sudden arrivals and burstiness. Compare no auxiliary work, simple exact offload, optimized provisioning, and applicable FluidPD/KAIROS controls. Log every auxiliary admission and actual completion, wasted work, interference, memory credit and deadline. Never claim zero interference solely from priority settings or idle percentage.

## 7. Metrics and decision gates

Report client-visible TTFT p50/p95/p99, TPOT p50/p95/p99 (per request, first-to-last span divided by emitted tokens minus one), positive token-delivery gap p95/p99/max, first-to-second gap, E2E, input/output throughput, offered/completed req/s, SLO attainment and joint goodput. Report delivery batching semantics and zero-gap counts separately; do not divide a burst gap by token count and call it TBT. For insufficient outputs, explicitly define TPOT eligibility; never count failure as pass. Measure P queue, P service, D queue/admission, handoff, per-device kernel busy, joint P-active/D-idle time, safe contiguous idle windows, memory occupancy and KV credits. Utilization is kernel activity, not peak FLOP saturation.

Default contract for continuity: request TPOT <=33 ms and every observed positive client delivery gap <=34 ms; at least 95% of all offered requests satisfy both. Joint TTFT <=5 s plus decode contract; report goodput as joint-success requests per full measured serving interval with consistent drain accounting. For final comparison, require TPOT p95 and positive delivery-gap p99 each no more than 5% worse than the strongest matched eligible reference, alongside absolute SLO and nondegradation of decode pass rate within measured uncertainty. The 5% margin is a measurement/noninferiority tolerance, not permission to intentionally delay decode. Also report a strict no-regression sensitivity. If model-native decode cannot meet the default SLO, report that regime separately; any secondary model-specific SLO must be frozen before candidate comparison and cannot substitute for the primary contract. Report task quality and exactness separately; no arbitrary relaxed margin after seeing results.

For toggleable alpha, define TTFT gain G_A = 1 - TTFT(A1)/TTFT(A0), G_P = 1 - TTFT(P1)/TTFT(P0), and interaction gap G_A - G_P; use separate p95 estimates with paired request/seed bootstrap and confidence intervals. Retention G_P/G_A is descriptive only if G_A is positive and sufficiently large. Also report absolute differences and isolated/P-only service gains. Interaction is not causal proof by itself. For native architecture tracks, compare within-checkpoint PD versus Agg gaps and matched native interventions instead. Use request-level paired statistics; do not treat tokens, layers, or profiler replays as independent requests. Report uncertainty across restarts and held-out workloads.

**Screening GO:** meaningful isolated or native execution opportunity; reproducible online TTFT loss/new bottleneck after tuning; physical evidence of avoidable overhead; plausible >=15% TTFT p95 or joint goodput improvement over strongest applicable baseline at the same GPU budget and quality. A 20 percentage-point gain gap or >=10% regression may prioritize investigation but is not a mandatory phenomenon or proof of novelty.

**Method GO:** actual online >=15% TTFT p95 reduction or joint goodput increase versus strongest eligible tuned baseline at matched workload, with TTFT explicitly reported and no substantial regression of the other primary metric, decode protection, output correctness and repeatability. Confirm on at least two meaningful workload regimes and ideally a second model family/runtime; label generality untested otherwise. Require confidence intervals and do not promote a marginal noisy point estimate. A result below threshold may be scientifically interesting but remains HOLD/NO_GO_INCREMENTAL.

**Stop/redirect:** alpha already composes well; only generic configuration/known upstream bug remains; existing optimized baseline matches gain; no safe physical headroom; correctness unresolved; only offline oracle gain; model cannot fit or lacks native support. Use independent verdicts per track: GO_PHENOMENON, GO_ONLINE_METHOD, NO_GO_INCREMENTAL, NO_GO_NO_PHENOMENON, HOLD_CORRECTNESS, BLOCKED_MEMORY, BLOCKED_SUPPORT, NOT_RUN. A blocked track is not a universal NO-GO. Do not force a positive outcome.

## 8. Resource allocation and execution autonomy

Start with independent feasibility/smoke jobs on approved disjoint devices if available: hybrid on 2 GPUs, conventional PD reference on 2, PCP on 4; sparse may require all eight and must be scheduled separately after fit analysis. Adjust to actual availability and topology. Prefer short screening and redirect budget to the strongest measured interaction. Run decisive comparisons without competing jobs sharing the same interconnect/host bottleneck, or verify absence of material contention. No fixed wall-clock limit was specified by the user; choose a practical bounded campaign and report elapsed time and GPU-hours. Do not idle merely to fill a budget. If implementation is blocked, diagnose and try supported alternatives; do not fake native execution. Do not launch expensive exhaustive grids without evidence.

## 9. Deliverables and reproducibility

Create an isolated branch (suggested `flashvep/pd-prefill-acceleration-composability-poc`, avoid collision). Use `poc_flashvep/pd_prefill_acceleration_composability/` for scripts, configs, frozen workload manifests, raw per-request results, traces, source hashes, logs and figures. Place human-readable reports in `poc_flashvep/reports/`:

- `pd_prefill_acceleration_composability_final_summary.md` (executive verdict, most important actual results, evidence classification, limitations)
- `pd_prefill_acceleration_support_prior_art_audit.md` (model fit, actual support, source links, novelty collisions)
- `pd_prefill_acceleration_online_pareto.md` (matched online results, tuned baselines, SLO/quality, CIs)
- `pd_prefill_acceleration_bottleneck_attribution.md` (critical path, interventions, rejected profiles)
- `pd_prefill_acceleration_method_candidates.md` (candidate decisions, negative results, further evidence required)

Include a README with exact reproduction commands, environment manifest, actual GPU mapping, request manifest hashes, raw data index, failures and resource restoration receipt. Store compact results and figure data; do not commit model weights, secrets, huge traces or unrelated files. Figures: TTFT vs load, joint goodput vs load, TPOT/TBT Pareto, phase breakdown, alpha retention for valid factorial arms, physical state/communication attribution, and decision matrix. Clearly distinguish measured, trace analysis, analytical/oracle and not-run values. Publish only task-owned changes using authorized repository credentials; if push fails, report local commit and blocker. Never claim a successful push without verification.

Final report must answer: Which alpha actually runs on H100? Which improves standalone service? Does the improvement survive PD? What physical cause explains any lost benefit? Does the cause survive tuning and prior-art controls? Is a novel multi-GPU intervention necessary, and does it deliver online TTFT/goodput while protecting decode and quality? If none qualify, recommend stopping or a specific bounded next test with evidence, not generic speculation.
