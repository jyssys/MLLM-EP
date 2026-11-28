# Qwen3-30B-A3B Prefill-heavy PD 연구 결과

**Motivation은 `CONDITIONAL_PREFILL_HEAVY`, 물리 판정은 A/B/C 모두 `NO_GO_INCREMENTAL`이다.** 실제 1P/1D에서 높은 P SM 활동과 backlog, 낮은 D SM 활동을 재현했다. 공동 커널 계측은 관측 오버헤드 기준을 넘겼다. D의 기존 원본 weights로 Expert 작업을 실행했으나 통신을 포함한 같은 작업 대조에서 일반 Token 분할과 같은 자원의 DP2를 앞설 근거가 부족했다. 신규 A/B/C Online Serving은 `NOT_RUN`이다.

## 모델·실험 계약

같은 H200 5/6에서 Qwen3-30B-A3B `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, BF16 원본, 48개 MoE layer, 128 Experts와 original top-8 routing을 썼다. Native 용량 증거에서 P의 토큰 budget은 B16384, D는 B8192였고, 양쪽 weight storage는 각각 **56.871 GiB**, 실제 Fused MoE weight와 CUDA Graph를 사용했다. KV tensor는 GPU별 **48 GiB**, 합산 device 사용량은 P **108.276 GiB**, D **107.044 GiB**였다. Original MoE, FA3, NIXL 및 청정 online benchmark에서 native CUDA Graph를 유지했다. [실험 계약](moe_pd_prefill_heavy_idle_compute_poc_spec.md) · [런타임 및 체크포인트](../moe_pd_prefill_heavy_idle_compute_discovery/results/runtime_receipt.json)

## Native Motivation

독립 P는 16,384-token prompt에서 최고 테스트 B16384로 **2.572 req/s**, **42.13K input tok/s**를 완료했다. 실제 Native P가 만든 16K prompt 전체 KV를 imports한 D 단독 Fixed64 측정에서 동시에 8건을 제출한 세 반복은 총 **24/24**가 Decode SLO를 통과했고 pooled 완료율은 **4.91 req/s**였다. 16건씩 제출한 세 반복은 완료율 5.48 req/s에서 35/48만 Decode SLO를 통과했다. D stage 수치는 실제 수신과 첫 출력 및 완료를 포함한 finite batch이며 sustainable capacity는 별도다. [용량, 입력·출력 sweep 및 유휴 그림](moe_pd_prefill_heavy_motivation.md)

원본 길이를 맞춘 16,384-token, Fixed16, QPS 3.215 N128 Native clean run에서 **P/D SM activity 94.71%/8.07%**, **P 대기 평균 13.79**, P 완료 입력율은 최고 독립 P finite reference의 **95.71%**였다. D capacity waiting 최대는 0이었다. 128/128이 Decode SLO를 통과했다. 이 조건은 offered load가 P 독립 service보다 높았고 queue가 늘어나는 것이 관측됐다. D의 GPM SM active와 CUDA kernel 측정은 증거 등급을 나눴다. [Native 동시 계측](moe_pd_prefill_heavy_motivation.md)

더 낮은 QPS 2.314에서 같은 N128의 clean 실험은 **P/D SM 85.7%/7.3%**, 평균 P 대기 **0.70**, TTFT p95 **2.473 s**, Decode **128/128**이었다. 중앙 구간의 **36.61K input tok/s**는 최선 독립 P finite reference의 **86.9%**였다. 제한된 중앙 구간에서 Prefill-heavy GPU activity를 유지하면서 burst가 처리되는 것을 관측했다. 임의의 장시간 운영에서 같은 부하를 처리할 수 있는지는 이 실험 범위를 넘어선다. [Near-capacity 대조](moe_pd_prefill_heavy_motivation.md)

Clean N128 중앙 구간 GPM에서 3.215 req/s의 P/D Tensor activity는 **62.4%/0.8%**, DRAM bandwidth activity는 **16.8%/6.3%**, P 송신과 D 수신은 **3,868/3,848 MiB/s**였다. 2.314 req/s의 대응 값은 **56.4%/0.7%**, **15.3%/5.7%**, **3,504/3,544 MiB/s**였다. P는 독립 서비스 상한에 근접했고 Tensor Core 활동이 높았다. 이 수치로 연산 유닛의 최대 처리율이나 D의 실제 제시간 완료 예산까지 확정할 수는 없다. [GPM 원자료](../moe_pd_prefill_heavy_idle_compute_discovery/results/raw_native_probes.tar.gz.manifest.json)

실제 NIXL READ 기록 128/128을 Native 요청과 일치시켰다. first post에서 D worker의 KV-ready까지 p95 **202.06 ms**, DONE 관측에서 ready까지 p95 **0.116 ms**였고 실제 native telemetry에는 **206,158,430,208 B**의 전체 prompt KV가 포함됐다. 보수적인 READ outstanding 상한 구간은 중앙 구간의 **35.5%**였다. 이 N128 계측의 프로파일된 TPOT는 before/after 대조보다 74.94%/51.73% 증가했고, D CUPTI는 513,792 records를 놓쳤다. 해당 run은 joint kernel-idle 판정에서 제외했다. READ 기록은 `DIAGNOSTIC`이며 exclusive DMA 및 deadline-safe idle은 별도 검증 대상이다. [원시 Clock 및 NIXL 계측](moe_pd_operator_critical_path.md)

경량 N64 CUPTI에서는 양 GPU의 kernel record 손실이 0이었다. 같은 **15.447 s** 중앙 구간에서 P/D kernel busy는 **92.72%/15.56%**, P kernel busy ∩ D kernel idle은 **77.80%**였다. D의 연속 kernel-idle 구간 426,162개 중 **32개가 100 ms 이상**, **27개가 250 ms 이상**, **5개가 500 ms 이상**이었다. P/D를 계측한 profile은 63/64만 완료했고 전후 clean은 각각 64/64였다. Paired 최대 변화 **39.96%**로 5% observer gate에 실패했다. 따라서 이 값들은 `DIAGNOSTIC`이며, 전송·대기열·요청 기록이 완전한 사용 가능 예산 및 측정 기반 배치 oracle은 `NOT_RUN`이다. [공동 커널 계측](moe_pd_prefill_heavy_motivation.md) · [Oracle 보류 근거](moe_pd_idle_window_oracle.md)

같은 N128의 P CUPTI 캡처에는 손실이 없었다. P Kernel Busy **96.8%**였으며 P 커널 활성 시간 합집합에서 Attention **46.8%**, 이름으로 확인한 Expert compute **33.0%**, MoE routing/combine **2.2%**, 일반 Linear/GEMM **11.1%**였다. Paired observer 기준을 넘긴 epoch에서 계측한 서비스 구간의 kernel 기여율이므로 `DIAGNOSTIC`이다. 개별 요청의 Prefill critical path 비율은 별도 검증이 필요하다. [Operator attribution](moe_pd_operator_critical_path.md)

## A와 B의 물리 판정

48개 중 실제 첫 Layer를 원본 BF16 checkpoint와 원본 prompt, native router로 재구성했다. H200 쌍에서 Native Triton Fused Experts CUDA Graph를 기준으로 18개 실제 batch-one/query-context 형상과 378개 split arm을 시험했다. A와 B는 P/D의 원래 Expert weights를 재사용했다. 원본 expert ID·route weight를 유지했으며 378개 arm 모두 해당 Layer의 상대 L2 기준 0.006을 통과했다. 최대 오차는 0.002700이다. Native graph와 eager는 모든 18개 형상에서 bitwise 일치했다. 후보 full-model logits·KV와 자연 품질은 이 Layer 검사 범위를 넘어선다. [정합성, 물리 DAG 및 시간 예산](moe_pd_expert_split_physical.md)

| 물리 후보 | 16,384 query 결과 | 판정 |
| --- | --- | --- |
| A · Whole-expert assistant | 고정 문서의 Expert 경로 −0.1%, 원본 장문 +2.9%. 같은 routed work의 전체 Token control보다 31.6–44.5% 느림. | `NO_GO_INCREMENTAL` |
| B · Intra-expert rows | Expert 경로 +11.2–11.5%. 공통 Attention 등을 포함한 optimistic block 절약은 4.6–4.8%. 같은 routed work의 전체 Token control보다 27.5–28.0% 느림. | `NO_GO_INCREMENTAL` |

Top-8에서 한 token의 assignments가 P와 D 양쪽에 놓이기 쉽다. B의 40% assignment 예산은 D에 **8,826–8,883**개 activation rows를 보내고, 같은 양의 전체 Token control은 **6,554**개만 보냈다. B의 양방향 payload는 **72.87–73.34 MB**, 대조는 **54.11 MB**였다. 별도 실제 선택·compaction 중앙값 **0.454–0.466 ms**가 물리 MoE 절약 **0.300–0.309 ms**보다 컸다. 128/512/2,048 query의 후보는 Native보다 느렸다. 전체 Token을 한쪽에서 완료하면 그 token의 route를 원래 Fused MoE로 함께 계산하고 같은 activation을 양쪽에서 소비하는 비용을 줄일 수 있었다. [A Expert 단위](moe_pd_expert_level_compute_split.md) · [B 행 단위](moe_pd_intra_expert_token_split.md)

16K의 가장 빠른 A2 분할을 동일 GPU에서 순차 실행하는 A1도 대조했다. Native Fused MoE **2.652–2.655 ms**는 전송과 packing 없이 두 Expert launch로 나눴을 때 **3.446–3.461 ms**, 매 실행의 packing까지 포함하면 **3.745–3.777 ms**였다. 모든 90개 A1 arm에서 layer 상대 L2 0.006을 통과했다. 이 대조는 통신 전에도 launch와 분할 형상 비용이 존재함을 확인한다. [A1 원자료](../moe_pd_prefill_heavy_idle_compute_discovery/results/expert_a1_local/summary.json)

A/B 물리 arm은 GPU마다 해당 Layer의 원래 Expert weight 1,207,959,552 B를 그대로 썼다. P side에는 실제 앞방향 activation·route buffer와 반환 buffer가 필요했다. 이 명시 저장량은 16K의 가장 빠른 A에서 약 107.36–115.64 MB, B에서 72.87–73.34 MB였다. D는 실제 상대편 입력 buffer와 결과 tensor를 썼다. GEMM의 peak workspace 및 full-model online 보조 경로의 peak VRAM은 확인하지 않았다. [원본 buffer와 장치 전송 코드](../moe_pd_prefill_heavy_idle_compute_discovery/expert_physical.py)

실행 중인 D의 새 업무가 끝날 때까지 새 native-like Decode 작업이 기다리는 FIFO probe는 30% 배치에서 A **2.07–2.19 ms**, B **1.13–1.14 ms**의 ingress+Expert enclosure를 관측했다. Active Decode 시 추가 dispatch를 거절했다. 이 결과는 실제 장치 경계의 분리 실험이며 full-model TPOT 또는 online TBT로 사용하지 않는다. 실제 deadline-safe 예산과 작업 완료율은 후보 online 통합이 필요하다. [D time budget 실측](moe_pd_expert_split_physical.md)

## C의 물리 판정

독립 요청들의 Attention과 원격 Expert를 네 개 원본 Layer에 걸쳐 교차 발행했다. 실제 peer-copy와 비용 전체가 있는 B8192 geometry에서 Pipeline2는 **7.356 ms**, 같은 두 microbatch의 serial peer는 **11.788 ms**, 동일 GPU 수의 DP2는 **7.047 ms**였다. B16384 uncached는 **13.183/23.287/12.173 ms**였다. 4K cached prefix가 있는 B8192에서 가장 좋은 C는 **8.596 ms**로 DP2 **8.647 ms**와 약 **0.6%** 차이였다. B16384 cached에서 가장 빠른 C는 **17.205 ms**, 동일 자원의 DP2는 **15.260 ms**였다. 물리 P2P 전송, 실제 중첩, 독립 요청별 정확성이 성립하는 범위에서 C는 같은 자원의 strong control 대비 10% 개선 근거를 확보하지 못했다. 이 microbatch 형상은 실제 Native의 batch-one 16K iteration와 구분된다. C는 **`NO_GO_INCREMENTAL`**이다. [Timeline 및 물리 P2P 비교](moe_pd_attention_expert_pipeline.md)

## Online 정확성과 분리

Qwen3 MoE Native PD에서 실제 NIXL handoff 후 D가 첫 token과 decode를 생성했다. N8 A/A 두 번은 8/8 완료, 전체 greedy sequence 7/8 일치였다. 한 응답에서 첫 차이가 7번째 token에 나타났다. 충분히 priming한 N128 paired 관측은 128/128 출력 sequence가 모두 일치했다. Native 원본 장문 QPS1.8의 EOS 허용 샘플은 24/24 완료했고 18개가 128-token cap보다 짧았다. Decode SLO는 19/24였으며 ITL p99는 65.102 ms였다. 이는 Native 품질/부하의 별도 범위이며 A/B/C의 task-quality 증거는 `NOT_RUN`이다. [Native와 Online 기준선](moe_pd_decode_protection_online_serving.md)

동일 3.215 req/s N64에서 각 방식이 완료한 실제 기준선 결과다. Strict Decode를 충족한 구성은 Native PD 하나였다. EP2는 64개씩 서로 다른 Expert를 보유한 두 rank가 실제 all-to-all을 수행했다. DP2/EP2와 TP2에 더 큰 실용 KV 용량을 허용했고, 별도 48 GiB 유효 용량 대조도 실행했다. B4는 같은 요청에서 실제 NIXL 전송을 **103.08→77.31 GB**로 줄였으며 strict Decode에 실패했다. [실용·제어 기준선, 실제 Expert 배치 및 Native CUDA Graph 범위](moe_pd_native_aggregated_baselines.md)

| 16K/16, N64 | TTFT p95 | TPOT p95 | ITL p99 | 절대 Decode | Joint req/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native PD | 7.109 s | 3.269 ms | 8.648 ms | 64/64 | 1.717 |
| B4 Token Suffix | 2.892 s | 75.953 ms | 338.650 ms | 5/64 | 0.233 |
| B5 Whole Deflection | 4.959 s | 19.420 ms | 175.170 ms | 46/64 | 1.795 |
| DP2 B8192 | 1.121 s | 100.786 ms | 247.782 ms | 31/64 | 1.537 |
| DP2/EP2 AGRS | 2.101 s | 274.536 ms | 303.288 ms | 4/64 | 0.195 |
| TP2 B8192 | 1.406 s | 129.945 ms | 148.675 ms | 14/64 | 0.700 |

## 문헌과 적용 범위

ExpertPlex는 전용 shared pool에서 P/D attention을 분리하고 tile 단위로 Decoder를 우선한다. Janus와 METRO는 요청 또는 batch의 전체 Expert를 이미 있는 replica로 배치하는 메커니즘을 포함한다. SGLang의 actual per-route replica dispatch는 원본 논리 Expert를 유지한다. MegaScale-Infer와 ASAP에는 독립 attention/FFN pipeline 사례가 있다. 이 연구에서 검증할 좁은 차이는 이미 상주한 별도 Native PD의 D를 유휴 중에만 빌려 Decode 격리와 추가 TTFT 이득을 함께 확보하는 것이다. 물리적 비교에서 A/B에 대해 그러한 추가 이득은 확보하지 못했다. [논문과 공개 구현의 audit](moe_pd_idle_compute_prior_work.md)

## 연구 질문과 증거 범위

| 질문 | 답변 | 증거 |
| --- | --- | --- |
| 1. 일반 AR MoE의 P saturation과 D idle | 높은 P SM 활동과 대기, 낮은 D SM을 실제 1P/1D N128에서 함께 관측했다. | `MEASURED_ONLINE`, `TRACE_ANALYSIS` |
| 2. 실제 P/D kernel 및 SM | 고부하 clean P/D SM 94.71–94.96%와 8.07–8.21%. 경량 N64의 P/D kernel 92.72%/15.56%, P busy∩D idle 77.80%. Profile이 paired 5% 기준을 통과하지 못했다. | `MEASURED_ONLINE`, `DIAGNOSTIC` |
| 3. 대표 조건 | 16,384→16, 3.215 req/s N128에서 P 대기 평균 13.79, D capacity 대기 0, 절대 Decode 128/128. | `MEASURED_ONLINE` |
| 4. 낮은 부하 | 2.314 req/s N128에서 P/D SM 85.7%/7.3%, TTFT p95 2.473 s, Decode 128/128. 무한 지속을 확인한 부하 시험은 없다. | `MEASURED_ONLINE` |
| 5. 실제 사용 가능한 D 예산 | N64에서 원시 D kernel idle 100/250/500ms 이상 구간은 32/27/5개였다. 별도 N128에서는 NIXL READ의 가능한 진행 구간이 중앙 ROI의 35.5%였다. 관측 결과에서 사용 가능한 deadline-safe 예산은 검증하지 못했다. | `DIAGNOSTIC`, `NOT_RUN` |
| 6. Expert 기여율 | 손실 없는 P trace에서 그룹화된 Expert compute는 활성 시간의 33.0%였다. 동일 paired epoch의 observer 오류 때문에 서비스 구간 attribution이다. | `DIAGNOSTIC` |
| 7. A의 순이득 | 16K 실제 장치 및 두 방향 전송에서 Expert 경로 −0.1%~+2.9%. | `MEASURED_PHYSICAL` |
| 8. B와 A | 동일 Expert 내부 행 배치 B가 16K 두 문서에서 A보다 빠르다. 동일 routed work의 일반 Token 대조보다 27.5–28.0% 느렸다. | `MEASURED_PHYSICAL` |
| 9. C의 bubble | 독립 요청 실행으로 직렬 remote 대비 paired 28.75–45.50% 감소. 같은 H200 예산의 DP2에서 가장 큰 paired 개선은 0.82%. | `MEASURED_PHYSICAL` |
| 10. 실제 Resident D와 Buffer | 추가 Expert replica 없이 같은 weight를 사용했다. 선택된 B16K의 명시적 양방향 Buffer는 72.87–73.34 MB 수준이며 full-model peak workspace는 미측정이다. | `MEASURED_PHYSICAL` |
| 11. 일반 Token Split·Deflection 대비 | 같은 routed work에서 A/B의 추가 물리 이득은 없었다. B4/B5는 같은 online N64에서 TTFT p95를 59.32%/30.24% 줄였고 모두 strict Decode에 실패했다. | `MEASURED_PHYSICAL`, `MEASURED_ONLINE` |
| 12. Agg DP2/EP2 대비 | C는 같은 두 GPU의 DP2 물리 기준선을 뚜렷하게 앞서지 못했다. Aggregated EP2와 Native PD의 실제 TTFT–Decode 비교는 별도 표에 있다. | `MEASURED_PHYSICAL`, `MEASURED_ONLINE` |
| 13. Native Decode 유지 | Native 고정 출력 N128 128/128과 D-only 실제 import 실험을 확인했다. A/B/C가 본래 full serving TPOT/ITL을 유지하는지는 미실행이다. | `MEASURED_ONLINE`, `NOT_RUN` |
| 14. ExpertPlex와 다른 이득 | 기존 Native D의 원래 weight와 temporal admission은 배치가 다르다. 신규 방식의 독립적인 성능 이득은 확보하지 못했다. | `TRACE_ANALYSIS`, `MEASURED_PHYSICAL` |
| 15. Online 승격 | 없음. 세 후보 모두 실제 강한 물리 대조에서 승격 근거가 부족했다. | `NO_GO_INCREMENTAL` |
| 16. Secondary MoE | DeepSeek-V2-Lite-Chat은 Primary 후보의 물리 기준 미달로 `NOT_RUN`. | `NOT_RUN` |
| 17. 실패 원인 | 여러 top-8 route가 한 Token의 BF16 activation을 양쪽에 요구한다. 분산된 작은 GEMM, route compaction, 반환 및 재병합 비용이 줄인 계산을 상쇄했다. C의 비용에는 요청 간 버블과 Layer별 왕복이 포함됐다. | `MEASURED_PHYSICAL` |

## 원자료와 그림

- Native [P/D SM timeline](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/native_pd_shared_sm_timeline.svg), [공동 Kernel 및 D idle 분포](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/joint_idle_2.svg), [입력 × 출력 × Offered Load](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/native_pd_full_operating_grid.svg), [P/D 독립 용량](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/native_stage_capacity.svg), [P operator 점유](../moe_pd_prefill_heavy_idle_compute_discovery/results/motivation/operator_unions_1.svg)
- [실험 종료 후 승인된 GPU0–7 burner 상태](../moe_pd_prefill_heavy_idle_compute_discovery/results/burner_restore.json)
- A/B [실제 expert routes](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_expert_route_share.png), [전송과 물리 makespan](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_assignment_and_transport_cost.png), [D-side 예산과 물리 작업](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/ab_useful_work_d_budget.png), [A/B 실행 순서](moe_pd_expert_split_physical.md)
- C [P/D pipeline timeline 및 물리 비교](../moe_pd_prefill_heavy_idle_compute_discovery/results/pipeline_physical/attention_expert_pipeline.svg)
- Online [TTFT–TPOT–ITL](../moe_pd_prefill_heavy_idle_compute_discovery/results/baselines/native_pareto.svg), [Joint Goodput 및 Decode SLO](../moe_pd_prefill_heavy_idle_compute_discovery/results/baselines/native_attainment.svg), [모든 기준선과 EP2 검증](moe_pd_native_aggregated_baselines.md), [후보 판정](../moe_pd_prefill_heavy_idle_compute_discovery/results/figures/candidate_verdict_matrix.svg)
- [Native 계측 원자료 및 SHA-256](../moe_pd_prefill_heavy_idle_compute_discovery/results/raw_native_probes.tar.gz.manifest.json), [온라인 비교 원자료 및 SHA-256](../moe_pd_prefill_heavy_idle_compute_discovery/results/raw_native_baselines.tar.gz.manifest.json), [재현 명령](moe_pd_prefill_heavy_idle_compute_poc_spec.md), [소스 및 외부 도구 SHA-256](../moe_pd_prefill_heavy_idle_compute_discovery/results/source_provenance.json)
