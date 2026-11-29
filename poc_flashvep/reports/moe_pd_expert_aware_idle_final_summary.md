# MoE-aware Idle Window Scheduling 최종 결과

**최종 판정은 `NO_GO_INCREMENTAL`이다.** 같은 크기의 Decode 배치에서 Expert 중첩을 높이면 H200의 Native forward가 빨라졌다. 이 효과를 Prefill에 실제 사용할 수 있는 D 유휴 시간과 연결해, FIFO 대비 TTFT를 줄이고 Native TPOT/TBT를 지킨다는 근거는 확보하지 못했다.

| 방향 | 가장 직접적인 증거 | 판정 |
|---|---|---|
| A. Expert 비용 기반 FIFO | 16K에서 같은 길이 요청의 Prefill 시간 p90−p10이 중앙값의 0.687%였다. 동일 요청 반복 편차 p95는 0.825%였다. 미래 Expert 정보로도 도메인 홀드아웃 MAE는 0.878→0.870ms였다. | `NO_GO_COST_HETEROGENEITY` |
| B. Expert 기반 Decode admission | 16K 같은 B에서 미래 route로 고른 고중첩 그룹의 실제 GPU forward는 1.70–3.59% 빨랐다. 고·저 그룹의 greedy output은 각 B에서 32/32 일치했다. 결정 전에 얻을 수 있는 P 마지막 행을 쓴 held-out 그룹의 실제 B4 개선은 FIFO 대비 0.15–0.40%였다. | `CONDITIONAL_PHYSICAL_SIGNAL` |
| C. 유휴 창 확대 | Fixed16 clean N128과 N512의 2행 이상 D iteration은 0이었다. 복수 Decode가 관측된 Fixed64 이상에서 D 요청 점유와 handoff 구간에 겹친 TBT tail도 늘었다. | `NO_GO_IDLE_OPPORTUNITY` |

[Prefill 비용](moe_pd_prefill_expert_cost_heterogeneity.md) · [동일 B 물리 대조](moe_pd_decode_expert_locality.md) · [Causal admission](moe_pd_expert_aware_admission.md) · [유휴 창](moe_pd_idle_window_consolidation.md)

## 온라인 사실

- **Generic FIFO.** 16K/Fixed16 N128, 예정 QPS 2.314에서 TTFT p95는 Native 2.630–2.713초, FIFO 1.723초였다. TPOT p95는 3.410–3.417→3.272ms, TBT p99는 4.729–4.852→4.815ms였다. 두 Native 반복 대비 strict 기준을 통과했다. D-local 24/128건의 원래 Prefill을 D가 실제 수행했다.
- **긴 실행의 보호 편차.** 같은 계열의 N512에서 5.672–6.080→2.206초로 TTFT가 내려갔지만 TPOT p95가 더 빠른 Native 반복 대비 6.88% 증가했다. 3.215의 N128에서도 보호 기준을 두 Native 반복 모두 충족하지 못했다. 두 조건 모두 모든 요청의 절대 Decode SLO는 충족했다.
- **출력 길이.** Fixed64 N64에서 Native의 39/64만 절대 Decode 한계를 통과했고 FIFO cap1은 64/64였다. TTFT p95는 1.849→2.659초로 늘었다. Fixed128에서는 12→64건을 보호했으나 TTFT가 1.957→14.384초로 늘었다. 같은 trace의 cap2 및 cap4는 두 목표를 함께 만족하지 못했다.
- **Natural EOS.** 원본 LongBench N64의 독립 확인에서 Native 두 반복은 2.435·1.475초, FIFO는 1.624초였다. Decode 보호는 통과했으며 두 Native 반복에 대한 TTFT 이득은 재현되지 않았다. 공식 평가 표본의 점수 차이는 +0.033·−0.010점이었다.
- **강한 Generic 대조.** Packed NIXL은 동일한 Fixed64 N64에서 Native의 절대 Decode를 39/64→64/64로 올렸다. 높은 부하의 Packed Fixed64 N128에서는 Generic cap1이 Decode를 지키며 TTFT를 13.36% 낮췄다. 해당 Native에서는 8,192번의 D iteration 중 복수 행을 실행한 경우가 없었다. 같은 GPU의 practical DP2·DP2/EP2·TP2는 대표 Fixed16에서 절대 Decode 95% 기준을 통과하지 못했다.

[전체 온라인 대조 및 출력별 수치](moe_pd_expert_aware_online_serving.md) · [실제 Native/FIFO Pareto](../moe_pd_expert_aware_idle_consolidation/results/figures/07-online-pareto-output64.png)

## 제한을 확인한 실험

높은 16K/Fixed16 N128에서 P는 가장 좋은 새 독립 Prefill의 95.9%를 처리했다. Native N512도 93.4%였다. 두 조건에서 D HTTP request-free 시간은 중앙 관측 구간의 36.17%와 38.35%였지만, P backlog proxy가 함께 있을 때 연속 창의 p95는 282.4·281.5ms였다. 실제 D-local의 중앙 서비스에 약 471ms가 필요했다. 같은 시점의 Native handoff와 첫 토큰 시점을 그대로 둔 계산에서는 첫 토큰 이후 Decode 비용을 전부 없애도 해당 길이를 넣을 추가 창은 0개였다. 이 마지막 수치는 `OFFLINE_ORACLE`이다.

Fixed64/128 2.314에서 클라이언트의 34ms 초과 구간 28/88개는 모두 동일 요청의 EngineCore에서도 34ms를 넘었고, 다른 D handoff의 제출–첫 토큰 구간과 겹쳤다. Fixed64 N128의 별도 진단에서 P가 실제로 만든 KV를 NIXL이 128건 모두 가져왔다. READ 게시부터 D worker KV-ready까지 p95는 203.2ms였다. 이 수신 측 지연의 원인이 모두 물리 전송이라는 인과 해석을 하지는 않는다. [D 요청/커널 상태 및 장출력 결과](moe_pd_idle_window_consolidation.md)

새로운 정확 재사용 가능성도 검사했다. 원본 layer 0 캡처 두 개에서 공통 prefix 25개를 빼고 각각 16,359개 BF16 Expert 입력을 비교했다. 같은 위치에서 token ID는 152건, Top-8 집합은 15건이 같았으나 Expert 입력이 비트 동일한 행은 0개였다. 위치를 자유롭게 비교한 payload hash 교집합도 0개였다. Qwen3 MoE의 Expert 입력은 같은 층의 self-attention과 residual 이후에 만들어진다. 이 결과는 두 문서의 첫 층 `TRACE_ANALYSIS`다. [Source와 동일 상태 검사](../moe_pd_expert_aware_idle_consolidation/results/exact_state_audit.json)

## 재현 범위와 미실행 항목

호스트는 `henn-0`, GPU5/6은 H200 143,771MiB와 NV18이며 BF16 체크포인트는 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`다. vLLM 0.26.0+cu129, PyTorch 2.11.0+cu129, NVIDIA Driver 580.126.16, NIXL 1.4.1, FA3 및 Native TritonExperts를 사용했다. P/D는 각각 KV48GiB이며 APC는 끄고 CUDA Graph를 유지했다. NVML의 장치 단위 SM/DRAM 활동과 CUPTI kernel activity를 구분했다. 계정에 GPU counter 관리자 권한이 없어 Expert weight만의 HBM 읽기 바이트는 검증하지 못했다. Fixed64 N128 공동 CUPTI에서 D 기록 손실과 5% 관측 guard 실패가 있었으므로 그 trace는 DIAGNOSTIC으로 보존했다.

Fixed16 3.215 재계측에서는 원래 토큰과 기록 손실 검증을 통과했다. P/D kernel busy와 교집합은 95.44%·16.49%·79.45%였고 tail 5% 관측 guard를 통과하지 못했다. 따라서 최종 공동 커널 그림도 DIAGNOSTIC이다. D에서 실제 복수 행이 없던 조건은 별도 clean 런타임 카운터로 확인했다.

A/B/C의 새 스케줄러, Kairos-style 및 ELDR+FIFO의 온라인 결합, 전체 Generic Adaptive Admission, 두 번째 MoE 및 Dense control, 새 method의 teacher-forced 전체 logits와 원본 품질 비열등성은 `NOT_RUN`이다. 기존 FIFO와 caps, 실제 GPU와 원래 route로 측정한 matched grouping, 별도의 진단 및 oracle을 사용했다. 같은 메커니즘의 기존 기능과 경계를 비교했고 이 캠페인에서는 독립적인 온라인 성능 기여를 확보하지 못했다. [논문과 지원 소스 범위](moe_pd_expert_aware_prior_work.md)

남은 근본 문제는 Prefill이 공급한 KV와 D 첫 토큰의 도착을 어떻게 조정해, 복수 Decode의 GPU 절감을 연속된 유효 Prefill 시간으로 바꾸는가다. 현재의 고정 출력 조건에서는 먼저 관측되는 제약이 더 작은 Expert 비용 차이가 아니라 준비된 요청 수와 handoff 시점이다.

초기 routing exporter의 `prompt_start == length` 요청은 pinned Runtime 검증에서 실패했다. 한 행을 포함해 내보낸 뒤 실제 Decode 구간을 분리하도록 수정하고 다시 실행했다. 또 matched-clean이 완료된 뒤 수정 중인 Bash launcher가 이어지는 실행에서 EOF를 내서, 후속 audit를 독립 실행으로 재개했다. 원래 실패 기록과 성공한 결과를 함께 보존했다.

Native 복원부터 마지막 GPU 계측까지 약 2시간 25분 동안 H200 시험을 진행했다. 선정 기준에 근거해 새로운 온라인 후보를 구현하지 않았고, 별도 재실행과 강한 Generic 대조로 결과를 확인했다. 실험 후 승인된 `train_lm.py`의 SHA와 GPU0–7의 실행 PID를 확인했다. 세 번의 측정에서 각 GPU의 이용률은 79–94%였다. [GPU 복원 기록](../moe_pd_expert_aware_idle_consolidation/results/burner_final.json)

[실험 계약](moe_pd_expert_aware_idle_poc_spec.md) · [재현 명령](../moe_pd_expert_aware_idle_consolidation/README.md) · [측정 요약](../moe_pd_expert_aware_idle_consolidation/results/summary.json) · [Figure 및 원시 자료](../moe_pd_expert_aware_idle_consolidation/results/)
