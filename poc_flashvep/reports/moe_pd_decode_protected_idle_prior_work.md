# MoE PD 후속 실험의 선행연구와 사전 판정 기준

Qwen3-30B-A3B 원본 BF16의 1P/1D에서 D의 유휴 시간에 prefill을 실행해 전체 요청의 TTFT p95를 줄일 수 있는지 검증한다. 기존 고부하 N64의 D-local whole-request deflection은 TTFT p95를 7.109초에서 4.959초로 줄였으며 TPOT p95는 3.269ms에서 19.420ms, ITL p99는 8.648ms에서 175.170ms로 증가했다. 기존 요청이 없을 때 D 작업을 시작하더라도 이후 도착한 native Decode는 실행 중인 prefill과 섞일 수 있다. 후속 실험은 시작 조건과 실행 중 D의 소유권을 각각 통제한다. [이전 MoE 온라인 결과](https://github.com/jyssys/MLLM-EP/blob/c3f354e25e553d4872bd5124765967e9c376908e/poc_flashvep/reports/moe_pd_idle_compute_final_summary.md)

## 선행연구 범위

| 선행연구 | 본 실험과 관련된 메커니즘 |
| --- | --- |
| 프로젝트의 MLLM EPD | `naive_isolated`는 D-local 요청의 첫 토큰에서 prefill 소유권을 풀지 않고 전체 HTTP 스트림이 끝날 때까지 유지한다. 후속 MLLM N64에서 같은 계열의 제어는 TTFT p95를 30.0% 줄였고 TPOT p95 및 ITL p99가 각각 6.86%, 6.61% 늘었다. 두 arm 모두 절대 Decode SLO 64/64였다. [기존 코드](https://github.com/jyssys/MLLM-EP/blob/f5d6d70d750ea7b0a2c9f0599e874c07d4a5409b/poc_flashvep/mllm_epd_prefill_heavy_modality_discovery/local_route.py) · [후속 MLLM 결과](https://github.com/jyssys/MLLM-EP/blob/f12303c030130ac348ed3f89d4d21b886de088b6/poc_flashvep/reports/mllm_epd_modality_aware_idle_execution_final_summary.md) |
| Kairos | P 예상 TTFT와 D 활성 Decode의 TBT를 함께 예측하고, D로 전환한 prefill을 적응형 chunk로 혼합 실행한다. 실험에 DeepSeek-V2-Lite MoE를 사용했고 제시한 TBT 계약은 70ms다. [Kairos §3–5](https://arxiv.org/html/2607.02043v1#S4) |
| FluidPD · SLOWeave | FluidPD는 P에 prefix를 두고 D가 suffix를 이어 처리한다. Decode 직전 남은 TPOT 여유로 chunk를 정하며 최소 256토큰을 실행하는 예외가 있다. SLOWeave는 이미 활성화된 Decode의 가장 가까운 다음 토큰 기한을 이용해 chunk를 선택한다. [FluidPD §4.3](https://arxiv.org/html/2610.06917v2#S4.SS3) · [SLOWeave §3](https://arxiv.org/html/2609.07883v1#S3) |
| Crossflow · PPD | Crossflow는 D가 제공하는 취소 가능한 compute·KV·transfer 예산과 실행 직전 제한 확인으로 D-local prefill을 제어한다. PPD는 D에 이미 존재하는 이전 turn의 KV를 재사용하는 append-prefill을 조건부로 배치한다. [Crossflow §4](https://arxiv.org/html/2609.27085v1#S4) · [PPD](https://arxiv.org/abs/2603.13358) |
| ExpertPlex · DuetServe | ExpertPlex는 공유 MoE 풀에 상주한 커널에서 tile 경계로 Decode 우선권을 보장한다. DuetServe는 prefill과 decode 사이 SM 공간 분할을 조절한다. [ExpertPlex §4](https://arxiv.org/html/2607.18002v1#S4) · [DuetServe §4](https://arxiv.org/html/2511.04791v2#S4) |

전체 스트림 격리와 D 예산 예약은 선행 구현에 근거한 일반 스케줄링 후보다. 이 실험의 근거 범위는 H200 1P/1D MoE의 실제 Native-relative Decode tail이다. D의 커널 유휴 비율과 앞으로 쓸 수 있는 안전 시간은 각각 별도로 확인한다.

## 실행 가설 및 대조

| 가설 | 실행 가설을 구분할 대조 |
| --- | --- |
| **전체 스트림 게이트.** D가 비어 있고 P가 밀릴 때 D-local 요청 한 건을 시작한다. 해당 스트림이 끝나면 보류 중인 native handoff를 우선한다. 장시간 prefill과 활성 Decode의 직접 중첩이 사라지면 TPOT/TBT tail이 개선될 수 있다. | 같은 D 토큰 예산의 ungated deflection과 비교한다. 첫 토큰에서 소유권을 푸는 경로와 마지막 토큰까지 유지하는 경로가 다르게 작동하는지 본다. 보류 시간이 native TTFT에 포함되며 여러 KV 전송이 해제 후 한꺼번에 진행되는지 기록한다. |
| **Native scheduler 게이트.** D의 활성·준비 Decode가 없는 tick에서만 보조 prefill chunk를 발행한다. 다음 tick에서 Decode를 먼저 검사하며 미완료 보조 요청의 KV를 유지한다. P 진행률에서 알게 된 가까운 native handoff 예약을 고려하면 잔여 chunk의 충돌을 줄일 수 있다. | 예약 없는 decode-first와 비교한다. Native KV fetch 대기와 실제 compute-ready를 구분하고, 보조 chunk와 native Decode가 같은 step에 배치되었는지 확인한다. 실행 중인 커널은 다음 경계까지 계속된다. 과거·현재의 이벤트로만 판단한다. |
| **아직 시작하지 않은 FIFO 요청 배치.** P에 아직 제출하지 않은 대기열의 선두 요청을 D 유휴 시 즉시 배치한다. 외부 도착 순간에만 deflect하는 정책보다 지속적으로 작업을 공급할 수 있다. | 정책을 끈 동일 P 제출 큐와 같은 P 동시 제출 수를 비교한다. P에 이미 제출한 요청은 옮기지 않는다. P 단독 처리율, 도착→제출 대기, D가 실제 처리한 요청과 토큰, 가장 오래 대기한 요청의 지연을 함께 본다. |

설치된 vLLM 0.26.0+cu129에서 `--scheduler-cls`를 통해 비동기 스케줄러를 비교할 수 있다. 기존 `throttle_prefills`는 DP cadence 제어를 위한 옵션이며, capacity-bound 상태와 활성 Decode 조건에 따라 동작한다. Native scheduler 게이트는 활성·대기 요청 선택과 각 step의 token 수를 직접 확인해야 한다. [vLLM v0.26.0 Scheduler](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/core/sched/scheduler.py) · [AsyncScheduler](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/core/sched/async_scheduler.py)

## 고정 판정 기준

- 동일 H200 2대, 모델 revision·BF16·KV 예산·APC·입력·출력·도착 시각을 고정한 Native PD와 비교한다. 주 대상은 16K/Fixed16의 근접부하 2.314 req/s와 고부하 3.215 req/s다. 한정된 과부하 코호트의 drain과 지속 가능한 처리율은 따로 본다.
- **TTFT p95 ≥15% 감소, TPOT p95와 토큰 간 지연 TBT p99 각각 ≤5% 증가, 절대 Decode SLO ≥95%와 Native 대비 비열등**을 동시에 적용한다. 절대 기준은 요청 TPOT ≤33ms, 모든 관측 TBT ≤34ms다. TTFT 5초를 포함한 Joint SLO 및 goodput도 병기한다. TTFT는 클라이언트 도착부터 첫 토큰까지이며 권한 대기와 KV handoff 보류를 포함한다.
- **Decode shape 통제.** 동일 D `max_num_batched_tokens`, `max_num_seqs`, 비동기 scheduling 및 CUDA Graph의 native 무보조 대조를 실행한다. 후보가 native 동시 수를 제한하면 같은 제한의 무보조 arm을 하나 더 둔다. 기본 NativeStrong도 유지한다. 전체 요청이 주 판정 표본이며, 같은 ID의 native 유지 요청끼리 비교한 결과와 D-local 요청 결과를 별도 제시한다. D 활성 수, 실제 step rows, context와 KV transfer 동시 수를 출력한다. 배치가 바뀐 정책 효과는 전체에서 판단하고 같은 shape의 분석으로 직접 실행 영향을 진단한다.
- 동일 open-loop 도착, 완료 요청 수와 출력 계약을 확인한다. SSE 한 이벤트에 토큰이 합쳐진 횟수와 같은 시각으로 기록한 토큰 간격 수를 제시한다. 커널 진단 또는 사후 여유로 온라인 승격을 대신하지 않는다.
