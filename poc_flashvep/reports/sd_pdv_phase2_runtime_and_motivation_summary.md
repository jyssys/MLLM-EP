# SD-PDV Phase II — 분리 Runtime과 2GPU Online 검증

## 결론

**이전 Runtime HOLD는 해결했다.** Qwen3-8B의 Independent Draft, EAGLE3, DFlash에서 실제 PV/D와 PD/V를 구현했다. 두 배치에서 Native proposer와 rejection sampler를 그대로 사용했다. 각 방식은 다중 요청이 겹치는 N64 Online Serving을 완료했다. 세 방식과 두 배치의 조합은 각각 Batch-invariant Greedy에서 AR 참조와 48/48건이 일치했다.

**신규 배치가 가장 강한 기준선보다 낫다는 근거는 확보하지 못했다.** DFlash K15의 신규 LongBench 두 조건에서 네 배치를 N128×3 독립 시작으로 비교했다. 총 3,072/3,072건이 완료됐다. 각 시작에서 네 배치의 전체 출력 토큰이 일치했다. 두 조건에서 P/DV가 사전 등록한 목적함수의 최선이었다. PV/D는 첫 토큰 지연을 크게 줄인 조건이 있었지만 TPOT 또는 SLO goodput의 승격 조건을 충족하지 못했다.

**연구 권고: 지금 TTS-PDV를 SD-PDV로 전환하지 않는다.** 세 단계의 물리 수요 차이, 실제 장치 간 겹침, Target KV 이동 제거는 별도의 실측 성과다. 이 현상은 신규 배치의 종합 성능 우위나 일반적인 배치 순위 역전을 뜻하지 않는다.

[Phase I 보고서](sd_pdv_motivation_discovery_summary.md) · [실행 코드](../sd_pdv_phase2/) · [원자료 인덱스와 Figure](../sd_pdv_phase2/artifacts/)

## 1. 이전 실패와 수정 범위

이전 기준점은 `5c14be1d5184ceaa46fd71be1c969773ae9234b4`다. Phase I 원자료는 `/home/esjung/external/sd-pdv-discovery-20261210`에 그대로 남겼다.

- 이전 EAGLE3 K5, 16K/128, 2 req/s에서 P/DV의 TPOT p95는 Agg보다 80.89% 낮았다. TTFT p95는 7.24배였고 SLO goodput은 14.00% 낮았다. 새 실험은 이 배치 효과와 별개로 PV/D와 PD/V를 평가한다.
- 이전 DFlash의 자연 EOS N32에서 TPOT p95는 11.745→7.278 ms/token이었다. E2E p95는 3.388→2.652 s였다. SLO goodput은 3.493→3.711 req/s였지만 TTFT는 증가했다. 단일 개발 시작이다.
- Phase I의 물리 Capture 0/7개가 관문을 통과했다. 52.44% Draft와 74.66% Verify는 당시의 진단값이다. 새 적격 측정값으로 대체한다. 양쪽 보고서가 Draft 초기화와 Feature 처리를 포함하는 방식도 다르므로, 수치를 그대로 이어 붙이지 않는다.
- 이전 MineDraft는 HTTP Warm-up에서 `IndexError`였다. 한 요청에서 재현했다. 별도 in-process 경로는 Request/Sequence ID 문제와 KV Block 조회 오류가 있었다. 공식 토큰 ID 직렬화와 비동기 MQ Engine Client를 사용해 실제 Open-loop Serving을 복구했다. HTTP Endpoint 성공은 보고하지 않는다.

각 실패, 재현 조건, 수정은 [실패 기록](../sd_pdv_phase2/failure_audit.md)에 있다.

## 2. 모델, Runtime 및 실제 장치 배치

Target은 `Qwen/Qwen3-8B`다. vLLM `0.32.0+cu129`, PyTorch `2.13.0+cu129`, Transformers `5.19.0`, V2 Model Runner, NIXL `1.4.1`, BF16, TP1을 사용했다. [모델 Revision](../sd_pdv_motivation_discovery/config.py)은 이전 실험과 동일하다. Native Chunked Prefill과 CUDA Graph를 유지했다. Independent Draft의 일부 Native 경로는 원래 Eager다. Core 비교에서 APC를 껐다. 신규 Split Runtime은 APC와 LoRA를 지원하지 않는다.

| 배치 | 첫 번째 GPU | 두 번째 GPU | 장치 경계 |
|---|---|---|---|
| Agg SD | P+D+V | P+D+V | 두 독립 Native 복제본 |
| P/DV | P와 Native Draft 초기화 | D+V | Target/호환 Draft KV의 NIXL Handoff |
| PV/D | 한 Target Engine의 P+V, Target KV | D와 지속 Draft KV | 매 라운드의 제안 및 상태를 GPU P2P로 전송 |
| PD/V | P, Draft 초기화, 이후 D | V와 Target KV | NIXL과 GPU P2P를 모두 사용 |

Independent Draft는 Qwen3-0.6B 자기회귀 Draft다. EAGLE3는 AngelSlim의 Target Feature 조건부 자기회귀 Draft다. DFlash는 z-lab DFlash-b16의 병렬 블록 Draft다. 세 방식의 Native 알고리즘을 서로 바꾸지 않았다. PV/D는 Target Weight와 Target KV를 한 Engine 안에서 공유한다. PD/V의 P Producer와 원격 Draft 경로는 같은 GPU에 별도의 Draft 사본을 둘 수 있다. PD/V에 단일 Draft 복제본의 메모리 이점이 있다고 해석하지 않는다.

각 Serving Arm은 H100 80GB 두 대를 사용했다. Driver는 `570.211.01`이다. GPU 쌍은 NV18 경로였다. 독립 Arm만 병렬로 실행했다. 비교 중에는 물리 GPU 쌍을 바꾸지 않았다. CPU Affinity와 GPU ID는 예약 원장에 남겼다.

Engine은 같은 논리적 KV Block ID를 사용한다. Drafter는 할당된 Device의 KV를 유지한다. 매 라운드의 전체 Prefix를 다시 Prefill하지 않는다. Commit, Rejection, EOS는 Native 상태 기계를 따른다. NIXL의 Consumer는 KV Descriptor를 실제 Cache 주소의 Device에 등록한다. 호환성 검사를 우회하지 않는다. 일반 JSON RPC를 speculative round마다 사용하지 않는다.

분리 Drafter는 별도 GPU에서 실행하지만 단일 Engine의 Scheduler를 따른다. 기본 PV/D에 독립적인 Draft 입장 Queue나 Worker Pool은 없다. 두 Engine을 쓴 별도 대조에서는 Queue도 두 개로 나뉜다. 이것을 단일 Weight 사본의 병렬 Pipeline으로 표기하지 않는다.

## 3. 정합성, 상태, Online 구현 관문

AR, Native SD, Custom Split SD를 같은 문제와 Greedy 설정에서 대조했다. W1 16K/64, W3 4K/64, 자연 EOS가 가능한 길이 제한 Cohort에서 각각 N16을 실행했다. 표의 48은 세 Cohort의 합이다. 확률적 분포 보존을 검증한 표가 아니다.

| 방식 | PV/D vs AR | PD/V vs AR | 실제 Online Serving |
|---|---:|---:|---|
| Independent Draft K5 | 48/48 | 48/48 | 두 배치 N64 완료, 요청 간 겹침 확인 |
| EAGLE3 K5 | 48/48 | 48/48 | 두 배치 N64 완료, 요청 간 겹침 확인 |
| DFlash K15 | 48/48 | 48/48 | 두 배치 N64 및 N128×3 완료 |

초기 EAGLE3 Split은 출력 토큰이 맞아도 수락량이 비정상적으로 낮았다. Target Attention 입력의 원격 CUDA Graph Buffer를 라운드마다 갱신하도록 수정했다. 이후 Greedy 대조에서는 Native EAGLE3와 라운드 수, 수락 토큰 수가 일치했다. DFlash에서는 출력이 같아도 일부 라운드 수가 달랐다. 예를 들어 W3 N16의 Native Agg와 PV/D에서 Verify 라운드는 347회와 344회였다. 수락 토큰은 701개와 697개였다.

Independent Draft의 취소 검사에서 Agg, PV/D, PD/V의 수락 Prefix를 각각 917, 883, 951개 라운드에서 확인했다. 불일치는 없었다. 세 배치 모두 첫 토큰 거부, 중간 토큰 거부, 전체 수락, Block 내부 EOS를 관측했다. 각 배치에서 취소 2건의 Engine 종료를 확인했다. 다른 요청은 정상 완료했다. 취소한 요청을 재제출한 출력은 취소 시점까지의 Prefix와 일치했다. 이 검사는 성능 분모에 넣지 않는다. Logit 전 원소 및 stochastic exactness는 독립 검증하지 않았다.

이전 단문 검증을 넘어 EAGLE3 K5의 16K/128, 0.70 req/s에서도 AR과 SD를 대조했다. 네 SD 배치 모두 AR과 32/32건 일치했다. PV/D와 PD/V는 대응 Native SD 경로의 라운드 수와 수락 토큰 수도 지켰다.

## 4. 물리 GPU 수요와 계측

계측은 Warm-up과 Graph Capture 뒤의 고정 구간을 사용했다. CUDA Launch Correlation, CUPTI Device UUID, Kernel Activity를 연결했다. 드롭된 레코드를 점검했다. Capture 종료 후 Drain을 기다려 파일을 썼다. 관문은 기존과 같은 5%다. TTFT p95, TPOT p95, E2E p95, 확정 토큰 처리량의 계측 편차와 Clean-to-Clean 변동을 확인했다. 전체 요청 완료와 토큰 일치도 요구했다. 분석한 Capture 33개 중 14개가 통과했다. 19개는 진단으로 남겼다. 그 외 네 번의 시도는 분석 가능한 Capture를 남기지 못했다.

분모는 동일 구간의 GPU별 Kernel 활성 시간의 합집합이다. 이 비율을 GPU Utilization, SM 효율, Host 지연으로 해석하지 않는다. 한 GPU의 겹친 구간을 두 번 더하지 않았다. Draft 초기화, Draft Feature, Acceptance, 혼합 Batch, 기타, 미분류 구간을 Core P/D/V에 강제로 넣지 않았다. 통신 DMA를 Kernel 분모에 더하지 않았다. `P=0.07%`는 독립 P로 식별한 시간이다. Prefill 자체가 거의 없었다는 뜻이 아니다.

| 적격 원래 목표와 추가 사례 | 배치 | 입력/최대 출력 | QPS | P | D | V | 최대 계측 편차 |
|---|---|---|---:|---:|---:|---:|---:|
| Independent Draft K5 | Agg SD | 1K/512 | 0.32 | 0.48% | 47.90% | 48.60% | 1.42% |
| EAGLE3 K5 | P/DV | 16K/128 | 0.70 | 30.48% | 11.26% | 53.04% | 4.03% |
| DFlash K15 | P/DV | 1K/512 | 0.38 | 1.63% | 15.74% | 78.41% | 0.95% |
| Independent Draft K5 | Agg SD | 1K/512 | 1.10 | 0.07% | 47.41% | 45.33% | 3.98% |
| DFlash K15 | P/DV | 32K/64 | 0.38 | 46.56% | 7.68% | 42.74% | 4.80% |
| DFlash K15, 짧은 답을 요구한 LongBench QA | P/DV | 32K/최대 64 | 0.38 | 80.75% | 2.46% | 13.53% | 1.66% |
| DFlash K15 | PV/D | 1K/512 | 0.90 | 0.00% | 15.19% | 75.86% | 2.98% |
| DFlash K15 | PD/V | 1K/512 | 0.90 | 3.29% | 14.89% | 75.40% | 2.07% |
| Independent Draft K5 | Agg SD | 16K/64 | 0.32 | 30.17% | 35.86% | 23.64% | 1.49% |

즉 Independent Draft K5는 적격 D+V-heavy와 Balanced 조건을 만들었다. DFlash K15는 적격 P-heavy, V-heavy, P+V-heavy를 모두 만들었다. EAGLE3 K5의 한 적격 조건은 V-heavy이자 P+V-heavy다. 이 비교는 모델, 입력, 배치, 부하의 효과를 각각 분리하는 인과 대조가 아니다.

**Draft-heavy는 별도 보류다.** Independent Draft K8의 저부하 Kernel-only 진단은 D 58.95%였다. Clean 반복의 TPOT p95 변동이 5.06%여서 실패했다. 1.10 req/s의 K8 재검증은 D 57.88%였다. TPOT p95의 계측 편차가 6.12%여서 실패했다. K12 진단의 D 69.17%도 계측 기준을 넘었다. 적격 조건에서 D는 최대 47.90%까지 관측했다. 기준을 사후 완화하지 않았다.

K8 16K/64, 0.80 req/s는 별도 적격 Capture였다. 독립 P는 9.90%, D는 34.01%, V는 13.36%였다. 혼합 구간을 P와 D에 임의로 배분하지 않았다. 이 조건은 P+D-heavy로 분류되지 않았다.

32K의 P-heavy 조건은 실제 QA 문맥을 사용했다. Padding과 수락률 강제 조작은 없었다. 32건 중 31건은 자연 종료했다. 평균 확정 출력은 14.75 tokens/request였다. 같은 QA의 이전 Capture는 TTFT 관문을 0.11%p 초과했다. 새 18초 Kernel-only Capture는 복사 기록을 끈 뒤 관문을 통과했다. 이 Trace는 DMA를 계측하지 않으므로 통신량을 0으로 표기하지 않는다.

P-heavy의 전체 Cohort 관문과 별도로, Capture 안에 예정 도착한 7건을 비교했다. 이 부분집합의 최대 계측 편차는 3.18%, 최대 단독 변동은 3.11%였다. 작은 부분집합의 민감도 점검이다.

EAGLE3 W1의 적격 Capture에서 Producer가 Draft 초기화 Kernel 507.04 ms를 실행했다. 두 GPU의 Kernel 활성 비율은 각각 42.57%와 90.63%였다. 해당 24.922초 창의 비율이다. GPU 사용률의 장시간 평균이나 SM 효율은 아니다.

## 5. 독립 Online 확인

두 조건 모두 Target/Draft Revision, K, Open-loop 시드, GPU 쌍, 후보별 할당 정책을 고정했다. 시작마다 새 Engine을 올렸다. 개발 Manifest 및 Phase I과 겹치지 않는 LongBench 원문 ID와 Prompt 지문을 확인했다. 같은 문제를 반복 시작에 사용했으며 고유 문제 수를 세 배로 계산하지 않는다. SLO는 TTFT ≤5 s, TPOT ≤33 ms/token, 요청별 양의 Burst Gap p95 ≤150 ms, E2E ≤5 s + 최대 출력 토큰 수×33 ms, 정상 완료다.

W6의 첫 확인 시작에서 입력 길이 p50/p95는 5,814.5/13,605.2 tokens였다. 출력 길이 p50/p95는 128/512 tokens였다. EOS를 허용했고 최대 출력은 512 tokens였다.

TTFT는 예정 도착부터 첫 **확정** 토큰까지다. TPOT는 첫 토큰 이후 시간을 확정 토큰 수−1로 나눈 값이다. Burst 내부의 동시 방출과 Burst 간 간격을 구분했다. Goodput은 첫 도착부터 Drain까지의 SLO 충족 답변/s다. 실패하거나 미완료한 요청도 SLO 분모에 포함한다. [등록 규칙](../sd_pdv_phase2/confirmation.md)은 후행 결과로 바꾸지 않았다.

아래는 DFlash K15 독립 시작 3회의 중앙값이다. 괄호 안은 각 시작의 SLO 충족 건수다. 각 값의 분모는 128이다.

| 조건 | 배치 | TTFT p95 (ms) | TPOT p95 (ms/token) | Burst Gap p99 (ms) | E2E p95 (s) | 확정 tok/s | SLO goodput (req/s) | SLO 건수 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| W4 1K/512, 0.90 req/s | Agg SD | 110.06 | 11.255 | 37.86 | 5.835 | 461.70 | 0.9018 | 128/128/128 |
| W4 | P/DV | 210.24 | 9.834 | 25.41 | 5.206 | 461.36 | 0.9011 | 128/128/128 |
| W4 | PV/D | 113.87 | 10.215 | 39.31 | 5.311 | 461.62 | 0.9016 | 128/128/128 |
| W4 | PD/V | 232.06 | 10.126 | 43.88 | 5.377 | 461.38 | 0.9011 | 128/128/128 |
| W6 자연 EOS, 1.65 req/s | Agg SD | 600.78 | 18.393 | 245.12 | 5.595 | 346.08 | 1.5044 | 115/122/124 |
| W6 | P/DV | 1,087.07 | 15.139 | 82.41 | 4.750 | 345.01 | 1.6468 | 128/128/128 |
| W6 | PV/D | 943.61 | 28.754 | 286.94 | 7.497 | 344.24 | 0.9527 | 74/78/76 |
| W6 | PD/V | 1,551.19 | 23.283 | 173.75 | 6.306 | 344.17 | 1.5325 | 119/122/121 |

W4의 PV/D는 P/DV보다 TTFT p95를 46.03% 줄였다. TPOT p95는 6.01%, E2E p95는 4.10% 늘었다. Agg 대비 TPOT p95는 11.64% 낮았고 TTFT p95는 5.39% 높았다. W4의 SLO 분모는 세 시작 모두 네 배치에서 128/128이었다. W6의 PV/D는 P/DV보다 SLO goodput이 40.71% 낮았다. PD/V는 5.70% 낮았다. 이 변화율은 각 시작 쌍 변화의 중앙값이다. 표에 적은 중앙값끼리 나눈 값이 아니다.

W6에서 P/DV는 Agg보다 TPOT p95가 15.89% 낮았다. 그러나 TTFT p95가 492.07 ms, 82.70% 높았다. 이 비교 역시 TTFT 보호 기준을 통과하지 못했다. W4와 W6에서 P/DV의 종합 1위는 실제 측정한 등록 배치 사이의 순위다. 모든 가능한 배치에 대한 최적성 주장이 아니다. 독립 시작은 세 쌍이다. 개별 재시작 값을 공개하며 작은 표본에서 모집단 Tail 신뢰도를 추정하지 않는다.

같은 Native vLLM의 AR DP2와 PD AR을 첫 확인 시작의 문제, GPU 6–7, 시드와 맞춰 각각 한 번 실행했다. 모든 AR–SD 대응에서 출력은 128/128건 일치했다. W4 AR DP2와 PD AR의 TPOT p95는 각각 22.191 및 21.720 ms/token이었다. W6에서는 각각 38.028 및 27.239 ms/token이었다. W4 두 AR은 모두 128/128건의 SLO를 충족했다. W6 AR DP2는 107/128건, PD AR은 128/128건을 충족했다. 이는 같은 Runtime에서 SD 자체의 효과를 확인하는 대조다. PV/D 또는 PD/V의 독립적 개선은 아니다.

### 높은 부하의 개발 대조

확인과 다른 개발 Manifest에서 DFlash W4를 N128로 실행했다. 설정 QPS 3.50 및 6.00에서 실제 평균 도착률은 3.843 및 6.588 req/s였다. 네 배치 모두 각 부하에서 128/128건을 완료했고 해당 부하의 Agg와 출력 토큰이 일치했다. 모두 128/128건의 SLO를 충족했다. 두 부하에서 Agg SD의 E2E p95와 SLO goodput이 최선이었다. 더 높은 설정에서 SLO를 통과했다는 사실만으로 지속 용량을 추정하지 않는다.

| 설정 QPS | 배치 | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (s) | SLO goodput (req/s) |
|---|---|---:|---:|---:|---:|
| 0.90 | Agg SD | 108.61 | 10.156 | 5.286 | 0.9761 |
| 0.90 | P/DV | 212.72 | 8.768 | 4.673 | 0.9765 |
| 3.50 | Agg SD | 102.12 | 8.523 | 4.444 | 3.289 |
| 3.50 | P/DV | 230.23 | 9.335 | 4.938 | 3.263 |
| 3.50 | PV/D | 142.07 | 9.846 | 5.112 | 3.269 |
| 3.50 | PD/V | 273.26 | 9.661 | 5.140 | 3.272 |
| 6.00 | Agg SD | 115.32 | 8.750 | 4.556 | 5.004 |
| 6.00 | P/DV | 273.73 | 11.084 | 5.861 | 4.985 |
| 6.00 | PV/D | 435.39 | 14.477 | 7.530 | 4.863 |
| 6.00 | PD/V | 454.82 | 14.014 | 7.438 | 4.847 |

부하를 원인으로 좁히기 위해 같은 개발 문제 128건, 같은 GPU 쌍과 배치 설정을 사용해 0.90 req/s 대조를 추가했다. 도착 시드는 같고 간격을 부하에 맞춰 조정했다. 실제 도착률은 0.988 req/s였다. 낮은 부하에서 Agg와 P/DV는 모두 SLO 128/128이었다. P/DV의 E2E p95는 4.673초로 Agg 5.286초보다 11.61% 낮았다. 높인 부하에서는 반대로 Agg가 더 낮았다. 이는 기존 두 배치 사이의 **부하에 따른 순위 역전**이다. 각 새 부하의 개발 비교는 단일 시작이다. 낮은 부하에서 PV/D와 PD/V를 이 개발 문제로 반복 실행하지 않았다. 3종 Hybrid만의 종합 순위 역전이나 새 배치의 독립 우위로 해석하지 않는다.

같은 조건에서 GPU를 더 쓰지 않고 PV/D의 두 Engine도 비교했다. 총 설정 KV 예산은 유지했다. 두 Engine은 Target Weight를 따로 보유했다. 출력은 두 부하에서 Agg와 각각 128/128건 일치했다. 설정 부하 3.50에서 TPOT p95는 18.832 ms/token, E2E p95는 9.783초, SLO goodput은 2.967 req/s였다. 6.00에서는 각각 24.421 ms/token, 12.723초, 3.997 req/s였다. SLO는 각각 128/128과 126/128이었다. 이 구현은 높은 부하에서 단일 PV/D보다도 느렸다. 이 결과는 단일 Target Weight를 이용한 Pipeline의 성능을 예측하지 않는다.

### 다른 입력과 Draft 방식

ShareGPT 33건과 MATH 31건을 섞은 새 N64 적용 대조를 했다. 설정 부하는 2.25 req/s였다. DFlash K15의 네 배치는 64/64건을 완료했고 출력이 일치했다. EOS를 허용했지만 55건은 384-token 상한까지 갔다. 자연 종료 9건과 상한 도달 55건을 분리해 기록했다. 모델의 수학 정답률은 이 대조에서 평가하지 않았다.

이 조건에서 PV/D의 TTFT p95는 129.31 ms, P/DV는 242.50 ms였다. TPOT p95는 각각 8.212와 8.114 ms/token이었다. E2E p95는 각각 2.868과 2.872초였다. 네 배치 모두 SLO 64/64였다. 짧은 입력에서 PV/D가 TTFT와 TPOT의 상충을 완화할 수 있다는 단일 시작 대조다. 0.13%의 E2E 차이를 종합 우위로 승격하지 않는다.

EAGLE3 K5의 LongBench 자연 EOS N64, 1.65 req/s에서는 Agg, P/DV, PV/D, PD/V가 모두 64/64건을 완료했다. SLO 충족은 각각 61, 64, 49, 63건이었다. P/DV의 TPOT p95는 16.687 ms/token이었다. PV/D는 26.544 ms/token이었다. DFlash의 결과를 모든 proposer로 확대하지 않는다.

## 6. MineDraft와 같은 Runtime의 강한 대조

공식 MineDraft `272c8556797495fe9c9f6a3008337bcd5cc2d031`를 격리한 vLLM 0.9.2, PyTorch 2.7.0, Transformers 4.53.2 환경에서 사용했다. 동일한 2GPU와 동일한 4K/256, 1.35 req/s, N64다. 종료 시점에 요청을 Drain했다. 각 Arm은 같은 비동기 Engine API로 비교했다. 이는 HTTP 요청의 지연이 아니다. KV Block 수는 MineDraft 8,192, DP2는 복제본당 4,096이다. 구성별 Memory Residency가 다르므로 이 숫자를 동일 Cache Byte라고 해석하지 않는다.

| vLLM 0.9.2 기준선 | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (s) | SLO | SLO goodput (req/s) |
|---|---:|---:|---:|---:|---:|
| AR DP2 | 120.38 | 17.576 | 4.591 | 64/64 | 1.3508 |
| Standard SD DP2 | 201.65 | 31.567 | 8.240 | 41/64 | 0.8336 |
| 공식 MineDraft, PV/D | 247.23 | 64.293 | 16.582 | 1/64 | 0.0187 |

세 Arm 모두 64/64건을 완료했다. Greedy AR과 전체 출력 ID가 일치한 건수는 MineDraft 27/64, Standard SD 28/64였다. 이 Legacy Runtime 대조의 지연은 관측값이다. 토큰 동등 조건의 성능 결과로 승격하지 않는다. 이 한 조건의 순위를 MineDraft 알고리즘 전체로 확대하지 않는다. 최신 Native 0.32와의 수치를 같은 Runtime의 속도 비교로 사용하지 않는다.

## 7. SD에서 추가로 확인한 현상

**수락률과 반복 작업.** DFlash K15, 1K/512, 1.35 req/s에서 미리 정한 도메인 그룹을 각각 N64로 시험했다. 낮은 수락 그룹은 Code 및 장문 요약이다. 높은 수락 그룹은 장문 QA 및 대화다. 사후 수락률을 사전 배치 선택에 쓰지 않았다. 낮은 그룹의 Agg에서 수락률 <10%인 9건은 확정 토큰당 Verify 0.5521회와 Draft 제안 8.281개를 기록했다. 수락률 ≥25%인 22건은 각각 0.1586회와 2.378개였다. 높은 그룹에서 수락률 ≥25%인 요청은 53/64건이었다. 모든 배치의 SLO 건수는 두 그룹 모두 64/64였다. 이 결과는 반복 작업 증폭을 보여준다. 수락률만의 인과 효과 또는 재현된 최적 배치 역전은 아니다.

**K만 바꾼 대조.** DFlash P/DV, 1K/512, 0.38 req/s의 같은 N24에서 K7과 K15를 비교했다. 두 설정의 출력은 24/24건 일치했다. K7→K15에서 확정 토큰당 제안은 2.054→3.899개, Verify 라운드는 0.2934→0.2599회였다. 각 라운드에서 제안하는 길이와 전체 라운드 수가 동시에 변했다. 처음 두 Capture의 시간 관문은 통과했으나, 단일 CUDA Context에서 일부 Peer DMA의 상대 장치를 식별하지 못했다. 이 두 Capture의 물리 비율은 진단이다. Counter 변화만으로 최적 배치의 변화라고 판단하지 않는다.

NIXL을 제거한 Agg의 별도 N20 Kernel-only 대조에서는 두 K의 출력이 20/20건 일치했다. 그러나 계측 TTFT 편차가 K7에서 8.67%, K15에서 7.91%였다. 따라서 이 대조로 K 변경에 따른 적격 물리 수요 차이를 주장하지 않는다. 같은 K에서 EAGLE3와 DFlash의 분리 비용을 순수 알고리즘 차이로 해석할 근거도 부족하다.

**Target 상주와 KV.** DFlash W4 확인 시작 1에서 P/DV와 PD/V의 NIXL Counter는 각각 128회의 전송과 22,011,707,392 Bytes를 기록했다. PV/D에는 이 Target KV Handoff 경로가 없다. 대신 Draft Feature와 제안을 반복 전송한다. Split의 로그가 보고한 Target Weight는 16,381,470,720 Bytes다. 동일 구간의 NVML Peak는 PV/D Target/Draft가 38.637/9.051 GiB, P/DV Producer/Consumer가 43.848/43.803 GiB였다. 1초 샘플의 GPU 상주량이다. 최대 지속 Batch 크기 또는 순수 Weight 풋프린트가 아니다.

이때 P/DV의 NIXL 전송 시간 합계는 W4에서 2.671초/128회, W6에서 8.710초/128회였다. 요청당 평균은 약 20.87 및 68.04 ms다. 같은 요청의 전체 노출 지연을 뜻하지 않는다. W6의 보고된 전송량은 144,610,361,344 Bytes였다. 양쪽 Cohort 모두 Connector 전송 실패는 0건이었다.

**필요 Feature만 보내는 대조.** DFlash PV/D W3의 같은 입력 64건에서 두 전송 방식의 전체 출력이 64/64건 일치했다. 필요한 Feature만 전송할 때 17.976초 구간의 P2P 전송은 3,902,481,424 Bytes, 확정 토큰은 4,604개였다. Target의 최종 Hidden State를 추가하면 17.983초 구간에서 4,681,056,112 Bytes와 4,602개였다. 필요한 Feature만 사용한 경우 관측 토큰당 Bytes가 16.67% 적었다. 전 레이어를 복사한 대조가 아니다. 양쪽 Capture는 지연 관문에서 실패했다. 이 Bytes 비교는 진단 결과이며 적격 Latency 개선으로 해석하지 않는다.

EAGLE3의 같은 대조에서 두 Capture는 관문을 통과했다. W3, 1.20 req/s, N48의 출력은 48/48건 일치했다. 필요 Feature 경로는 15.994초 동안 1,653,191,776 Bytes와 확정 토큰 3,188개를 기록했다. 최종 Hidden State를 추가한 경로는 15.986초 동안 2,203,017,760 Bytes와 3,178개를 기록했다. 확정 토큰당 P2P Bytes의 차이는 25.19%였다. 양쪽의 SLO는 48/48이었다. 별도 무계측 Arm의 TPOT p95는 각각 19.009와 18.907 ms/token이었다. 전송량 절감이 Latency 개선을 입증하지는 않는다.

**다른 요청 간 겹침.** Independent Draft K5, W3 4K/256, 1.35 req/s에서 PV/D 단일 Engine과 두 Engine을 같은 두 GPU에서 비교했다. 두 Engine은 Target Weight를 복제하고 Cache 예산을 나눴다. 단일 Engine의 D–V Kernel 겹침은 0이었다. 두 Engine에서는 17.918초 중 6.062초가 서로 다른 Engine 간 Draft/Verify 실행으로 겹쳤다. 측정된 P2P 전송량은 한 Engine에서 1,750,408 Bytes, 두 Engine에서 1,861,456 Bytes였다. 두 Engine은 SLO 충족을 25/64에서 43/64로 높였다. 그러나 같은 Workload의 Native P/DV는 64/64를 충족했다. 겹침 자체가 강한 기준선 우위를 보장하지 않는다.

## 8. 세 종류의 단계 공존 대조

실제 Native Independent Draft K5에서 얻은 4K Prefix, KV, Proposal을 재사용했다. V는 5개 제안의 실제 Target Forward와 Native Rejection 경로다. AR의 한 토큰 Decode로 대체하지 않았다. P와 D 또는 V는 서로 다른 요청이다. 같은 GPU에서 두 Engine의 상주량과 KV 설정을 유지했다. 단계마다 단독→공존→단독을 측정했다. 각 Arm의 처음 2.5초는 버린 뒤 14초를 기록했다.

| 공존 | P 단독→공존 p95 | D 단독→공존 p95 | V 단독→공존 p95 |
|---|---:|---:|---:|
| P+D | 141.13→220.57 ms (1.563×) | 96.91→95.76 ms (0.988×) | — |
| D+V | — | 89.82→89.87 ms (1.001×) | 24.12→36.06 ms (1.495×) |
| P+V, 두 Forward | 141.10→282.91 ms (2.005×) | — | 25.38→50.40 ms (1.986×) |
| P+V, Native Mixed Forward | 합성 Batch p95 153.64 ms | — | P와 V를 별도로 배분하지 않음 |

단독 p95는 전후 p95의 평균이다. 세 쌍의 역할별 공존 표본은 49–381개다. 모든 역할에서 단독 전후 차이는 2.54% 이하였다. 기록된 반복의 출력은 고정 참조와 일치했다. Mixed는 P 4,096 tokens, V 6 tokens의 한 Forward로 46회 반복했다. 이를 단독 p95의 합과 나눠 Mixed Batch 개선률을 만들지 않는다.

이 값은 CUDA Event의 `OFFLINE_REPLAY`다. GPU 내 Context Scheduling과 자원 경합을 포함할 수 있다. 실제 한 요청의 D→V 대기를 재현한 수치가 아니다. 처음 재생에서 일부 p95의 단독 변동이 컸다. 특히 P+V의 P는 61.92% 변동했다. 안정화 재생의 값과 이전 결과를 분리했다. Phase I의 P–D 요청 지연 53.22→66.25 ms와 달리, 이번 고정 작업에서는 D p95 증가가 재현되지 않았다.

EAGLE3 K5와 DFlash K15에서도 D+V 대조를 했다. EAGLE3의 D/V p95는 각각 1.875×/1.594×였고, 단독 변동은 각각 1.23%/1.31%였다. DFlash의 D p95는 1.667×였고 단독 변동은 0.28%였다. DFlash의 V p95 비율 1.732×는 단독 변동이 6.82%여서 진단으로 남긴다. 두 방식은 서로 다른 Native K와 연산 Shape를 사용했다. 알고리즘만의 인과 대조가 아니다.

## 9. Six-case Online 대조

표의 값은 TTFT p95 **ms** / TPOT p95 **ms/token**이다. 행 안에서 모델, 문제, K, 부하, 물리 GPU를 고정했다. 서로 다른 행의 절대 Latency는 직접 비교하지 않는다. N32는 탐색이다. S5는 독립 시작 3회의 중앙값이다.

| 사례와 관측 조건 | Agg SD | P/DV | PV/D | PD/V | 판정 |
|---|---:|---:|---:|---:|---|
| S1 P-heavy: DFlash K15, 32K 단답 QA, 0.38, N32 | 1,645.45 / 30.095 | 2,144.12 / 30.415 | 1,661.86 / 30.877 | 2,147.43 / 30.796 | P/DV 종합 우위 미입증 |
| S2 D+V-heavy: Independent K5, 1K/512, 1.10, N64 | 168.96 / 14.733 | 438.90 / 14.747 | 171.94 / 15.052 | 467.31 / 15.249 | P/DV의 TTFT 불리. SLO는 각 64/64 |
| S3 D-heavy에서 PV/D | — | — | — | — | D-heavy 진단은 반복 관측. 적격 Online 비교는 미실시 |
| S4 P+V-heavy: DFlash K15, 32K/64, 0.38, N32 | 1,645.58 / 28.293 | 2,146.05 / 28.174 | 1,704.10 / 50.225 | 2,378.51 / 33.714 | PV/D 불리. SLO 2/32, Agg와 P/DV는 각 32/32 |
| S5 V-heavy: DFlash K15, 1K/512, 0.90, N128×3 | 110.06 / 11.255 | 210.24 / 9.834 | 113.87 / 10.215 | 232.06 / 10.126 | PD/V의 P/DV 대비 우위 미입증 |
| S6 P+D-heavy에서 PD/V | — | — | — | — | 평가한 조건에서 적격 P+D-heavy 미관측 |

S1과 S4는 다른 문제와 다른 출력 종료 계약이다. S1은 32건 모두 각 배치에서 완료했다. Agg와 P/DV의 SLO는 32/32였다. PV/D와 PD/V는 31/32였다. S1에서 P/DV의 TTFT p95는 Agg보다 30.30% 높았다. Prefill 분리로 제거할 경합이 있어도 한 P Worker의 처리와 KV Handoff가 남는다. 이 차이를 전부 NIXL의 인과 효과로 귀속하지 않는다.

S4에서 PV/D의 TTFT는 Agg와 비슷했지만 TPOT p95는 P/DV보다 78.27% 높았다. P와 V가 한 Target에서 경쟁할 수 있다는 재생 결과와 일관된다. Serving에서 관측한 차이 전체가 순수 P–V 간섭이라는 뜻은 아니다.

EAGLE3의 적격 P+V-heavy 설정인 16K/128, 0.70 req/s에서도 별도 N32 Online 대조를 했다. P/DV의 TPOT p95는 22.123 ms/token, PV/D는 44.224 ms/token이었다. SLO는 각각 32/32와 12/32였다. Agg는 27/32, PD/V는 30/32였다. 이 대조는 DFlash S4의 불리한 방향을 다른 Proposer에서도 뒷받침한다. 새로운 독립 확인 세 쌍은 아니다.

S5의 낮은 부하 0.38 req/s에서도 네 배치를 N32로 비교했다. 모두 정확한 출력 32/32와 SLO 32/32를 보였다. PD/V의 TPOT p95는 10.411 ms/token이었다. P/DV는 10.396 ms/token이었다. V-heavy라는 분류만으로 V 전용 배치의 추가 이득을 예측할 수 없었다.

### Balanced 대조

Independent Draft K5의 16K/64, 0.32 req/s에서 같은 물리 GPU 쌍으로 비교했다. 네 배치 모두 32/32건을 완료하고 SLO도 32/32 충족했다. 네 배치의 출력 ID는 모두 일치했다.

| 배치 | TTFT p95 (ms) | TPOT p95 (ms/token) | E2E p95 (s) | SLO goodput (req/s) |
|---|---:|---:|---:|---:|
| Agg SD | 917.28 | 27.236 | 2.629 | 0.3235 |
| P/DV | 1,282.82 | 27.425 | 2.995 | 0.3222 |
| PV/D | 911.63 | 28.049 | 2.669 | 0.3233 |
| PD/V | 1,248.54 | 28.548 | 3.020 | 0.3222 |

Agg의 E2E p95가 가장 낮았다. PV/D의 TTFT p95는 Agg와 비슷했고 TPOT p95는 높았다. Balanced의 한 개발 시작이다. 모든 Balanced 요청 집단에 같은 순위를 적용하지 않는다.

## 10. 연구 범위, 선행 연구 및 후속 결정

[TTS-PDV](https://github.com/jyssys/MLLM-EP/blob/9e2a0c8edb7564452d462821ed8b8fa9620dcf36/poc_flashvep/reports/pdv_colocation_interference_summary.md)와 같이 배치에 따라 TTFT와 토큰 지연의 방향이 달라졌다. 다만 TTS의 P와 D는 Generator를 공유한다. SD에서는 P와 V가 Target을 공유한다. SD의 수락 Prefix는 동일한 출력 길이에서 Draft 라운드와 Verify 라운드를 함께 바꾼다.

[MineDraft](https://proceedings.mlr.press/v306/tang26w.html)는 요청 Batch 간 Draft와 Verify를 겹친다. 우리 두 Engine이 보여준 겹침은 해당 원리의 한 대조다. 공식 Scheduler를 복제한 것은 아니다. [TriInfer](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7)는 E/P/D 단계 수요와 용량으로 배치를 선택한다. 단계 이름을 P/D/V로 바꾸는 것으로 신규성을 주장하지 않는다. [vLLM RFC #42109](https://github.com/vllm-project/vllm/issues/42109)는 Draft Worker·Verifier 연결을 제안한다. 이번 실행이 해당 RFC의 API를 구현한 것은 아니다.

| 연구 질문 | 판정 | 근거의 범위 |
|---|---|---|
| 물리 수요가 다른가? | 조건부 확인 | P-heavy, V-heavy, Balanced, D+V-heavy, P+V-heavy 적격. Draft-heavy는 `HOLD_PROFILE_QUALIFICATION`. |
| 단계 공존 영향이 있는가? | 확인 | 세 쌍의 실제 고정 작업 재생. 순수 자원 경합이나 Live Queue로 귀속하지 않음. |
| 신규 배치의 종합 Crossover가 있는가? | 독립 확인에서 미입증 | Agg와 P/DV의 부하 Crossover는 실측. PV/D와 PD/V의 반복 SLO 우위는 없음. |
| 강한 같은 예산 기준선을 개선했는가? | `NO_GO_STRONG_BASELINE` | 평가한 DFlash K15 Held-out에서 승격 기준을 넘지 못함. 다른 Runtime과 Workload로 확대하지 않음. |
| 세 Draft 방식에서 분리 실행이 일반화되는가? | Greedy Runtime 범위에서 확인 | 세 방식 모두 실제 N64. 새로운 배치의 독립 N128×3 성능은 DFlash에 한정. |
| SD 고유 최적화 기회가 있는가? | 현상 확인, 배치 이득 미입증 | 수락 기반 작업량 변화, Target KV Handoff 제거, Peer Bytes 감소, 요청 간 겹침을 분리해 확인. |

다음 우선순위는 두 개의 Target 사본 없이 다른 요청의 Draft와 Verify를 겹치는 실험이다. 지속 부하에서 SLO goodput을 먼저 확인한다. 단일 Thread의 명목상 Worker 분리나 Weight/KV 공간 절감률을 성능 이득으로 바꾸지 않는다. stochastic exactness, APC, EAGLE3 독립 반복, 장시간 지속 용량, 3/4GPU Worker Ratio는 이 보고서에서 일반화하지 않는다.

## 11. 비용과 보존

첫 GPU 예약부터 마지막 실험 종료까지 137.69분이었다. 실제 GPU 예약은 15.1455 GPU-hours였다. 실패한 초기화, Warm-up, 측정, Drain은 예약 비용에 들어간다. 실험을 기다리는 Burner의 GPU 시간은 포함하지 않았다. 이 비용은 Kernel 활성 시간과 다르다.

총 예약 기록은 83개였다. 그중 81개에 예약 시간이 남았다. 별도 정합성용 출력 상한을 적용하지 않은 무계측 Open-loop는 Native/Custom 112개 Arm과 Legacy 4개 Arm이었다. 두 그룹의 요청은 각각 8,976/8,976건과 256/256건을 완료했다. 추가 Observer Cohort는 102개 Arm, 3,912/3,912건이었다. 정합성 Probe는 60개 Arm, 822/828건이었다. 마지막 차이는 의도한 취소 6건이다. 이 수에는 Warm-up이 없다. 고정 작업 재생 10건과 요청 수를 합치지 않았다.

[산출물 카탈로그](../sd_pdv_phase2/artifacts/CATALOG.md)에 Figure, CSV, 장치 Timeline과 원자료 인덱스를 연결했다. 전체 Trace와 단계별 실패 로그는 `/home/esjung/external/sd-pdv-phase2-20261210`에 보존했다. Git Branch는 `flashvep/sd-pdv-phase2-runtime`이다. 원본 Checkout과 Index는 변경하지 않았다.

실험 뒤 `run_utilize.sh`를 사용하는 승인 Burner를 GPU 0–7에 복원했다. 여덟 GPU 모두 승인된 Process Group과 새 토큰 생성을 확인했다. [복구 기록](../sd_pdv_phase2/artifacts/burner_restoration.json)을 보존했다.

TTS-PDV Method IV는 `a80c1bba119d32e4f0ae3b7da25a3c263fcb89bf`에 보존했다. 기존 미커밋 두 파일도 그대로다. 재개 방법은 `/home/esjung/external/pdv-trace-guided-20261209/user_pause_20261210_summary.md`에 있다. 사용자 요청이 있을 때 기존 봉인 설정, 도착 시드, GPU 집합으로 중단 Arm을 **새 시도 ID**에서 실행한다. 일시 정지한 디스패처를 즉시 재개하지 않는다. 이번 캠페인은 해당 작업을 재개하지 않았다.
