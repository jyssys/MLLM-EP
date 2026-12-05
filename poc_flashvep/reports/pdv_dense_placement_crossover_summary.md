# 검증 간격과 부하에 따른 배치 순위

## M1: 같은 도착 Trace에서 검색 정책을 바꾼 2GPU 대조

Qwen3-8B와 7B PRM, Offered QPS 2.5, 같은 64문제를 비교했다.
세 정책에서 문제 ID, 입력 Hash, Seed 및 도착 Offset이 일치했다.
정책 내부의 네 배치는 같은 GPU 쌍에서 실행했다.
BoN4와 Beam의 물리 GPU 쌍은 서로 다르다.
모든 Arm이 64/64건을 완료했다.
측정 중 JIT 경고는 없었다.

| 배치 | BoN4 최종 검증 Final p95 (s) | Beam 4 · 간격 4 Final p95 (s) | Beam 4 · 간격 1 Final p95 (s) |
|---|---:|---:|---:|
| Agg DP2 | 14.101 | 17.734 | 28.653 |
| PD/V | 20.579 | 17.171 | 23.809 |
| P/DV | 25.767 | 21.119 | 43.998 |
| PV/D | 19.970 | 17.638 | 24.835 |

BoN4의 최저 p95는 Agg였다.
매 Step을 검증하는 Beam에서는 PD/V가 Agg보다 16.91% 빨랐다.
간격 4의 PD/V 차이는 3.18%다.
두 Beam 조건에서 PD/V가 가장 짧았다.
이는 같은 입력과 Offered QPS에서 Search에 따라 두 배치의 순위가 바뀐 Online Screening이다.

Agg의 후보 점수화는 BoN4에서 256회다.
Beam 간격 1에서는 3,520회다.
Agg의 Generator 출력은 각각 187,023 및 125,189 Tokens다.
Verifier 입력은 각각 217,632 및 858,698 Tokens다.
따라서 Search 변경은 Feedback 간선뿐 아니라 양쪽 모델의 작업을 바꾼다.
BoN4와 Beam의 정확도가 같다고 가정하지 않는다.
같은 Beam 간격 1에서 정답은 Agg 39/64, PD/V 42/64다.
Feedback만의 인과 효과는 고정 작업 Replay와 Score 전달 대조를 사용한다.

원자료는 `m1_bon4_two_gpu_load`, `m1_bon4_two_gpu_load_agg_retry` 및 `m1_beam_two_gpu_matched_load`다.

### 같은 물리 GPU와 128문제에서 확인

Agg DP2와 PD/V를 모두 GPU 2–3에서 실행했다.
같은 128문제, Seed 및 도착 Trace를 세 정책에 적용했다.
Offered QPS는 2.5, 실현 도착률은 2.789 req/s다.
처음 BoN Agg의 측정 중 JIT 경고는 4건이었다.
두 BoN Arm을 다시 시작해 분리된 64문제 트래픽을 먼저 실행했다.
준비 트래픽에서 발생한 경고는 측정 응답에 포함하지 않았다.
아래 Arm은 모두 측정 중 JIT 경고가 없었고 128/128건을 완료했다.

| 검증 정책 | Agg Final p95 (s) | PD/V Final p95 (s) | Agg / PD/V의 30초 검증 완료 | Agg / PD/V의 정답 |
|---|---:|---:|---|---|
| BoN4, 최종 검증 | 14.735 | 30.009 | 128/128 · 121/128 | 99/128 · 96/128 |
| Beam 4, 간격 4 | 19.079 | 17.619 | 128/128 · 128/128 | 90/128 · 95/128 |
| Beam 4, 간격 1 | 38.071 | 30.476 | 112/128 · 120/128 | 92/128 · 93/128 |

같은 GPU 쌍에서도 BoN 및 매 Step Beam의 두 배치 순위가 반대였다.
Beam 간격 1에서 PD/V의 Final p95는 19.95% 짧았다.
같은 행에서 30초 정답 Verified Goodput은 Agg 1.3752답/s, PD/V 1.3093답/s였다.
Final p95의 개선을 정답 Goodput 개선으로 세지 않는다.

BoN에서 각 배치는 후보 512개를 점수화했다.
Beam 간격 1에서 각 배치는 후보 7,040개를 점수화했다.
BoN PD/V의 PD Queue는 Native Sequence당 평균 9,938.790 ms였다.
BoN PD/V의 V Queue는 5.964 ms였다.
BoN에서는 이 조건의 G 병렬성을 줄이는 비용이 컸다.
후보 수와 Feedback 간선이 모두 바뀌므로 이 결과는 Feedback만의 효과가 아니다.
각 정책은 적격 독립 시작 한 번에 해당한다.
BoN과 Beam의 실측 시작은 다르다.
원자료는 `m1_held_search_crossover_primary`의 Beam과 `m1_held_bon_warm_control_early`의 확인 BoN이다.

## M1: 3GPU 배치에 따라 다른 Queue가 증가

같은 Beam 4, 간격 1에서 QPS가 2.5부터 4로 증가했다.
아래 값은 Native Engine Sequence당 평균 Queue Wall Time이다.
128문제의 강화 Warm-up 첫 독립 시작이다.

| 배치 | Worker | QPS 2.5 평균 Queue (ms) | QPS 4 평균 Queue (ms) |
|---|---|---:|---:|
| Full PDV | D | 53.925 | 634.952 |
| Full PDV | V | 20.854 | 34.844 |
| Hybrid `(PD)(PD)(V)` | PD | 0.070 | 4.340 |
| Hybrid `(PD)(PD)(V)` | V | 29.491 | 503.615 |

QPS 4에서 Full PDV는 7,017개 후보를 점수화했다.
같은 부하에서 Hybrid는 7,039개를 점수화했다.
Generator 출력은 각각 246,311 및 246,089 Tokens다.
두 배치의 모든 Worker에 Native Preemption은 0이었다.
두 배치가 같은 GPU Kernel 작업을 실행했다는 뜻은 아니다.

Full PDV에서는 높은 부하의 D 노출 Critical Path가 평균 20.519초였다.
Hybrid에서는 PD의 평균 노출 경로가 8.129초다.
Hybrid의 V 노출 경로는 QPS 2.5의 1.232초에서 QPS 4의 5.866초로 늘었다.
두 배치 모두 전용 V가 하나다.
높은 부하에서 Generator 쪽 대기를 줄인 구조는 V에 더 큰 대기를 관측했다.
공용 메모리 대역폭이 병목이라고 판정하지 않는다.
부하에 따라 바뀌는 서비스 대기열만으로 설명할 수 있는지도 별도로 확인한다.
새 Feedback-aware Optimizer의 필요성을 단독으로 입증하지 않는다.

원자료는 `verify_m1_r2_tuned_3`다.

## 긴 M1 부하의 반례: 512건·QPS 4

128개 고유 문제를 각 네 번 다른 요청 ID 및 Seed로 사용했다.
같은 3GPU 예산과 같은 도착 Trace에서 Beam 4·검증 간격 1을 실행했다.
실제 도착률은 세 배치 모두 4.006 req/s였다.
모든 Arm은 분리한 32문제 한 Wave로 Warm-up했다.
측정 중 JIT 경고와 Native Preemption은 없었다.

| 배치 | Final p95 (s) | 완료 / Offered | 30초 검증 완료 | 30초 정답 Verified Goodput (답/s) | 최대 미정산 요청 |
|---|---:|---:|---:|---:|---:|
| Agg DP3 | 46.219 | 512/512 | 396/512 | 2.2530 | 124 |
| Full PDV | 126.895 | 498/512 | 66/512 | 0.2177 | 318 |
| Hybrid `(PD)(PD)(V)` | 64.139 | 511/512 | 186/512 | 0.8359 | 211 |

128요청 QPS 4의 앞선 두 시작에서는 Hybrid가 Agg보다 낮은 p95를 기록했다.
512요청에서는 Agg의 p95와 정답 Verified Goodput이 세 배치 중 가장 좋았다.
이 QPS에서 어느 배치도 30초 검증 완료율 90%에 도달하지 않았다.
따라서 이 셀의 Reasoning 적격 배치는 없다.

Hybrid의 평균 V Queue는 Native Sequence당 3,343.589 ms였다.
같은 Arm의 PD Queue는 6.838 ms였다.
Full PDV의 D Queue는 3,548.008 ms였다.
Agg의 V Queue는 64.408 ms였다.
30–90초 구간에 세 배치가 각각 250건을 받았다.
같은 구간에서 Agg, Full 및 Hybrid의 완료는 각각 213, 104, 150건이다.
구간이 끝날 때 미정산 요청은 각각 114, 231, 165건이었다.
서로 다른 Phase가 지체됐으며 아직 대기열이 배출되지 않았다.

Full은 Client 연결 Reset 5건 및 Server Disconnected 9건을 기록했다.
Hybrid는 Server Disconnected 1건을 기록했다.
Final p95는 완료한 요청에서 계산했다.
Goodput은 실패를 포함한 전체 관측 창을 사용했다.
Client 오류만으로 어느 Kernel 또는 Connector가 실패 원인인지 판정하지 않는다.

### 같은 긴 Trace 안의 순위 교체

하나의 128문제 묶음을 네 번 사용했다.
각 묶음에 모든 문제가 정확히 한 번씩 있다.
묶음마다 문제 순서와 샘플 Seed를 바꿨다.
같은 묶음 안에서 세 배치의 모든 예정 도착과 Seed는 같다.

| QPS 4의 도착 묶음 | Agg Final p95 (s) | Full Final p95 (s) | Hybrid Final p95 (s) |
|---|---:|---:|---:|
| 첫 128건 | 42.477 | 51.985 | 28.752 |
| 두 번째 128건 | 47.446 | 109.188 | 44.708 |
| 세 번째 128건 | 49.536 | 130.910 | 66.707 |
| 마지막 128건 | 41.928 | 128.701 | 67.095 |

첫 묶음은 모든 배치가 128/128건을 완료했다.
마지막 묶음은 순서대로 128/128, 114/128, 127/128건을 완료했다.
전체 Trace에서 Agg 및 Hybrid의 후보 점수화는 28,074 및 28,023회다.
V 입력은 각각 6,921,260 및 6,916,827 Tokens다.
Hybrid가 앞부분에서 앞섰지만 같은 실행의 뒤쪽에서 Agg보다 느려졌다.
여러 묶음을 독립 서버 시작으로 세지 않는다.
다른 샘플과 도착 Burst의 영향을 완전히 분리하지 못했다.
같은 문제 구성에서도 짧은 관측 창이 다른 배치 순위를 보여 줄 수 있다는 근거다.

QPS 1.5에서는 Agg, Full 및 Hybrid의 Final p95가 22.092, 20.461, 18.075초였다.
모두 512/512건이 30초 내 유효한 검증을 완료했다.
30초 정답 Verified Goodput은 각각 1.0608, 1.0846, 1.0808답/s다.
Hybrid가 p95에서 가장 좋았다. 정답 Goodput의 최댓값은 Full이었다.
60초 내부 Window 다섯 개에서 세 배치의 미정산 요청은 부하와 함께 오르내렸다.
이는 QPS 4에서 도착 중에 쌓인 큰 대기열과 다르다.

이 대조는 같은 긴 Trace의 한 시작이다.
짧은 128건과는 도착 Seed 및 문제 반복 여부도 다르다.
Generator APC는 활성 상태다.
따라서 N을 늘린 것만이 순위를 바꾼 단독 원인인지 입증하지 않는다.
세 배치는 Replica 수가 다르다.
4GPU에서 두 Generator와 두 V의 상주 상태를 고정한 활성 V 대조를 아래에 별도로 기록했다.
원자료는 `m1_load512_3g`다.

### 같은 부하 길이의 독립 재현

QPS 4의 Agg 및 Hybrid를 독립 서버 시작 두 번 더 실행했다.
같은 512요청 Manifest와 배치별 튜닝을 유지했다.
출발 순서를 교차했고 한 시작은 다른 GPU 집합에서 실행했다.
각 시작 안에서 두 배치의 도착 Trace는 같다.
실현 도착률은 세 시작 순서대로 4.006, 4.189, 4.032 req/s였다.
모든 Arm에서 Worker Warm-up과 측정 중 JIT 기준을 확인했다.

| 시작 | Agg Final p95 (s) | Hybrid Final p95 (s) | 30초 검증 완료: Agg / Hybrid | Hybrid V Queue (ms/Sequence) |
|---|---:|---:|---|---:|
| 첫 시작, GPU 0–1·6 | 46.219 | 64.139 | 396/512 · 186/512 | 3,343.589 |
| 둘째 시작, GPU 0–1·6 | 49.254 | 70.315 | 380/512 · 114/512 | 4,113.787 |
| 셋째 시작, GPU 2–3·7 | 44.782 | 57.091 | 390/512 · 250/512 | 2,604.612 |

Agg는 모든 시작에서 512/512건을 완료했다.
Hybrid의 완료는 순서대로 511/512, 510/512, 509/512건이다.
Agg의 V Sequence 평균 Queue는 64.408, 77.002, 63.885 ms였다.
독립 시작 세 개에서 Hybrid/Agg의 Final p95 비율은 1.3877 [95% CI 1.2749, 1.4276]이다.
30초 정답 Verified Goodput 비율은 0.3710 [0.2312, 0.4978]이다.
모든 시작에서 두 배치 모두 30초 적격 기준 90%에 미달했다.

첫 128건에서 Hybrid의 p95는 세 시작 모두 Agg보다 짧았다.
마지막 128건에서는 세 시작 모두 그 순위가 반대였다.
각 묶음이 같은 고유 문제를 포함하므로 서로 다른 Dataset으로 인한 변화는 아니다.
문제 순서, 샘플 및 Arrival Burst는 묶음과 시작 사이에 달라질 수 있다.
실행을 짧게 잘라 관찰하면 긴 부하의 순위를 놓칠 수 있다는 동기를 확인했다.
사용자 QPS와 검증 지표를 같이 확인하지 않고 고정 Hybrid를 선택하는 근거가 되지 않는다.
원자료는 `m1_load512_3g` 및 `m1_load512_q4_r{2,3}`이다.

## 6GPU Scaling Screening과 실패한 시작

M1 Beam 4와 같은 128문제·도착 Trace를 6GPU에 적용했다.
모든 정책에서 Warm-up 문제는 별도 32개다.
QPS 2.5 및 5의 실현 도착률은 각각 2.630 및 5.261 req/s였다.
측정을 시작한 세 배치는 각 Arm의 128/128건을 완료했다.

| 배치 | 간격 1 · QPS 2.5 Final p95 (s) | 간격 1 · QPS 5 Final p95 (s) | 간격 4 · QPS 5 기존 Decode 통과 |
|---|---:|---:|---:|
| Agg DP6 | 20.777 | 25.909, JIT 진단 | 73/128 |
| Hybrid 4PD/2V | 17.238 | 18.801 | 121/128 |
| Full 1P/3D/2V | 17.912 | 19.799 | 96/128 |

Agg DP6의 간격 1·QPS 5에서 측정 중 JIT 경고가 4건 발생했다.
그 행의 고부하 지연을 적격 우위 판정에 쓰지 않는다.
Full 2P/2D/2V의 첫 시작은 Loopback Port 충돌 `Errno 98`로 실패했다.
해당 시작에서 모델 서버와 Client 측정은 실행되지 않았다.
메모리 실패 또는 배치 성능 실패가 아니다.
두 누락 셀은 분리된 Shape 준비와 낮은 Port 범위에서 다시 확인한다.
원자료는 `m1_scale6_screen`이다.

### 6GPU: 낮은 Port와 추가 Shape 준비로 복구

같은 GPU 집합과 도착 Trace에서 Agg DP6의 고부하 간격 1과 Full 2P/2D/2V를 다시 시작했다.
각 배치의 분리된 64문제 준비 Trace는 아래 수치에 포함하지 않는다.
모든 확인 Arm은 128/128건을 완료했다.
측정 중 JIT 경고는 없었다.
초기 실패 영수증은 보존했다.

| 배치 | 간격 1 · QPS 2.5 Final p95 (s) | 간격 1 · QPS 5 Final p95 (s) | 간격 4 · QPS 5 Final p95 (s) | 간격 4 · QPS 5 기존 Decode 통과 |
|---|---:|---:|---:|---:|
| Agg DP6 | 20.777 | 24.665 | 16.358 | 73/128 |
| Hybrid 4PD/2V | 17.238 | 18.801 | 16.113 | 121/128 |
| Full 1P/3D/2V | 17.912 | 19.799 | 16.669 | 96/128 |
| Full 2P/2D/2V | 18.856 | 20.788 | 16.622 | 128/128 |

간격 1에서는 관측한 두 QPS에서 Hybrid가 Final p95 최저였다.
QPS 5에서의 정답 Verified Goodput은 Agg 및 Hybrid가 각각 2.2221 및 2.1753답/s였다.
지연이 가장 짧은 배치가 정답 Goodput에서 최선인 것은 아니다.

간격 4의 이 비교에서는 Full 2P/2D/2V만 기존 Decode 95%를 통과했다.
같은 셀에서 Agg, Hybrid 및 Full 2P/2D/2V의 정답은 모두 95/128이었다.
Full 2P/2D/2V의 Final p95는 Hybrid보다 0.509초 길었다.
Full 1P/3D/2V의 TBT p99 15.586 ms는 2P/2D/2V의 18.809 ms보다 낮았다.
그러나 모든 양의 Token Gap을 기준으로 한 절대 SLO 통과 요청 수는 더 적었다.
p99가 작은 것으로 절대 통과율을 대신하지 않는다.
이 셀은 시작 한 번의 Screening이다.
같은 정책과 부하에서 Agg, Hybrid 및 2P/2D/2V의 독립 확인 두 번을 예약했다.
원자료는 `m1_scale6_screen`과 `m1_scale6_warm_retry`다.

### 6GPU: 기존 Decode SLO의 독립 확인

Offered QPS 5, Beam 4·간격 4의 Agg, Hybrid 및 Full 2P/2D/2V를 두 번 더 시작했다.
모든 확인 Arm은 128/128건을 완료했고 30초 내 검증을 마쳤다.
세 번의 Full 시작 모두 측정 중 JIT 경고는 없었다.
Agg의 첫 추가 확인에는 JIT 경고 4건이 있었다.
그 Agg 셀은 타이밍 적격 비교에서 제외한다.
Full과 Hybrid의 동일 Trace 비교는 세 시작에서 Warm 기준을 충족했다.

| 시작 | 실현 req/s | Agg 기존 Decode | Hybrid 기존 Decode | Full 기존 Decode | 정답: Agg / Hybrid / Full | Final p95: Agg / Hybrid / Full (s) |
|---|---:|---:|---:|---:|---|---|
| 최초 6GPU 비교 | 5.261 | 73/128 | 121/128 | 128/128 | 95 / 95 / 95 | 16.358 / 16.113 / 16.622 |
| 확인 R2 | 5.259 | 74/128, JIT 진단 | 109/128 | 128/128 | 91 / 96 / 91 | 16.209, JIT 진단 / 16.539 / 16.354 |
| 확인 R3 | 5.140 | 49/128 | 108/128 | 128/128 | 94 / 91 / 94 | 16.968 / 16.189 / 16.711 |

Full 2P/2D/2V는 세 시작에서 모두 절대 Decode 요건을 충족했다.
Full의 최대 양의 TBT는 각 시작에서 29.958, 33.768, 32.290 ms였다.
Full의 정답 95, 91 및 94건은 모두 기존 Joint SLO를 통과했다.
같은 셀의 Agg와 Full의 Raw 정답 수는 일치했다.
Hybrid는 세 시작 모두 Decode 95% 기준에 미달했다.
Full의 Final p95는 Hybrid보다 항상 낮지 않았다.
이 결과는 동일 GPU 예산에서 Full이 **서비스에 적격인 배치**가 되는 조건이다.
Final p95 또는 30초 정답 Goodput의 15% 우위를 일반화하지 않는다.
강한 Reasoning 부하에서 Hybrid가 더 낮은 최종 지연을 보인 결과와 목적이 다르다.
원자료는 `m1_scale6_strict_r{2,3}`이다.

## 8GPU: 배치 후보의 일반화 Screening

M1의 128문제와 같은 도착 Trace를 네 가지 8GPU 배치에 적용했다.
Agg, Hybrid, Full 두 가지를 비교했다.
8GPU의 두 Full Arm은 같은 수의 Generator Weight와 전용 V를 상주시켰다.
P/D 역할 비율은 다르다.
32문제 Warm-up과 분리된 64문제 고부하 Shape 준비를 수행했다.
표의 12개 측정 Arm은 모두 128/128건을 완료했고 30초 내 검증을 마쳤다.

| 배치 | 간격 1·QPS 2.5 Final p95 (s) | 간격 1·QPS 5 Final p95 (s) | 간격 4·QPS 5 Final p95 (s) | 간격 4·QPS 5 기존 Decode 통과 | 간격 4·QPS 5 정답 |
|---|---:|---:|---:|---:|---:|
| Agg DP8 | 19.132 | 23.174, JIT 진단 | 15.850 | 96/128 | 96/128 |
| Hybrid 6PD/2V | 16.707 | 17.725 | 15.069 | 124/128 | 93/128 |
| Full 1P/5D/2V | 17.923 | 19.032 | 15.697 | 127/128 | 94/128 |
| Full 2P/4D/2V | 17.452 | 18.838 | 15.959 | 119/128 | 93/128 |

Agg DP8의 간격 1·QPS 5에서 측정 중 JIT 경고 16건을 관측했다.
이 값은 강한 Agg의 정상 Warm 지연으로 쓰지 않는다.
나머지 11개 측정 Arm에는 JIT 경고가 없었다.
준비 Trace의 경고는 표의 횟수에 넣지 않았다.

QPS 5·간격 4에서는 Full 1P/5D/2V와 Hybrid 6PD/2V가 기존 Decode 95%를 모두 충족했다.
동일한 6GPU 정책에서는 Full 2P/2D/2V만 세 시작에서 반복 통과했다.
이 차이로 GPU를 늘린 효과를 배치 하나의 인과 효과로 계산하지 않는다.
각 예산에서 Generator 및 V 복제본 수가 달랐다.
8GPU에서는 Hybrid가 Final p95에서 Full보다 짧았다.
8GPU 결론은 한 시작의 Screening이다.
원자료는 `m1_scale8_screen`이다.

## M5: 동일 4GPU 상주 조건에서 Verifier 활성 복제본 수 변경

Qwen3-14B와 Llemma Reward-34B를 사용했다.
두 Generator와 두 Verifier를 두 Arm에서 모두 상주시켰다.
Native KV 용량을 바꾸지 않았다.
활성 Verifier 라우팅만 하나 또는 둘로 제한했다.
QPS 4에서 Beam 2, 검증 간격 1과 도착 Trace를 고정했다.
같은 서버 시작에서 64문제를 비교했다.
두 Arm에 측정 중 JIT 경고 및 Native Preemption은 없었다.

| 활성 V | Final p95 (s) | V Queue 평균 (ms / Native Sequence) | TBT p99 (ms) | 60초 검증 완료 | 60초 정답 Verified Goodput (답/s) | 정답 |
|---|---:|---:|---:|---:|---:|---:|
| 하나 | 55.012 | 3,023.469 | 35.606 | 64/64 | 0.6918 | 49/64 |
| 둘 | 32.533 | 499.555 | 36.210 | 64/64 | 1.1251 | 52/64 |

두 Arm 모두 후보 점수화는 1,984회다.
V 입력은 각각 525,111 및 526,918 Tokens다.
활성 V 두 개는 A/B 대조의 Final p95를 40.9% 줄였다.
두 배치가 같은 모델 상주 조건을 사용했다.
따라서 이 결과를 Weight 및 KV 용량 감소 효과로 설명할 수 없다.
단, 실행 중 활성 V 용량은 다르다.
이 대조는 하나의 V를 비활성화한 인과 대조다.
같은 GPU 예산의 강한 배포 구조와 비교하는 별도 Arm이 있다.

QPS 2.5에서는 활성 V 두 개인 Arm에서 측정 중 JIT 경고 8건을 관측했다.
그 셀을 정상 Warm 성능 비교에 사용하지 않는다.
위 QPS 4 비교는 N64의 한 시작이다.
아래의 두 독립 시작에서는 새 128문제를 사용했다.
실행 순서 및 단일 V의 물리 위치를 바꿨다.
34B는 시스템 스트레스 대조다.
다른 Verifier의 정확도 또는 일반 품질 우위를 주장하지 않는다.
원자료는 `m5_four_gpu/two_gen_two_ver`다.

같은 QPS 4에서 세 가지 4GPU 배포도 비교했다.
아래의 Full 분리 Arm은 D가 두 개, V가 한 개다.
모든 Arm에 측정 중 JIT 경고는 없었다.

| 배포 | Final p95 (s) | V Queue 평균 (ms / Native Sequence) | 60초 정답 Verified Goodput (답/s) | 완료 |
|---|---:|---:|---:|---:|
| `(PD)(PD)(V)(V)` | 32.533 | 499.555 | 1.1251 | 64/64 |
| `(PD)(PD)(PD)(V)` | 52.665 | 3,014.002 | 0.7730 | 63/64 |
| `(P)(D)(D)(V)` | 53.520 | 2,914.072 | 0.7663 | 64/64 |

이 비교는 같은 4GPU 배포 예산을 사용했다.
Replica 수가 다르므로 앞의 고정 상주 대조와 인과 해석을 분리한다.
기존 Interactive Decode에 통과한 요청은 세 배치 모두 0/64다.
Offered QPS 4를 지속 가능 처리량이라고 해석하지 않는다.

### 새 128문제의 동일 상주 확인

두 Generator 및 두 34B Verifier의 Model Residency와 KV 용량을 고정했다.
같은 128문제, Beam 2·간격 1, Offered QPS 4에서 활성 V를 하나에서 둘로 바꿨다.
확인 첫 시작은 활성 V 하나를 먼저 실행했다.
실제로 사용한 Verifier Worker 수는 각각 하나와 둘이었다.
측정 중 JIT 경고와 Native Preemption은 없었다.

| 활성 V | Final p95 (s) | 완료 / Offered | 60초 검증 완료 | 60초 정답 Verified Goodput (답/s) | V Queue (ms/Sequence) | TBT p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 하나 | 95.407 | 126/128 | 30/128 | 0.1735 | 6,596.270 | 36.063 |
| 둘 | 49.159 | 128/128 | 128/128 | 1.3289 | 1,613.022 | 35.804 |

최종 p95는 48.47% 줄었다.
60초 정답 Verified Goodput은 기준선의 60초 통과가 적었던 조건에서 7.66배였다.
전체 정답 수는 각각 96/128 및 95/128이었다.
점수화한 후보는 3,903 및 3,965개다.
활성 V 두 개가 더 적은 후보를 평가해서 빨라진 결과는 아니다.
한 개 Arm의 실패와 실제 Search Shape 차이는 남는다.
V를 복제하기 위해 GPU 수를 늘렸다는 비교가 아니다.
이미 상주하던 V에서 활성화 여부를 바꾼 대조다.
원자료는 `m5_replica_resident_confirm/resident_r2`다.

두 번째 128문제 시작은 활성 V 둘을 먼저 실행했다.
활성 V가 하나인 Arm의 물리 GPU도 교차했다.
Offered QPS는 4로 유지했다.
두 시작의 실현 도착률은 각각 4.876 및 3.814 req/s였다.
각 시작 안의 두 Arm은 보낸 Trace가 같다.

| 활성 V | Final p95 (s) | 완료 / Offered | 60초 검증 완료 | 60초 정답 Verified Goodput (답/s) | V Queue (ms/Sequence) | TBT p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 하나 | 91.752 | 127/128 | 34/128 | 0.2024 | 6,023.533 | 34.847 |
| 둘 | 43.821 | 128/128 | 128/128 | 1.3909 | 1,154.189 | 36.269 |

활성 V가 두 개일 때 두 번째 시작의 Final p95는 52.24% 줄었다.
전체 정답 수는 98/128 및 99/128이었다.
점수화한 후보 수는 3,929 및 3,965개였다.
측정 중 JIT 경고와 Native Preemption은 없었다.
두 확인 시작의 활성 V 하나는 Client 연결 오류를 각각 2건 및 1건 기록했다.
활성 V 두 개에서는 Client 실패가 없었다.
어느 경우도 기존 Interactive Decode 95%를 충족하지 못했다.
N64 Screening과 두 N128 시작에서 방향은 같았다.
서로 다른 N을 한 CI로 합치지 않는다.
원자료는 `m5_replica_resident_confirm/resident_r3`다.

## M1: 7B Verifier의 활성 용량과 긴 부하

같은 4GPU 배포에 Generator 둘과 7B PRM 둘을 상주시켰다.
Native KV 용량과 동일 Native Server Start를 유지했다.
Hybrid의 활성 V 수만 하나에서 둘로 바꿨다.
별도 Agg DP4는 같은 GPU 수와 같은 Trace의 배포 기준선이다.
Agg는 상주 Replica 수를 고정한 대조가 아니다.

QPS 4, Beam 4, 검증 간격 1의 512요청은 앞의 3GPU 부하 실험과 Trace Hash가 같다.
실현 도착률은 4.006 req/s였다.
128개 고유 문제를 네 번 섞어 제출했다.
세 Arm에 측정 중 JIT 경고 및 Native Preemption은 없었다.

| 4GPU 배포 | 완료 / Offered | Final p95 (s) | V Queue 평균 (ms/Sequence) | 30초 검증 완료 | 30초 정답 Verified Goodput (답/s) | 전체 정답 |
|---|---:|---:|---:|---:|---:|---:|
| Agg DP4 | 511/512 | 33.160 | 19.980 | 457/512 | 2.5802 | 378/512 |
| Hybrid, 활성 V 하나 | 512/512 | 62.274 | 3,201.883 | 192/512 | 0.8735 | 377/512 |
| Hybrid, 활성 V 둘 | 512/512 | 20.937 | 8.078 | 512/512 | 2.6508 | 376/512 |

같은 Hybrid 상주에서 활성 V 둘은 Final p95를 66.38% 줄였다.
같은 예산의 Agg DP4 대비 Final p95는 36.86% 줄었지만 30초 정답 Verified Goodput은 2.73% 증가했다.
이 Cohort에서 90% Deadline 완료 기준을 충족한 Arm은 활성 V 둘뿐이다.
세 Arm에 기존 Interactive Decode 적격 배치는 없었다.
두 Hybrid Arm의 점수화는 28,095회 및 28,088회다.
Generator 출력은 각각 1,001,520 및 999,988 Tokens다.
검증 호출을 생략하거나 같은 분모에 더 많은 GPU를 추가한 결과가 아니다.

짧은 N128·QPS 5 고정 상주 대조에서는 V 하나와 둘의 Final p95가 30.872 및 21.201초였다.
V Queue는 1,192.050 및 13.161 ms/Sequence였다.
30초에 각각 119/128 및 128/128건을 검증했다.
N128과 N512는 같은 서버 시작을 사용했다.
이를 독립 반복 두 번으로 세지 않는다.
이 결과는 더 오래 계속하면 항상 같은 처리량이 나온다는 뜻이 아니다.
원자료는 `m1_scale4_allocation_screen`이다.

### 같은 4GPU 예산의 배포 비교

Beam 4·간격 1의 128문제를 같은 두 도착 Trace로 제출했다.
QPS 2.5 및 5의 실현 도착률은 각각 2.630 및 5.261 req/s였다.
각 배포를 한 번 시작했다.
같은 GPU 수를 유지했다.
배포별 Generator 및 Verifier Replica 수는 다르다.

| 배치 | QPS 2.5 Final p95 (s) | QPS 2.5: 30초 검증 완료 | QPS 5 Final p95 (s) | QPS 5: 30초 검증 완료 | QPS 5: 30초 정답 Verified Goodput (답/s) |
|---|---:|---:|---:|---:|---:|
| Agg DP4 | 24.296 | 128/128 | 29.999 | 121/128 | 2.0665 |
| Hybrid 3PD/1V | 18.636 | 128/128 | 30.800 | 116/128 | 1.6470 |
| Hybrid 2PD/2V | 18.721 | 128/128 | 21.201 | 128/128 | 2.2898 |
| Full 1P/2D/1V | 19.767 | 128/128 | 33.324 | 113/128 | 1.5788 |
| Full 1P/1D/2V | 20.910 | 128/128 | 33.849 | 111/128 | 1.6658 |

QPS 2.5에서 두 Hybrid의 Final p95 차이는 0.085초였다.
QPS 5에서 Hybrid 2PD/2V가 두 주요 지표에서 가장 좋았다.
같은 부하에서 Full 1P/2D/1V는 V Queue 평균 1,229.124 ms/Sequence를 기록했다.
Full 1P/1D/2V는 D Queue 평균 554.785 ms/Sequence를 기록했다.
Replica 수를 바꾸면 어느 Worker가 병목인지도 바뀌었다.
이 표는 한 시작의 Screening이므로 두 Hybrid 사이 저부하 순위의 재현을 입증하지 않는다.

## M5: 같은 2V에서 Full PDV와 Hybrid 비교

활성 V가 둘일 때의 Hybrid 확인 R2와 동일한 128문제·도착 Trace로 Full 1P/1D/2V를 실행했다.
두 배치 모두 Generator Weight 두 개와 V Weight 두 개를 사용했다.
같은 GPU 네 대를 사용했다.
모든 Arm은 128/128건을 60초 안에 검증했다.
JIT 경고와 Native Preemption은 없었다.

| 배치 | Final p95 (s) | TBT p99 (ms) | V 평균 Queue (ms/Sequence) | 정답 | 60초 정답 Verified Goodput (답/s) | 기존 Decode |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid 2PD/2V | 49.159 | 35.804 | 1,613.022 | 95/128 | 1.3289 | 0/128 |
| Full 1P/1D/2V | 49.804 | 34.830 | 942.712 | 94/128 | 1.2796 | 1/128 |

Full의 D Queue는 299.112 ms/Sequence였다.
Hybrid의 PD Queue는 0.568 ms/Sequence였다.
같은 V 용량에서도 더 낮은 V 대기가 전체 답변 시간의 우위로 이어지지 않았다.
Final p95의 차이는 약 1.31%다.
하나의 짝지은 Trace를 서로 다른 서버 시작에서 비교했다.
같은 완료 정확도 또는 인과적 GPU 간섭을 입증하지 않는다.
원자료는 `m5_replica_resident_confirm/resident_r2`와 `m5_full_two_v_held`다.

## 3GPU Screening

Offered QPS는 2.5다.
각 Model Pair와 검색 간격 안에서 동일한 64개 문제와 도착 Trace를 사용했다.
Generator는 Non-thinking이다.
Beam Width는 4다.
검증 간격을 바꾸면 Search Policy도 바뀐다.

| Pair | 검증 간격 | Agg DP3 Final p95 (s) | Full PDV Final p95 (s) | Hybrid Final p95 (s) | Hybrid 기존 Decode 통과 |
|---|---:|---:|---:|---:|---:|
| M1: 8B + 7B PRM | 1 | 20.724 | 17.984 | 15.974 | 46/64 |
| M1: 8B + 7B PRM | 4 | 13.348 | 14.338 | 13.324 | 62/64 |
| M3: 14B + 7B PRM | 1 | 32.697 | 29.051 | 27.178 | 0/64 |
| M3: 14B + 7B PRM | 4 | 23.282 | 22.042 | 18.252 | 0/64 |

M1에서는 검증 간격에 따라 Agg와 Full PDV의 p95 순위가 바뀌었다.
같은 두 셀에 Hybrid를 포함하면 최저 p95 배치는 둘 다 Hybrid다.
따라서 두 배치 사이의 순위 변화와 전체 측정 배치의 우승 교체를 구분한다.
간격 4의 Full PDV는 한 Verifier RPC에서 연결이 끊겼다.
Final p95는 완료 63건에서 계산했다.
Goodput과 SLO는 64건을 분모로 유지한다.

강한 Hybrid는 `(PD)(PD)(V)`다.
Agg, Full PDV 및 Hybrid의 Generator와 Verifier Replica 수는 다르다.
이 표는 같은 GPU 예산의 전체 배치 비교다.
공통 Replica를 유지하는 인과 대조는 동일 상주 V Routing 실험에 있다.

원자료는 `three_m1_online_screen` 및 `three_m3_online_screen`이다.
누락된 M1 고부하 Hybrid 간격 4 셀은 `three_m1_screen_retry`에서 별도 시작으로 복구했다.
해당 셀은 독립 반복을 늘리지 않는다.

## 대조 기준

최종 p95, 고정 Deadline 내 유효 완료 Goodput 및 정답 Verified Goodput은 각각 순위를 낸다.
가장 빠른 배치가 품질 및 Deadline 기준을 만족한다고 가정하지 않는다.
적격 배치가 없는 실측 셀은 `NO_FEASIBLE_PLACEMENT`다.
실행하지 않은 셀에는 값을 넣지 않는다.

Input과 Output 길이를 고정한 Replay는 Graph Dependency의 대조다.
실제 Search에서 정답 후보가 동일하거나 실행 비용이 같다는 근거가 아니다.
자연 Search와 Replay의 최종 판정은 분리한다.
