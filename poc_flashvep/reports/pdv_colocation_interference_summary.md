# 검증 간섭과 계측 경계

## 통합 Kernel Capture의 실패

Qwen3-8B와 7B PRM의 Full PDV를 GPU 2, 3, 6에서 실행했다.
셋의 Native Worker에 Warm-up 요청을 보냈다.
같은 64개 요청과 도착 Trace를 Clean/Profile/Clean 순서로 실행했다.
Offered QPS는 2.5다.
Nsight는 CUDA Graph의 개별 Node를 계측했다.

| 순서 | 완료 / Offered | 실패 | 판정 |
|---|---:|---:|---|
| 첫 비계측 | 64/64 | 0 | 계측 전 기준 |
| 계측 | 13/64 | 51 | DIAGNOSTIC |
| 계측 종료 후 비계측 | 0/64 | 64 | DIAGNOSTIC |

계측 중 D의 Generation Throughput이 0으로 떨어졌다.
D Worker의 Native Counter에는 Running 및 Waiting 요청이 남았다.
P 로그에는 D가 가져가지 않은 KV의 만료가 나타났다.
계측을 끈 뒤에도 같은 서버는 회복하지 않았다.
이 Capture로 정상 Serving의 P/D/V Kernel 비중을 추정하지 않는다.
Nsight와 NIXL 경로의 정확한 내부 원인은 아직 확정하지 못했다.

원자료는 `profile_all_m1_retry`에 있다.
이전 예약 전 중단은 `leases/profile_all_m1.json`에 있다.
두 기록을 같은 GPU 실행 실패로 세지 않는다.

NIXL을 쓰지 않는 2GPU PD/V의 통합 Capture도 실행했다.
Clean/Profile/Clean은 동일한 32개 요청에서 실행했다.
첫 Clean 대비 마지막 Clean의 TTFT p95는 10.54% 높았다.
TPOT p95는 6.41% 높았다.
이 차이도 5% Observer 기준을 초과했다.
따라서 해당 PD 및 V Kernel 집계도 `DIAGNOSTIC`이다.
원자료는 `profile_m1_aggv/profile_summary.json`이다.

## 후속 대조

같은 상주 상태에서 활성 V의 위치를 P, D 또는 전용 GPU로 바꾼다.
이는 Colocation의 총 효과를 측정한다.
Kernel 또는 HBM만의 효과로 표현하지 않는다.
별도 Native Microbenchmark에서 모델의 상주 상태를 유지하고 P, D, V의 활성 조합만 바꾼다.
NIXL을 사용하지 않는 `(PD)(V)` 구성에는 독립 Profiler 대조를 적용한다.
이 구성의 PD 측정치는 P와 D로 분리하지 않는다.

## 같은 상주 조건에서 V 위치 변경

GPU 0에 PV, GPU 1에 DV, GPU 7에 V가 모두 상주한다.
세 Arm에서 P와 D의 Worker, 각 GPU의 모델과 KV 설정을 유지했다.
검증 요청은 상주한 V 중 지정한 한 Worker로만 보냈다.
Qwen3-8B와 7B PRM을 사용했다.
Beam Width는 4, 검증 간격은 1, Offered QPS는 2.5다.
같은 실행에서 같은 도착 Trace를 쓴 64건 Screening이다.

| 활성 V 위치 | 완료 | Final p95 (s) | TPOT p95 (ms) | TBT p99 (ms) | 기존 Decode 통과 | 정답 |
|---|---:|---:|---:|---:|---:|---:|
| P와 같은 GPU | 64/64 | 21.787 | 10.484 | 21.653 | 27/64 | 52/64 |
| D와 같은 GPU | 64/64 | 38.626 | 24.212 | 41.705 | 0/64 | 51/64 |
| 전용 GPU | 64/64 | 18.708 | 11.107 | 23.751 | 37/64 | 52/64 |

V를 D에 배치한 Arm의 TBT p99는 P에 배치한 Arm의 약 1.93배였다.
Model Replica나 설정한 KV 용량을 바꾸지 않았으므로 그 차이만으로 설명되지 않는다.
이것은 전체 Colocation Slowdown이다.
GPU Kernel, HBM, CUDA Context 및 Scheduler를 각각 원인으로 확정하지 않는다.
두 Arm의 Native Sampling 출력이 동일하다고 가정하지 않는다.
P+V와 D+V의 후보 점수화 수는 3,519와 3,520이었다.
생성 Token은 각각 115,511과 117,428이었다.
V 입력 Token은 각각 849,711과 855,337이었다.
실행한 작업량은 비슷했지만 같지 않았다.
전용 V는 P+V보다 최종 p95가 짧았다.
TBT p99는 P+V가 더 낮았다.
고정 입출력 Replay와 독립 서버 시작으로 차이를 재검증한다.

원자료는 `controlled_v_placement_m1/resident/{pv_g1,dv_g1,dedicated_g1}.json.gz`다.

같은 상주 조건과 QPS에서 검증 간격을 4로 바꾼 대조도 실행했다.
모든 Arm은 64/64건을 완료했다.

| 활성 V 위치 | 검증 간격 | Final p95 (s) | TPOT p95 (ms) | TBT p99 (ms) | 기존 Decode 통과 | 정답 |
|---|---:|---:|---:|---:|---:|---:|
| P와 같은 GPU | 4 | 14.772 | 8.578 | 19.783 | 56/64 | 51/64 |
| D와 같은 GPU | 4 | 18.117 | 13.122 | 27.801 | 13/64 | 53/64 |
| 전용 GPU | 4 | 14.935 | 8.715 | 19.012 | 47/64 | 50/64 |

D+V의 TBT p99 대 P+V 비율은 간격 1의 1.93배에서 간격 4의 1.41배로 줄었다.
간섭의 방향은 같았다.
이 변화는 검증 간격에 따른 실행 구조와 작업량을 모두 포함한다.
Feedback 간선 자체의 독립 효과로 판정하지 않는다.

원자료는 `controlled_v_placement_m1/resident/{pv_g4,dv_g4,dedicated_g4}.json.gz`다.

Offered QPS 0.75, 검증 간격 1의 대조에서도 D+V의 지연이 늘었다.
P+V와 D+V는 모두 64/64건을 완료했다.
TPOT p95는 각각 9.428 ms와 18.788 ms였다.
TBT p99는 각각 20.381 ms와 32.891 ms였다.
Final p95는 각각 16.397초와 22.661초였다.
기존 Decode 기준은 각각 53/64건과 7/64건이 통과했다.
이 비교에서 간섭이 높은 부하에만 나타나지는 않았다.
이는 동일 서버 시작에서 얻은 Screening이다.

## 동일 GPU의 실행 조합 대조

GPU 7에 8B Generator와 7B PRM을 모두 상주시켰다.
Generator KV는 12 GiB, Verifier KV는 8 GiB로 고정했다.
실제 Beam Trace에서 얻은 입력을 사용했다.
P의 입력은 Cold Prompt다.
D는 Warm Prefix와 32개 출력 Token을 사용했다.
각 조합은 같은 입력을 사용한 32개 Block에서 실행했다.
각 Block 안에서 실행 순서를 바꿨다.
한 번의 Native 서버 시작에서 얻은 Microbenchmark다.
NIXL은 사용하지 않았다.

| 측정 대상 | 단독 p95 (ms) | P+D | P+V | D+V | P+D+V |
|---|---:|---:|---:|---:|---:|
| P | 99.788 | 118.546 | 137.437 | — | 158.435 |
| D | 254.866 | 322.426 | — | 394.314 | 436.438 |
| V | 163.751 | — | 205.103 | 279.403 | 293.098 |

숫자는 8개 요청으로 구성한 작업의 클라이언트 관측 Wall Time이다.
D의 양의 Token Gap p99는 D 단독 8.031 ms, P+D 9.069 ms, D+V 19.706 ms, P+D+V 19.749 ms였다.
D+V의 Gap p99는 D 단독의 2.45배였다.
V가 D와 함께 실행될 때 V p95도 단독의 1.71배였다.
같은 Model Residency와 KV 설정을 유지했다.
실행 조합에 따른 이 차이는 Kernel, Runtime 및 Host 대기를 함께 포함한다.
이 실험은 실제 Search Feedback 또는 절대 Decode SLO를 재현하지 않는다.

원자료는 `interference_m1_gpu7/interference.json`이다.

Qwen3-14B 및 같은 7B PRM에서도 GPU 7의 고정 상주 대조를 실행했다.
조건마다 32개 Block과 제출 Batch 8을 사용했다.
같은 조건 안에서 P/D/V의 활성 조합만 바꿨다.
D의 Token Gap p99는 단독 13.300 ms, P+D 13.956 ms, D+V 30.191 ms였다.
D의 전체 작업 p95는 단독 415.742 ms, D+V 666.648 ms였다.
14B에서도 D와 V를 같은 GPU에서 활성화한 경우 D 꼬리지연이 늘었다.
두 Generator의 실제 입력 길이와 실행 Shape는 다르다.
8B와 14B 사이의 값 차이를 모델 크기만의 효과로 계산하지 않는다.
원자료는 `interference_m3_gpu7/interference.json`이다.

## 첫 독립 시작의 128문제 V Routing 대조

GPU 0, 1, 7에 PV, DV 및 V를 모두 상주시켰다.
Beam Width 4, 검증 간격 1, Offered QPS 2.5의 Hold-out 문제 128개를 실행했다.
활성 V만 바꿨다.
세 Arm 모두 128건을 완료했다.

| 활성 V 위치 | Final p95 (s) | TBT p99 (ms) | 60초 내 검증 완료 | 기존 Decode 통과 | 정답 |
|---|---:|---:|---:|---:|---:|
| P와 같은 GPU | 32.884 | 22.033 | 128/128 | 63/128 | 92/128 |
| D와 같은 GPU | 74.722 | 42.665 | 76/128 | 0/128 | 93/128 |
| 전용 GPU | 27.691 | 25.168 | 128/128 | 31/128 | 91/128 |

전용 V는 이 시작에서 가장 낮은 Final p95를 기록했다.
P+V는 TBT p99와 기존 Decode 통과율에서 더 나았다.
세 Arm 모두 기존 Decode 통과율 95%를 충족하지 못했다.
이 시작에서 관측한 정확도 차이는 원시 차이다.
품질 비열등성 또는 수치적 정합성을 뜻하지 않는다.

이는 활성 V의 위치를 바꿀 때 나타난 Native 전체 효과다.
샘플링 결과까지 고정한 대조는 뒤의 Fixed Replay로 분리한다.
원자료는 `control_vroute_m1_r1/resident/{pv_g1,dv_g1,dedicated_g1}.json.gz`다.

세 Arm의 검증 후보 점수화는 각각 7,022회였다.
생성 Token은 P+V 245,524개, D+V 247,015개, 전용 V 247,809개였다.
세 Arm에서 D 또는 V의 Native Preemption은 0이었다.

| 활성 V 위치 | D 평균 Native Queueing (ms/Sequence) | V 평균 Native Queueing (ms/Sequence) | 최대 미정산 사용자 요청 |
|---|---:|---:|---:|
| P와 같은 GPU | 40.52 | 978.49 | 67 |
| D와 같은 GPU | 1,832.18 | 41.44 | 100 |
| 전용 GPU | 238.88 | 22.64 | 52 |

세 Arm의 총 생성 Token은 비슷했다.
요청별 생성 길이와 Batch Shape가 같았다는 뜻은 아니다.
P+V는 D의 Queueing을 줄였지만 V의 Queueing이 늘었다.
이 지표는 Engine의 Native Sequence 단위다.
하나의 사용자 요청에서 합산한 대기 시간이나 Kernel 시간은 아니다.
최대 미정산 요청에는 대기 중인 요청과 실행 중인 요청이 모두 포함된다.

## 두 번째 독립 시작: GPU 2, 3, 7

같은 상주 계약과 QPS 2.5·간격 1을 유지했다.
새 도착 Seed를 세 Arm에 같이 적용했다.
세 Arm은 128/128건을 완료했다.
후보 점수화는 각각 7,022회다.
측정 중 JIT 경고는 없었다.

| 활성 V 위치 | Final p95 (s) | TBT p99 (ms) | D Queue 평균 (ms/Sequence) | V Queue 평균 (ms/Sequence) | 60초 검증 완료 |
|---|---:|---:|---:|---:|---:|
| P와 같은 GPU | 26.941 | 23.289 | 53.837 | 419.567 | 128/128 |
| D와 같은 GPU | 68.350 | 41.599 | 1,439.864 | 61.626 | 103/128 |
| 전용 GPU | 24.115 | 23.709 | 101.657 | 27.513 | 128/128 |

두 번째 시작에서도 D+V의 D Queue와 TBT 꼬리가 P+V보다 컸다.
P+V에서는 V Queue가 가장 컸다.
전용 V가 Final p95에서 가장 짧았다.
P+V와 전용 V의 TBT p99 차이는 0.420 ms다.
이 차이를 독립 GPU Kernel 간섭으로 분해하지 않는다.
원자료는 `control_vroute_m1_r2`다.

## 세 번째 독립 시작: P와 전용 V의 물리 GPU 위치 교차

GPU 7에 P와 V를 상주시켰다.
GPU 5에 D와 V를 상주시켰다.
전용 V의 위치는 GPU 4였다.
P와 전용 V의 물리 위치를 교차했지만 D+V의 큰 D Queue와 TBT 꼬리는 남았다.
QPS 2.5, Beam 4, 검증 간격 1에서 각 Arm이 128/128건을 완료했다.
측정 중 JIT 경고와 Native Preemption은 없었다.

| 활성 V 위치 | Final p95 (s) | TBT p99 (ms) | D Queue 평균 (ms/Sequence) | V Queue 평균 (ms/Sequence) | 60초 검증 완료 | 점수화 |
|---|---:|---:|---:|---:|---:|---:|
| P와 같은 GPU | 33.145 | 23.583 | 76.154 | 754.483 | 128/128 | 7,022 |
| D와 같은 GPU | 75.659 | 43.767 | 1,730.773 | 48.857 | 85/128 | 7,029 |
| 전용 GPU | 29.759 | 27.050 | 236.916 | 41.640 | 128/128 | 7,022 |

Live Search의 D+V는 후보를 7개 더 점수화했다.
세 Arm의 실행 작업량이 완전히 같다고 주장하지 않는다.
고정 입력 Replay에서는 작업 Shape를 동일하게 통제했다.
검증 간격 4의 세 번째 시작에서 P+V 및 전용 V의 Final p95는 17.083 및 17.289초였다.
그 셀은 낮은 검증 강도에서 전용 V가 항상 더 빠르지 않다는 반례다.
0.206초의 차이만으로 P+V의 우위를 판정하지 않는다.
원자료는 `control_vroute_m1_r3`다.

## 14B Generator의 같은 상주 대조

Qwen3-14B 및 7B PRM의 상주 조건을 유지했다.
GPU 0, 1, 6에서 활성 V의 위치만 바꿨다.
Offered QPS는 2.5, Width는 4다.
각 Arm에 같은 64문제와 도착 Trace를 사용했다.
모든 Arm은 64/64건을 완료했다.
측정 중 JIT 경고와 Native Preemption은 없었다.

| 검증 간격 | 활성 V 위치 | Final p95 (s) | TBT p99 (ms) | D Queue (ms/Sequence) | 점수화 |
|---:|---|---:|---:|---:|---:|
| 1 | P와 같은 GPU | 37.966 | 33.054 | 148.186 | 3,519 |
| 1 | D와 같은 GPU | 62.999 | 52.338 | 917.362 | 3,519 |
| 1 | 전용 GPU | 35.476 | 33.435 | 226.893 | 3,519 |
| 4 | P와 같은 GPU | 26.806 | 32.290 | 31.171 | 448 |
| 4 | D와 같은 GPU | 29.177 | 38.574 | 43.532 | 448 |
| 4 | 전용 GPU | 26.537 | 32.766 | 31.645 | 448 |

D+V의 TBT는 두 검증 강도에서 모두 가장 길었다.
그 간섭의 크기는 간격 4보다 간격 1에서 컸다.
Batch 구성과 생성 출력은 세 Arm에서 같다고 가정하지 않는다.
이 결과는 14B의 한 독립 시작이다.
M1의 128문제 세 시작과 같은 반복 집합으로 합치지 않는다.
원자료는 `controlled_v_placement_m3`다.
