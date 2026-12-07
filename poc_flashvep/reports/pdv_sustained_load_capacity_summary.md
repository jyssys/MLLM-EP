# 지속 부하의 유효 용량

## 첫 Calibration 예시

이 절은 `MEASURED_ONLINE / CALIBRATION`이다.
최종 Held-out 결과가 아니다.
M1의 Qwen3-8B 및 Qwen2.5-Math-PRM-7B를 H100 2대의 Agg DP2로 실행했다.
Beam Width 4를 사용했다.
각 의미 Step 뒤에 검증했다.
모든 행에서 Native vLLM과 동일한 검색 정책을 사용했다.
각 행은 1회다.
32건의 Warm-up은 평가에서 제외했다.

| Offered QPS | Offered | 유효 검증 완료 | 30초 내 완료 | Final p95 | 종료 도착 시 미완료 | 지속 상태 |
|---:|---:|---:|---:|---:|---:|---|
| 2.25 | 96 | 96/96 | 93/96 | 26.964 s | 24 | CAPACITY_UNCERTAIN |
| 2.25 | 512 | 512/512 | 480/512 | 31.086 s | 37 | CAPACITY_UNCERTAIN |
| 3.50 | 512 | 512/512 | 243/512 | 59.146 s | 161 | UNSTABLE_OBSERVED |

QPS 2.25의 두 행은 동일 부하 순서에서 앞의 96건을 공유한다.
QPS 3.50의 행은 다른 도착 간격을 사용한다.
이 행에서 최종 Drain은 45.878초다.
전체 512건이 결국 완료됐지만, 도착 중 처리량은 충분하지 않았다.
세 지정 창에서 유효 완료 수를 도착 수로 나눈 값은 75.69%다.
미완료 요청은 세 창의 경계에서 51 → 68 → 105 → 139건으로 증가했다.
세 창의 Final p95는 49.433초, 60.099초, 65.023초였다.

### V가 병목인지 분리

QPS 3.50에서 전체 Native Queue 평균은 Agg Generator 1,012.61 ms 및 V 98.24 ms였다.
두 Worker 역할의 Native Preemption은 0회였다.
세 창의 V 제출은 5,279건, 5,877건, 5,573건의 후보였다.
같은 창의 V 완료는 5,262건, 5,930건, 5,533건이었다.
V에 도달한 내부 후보와 사용자 요청의 장부는 다르다.
V 제출과 완료가 가깝다는 사실만으로 V의 최대 용량을 알 수 없다.
이 Arm의 병목을 V 단독으로 보지 않는다.
Generator Queue도 시급한 후보 설명이다.
고정 상주에서 V 활성 수만 바꾸는 대조와 각 배치의 장시간 부하로 원인을 분리한다.

### 기록

- `m1_cal_sustained_2g/agg2/beam4_1_short_reference.json.gz`
- `m1_cal_sustained_2g/agg2/beam4_1_long_reference.json.gz`
- `m1_cal_sustained_2g/agg2/beam4_1_long_high.json.gz`
- 집계: 외부 Raw 경로의 `review/first_sustained_1651/{runs.json,queue_windows.csv}`

초기 Stable 또는 Unstable 관측은 수학적 무한 시간 용량을 보장하지 않는다.
단계별 실제 Kernel Active Time의 합을 이 표에서 계산하지 않는다.

## 같은 도착 Trace의 PD/V 대조

M1, QPS 2.25 및 N512에서 PD/V와 Agg DP2를 비교했다.
둘 다 GPU 0–1에서 실행했다.
둘 다 같은 Trace Hash `de90830f2efada8e04c40c09e35c74654db7455fd7aeac9a6fb754bd15c3e10c`를 사용했다.
각 배치는 독립 Native 시작 1회다.
두 배치는 모두 512/512건을 유효하게 검증했다.

| 배치 | 30초 내 완료 | 완료 Goodput | Final p95 | TBT p99 | Interactive Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 480/512 | 1.9212답/s | 31.086 s | 48.787 ms | 0/512 |
| PD/V | 512/512 | 2.0631답/s | 20.435 s | 24.983 ms | 122/512 |

PD/V의 Final p95는 34.26% 짧았다.
30초 완료 Goodput은 7.38% 높았다.
PD/V의 세 지정 창에서 유효 완료 수를 도착으로 나눈 값은 96.69%였다.
해당 유효 상태를 `STABLE_OBSERVED`로 분류했다.
Agg의 같은 값은 93.65%였다.
Agg는 `CAPACITY_UNCERTAIN`이다.
어느 배치도 Interactive의 95% Decode 기준을 충족하지 못했다.

원시 정답 비율은 Agg 420/512와 PD/V 415/512였다.
고유 문제 96개의 반복을 문제별로 묶었다.
Paired 정답 비율 차이는 −0.94%p였다.
95% Bootstrap CI는 [−2.81, +0.80]%p였다.
이 Calibration Arm의 문제 단위 CI다.
최종 품질 Gate 또는 세 시작의 반복 결과가 아니다.
이 차이를 새로운 Optimizer의 성능으로 사용하지 않는다.

## 높은 부하의 Search별 대조

M1 및 QPS 3.50에서 동일 2GPU에 각각 512건을 제공했다.
각 행은 1회 Native 시작이다.
검색 정책 사이의 속도 차이를 배치 효과로 사용하지 않는다.

| 배치와 정책 | 상태 | 30초 내 유효 완료 | Final p95 | 평균 G Queue | 평균 V Queue |
|---|---|---:|---:|---:|---:|
| Agg, Beam4 간격 1 | UNSTABLE_OBSERVED | 243/512 | 59.146 s | 1,012.61 ms | 98.24 ms |
| PD/V, Beam4 간격 1 | UNSTABLE_OBSERVED | 307/512 | 47.292 s | 1,270.03 ms | 92.36 ms |
| Agg, BoN4 | STABLE_OBSERVED | 512/512 | 15.997 s | 1.72 ms | 10.85 ms |
| PD/V, BoN4 | UNSTABLE_OBSERVED | 320/512 | 46.966 s | 17,190.51 ms | 9.13 ms |

BoN4에서 PD/V는 두 Generator 중 하나를 V 전용 GPU로 바꾼다.
이 비교는 V 배치와 Generator 수를 동시에 바꾼다.
큰 G Queue를 관측했다.
G와 V의 상주 수를 고정한 활성 Replica 대조를 별도로 등록했다.
이 경우에 V를 늘리면 성능이 개선된다고 가정하지 않는다.

## 같은 Beam Trace의 대기 위치

두 GPU를 쓰는 M1 Beam4·간격 1·QPS 3.50의 N512다.
P/DV와 PV/D는 P와 D가 분리된 형태다.
해당 Arm의 Native Preemption은 P, D, V에서 모두 0회였다.

| 배치 | Final p95 | 30초 완료 | Mean P Queue | Mean D Queue | Mean V Queue | Mean NIXL transfer wall |
|---|---:|---:|---:|---:|---:|---:|
| P/DV | 212.951 s | 30/512 | 163.694 ms | 6,680.129 ms | 91.779 ms | 13.995 ms |
| PV/D | 104.404 s | 92/512 | 0.132 ms | 17.915 ms | 6,533.696 ms | 7.319 ms |

Native Queue가 가장 긴 단계는 두 배치에서 달랐다.
이 값은 역할별 Wall Histogram이다.
통신, Kernel 및 Queue 시간의 합으로 읽지 않는다.
P/DV는 NIXL에서 496,263,757,824 Bytes를 기록했다.
PV/D는 419,407,331,328 Bytes를 기록했다.
동시 전송이 있을 수 있다.
이 Byte 수로 대기 원인을 단정하지 않는다.

중간 부하 QPS 2.25의 PV/D는 501/512건을 30초 안에 완료했다.
Final p95는 26.822초였다.
그러나 세 도착 창의 유효 완료율은 89.78%였다.
등록한 조건으로는 `UNSTABLE_OBSERVED`다.
Finite Deadline 적격과 관측 지속 적격을 평가 결과에 따로 기록한다.

### 요청당 전송량은 고정되지 않았다

M1 P/DV의 N512에서 QPS 2.25와 3.50을 비교했다.
검증 완료는 두 행 모두 505/512건이었다.
요청당 논리 P 입력은 약 7,628에서 7,650 Tokens로 바뀌었다.
NIXL 전송 횟수는 19,252에서 19,254회로 바뀌었다.
전송량은 365,709,754,368에서 496,263,757,824 Bytes로 늘었다.
이 증가는 35.70%다.
Producer의 Native Prefix Hit 비율은 61.89%에서 54.75%로 낮아졌다.
Consumer의 Native Prefix Hit 비율은 67.55%에서 51.24%로 낮아졌다.
두 행에서 Native Preemption 및 NIXL Failed Transfer는 각각 0회였다.
집계 Counter는 Native Query와 전송 동작을 기록한다.
KV Miss Token의 합을 물리 FLOPs 또는 늘어난 Critical Path로 바꾸지 않는다.
APC 설정을 고정해 바꾸는 별도 진단을 등록했다.
이 진단은 새로운 KV 최적화가 아니며 배치 모델 Fit에서도 제외한다.

두 실행 동안 GPU 2–3에서 M3 장시간 실험이 겹쳤다.
다른 GPU에서 겹친 실험은 일부 달랐다.
호스트의 1분 Load 중앙값은 QPS 2.25에서 13.18, QPS 3.50에서 14.76이었다.
각 Arm의 GPU 자원 표본은 17개다.
따라서 부하 외의 간섭이 같았다고 가정하지 않는다.
원본 집계는 `review/calibration_shared_context/shared_resources.csv`다.

## 14B Generator의 장시간 순위 역전

이 절은 `MEASURED_ONLINE / CALIBRATION`이다.
M3는 Qwen3-14B 및 Qwen2.5-Math-PRM-7B다.
GPU 2–3에서 Beam Width 4, 검증 간격 1, QPS 1.75를 사용했다.
N96과 N512는 따로 실행했다.
각 배치의 두 실행은 같은 Native 시작을 공유했다.
N512의 앞 96건은 N96과 같은 요청, Seed 및 도착 시각을 사용했다.
공통 Prefix Hash는 `402f7318713ebb0fd791d1356339cb2ee22ec20249c67557fc92d4b27afdc46d`다.

| 배치 | N96 Final p95 | N512 Final p95 | N512 60초 완료 | N512 완료 Goodput | N512 지속 상태 |
|---|---:|---:|---:|---:|---|
| Agg DP2 | 39.441 s | 44.939 s | 512/512 | 1.5461답/s | STABLE_OBSERVED |
| PD/V | 32.313 s | 54.651 s | 500/512 | 1.4411답/s | UNSTABLE_OBSERVED |
| P/DV | 59.319 s | 252.159 s | 79/512 | 0.1509답/s | UNSTABLE_OBSERVED |
| PV/D | 29.910 s | 43.423 s | 512/512 | 1.5161답/s | CAPACITY_UNCERTAIN |

PD/V는 N96의 Final p95에서 Agg보다 18.07% 빨랐다.
N512에서는 PD/V의 Final p95가 Agg보다 21.61% 느렸다.
이 방향은 한 Native 시작 쌍에서 관측했다.
N512의 PD/V는 60초 완료 기준 90%를 넘었다.
그러나 세 도착 창에서 유효 완료는 312건, 도착은 362건이었다.
미완료 요청은 세 창의 경계에서 26 → 26 → 51 → 76건으로 바뀌었다.
Agg는 같은 창의 362건 도착 중 344건을 완료했다.
Agg의 경계 미완료는 29 → 32 → 42 → 47건이었다.
`STABLE_OBSERVED`는 등록한 유한 관측 기준의 판정이다.

PD/V의 Native 평균 G Queue는 1,224.73 ms였다.
같은 실행의 평균 V Queue는 8.58 ms였다.
두 역할의 Native Preemption은 0회였다.
이 Arm에서는 V 용량 부족만으로 순위 역전을 설명할 수 없다.
PV/D의 Final p95가 가장 짧았지만, N512 완료 Goodput은 Agg보다 낮았다.
PV/D의 지속 용량은 이 관측에서 미확정이다.

같은 N512 실행의 첫 96건과 마지막 96건도 비교했다.
각 구간에서 네 배치의 도착 Trace는 같다.
첫 구간과 마지막 구간의 문제 분포는 같다고 가정하지 않는다.

| 배치 | 첫 96건 Final p95 | 마지막 96건 Final p95 | 마지막 96건 60초 내 완료 |
|---|---:|---:|---:|
| Agg DP2 | 41.475 s | 41.891 s | 96/96 |
| PD/V | 32.850 s | 62.350 s | 88/96 |
| P/DV | 84.228 s | 249.218 s | 0/96 |
| PV/D | 31.403 s | 49.750 s | 96/96 |

PD/V와 Agg의 순위는 하나의 긴 실행 안에서도 바뀌었다.
따라서 N96과 N512의 별도 호출 차이만으로 이 역전을 설명할 수 없다.
이는 새 시작에서 반복한 결과가 아니다.

원본은 `m3_cal_sustained_2g/{agg2,gen_v,p_dv,pv_d}/beam4_1_{short,long}_reference.json.gz`다.
집계는 `review/phase_cal_m3_1829/{runs.json,queue_windows.csv}`다.
새 Optimizer의 예측 정확도는 이 보정 자료에서 판정하지 않는다.

## M1·4GPU의 높은 부하: 유한 SLO와 지속 상태의 차이

M1의 Beam4·검증 간격 1을 GPU 4–7에서 실행했다.
다섯 배치에 QPS 5.85, N512의 동일 Arrival Trace를 사용했다.
각 배치는 시작 한 번이고 측정 중 Shape JIT가 없었다.

| 배치 | 30초 내 유효 완료 | Final p95 | 30초 완료 Goodput | 내부 창 유효 완료/도착 | 지속 상태 |
|---|---:|---:|---:|---:|---|
| Agg DP4 | 449/512 | 39.325 s | 3.9547답/s | 295/340 | UNSTABLE_OBSERVED |
| 3PD/1V | 81/512 | 86.026 s | 0.4793답/s | 140/340 | UNSTABLE_OBSERVED |
| 2PD/2V | 511/512 | 23.618 s | 4.7059답/s | 311/340 | CAPACITY_UNCERTAIN |
| 1P/2D/1V | 73/512 | 86.962 s | 0.4306답/s | 141/340 | UNSTABLE_OBSERVED |
| 1P/1D/2V | 79/512 | 97.748 s | 0.4451답/s | 132/340 | UNSTABLE_OBSERVED |

2PD/2V의 Final p95는 Agg보다 39.94% 낮았다.
완료 Goodput은 19.00% 높았다.
이는 같은 예산에서 서로 다른 배치의 유한 온라인 성능이다.
이 조건에서 Agg는 30초 적격 기준을 충족하지 못했다.
2PD/2V는 30초 기준을 충족했다.
하지만 2PD/2V의 내부 창 미완료는 53 → 46 → 71 → 82건이었다.
QPS 5.85에서 지속 가능한 배치라고 결론 내리지 않는다.
Interactive 전체 통과는 2PD/2V에서 116/512, Agg에서 0/512였다.

1P/2D/1V의 Native 평균 V Queue는 5,871.55 ms였다.
1P/1D/2V의 평균 D Queue는 2,999.07 ms였다.
두 Full 배치의 Worker 수를 바꾸면 가장 긴 Queue의 단계가 바뀌었다.
3PD/1V의 평균 V Queue는 5,892.44 ms였다.
2PD/2V와는 G 및 V Replica 수가 모두 다르다.
이 비교만으로 V 복제의 독립 효과를 추정하지 않는다.

원본은 `m1_cal_pressure_4g`다.
집계는 `review/cal_pressure4_observer3_2017/runs.json`이다.
독립 Hold-out의 배치 선택 성능은 아직 측정하지 않았다.

## M1·4GPU QPS 5.00: 짧은 요청 집합이 장시간 실패를 숨김

같은 GPU 4–7에서 M1 Beam4·검증 간격 1을 비교했다.
짧은 N96은 긴 N1,024의 정확한 첫 96건이다.
도착, 문제 및 Search Seed를 포함한 Prefix Hash가 같다.
한 배치의 두 실행은 같은 Native 시작을 공유했다.

| 배치 | N96 Final p95 | N96 30초 완료 | N1,024 Final p95 | N1,024 30초 완료 | N1,024 관측 상태 |
|---|---:|---:|---:|---:|---|
| Agg DP4 | 22.377 s | 96/96 | 39.910 s | 860/1,024 | CAPACITY_UNCERTAIN |
| 3PD/1V | 28.753 s | 95/96 | 163.592 s | 74/1,024 | UNSTABLE_OBSERVED |
| 2PD/2V | 19.750 s | 96/96 | 22.750 s | 1,024/1,024 | STABLE_OBSERVED |

세 배치 모두 짧은 실행의 30초 기준을 통과했다.
긴 실행의 3PD/1V에서 평균 Native V Queue는 11,578.34 ms였다.
같은 배치의 짧은 실행에서는 1,065.51 ms였다.
긴 실행의 2PD/2V는 같은 내부 도착 702건 중 700건을 완료했다.
세 창의 미완료 경계는 45 → 42 → 70 → 47건이다.
도착 기간은 216.566초다.
관측한 유한 Trace 밖의 지속 가능성을 보장하지 않는다.

N1,024의 30초 완료 Goodput은 Agg 3.5991답/s와 2PD/2V 4.3625답/s였다.
2PD/2V의 Final p95는 Agg보다 43.00% 낮았다.
완료 Goodput은 21.21% 높았다.
Interactive 전체 통과는 Agg 1/1,024, 2PD/2V 279/1,024였다.
이 개선은 Interactive 적격 또는 통계적 품질 비열등성의 입증이 아니다.

세 배치는 각각 Native 시작 한 번이다.
최종 정책의 추천을 검증한 Held-out은 아니다.
이 표는 해당 장시간 Suite에서 먼저 완료한 세 배치의 비교다.
원본은 `m1_dev_horizon_4g`다.
집계는 `review/hybrid4_horizon_2105/runs.json`이다.

나머지 두 Full 배치를 추가한 뒤에도 2PD/2V만 N1,024의 30초 기준과 관측 안정 조건을 함께 통과했다.
1P/2D/1V와 1P/1D/2V의 30초 완료는 70/1,024건과 77/1,024건이다.
두 배치의 Final p95는 각각 162.582 s와 191.839 s다.
같은 배치들의 짧은 N96에서는 각각 94건이 통과했다.
별도 QPS 5.00·N512 BoN4에서는 3PD/1V가 가장 높은 30초 완료 Goodput 4.1838답/s를 보였다.
그 BoN4 결과에서 2PD/2V는 4.1563답/s, Agg는 4.1482답/s다.
BoN4와 장시간 Beam 결과는 같은 Search 또는 같은 Horizon의 인과 대조가 아니다.
전체 25개 Arm은 `review/m1_complete_horizon4_2147/runs.json`에 있다.

## NIXL 전송의 APC 대조

M1 Beam4·간격 1을 GPU 0–1에서 각 128건 실행했다.
각 배치와 QPS의 APC ON/OFF에는 같은 Arrival Trace를 사용했다.
Weight, 명시적 KV 용량, Sequence 제한 및 검색 예산을 유지했다.
Generator APC 플래그만 바꿨다.
P/DV는 ON부터 실행했다.
PV/D는 OFF부터 실행했다.
각 설정의 Native 시작은 한 번이다.

| 배치 | QPS | 전송 GB, ON → OFF | 전송 횟수, ON → OFF | Final p95, ON → OFF |
|---|---:|---:|---:|---:|
| P/DV | 2.25 | 93.447 → 206.297 | 4,906 → 4,931 | 59.924 → 70.589 s |
| P/DV | 3.50 | 93.655 → 202.805 | 4,917 → 4,885 | 72.869 → 84.561 s |
| PV/D | 2.25 | 93.541 → 205.410 | 4,911 → 4,921 | 26.754 → 44.827 s |
| PV/D | 3.50 | 93.409 → 205.938 | 4,904 → 4,909 | 43.136 → 59.966 s |

GB는 10억 Bytes다.
8개 Arm 모두 측정 중 Shape JIT가 없었다.
유효 검증은 PV/D·QPS 3.50·APC OFF의 127/128건을 제외하면 각 128/128건이다.
전송 횟수가 거의 같아도 OFF의 전송량은 ON의 약 2.17–2.21배였다.
APC ON의 네 Arm에서 P Producer Hit Fraction은 63.83–64.14%였다.
같은 APC ON 상태에서 QPS를 올려도 이 N128 대조의 전송량은 거의 변하지 않았다.
앞선 N512에서 관측한 전송량 증가를 QPS 하나로 설명할 수 없다.

QPS 3.50 P/DV의 평균 D Queue는 APC OFF에서 1,627.02 → 2,043.01 ms로 늘었다.
같은 배치의 V Queue는 132.64 → 69.80 ms로 줄었다.
PV/D의 평균 V Queue는 QPS 3.50에서 2,041.42 → 3,530.23 ms로 늘었다.
APC는 전송량과 실제 P 처리량을 함께 바꾼다.
이 대조로 전송 자체가 최종 지연에 준 독립 효과를 추정하지 않는다.
기본 Native 설정의 영향을 분리하는 통제다.
새 KV 최적화나 배치 선택기의 성능 이득은 아니다.

원본은 `m1_dev_cacheprobe_early_2g`다.
집계는 `review/m1_apc_intervention_2115/runs.json`이다.

## M1·3GPU: 안정성, Deadline 및 병목의 구분

GPU 0–2의 네 배치에서 M1 Beam4·검증 간격 1을 실행했다.
QPS 4.00의 N96과 N1,024는 동일한 첫 96개 요청을 사용했다.
짧은 실행의 네 배치 모두 30초 완료율 90%를 넘었다.
긴 실행에서는 어느 배치도 그 기준을 충족하지 못했다.

| 배치 | N96 Final p95 | N1,024 Final p95 | N1,024 30초 완료 | 관측 상태 |
|---|---:|---:|---:|---|
| Agg DP3 | 26.029 s | 47.437 s | 771/1,024 | STABLE_OBSERVED |
| 2PD/1V | 23.473 s | 120.989 s | 136/1,024 | UNSTABLE_OBSERVED |
| 1PD/2V | 28.061 s | 173.170 s | 98/1,024 | UNSTABLE_OBSERVED |
| Full PDV | 26.193 s | 134.121 s | 128/1,024 | UNSTABLE_OBSERVED |

Agg는 내부 도착 720건 중 690건을 완료했다.
2PD/1V는 456건을 완료했다.
2PD/1V의 평균 V Queue는 7,526.57 ms였다.
1PD/2V는 평균 Generator Queue가 8,627.53 ms였다.
Full PDV는 평균 D Queue가 2,869.62 ms였다.
모든 배치의 기록된 Preemption은 0회였다.
같은 부하라도 배치마다 가장 긴 Native Queue가 달랐다.

낮은 QPS 2.50·N512에서는 네 배치 모두 관측 안정 조건을 넘었다.
2PD/1V의 Final p95는 19.888 s였다.
같은 요청의 Agg는 27.450 s였다.
30초 완료 Goodput은 각각 2.2740답/s와 2.2057답/s였다.
이 대조는 배치별 Native 시작 한 번이다.
고부하에서 적격한 배치가 없었다고 낮은 부하의 이득까지 부정하지 않는다.

원본은 `m1_dev_horizon_3g_late`다.
집계는 `review/m1_complete_horizon3_2246/runs.json`이다.

## M1 2GPU 부하 경계의 중간 확인

GPU 0–1에서 같은 M1, Beam4 및 매 Step 검증을 사용했다.
Offered QPS 2.70과 3.10에서 N512의 Agg 및 PD/V를 비교했다.
두 부하에서 요청 ID 및 Prompt Hash의 순서가 일치했다.
도착 Seed도 913731로 같았다.
실제 도착률은 2.906 및 3.337 req/s였다.
각 부하에서 배치별 Native 시작은 하나였다.

| Offered QPS | 배치 | Final p95 (s) | 30초 검증 완료 | 내부 창 완료/도착 | 관측 상태 |
|---:|---|---:|---:|---:|---|
| 2.70 | Agg DP2 | 46.887 | 402/512 | 345/361 | `STABLE_OBSERVED` |
| 2.70 | PD/V | 31.932 | 474/512 | 345/361 | `STABLE_OBSERVED` |
| 3.10 | Agg DP2 | 61.173 | 181/512 | 284/361 | `UNSTABLE_OBSERVED` |
| 3.10 | PD/V | 50.580 | 242/512 | 280/361 | `UNSTABLE_OBSERVED` |

QPS 2.70에서 두 배치 모두 안정 관측이었다.
30초 적격 기준을 넘은 배치는 PD/V만이었다.
QPS 3.10에서는 두 배치 모두 30초 기준을 놓쳤다.
같은 QPS에서 PD/V의 전체 유효 검증은 511/512건이었다.
QPS 3.10에서 Native Preemption은 두 배치 모두 0건이었다.
평균 Generator Queue는 Agg 1,342.89 ms, PD/V 1,668.96 ms였다.
평균 V Queue는 각각 108.05 ms와 116.34 ms였다.
이 관측은 비교한 두 배치의 부하 경계를 좁힌다.
최대 지속 용량 또는 미실행 PV/D와 P/DV의 가능 여부를 확정하지 않는다.

21:49 중간 Bundle의 A4, A6, A14는 QPS 3.10에서 PD/V를 골랐다.
B6의 역사 Short 보정도 PD/V를 골랐다.
A8, A10 및 B7은 결정을 보류했다.
실행한 두 배치에는 적격 후보가 없었으므로 Regret은 정의하지 않는다.
이 비교는 새 용량 Feature가 B7보다 낫다는 근거가 아니다.

원본: `m1_cal_pressure_2g` 및 `m1_cal_q310_bridge_2g`.
집계: `review/m1_mid_pressure_2047` 및 `review/m1_q310_bridge_0000`.

## M3의 2GPU QPS 2.10 압력 대조

GPU 2–3에서 Qwen3-14B와 7B PRM을 사용했다.
네 배치는 같은 Beam4 및 매 Step 검증의 N512 Trace를 사용했다.
Offered QPS는 2.10, 실제 도착률은 2.168 req/s였다.
각 배치를 한 번 시작했다.
모든 Arm이 Warm-up 및 측정 중 JIT 검사를 통과했다.

| 배치 | Final p95 (s) | 전체 검증 완료 | 60초 검증 완료 | 60초 GP (답/s) | 내부 창 완료/도착 | 관측 상태 |
|---|---:|---:|---:|---:|---:|---|
| Agg DP2 | 64.805 | 512/512 | 476/512 | 1.6678 | 316/342 | `CAPACITY_UNCERTAIN` |
| PD/V | 120.053 | 512/512 | 166/512 | 0.4925 | 227/342 | `UNSTABLE_OBSERVED` |
| PV/D | 98.210 | 506/512 | 234/512 | 0.7306 | 251/342 | `UNSTABLE_OBSERVED` |
| P/DV | 293.806 | 442/512 | 37/512 | 0.0724 | 111/342 | `UNSTABLE_OBSERVED` |

Agg만 60초 적격 기준을 통과했다.
Agg의 관측 안정성은 확인하지 못했다.
PD/V의 평균 Generator Queue는 5,298.26 ms였다.
같은 배치의 V Queue는 8.06 ms였다.
P/DV의 P와 D Queue는 각각 3,467.01 및 8,304.88 ms였다.
네 배치의 Native Preemption은 0건이었다.
P/DV의 p95는 완료 요청만 반영한다.
이 Arm의 미완료 요청은 Offered 분모와 Goodput에 남겼다.

21:49 중간 Bundle의 A0, A4, A6 및 A14는 Agg를 선택했다.
A8, A10, A12 및 B7은 보류했다.
B6의 역사 Short 보정은 부적격 PD/V를 선택했다.
A6과 A14는 이 셀에서 A0보다 나은 선택을 하지 않았다.
M1 QPS 3.10의 대조에서는 반대로 B7의 보류가 맞았다.
이 두 대조로 단일 선택기의 우위를 판정하지 않는다.

원본: `m3_cal_pressure_2g`.
집계 및 개발 예측: `review/m3_pressure_2g_0027`.

## M1 3GPU QPS 4.65의 과부하 보정

GPU 0–2에서 M1의 매 Step Beam4를 실행했다.
네 배치는 같은 N512 Trace를 사용했다.
Offered QPS는 4.65, 실제 도착률은 4.928 req/s였다.
각 배치의 Native 시작은 하나다.

| 배치 | Final p95 (s) | 전체 검증 | 30초 검증 완료 | 내부 창 완료/도착 | 증거 범위 |
|---|---:|---:|---:|---:|---|
| Agg DP3 | 53.134 | 511/512 | 278/512 | 271/375 | 적격 계측 |
| 2PD/1V | 77.289 | 510/512 | 115/512 | 170/375 | 적격 계측 |
| 1PD/2V | 102.226 | 508/512 | 85/512 | 134/375 | 적격 계측 |
| 1P/1D/1V | 88.062 | 494/512 | 90/512 | 161/375 | `DIAGNOSTIC`: 측정 중 JIT |

계측에 통과한 세 배치는 모두 `UNSTABLE_OBSERVED`였다.
이 세 배치에는 30초 적격 배치가 없다.
Full PDV의 기록은 장시간 보정 Feature에 넣지 않는다.
2PD/1V의 평균 V Queue는 4,840.49 ms였다.
같은 배치의 평균 Generator Queue는 0.79 ms였다.
1PD/2V의 평균 Generator Queue는 5,208.07 ms였다.
같은 배치의 평균 V Queue는 2.10 ms였다.
N512의 Final p95는 완료한 요청만 반영한다.
이 관측은 같은 부하에서도 Worker 배치에 따라 대기 위치가 바뀜을 보인다.
물리 GPU 시간이나 최대 용량을 확정하지 않는다.

원본: `m1_cal_pressure_3g`.
집계: `review/m1_pressure_3g_0103/runs.json`.

## 6GPU의 같은 부하 대조

GPU 0–5에서 M1의 매 Step Beam4를 실행했다.
Offered QPS 5.75와 실제 도착률 6.171 req/s를 기록했다.
여섯 배치는 같은 N512 Trace를 사용했다.
장시간 Arm은 모두 Warm-up과 Shape JIT 검사에 통과했다.
각 배치의 Native 시작은 하나다.

| 배치 | Final p95 (s) | 30초 검증 완료 | 30초 GP (답/s) | 내부 창 완료/도착 | 기존 Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg DP6 | 30.003 | 486/512 | 4.8402 | 347/363 | 1/512 |
| 4PD/2V | 21.226 | 512/512 | 5.2054 | 356/363 | 18/512 |
| 3PD/3V | 20.114 | 512/512 | 5.2322 | 360/363 | 19/512 |
| 1P/3D/2V | 21.430 | 512/512 | 5.1177 | 356/363 | 176/512 |
| 2P/2D/2V | 24.898 | 511/512 | 5.0526 | 343/363 | 80/512 |
| 2PV/4D | 56.754 | 136/512 | 1.0373 | 192/363 | 152/512 |

3PD/3V의 Final p95는 Agg보다 32.96% 짧았다.
30초 완료 Goodput은 8.10% 높았다.
두 배치의 정답 수는 각각 418/512 및 416/512였다.
원시 정답 수만으로 비열등성을 판정하지 않는다.

도착 기간은 82.804초였다.
세 내부 창은 각각 19.321초였다.
창당 20초 기준을 넘지 않아 모든 배치는 `CAPACITY_UNCERTAIN`이다.
2PV/4D의 평균 Native V Queue는 3,290.53 ms였다.
같은 배치의 평균 D Queue는 12.99 ms였다.
가장 높은 절대 Decode 통과율도 176/512였다.
따라서 Reasoning의 30초 결과를 Interactive 자격이나 지속 용량으로 해석하지 않는다.
QPS 5.75의 짧은 Agg 및 2PV/4D Arm은 측정 중 JIT 때문에 `DIAGNOSTIC`이다.

원본은 `m1_cal_scale_6g`다.
집계는 `review/m1_scale6_0144/runs.json`이다.

## M1 2GPU: 독립 N512 과부하

QPS 3.20의 최종 홀드아웃은 512건 및 Realized QPS 3.334였다.
내부 세 창에서 132, 114, 128건이 도착했다.
Agg 완료는 91, 105, 99건이었다.
PD/V 완료는 89, 102, 88건이었다.
일정이 끝날 때까지 기다리면 두 배치는 512건 및 510건을 검증했다.
그러나 두 배치의 30초 성공은 각각 261건 및 269건이었다.
다른 PV/D와 P/DV까지 네 Arm 모두 관측 불안정이었다.

PD/V의 전체 Native 평균 G Queue는 1,609.04 ms였다.
V Queue는 46.62 ms였다.
동일 관측 부하의 PV/D에서 측정한 V Queue는 6,058.44 ms였다.
이 값들은 Host에서 관측한 지연 위치다.
물리 GPU 서비스 수요를 뜻하지 않는다.

N64의 PD/V Replay 실측은 64/64건을 30초 안에 완료했다.
그 결과로 N512를 적격이라 단정할 수 없다.
Core의 B7과 보조 가드는 이 셀에서 둘 다 추천을 보류했다.
별도 가드의 추가 선택 이득은 없었다.
원본: `m1_final_sustain_2g_r1`.
집계: `review/auto_m1_sustain_2g`.

## M3 2GPU: 14B Generator의 독립 과부하

QPS 2.60의 N512에서 실제 도착률은 2.771 req/s였다.
적격 계측 세 배치 모두 내부 관측에서 불안정했다.
Agg가 60초 완료 144/512건으로 가장 높았다.
이는 90% 기준보다 낮다.
Agg는 최종적으로 511/512건을 검증했다.
이 수치는 지속 Serving 용량이 아니다.
PD/V의 평균 Native G Queue는 10,487.82 ms였다.
V Queue는 4.09 ms였다.
이 부하에서 전용 V를 두어도 G의 밀림을 해결하지 못했다.
Native Host Queue의 위치를 측정했다.
물리 Kernel 시간으로 해석하지 않는다.

N64 Replay 및 N512를 같은 Offered QPS로 실행했다.
Realized QPS는 각각 2.037 및 2.771이었다.
따라서 높은 실현 도착률과 긴 Horizon이 함께 바뀌었다.
Core의 B7과 가드는 둘 다 보류했다.
소규모 Replay를 사용한 두 선택기는 Agg에서 부적격 선택을 기록했다.

원본: `m3_final_sustain_2g_r1`.
집계: `review/auto_m3_sustain_2g`.

## 같은 요청 Trace의 6GPU 유한 비교

M1, Beam 4 및 검증 간격 1을 고정했다.
Offered QPS 3.20의 동일 N128 Trace를 2, 3 및 6GPU에서 실행했다.
Realized QPS는 3.265였다.
아래 세 6GPU Arm은 GPU 0–5의 물리 집합을 공유한다.
모두 Warm 및 JIT 기준을 통과했다.
다른 GPU에서는 M4가 병렬 실행됐다.

| 6GPU 배치 | Final p95 (s) | 30초 완료 | 30초 완료 Goodput (답/s) | 30초 정답 Goodput (답/s) | GPU-s / 유효 완료 |
|---|---:|---:|---:|---:|---:|
| Agg DP6 | 21.835 | 128/128 | 2.3330 | 1.6769 | 2.572 |
| 4PD/2V | 17.579 | 128/128 | 2.3931 | 1.7574 | 2.507 |
| 2P/2D/2V | 19.688 | 128/128 | 2.3395 | 1.6632 | 2.565 |

4PD/2V의 p95는 같은 예산의 Agg보다 19.49% 짧았다.
같은 예산의 Full PDV보다 10.71% 짧았다.
Agg 대비 완료 Goodput 차이는 +2.57%였다.
각 배치 한 시작이다.
30초 Rule을 만족하더라도 내부 도착은 38.903초에 불과하다.
세 배치 모두 지속 용량은 `CAPACITY_UNCERTAIN`이다.
Interactive Decode 최고 통과는 Full PDV의 67/128건이었다.

같은 Trace의 3GPU 2PD/1V는 p95 21.629초, 30초 완료 Goodput 2.1827답/s를 기록했다.
GPU-s/유효 완료는 1.374였다.
6GPU 4PD/2V는 이 비교에서 지연이 더 낮지만 GPU-s 비용은 더 컸다.
다른 GPU 예산의 차이를 같은 예산의 Placement 효과로 쓰지 않는다.
4GPU 및 8GPU의 같은 Trace 결과는 당시 아직 수집하지 않았다.

원본: `m1_dev_scale_matched_6g`.
집계: `review/scale_match_through6_0434`.

## 6GPU N1,024: 관측 안정성과 실제 배치 차이

같은 H100 0–5에서 M1 Beam 4, 간격 1을 측정했다.
Offered QPS는 5.65, Realized QPS는 5.790이었다.
실제 도착 구간은 176.696초였다.
네 배치 모두 Warm 및 JIT Gate를 통과했다.
네 배치 모두 `STABLE_OBSERVED`였다.
이는 같은 1,024건과 내부 관측 창의 판정이다.
최대 지속 용량을 보장하지 않는다.

| 6GPU 배치 | Final p95 (s) | 30초 완료 | 완료 Goodput (답/s) | 정답 Goodput (답/s) | GPU-s / 정답 |
|---|---:|---:|---:|---:|---:|
| Agg DP6 | 28.620 | 991/1,024 | 5.1021 | 4.2166 | 1.421 |
| 4PD/2V | 19.164 | 1,024/1,024 | 5.3595 | 4.2657 | 1.407 |
| 3PD/3V | 20.073 | 1,024/1,024 | 5.3563 | 4.3206 | 1.389 |
| 2P/2D/2V | 23.431 | 1,023/1,024 | 5.2934 | 4.2585 | 1.409 |

표의 Goodput은 30초 기준이다.
4PD/2V의 p95는 Agg보다 33.04% 낮았다.
완료 Goodput은 5.05% 높았다.
정답 Goodput 최고 배치는 3PD/3V였다.
두 Hybrid의 완료 Goodput 차이는 0.06%였다.
독립 반복 없이 순위 차이를 강하게 해석하지 않는다.

내부 창에 257, 233, 227건이 도착했다.
4PD/2V의 해당 완료는 238, 247, 238건이었다.
그 배치의 Native V 평균 Queue는 43.64 ms였다.
절대 Interactive Decode 통과는 412/1,024건이었다.
가장 높은 배치의 이 값도 95%보다 낮았다.

앞의 QPS 5.75·N512과는 실현 도착률과 Horizon이 모두 다르다.
이 차이를 V Replica 최적 수를 바꾼 단일 원인으로 해석하지 않는다.
두 실험 모두 보정이고 최종 Held-out과 별개다.
원본: `m1_cal_pressure_6g`.
집계: `review/auto_pressure6`.

## 8GPU 같은 Trace: 비용과 지연의 분리

8GPU의 세 배치는 2/3/6GPU 대조와 같은 M1 N128을 사용했다.
같은 Realized QPS 3.265에서 실행했다.
세 배치 모두 Warm과 JIT Gate를 통과했다.
세 배치 모두 30초에 128/128건을 완료했다.
이 N128 부하의 지속 용량은 모두 불확실하다.

| 8GPU 배치 | Final p95 (s) | 30초 완료 Goodput (답/s) | 30초 정답 Goodput (답/s) | GPU-s / 유효 완료 | Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg DP8 | 20.902 | 2.3693 | 1.7770 | 3.377 | 16/128 |
| 5PD/3V | 17.273 | 2.4371 | 1.7898 | 3.283 | 78/128 |
| 2P/4D/2V | 17.857 | 2.3722 | 1.7792 | 3.372 | 116/128 |

5PD/3V의 p95는 같은 예산의 Agg보다 17.36% 낮았다.
완료 Goodput은 2.86% 높았다.
같은 예산의 Full PDV 대비 p95 차이는 3.27%였다.
Full PDV가 더 많은 내부 Decode 요청을 보호했다.
그러나 116/128건은 95% 기준을 충족하지 못한다.

이 요청 Trace에서 6GPU 4PD/2V의 p95는 17.579초였다.
8GPU 5PD/3V와 비교하면 약 1.74% 차이다.
GPU-s/유효 완료는 2.507에서 3.283으로 증가했다.
이 비교의 부하는 같은 3.265 req/s다.
높은 부하에서의 8GPU Serving Scaling을 이 결과로 대신하지 않는다.

원본: `m1_dev_scale_matched_8g`.
집계: `review/auto_same_trace_scaling`.

### 2/3/4/6/8GPU 전체의 같은 Trace 집계

4GPU의 동일 Trace도 실제로 완료했다.
4GPU의 물리 집합은 GPU 4–7이다.
세 Arm이 Warm과 JIT 검사에 통과했다.
같은 예산의 2PD/2V는 Agg 대비 p95가 24.07% 낮았다.
30초 완료 Goodput은 7.24% 높았다.
4GPU Full의 p95는 24.624초, 30초 완료는 127/128건이었다.

| GPU 수 | 측정한 최선의 30초 완료 Goodput 배치 | Final p95 (s) | 30초 완료 | 완료 Goodput (답/s) | GPU-s / 유효 완료 |
|---:|---|---:|---:|---:|---:|
| 2 | PD/V | 27.311 | 126/128 | 1.9830 | 0.993 |
| 3 | 2PD/1V | 21.629 | 128/128 | 2.1827 | 1.374 |
| 4 | 2PD/2V | 18.833 | 128/128 | 2.3785 | 1.682 |
| 6 | 4PD/2V | 17.579 | 128/128 | 2.3931 | 2.507 |
| 8 | 5PD/3V | 17.273 | 128/128 | 2.4371 | 3.283 |

모든 행에 같은 128건, 동일 도착 Hash 및 3.265 req/s의 실제 도착률을 사용했다.
총 14개 실측 Arm 중 이 표가 나타내는 다섯 행은 예산별 관측 최고다.
각 배치에 독립 시작은 한 번이다.
GPU 집합 및 동시 부하는 예산마다 다르다.
예산이 큰 배치가 선택한 사용자 서비스 지연과 예약 비용의 대조다.
모든 행의 상태는 `CAPACITY_UNCERTAIN`이다.
4→6GPU에서 완료 Goodput은 0.61% 늘었다.
서로 다른 최대 용량을 비교한 것이 아니다.
집계: `review/all_same_trace_0549/runs.json`.

## 8GPU N1,024: 2V와 3V의 부하 경계

GPU 0–7에서 M1 Beam 4, 검증 간격 1을 실행했다.
Offered QPS는 6.75였다.
네 배치가 같은 1,024건과 같은 도착 Trace를 사용했다.
실제 도착률은 7.112 req/s였다.
도착 구간은 143.839초였다.
배치마다 Native 시작 한 번을 사용했다.
네 배치가 Warm 및 JIT 기준을 통과했다.

| 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) | 30초 정답 Goodput (답/s) | 내부 완료/도착 | 관측 상태 |
|---|---:|---:|---:|---:|---:|---|
| Agg DP8 | 27.482 | 1,000/1,024 | 6.1405 | 5.1273 | 704/702 | STABLE_OBSERVED |
| 5PD/3V | 19.262 | 1,024/1,024 | 6.3956 | 5.1527 | 703/702 | STABLE_OBSERVED |
| 6PD/2V | 33.655 | 914/1,024 | 5.2648 | 4.5678 | 625/702 | CAPACITY_UNCERTAIN |
| 2P/4D/2V | 33.828 | 918/1,024 | 5.2814 | 4.4932 | 625/702 | UNSTABLE_OBSERVED |

5PD/3V의 Final p95는 Agg보다 29.91% 낮았다.
완료 Goodput은 4.15% 높았다.
정답 Goodput 차이는 +0.49%였다.
원시 정답은 Agg 838/1,024 및 5PD/3V 825/1,024였다.
고유 문제 96개로 반복을 묶은 5PD/3V의 정답 차이는 −1.30%p였다.
95% Bootstrap CI는 [−3.14, +0.28]%p였다.
−3%p 비열등성 기준을 충족하지 못했다.
같은 대조에서 제공 요청당 생성 Token 비율은 1.0025, 후보 점수화 비율은 1.0006이었다.
한 Native 시작씩의 대조다.
가장 많은 Interactive Decode 통과는 Full의 191/1,024건이었다.
95% 기준을 충족한 배치는 없었다.

5PD/3V의 Native 평균 V Queue는 18.83 ms였다.
6PD/2V에서는 1,257.43 ms였다.
5PD/3V의 내부 창 경계의 미완료 V Group은 5 → 15 → 4 → 7개였다.
6PD/2V에서는 40 → 51 → 101 → 120개였다.
두 배치의 제공 요청당 평균 후보 수는 54.74개와 54.75개였다.
기록된 Native Preemption은 두 배치 모두 0회였다.
배치가 바뀌면 V Replica뿐 아니라 G Replica도 바뀐다.
따라서 같은 시작에 상주 수를 고정한 활성 V 대조와 분리해 해석한다.
이 수치는 V의 물리 GPU 서비스 수요나 해당 배치의 최대 용량이 아니다.

출처: `m1_cal_pressure_8g` 및 `review/auto_pressure8/{runs.json,queue_windows.csv}`.
Paired 품질 및 작업량: `review/auto_pressure8/zero_budget_quality_audit.json`.
이 셀은 이후 Broad의 보정에 사용한다.
Broad의 독립 Held-out에 포함하지 않는다.

## 동일 장시간 Trace의 관측 창 민감도

이 절은 `DIAGNOSTIC`이다.
실제 요청 도착과 완료는 바꾸지 않았다.
내부 관측의 시작 비율을 0.15, 0.20, 0.25로 바꿨다.
끝 비율은 0.85, 0.90, 0.95로 바꿨다.
각 조합을 같은 길이의 세 창으로 나눴다.
등록한 0.20–0.90의 원래 판정부터 일치하는지 검사했다.
나머지 창도 같은 최소 관측 시간과 요청 수 및 안정성 기준을 적용했다.
아홉 조합은 같은 Trace를 재사용한다.
독립 실행 아홉 회가 아니다.

| 부하 | 배치 | 안정 | 불안정 | 불확실 |
|---|---|---:|---:|---:|
| 6GPU, QPS 5.65 | Agg, 4PD/2V, 3PD/3V, Full 각각 | 9/9 | 0/9 | 0/9 |
| 8GPU, QPS 6.75 | Agg DP8 | 6/9 | 0/9 | 3/9 |
| 8GPU, QPS 6.75 | 5PD/3V | 6/9 | 0/9 | 3/9 |
| 8GPU, QPS 6.75 | 6PD/2V | 0/9 | 5/9 | 4/9 |
| 8GPU, QPS 6.75 | 2P/4D/2V | 0/9 | 6/9 | 3/9 |
| 4GPU, QPS 5.00, N1,024 | Agg DP4 | 3/9 | 0/9 | 6/9 |
| 4GPU, QPS 5.00, N1,024 | 2PD/2V | 9/9 | 0/9 | 0/9 |
| 4GPU, QPS 5.00, N1,024 | 3PD/1V | 0/9 | 9/9 | 0/9 |

8GPU의 두 적격 배치는 등록 창에서 안정 관측이었다.
두 배치 모두 대체 창 일부에서 불확실했다.
6GPU의 해당 부하와 4GPU 2PD/2V 보정은 이 경계 변경에 덜 민감했다.
정확한 최대 용량이나 그 신뢰구간은 아니다.
낮은 부하의 안정 관측을 높은 부하의 안정으로 외삽하지 않는다.
공식 판정 및 Regret은 변경하지 않았다.
출처: `review/window_sensitivity_0550/{window_sensitivity.json,window_sensitivity.csv}`.

별도로 독립 Core 3GPU 및 4GPU의 N1,024 실행을 같은 방식으로 검사했다.
두 셀의 14개 배치 Arm 각각에서 9/9개 관측 창 조합의 상태가 원래 판정과 같았다.
3GPU Agg만 `STABLE_OBSERVED`였다.
4GPU의 Agg, 2PD/2V 및 PV/PV/D/D가 `STABLE_OBSERVED`였다.
각 배치가 실제로 아홉 번 실행됐다는 뜻은 아니다.
각 배치의 단일 관측에서 창 경계에 대한 민감도를 확인했다.
출처: `review/core34_window_sensitivity_0711`.

독립 Broad 6GPU의 N512에서는 가장 짧은 관측 창 한 조합이 20초 기준보다 짧았다.
남은 여덟 조합 모두에서 3PD/3V와 4PD/2V는 안정 관측이었다.
두 Full 배치에도 같은 결과가 나왔다.
Agg는 여덟 조합 중 일곱에서 안정 관측, 하나에서 불확실이었다.
2PV/4D는 자격을 갖춘 여덟 창 모두에서 불안정했다.

독립 Broad 8GPU N1,024의 Realized QPS는 5.9461이었다.
여섯 배치의 요청 흐름은 각각 9/9개 조합에서 안정 관측을 유지했다.
측정 중 JIT가 없는 Arm은 5PD/3V 하나였다.
창의 결과는 JIT가 발생한 배치의 적격 판정을 복구하지 않는다.
큰 QPS의 보정과 동일한 용량 경계로 간주하지 않는다.
출처: `review/final_broad/window_sensitivity`.
