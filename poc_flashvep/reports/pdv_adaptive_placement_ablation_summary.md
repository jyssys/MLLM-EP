# PDV Method II: Ablation 및 Verifier 일반화

## 비교할 효과

Joint Demand만 적용한 예측과 Replay를 포함한 선택을 분리한다.
이전 A1과 새 D4를 비교할 때는 같은 관측 규칙 및 GPU 예산을 사용한다.
일반 마감 관측, 사용자 Queue, 사용자 Queue와 V, Burst 추가를 차례로 비교한다.
모든 Profile에서 미래 답변, 점수와 장기 Queue는 입력으로 사용하지 않는다.
이 문서에서 개발 및 Final 표를 합치지 않는다.

## 새로운 Mixed 개발 대조

M1에서 25% BoN과 75% Beam을 사용했다.
계획 부하는 3.85 req/s이며 N512 도착선을 공유했다.
네 배치가 Warm-up과 JIT Gate를 통과했다.

| 3GPU 배치 | Final p95 | 30초 완료 | 전체 검증 완료 | 관측된 안정성 |
|---|---:|---:|---:|---|
| Agg DP3 | 26.419 s | 501/512 | 512/512 | CAPACITY_UNCERTAIN |
| 2PD/1V | 19.879 s | 512/512 | 512/512 | CAPACITY_UNCERTAIN |
| 1PD/2V | 60.591 s | 214/512 | 511/512 | UNSTABLE_OBSERVED |
| Full 1P/1D/1V | 45.800 s | 283/512 | 512/512 | UNSTABLE_OBSERVED |

같은 GPU 수에서 V Replica를 늘리고 PD Replica를 줄인 배치는 적격을 유지하지 못했다.
또한 이번 N512에서 2PD/1V의 Deadline 이득은 확인했지만, 지속 가능한 최대 QPS는 확인하지 않았다.

## M2의 Generative Verifier

Qwen3-8B와 ThinkPRM-14B를 사용했다.
TTS는 BoN2였다. QPS 0.30의 64개 개발 요청을 두 H100에서 비교했다.
두 배치는 같은 문제, Search, Critique 한도와 Verdict 설정을 사용했다.
둘 다 Warm-up 및 측정 JIT 검사를 통과했다.

| 2GPU 배치 | Final p95 | 180초 완료 | 정답 | Critique tokens/request | V Host 지연 비중 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 110.100 s | 64/64 | 53/64 | 2,764.56 | 78.89% |
| PD/V | 58.473 s | 64/64 | 54/64 | 2,597.75 | 82.74% |

PD/V의 Final p95는 46.89% 낮았다.
같은 64개 고유 문제의 정확도 차이는 +1.56%p [−4.69, +7.81]%p다.
사전 −3%p 비열등성은 입증하지 못했다.
이는 배치 효과의 개발 증거다. 새 선택기의 성능 또는 품질 보존의 확정 결과는 아니다.

독립 DAG 회계에서 평균 노출 V 시간은 40.743 s에서 21.688 s로 줄었다.
PD 평균은 10.886 s에서 4.512 s로 더 큰 비율로 줄었다.
따라서 V의 비중은 오히려 증가했다.
Critique 평균 노출 시간은 40.391 s와 21.465 s였다.
Verdict 시간은 0.351 s와 0.224 s였다.
이 수치는 Host Critical Path다. 물리 GPU 실행 비중이 아니다.
같은 정책에서도 실제 Critique 토큰 수가 달랐다.
차이의 전체 원인을 순수 GPU 간섭으로 해석하지 않는다.

고정 D4 Forecast는 두 배치를 모두 부적격으로 예측했다.
이 N64에서는 둘 다 180초 완료율 90%를 충족했다.
짧은 완료와 지속 부하의 적격은 다르다.
별도의 긴 M2 도착선을 등록한 이유다.

출처는 `review/dev_3g_mixed_p1/runs.json`, `review/m2_generative_transfer/runs.json`,
`review/m2_transfer_host_path_audit.json`, `review/m2_generative_transfer_forecast.json`이다.

## M4의 첫 Native 실행 제약

Qwen3-14B와 ThinkPRM-14B의 기존 배치 Preset을 사용했다.
QPS 0.24의 BoN2에서 PD/V는 64/64개의 검증을 180초 이내 마쳤다.
Final p95는 74.991초였다. 정확도는 54/64였다.
Agg는 실행을 시작하지 못했다.
V Worker 시작 시 GPU의 Free Memory는 40.73 GiB였다.
기존 0.52 한도가 요구한 시작 여유는 41.18 GiB였다.
따라서 이 Scope에서 Agg와 PD/V의 성능 비교는 없다.

이 오류는 모델 가중치의 구조적 `MEMORY_INFEASIBLE` 판정이 아니다.
이전 Campaign의 0.47 V 메모리 설정으로 재등록했다.
두 배치 모두 같은 0.47 설정과 기존 명시적 KV를 사용한다.
검증된 TP Launcher에서 TP1 Backend를 사용한다.
첫 Launcher와 flag 경로가 맞지 않는 대기는 GPU 예약 전에 취소했다.
시도 및 실패는 해당 Scope의 장부에 유지한다.
## 추가 대조: M2 생성형 V의 장기 부하

Qwen3-8B와 ThinkPRM-14B를 사용했다.
GPU 4–5, BoN2, 일정 0.30 req/s, 512건을 유지했다.
고유 문제는 128개다.
한 Cold 시작에서 각 배치를 기동했다.
두 배치 모두 Warm-up 및 측정 JIT Gate를 통과했다.

| 배치 | 유효 검증 / 512 | 60초 완료 | 180초 완료 | Final p95 | 정답 / 512 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 510 | 357 | 510 | 137.346초 | 432 |
| PD/V | 512 | 469 | 512 | 66.634초 | 435 |

PD/V의 p95는 51.48% 낮았다.
사전 180초 기준의 정답 Verified Goodput은 1.08% 높았다.
60초 민감도에서는 27.76% 높았다.
두 비율은 Drain 포함 등록 분모를 사용했다.
두 배치 모두 관측 창에서는 안정적이었다.
더 높은 QPS의 지속 가능 용량을 측정한 것은 아니다.

고유 문제 단위 정확도 차이는 +0.59%p [95% CI −1.17, +2.34]%p였다.
이 시작에서 사전 −3%p 비열등성을 충족했다.
V Critique는 요청당 2,714.11 및 2,722.68토큰이었다.
Generator 토큰 및 V 후보 수도 각 0.4% 이내였다.
검증을 줄여 얻은 배치 차이가 아니다.

완료 요청의 노출 Host V는 평균 44.228초에서 23.048초로 줄었다.
V의 비율은 오히려 80.52%에서 84.19%로 늘었다.
PD 경로가 더 큰 비율로 줄었기 때문이다.
이 비율은 물리 GPU 수요가 아니다.
같은 모델의 독립적인 N64 개발에서도 지연 차이의 방향은 같았다.

N64의 기존 D4는 두 배치의 Capacity를 각각 0.2013 및 0.1007 req/s로 추정했다.
0.30 req/s를 두 배치 모두 부적격으로 보았다.
이 추정은 N512의 실제 관측 안정성을 설명하지 못한다.
N64 예측과 N512 측정의 지평은 다르다.
이 비교는 정밀 용량을 새로 피팅한 결과가 아니다.
이는 `MEASURED_NATIVE_DEVELOPMENT_TRANSFER`다. 새로운 Optimizer의 독립 우위를 입증하지 않는다.

D4가 사용한 Native 단독 Profile의 최대 제출 폭은 4였다.
Critique Decode의 실측 Client 처리율은 332.92 tokens/s였다.
N512의 단일 전용 V는 같은 실행의 내부 세 창에서 860.35, 806.00, 786.98 Critique tokens/s를 완료했다.
이 값은 해당 부하의 관측 처리율이다. 최대 처리 용량 또는 물리 Kernel 처리율이 아니다.
전용 V에서 Native Iteration Token 수의 76.19%는 8개 초과 16개 이하였다.
이 카운터는 Prefill 및 Decode Token을 포함한다.
동시 Sequence 수의 직접 계측은 아니다.
따라서 폭 4 단독 Probe의 처리율을 실제 배치의 상한처럼 적용하기 어렵다.
수요 예측 오차만으로 두 배치의 False-infeasible을 설명할 수는 없다.

원본 Index는 `review/m2_sustained_index/runs.json`이다.
SHA-256은 `36e1cab3beca142411f11d042d6d93df9841891f057d1800d9a5880591f87c3a`다.

## M4 retune: 실제 두 배치 실행

Qwen3-14B와 ThinkPRM-14B에서 두 배치의 V 메모리 설정을 모두 0.47로 고정했다.
GPU 0–1, 0.24 req/s, BoN2, 64개를 사용했다.
별도 고정 설정에서 Warm-up 32개를 실제로 실행했다.
두 배치는 Warm-up 및 측정 JIT Gate를 통과했다.
이 결과는 앞선 0.52 Startup 실패를 구조의 영구적 메모리 불가능으로 보지 않을 근거다.

Agg와 PD/V 각각 64/64개가 180초 내 유효 검증을 완료했다.
Final p95는 147.145초와 68.417초였다.
정답 수는 54개와 51개였다.
paired 정확도 차이는 −4.69%p [95% CI −12.50, +1.56]%p다.
비열등성을 확인하지 못했다.
평균 V Critique도 요청당 2,990.33 → 2,700.19토큰으로 달랐다.
동일 예산을 사용했지만 실제 작업량까지 같지는 않았다.
64개 단일 시작이 증명하는 범위는 실행 가능성과 진단용 지연 차이다.
M4의 품질 보존 및 장기 용량은 판정하지 않는다.

## M5: Native TP 및 복제 대조

Qwen3-14B와 Llemma Reward-34B를 GPU 0–3에 배치했다.
비교마다 같은 Beam2, 간격 1, 128건과 실제 GPU 수를 사용했다.
TP와 모델 복제 방식은 바뀐다.
동일한 Native Scheduler 용량의 인과 대조는 아니다.

1.60 req/s에서 적격 2PD/2V TP1과 2PD/1V TP2의 p95는 23.636초와 24.774초였다.
두 배치 모두 128/128개가 60초 내 완료됐다.
같은 부하의 Agg TP2는 측정 중 JIT로 결격이다.
3.20 req/s에서 Agg TP2는 Warm/JIT 자격을 얻었으나 18/128개만 60초 내 완료했다.
같은 부하의 두 Hybrid는 각각 128/128개가 60초 내 완료했지만 측정 중 JIT로 결격이다.
따라서 3.20 req/s에서 자격을 갖춘 동일 부하의 속도 비교를 하지 못했다.
N128의 어느 Arm도 안정 용량을 확정하지 않는다.

여섯 Arm 모두 실제 Native 결과가 있다.
각 결과는 `review/m5_tp_transfer_index/runs.json`에 있다.
이 대조의 결격을 빼고 새로운 Optimizer의 일반화 이득으로 세지 않는다.
