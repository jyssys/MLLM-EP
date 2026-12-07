# 독립 Native Online 검증

## Core의 보정과 부하 경계

보정 모델과 검증 요청 집합을 분리했다.
Core Bundle의 SHA-256은 `2f93fe6aaf1e334d0d82956009b52447522432d3b5a1ee571e933f323aac8e49`다.
개발에서 고른 A계열은 단계 비용 A0다.
개발 결과에서 새 비용 모델이 기존 B7을 이겼다는 증거는 없었다.
B7 용량 가드는 별도 보조 후보다.

같은 셀에서 모델, Search, 검증 정책, Budget, 물리 GPU와 Offered Trace를 맞춘다.
배치별 Native Server를 독립적으로 시작한다.
단계 비용만의 선택, 실제 Short Replay를 반영한 선택, B6 및 B7을 구분한다.
실측한 적격 후보 안에서만 Restricted Empirical Best를 정한다.
오답과 미완료 요청도 평가 분모에 포함한다.
Reasoning과 Interactive는 별도 프로필이다.

## 첫 두 Beam 셀의 사전 Native Replay

M1과 M3의 2GPU Beam4·간격 1부터 시작했다.
M1은 GPU 0–1과 Offered QPS 2.00을 사용했다.
M3은 GPU 2–3과 Offered QPS 2.20을 사용했다.
각 셀의 실제 Short Replay는 별도 `cap_replay` 요청 64개를 사용했다.
최종 응답과 답을 보지 않고 Replay Arm을 등록했다.
A0 및 B6은 각자 최대 3개의 후보를 썼다.
두 목록의 합집합은 네 배치였다.
두 셀 모두 네 배치가 실제로 실행됐고 네 결과 모두 계측 자격을 갖췄다.

| 독립 셀 | A0, Replay 없음 | A0, Native Replay 3개 | B6, Native Replay 3개 | B7 | B7 용량 가드 |
|---|---|---|---|---|---|
| M1, Beam4 | Agg DP2 | PD/V | PD/V | PD/V | PD/V |
| M3, Beam4 | Agg DP2 | PD/V | PD/V | Agg DP2 | Agg DP2 |

이 표는 최종 실행 전에 봉인한 선택이다.
최종 성능 결과가 아니다.
B6은 TriInfer-style Adaptation이며 원 논문 Runtime의 실행이 아니다.
두 셀은 각각 별도의 N128 시작 세 회를 등록했다.
01:59–02:02 KST에 첫 두 셀의 Replay 결과를 봉인했고 첫 최종 시작을 시작했다.

봉인: `freeze/m1_final_beam_2g/frozen_receipt.json`과 `freeze/m3_final_beam_2g/frozen_receipt.json`.
Short Replay와 최종 측정의 Manifest 및 Trace를 각각 보존한다.

## M1 Beam 첫 독립 시작의 중간 감사

같은 N128 Trace로 네 배치를 실제 Native에서 비교했다.
네 Arm 모두 Warm-up과 Shape 자격을 통과했다.
이는 세 시작 중 첫 번째다.
서버 시작을 반복한 성능 CI는 아직 없다.

| 배치 | Final p95 (s) | 30초 완료 | 30초 GP (답/s) | 정답 | 기존 Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 25.920 | 125/128 | 1.5996 | 99/128 | 4/128 |
| PD/V | 17.915 | 128/128 | 1.6630 | 95/128 | 41/128 |
| PV/D | 19.220 | 128/128 | 1.6219 | 102/128 | 93/128 |
| P/DV | 45.586 | 97/128 | 1.0676 | 102/128 | 0/128 |

PD/V의 Final p95는 Agg보다 30.89% 짧았다.
30초 완료 Goodput은 3.97% 높았다.
A0, B6, B7의 실제 선택은 위 사전 표와 일치했다.
Replay를 쓴 A0, B6, B7 및 B7 가드는 같은 PD/V 성능을 참조했다.
이 시작에서 새 가드나 A계열의 별도 성능 이득은 없다.
기존 Interactive의 95% Decode 조건을 넘긴 배치는 없다.

PD/V와 Agg의 문제 단위 정답 차이는 −3.125%p였다.
128개 짝지은 문제 기준의 Paired 95% CI는 [−7.8125, +0.78125]%p였다.
하한은 −3%p의 비열등 기준을 통과하지 못했다.
이 시작만으로 품질을 보존했다고 판정하지 않는다.

중간 감사 자료는 `review/m1_held_r1_audit_0217`에 있다.

## M3 Beam 첫 독립 시작의 중간 감사

같은 N128 Trace로 네 배치를 실제 Native에서 비교했다.
네 Arm 모두 Warm-up과 Shape 자격을 통과했다.
이는 세 시작 중 첫 번째다.

| 배치 | Final p95 (s) | 60초 완료 | 60초 GP (답/s) | 정답 | 기존 Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 46.579 | 127/128 | 1.4972 | 100/128 | 0/128 |
| PD/V | 40.372 | 128/128 | 1.3878 | 101/128 | 9/128 |
| PV/D | 38.279 | 128/128 | 1.4561 | 98/128 | 0/128 |
| P/DV | 86.221 | 52/128 | 0.3830 | 101/128 | 0/128 |

PV/D의 Final p95가 가장 짧았다.
Agg의 60초 완료 Goodput이 가장 높았다.
PD/V의 Final p95는 Agg보다 13.33% 짧았다.
PD/V의 60초 완료 Goodput은 Agg보다 7.31% 낮았다.
전체 Cohort 시간은 PD/V 92.235 s 및 Agg 84.824 s였다.
완료 Goodput의 분모는 이 Cohort 시간이다.
완료 수나 p95 하나로 Goodput 순위를 결정하지 않는다.

두 Match Replay 선택기는 같은 PD/V를 골랐다.
두 선택기의 Restricted Regret은 7.31%였다.
A0 및 B7은 Agg를 골라 Regret이 0%였다.
이 시작에서 Replay는 더 높은 Goodput의 배치를 선택하지 못했다.
Replayed 선택과 Agg의 문제 단위 정답 차이는 +0.78125%p였다.
Paired 95% CI는 [−2.34375, +4.6875]%p였다.
문제 단위 하한은 이 시작에서 −3%p 기준을 통과했다.
독립 시작을 반복한 결론은 아니다.
기존 Interactive의 95% Decode 조건을 넘긴 배치는 없다.

중간 감사 자료는 `review/m3_held_r1_audit_0222`에 있다.

## M1 Beam 독립 시작 세 회의 자격 검사

세 시작에서 네 배치씩, 총 12개 Native Arm을 실행했다.
각 시작은 N128이었다.
같은 128개 문제를 시작마다 재사용했다.
품질 표본을 독립 문제 384개로 세지 않는다.

| 시작 | Agg → PD/V Final p95 (s) | Agg → PD/V 30초 완료 | Agg → PD/V 30초 GP (답/s) | 두 배치의 성능 자격 |
|---|---:|---:|---:|---|
| R1 | 25.920 → 17.915 | 125/128 → 128/128 | 1.5996 → 1.6630 | 통과 |
| R2 | 25.020 → 19.112 | 126/128 → 128/128 | 1.6242 → 1.6539 | PD/V 측정 중 JIT |
| R3 | 27.598 → 19.226 | 125/128 → 128/128 | 1.7438 → 1.8468 | 통과 |

R2에서 PD/V와 PV/D 모두 측정 중 JIT가 한 건 있었다.
R3에서는 P/DV도 측정 중 JIT가 한 건 있었다.
해당 배치 성능을 적격 결과로 승격하지 않는다.
최종 시간 및 원본 기록은 보존했다.

두 유효 Agg–PD/V 짝에서 p95 비율의 중앙값은 0.6939였다.
30초 완료 Goodput 비율의 중앙값은 1.0494였다.
성능의 독립 자격 짝은 두 개다.
이 표본에서 세 회 재현 또는 성능 CI를 주장하지 않는다.
유효 두 시작의 문제 단위 정답 차이는 −1.5625%p였다.
Paired 95% CI는 [−4.6875, +1.5625]%p였다.
하한은 −3%p 비열등 기준을 통과하지 못했다.
절대 Interactive Decode 기준도 통과하지 못했다.

원래 평가에서 B6, B7, 보조 가드 및 A0 Replay는 같은 PD/V를 골랐다.
R2에서는 모두 계측 부적격 배치를 선택했다.
따라서 네 선택기의 적격 누락은 각각 1/3이고 Worst Regret은 100%다.
Replay 없는 A0의 선택 Agg는 세 시작 모두 적격이었다.
A0의 Worst Regret은 5.58%였다.
자격이 있는 두 시작에서 PD/V가 빠르다는 사실은 이 실패를 지우지 않는다.

R2의 원래 Suite, 요청 Seed 927348, Prompt Manifest 및 GPU 집합을 고정했다.
같은 설정의 한 번 재현만 별도로 등록했다.
새 튜닝 또는 별도 선택기 Replay가 아니다.
원래 실패와 비교 평가를 바꾸지 않는다.
등록 Receipt는 `design/qualification_repeats/m1_repeat_beam_2g_jit.json`이다.

원래 세 시작의 평가: `review/m1_held3_0247`.
자격 쌍의 별도 집계: `review/m1_held3_0247/qualification_pair_audit.json`.

### 등록한 한 번의 정확 재실행

원래 R2의 GPU, Suite, 문제, 모델 Revision, 도착 Trace와 Engine 제한이 같음을 확인했다.
별도의 Native 시작을 사용했다.
재실행에서도 PD/V의 Generator 로그에 측정 중 `_topk_topp_kernel` JIT가 한 건 있었다.
P/DV에도 같은 Kernel의 측정 중 JIT가 한 건 있었다.
Agg와 PV/D에는 없었다.
원래 R2에서는 PD/V와 PV/D에서 발생했다.
이 재실행도 PD/V–Agg 성능 자격 쌍에 넣지 않는다.
PD/V의 17.617초와 Agg의 25.775초는 원본 `DIAGNOSTIC` 관측이다.
기존의 두 적격 시작 및 전체 선택 Regret을 변경하지 않았다.
새 재실행은 등록하지 않았다.

자료: `review/auto_m1_repeat_beam/qualification_repeat.json`.

## M1 4GPU: N1,024 전에 고정한 선택

QPS 4.65의 Beam 4, 검증 간격 1을 등록했다.
N64의 별도 Match Replay는 네 물리 GPU 4–7에서 실행했다.
일곱 개 고유 배치가 모두 Warm 검증을 통과했다.
각 배치에서 64/64건이 30초 안에 검증을 마쳤다.
이 수치는 N64의 유한 코호트 결과다.
지속 가능한 서비스 용량이 아니다.

K=3에서 실제 A0 Replay의 후보는 Agg, PV/PV/D/D 및 2PD/2V였다.
선택은 2PD/2V였다.
실제 B6의 후보는 Agg, P/DV/DV/DV 및 PV/PV/D/D였다.
선택은 PV/PV/D/D였다.
두 정책은 세 배치를 각각 평가했다.
그중 두 배치의 동일 Replay를 공유했다.
Replay가 없는 B7, 보조 가드 및 고정 Hybrid도 2PD/2V를 선택했다.
Replay가 없는 A0는 Agg를 선택했다.

N64의 2PD/2V Final p95는 17.271초였다.
PV/PV/D/D는 18.122초, Agg는 21.425초였다.
N1,024의 선택이 유효한지는 별도 측정으로 판단한다.
자료: `freeze/m1_final_sustain_4g/frozen_receipt.json` 및 `short_measurements/runs.json`.

## 2GPU Beam: M3의 세 독립 시작

Qwen3-14B와 7B Scoring PRM을 GPU 2–3에서 실행했다.
설정은 Beam 4, 검증 간격 1, Offered QPS 2.2였다.
시작별 N128의 Realized QPS는 2.031, 2.334, 2.073이었다.
세 시작의 12개 Arm이 모두 Warm 및 JIT 기준을 통과했다.
아래 Goodput은 60초 안에 검증을 완료한 답 수를 마지막 종료까지의 관측 시간으로 나눈 값이다.
지속 처리율로 해석하지 않는다.

| 시작 | Agg Final p95 (s), Goodput (답/s) | PD/V Final p95 (s), Goodput (답/s) | PV/D Final p95 (s), Goodput (답/s) |
|---|---:|---:|---:|
| R1 | 46.579, 1.4972 | 40.372, 1.3878 | 38.279, 1.4561 |
| R2 | 46.929, 1.5341 | 46.838, 1.3389 | 39.990, 1.4368 |
| R3 | 44.640, 1.4378 | 38.033, 1.3372 | 36.919, 1.3888 |

60초 달성 건수는 Agg가 127/128, 128/128, 128/128이었다.
PD/V와 PV/D는 각 시작에서 128/128이었다.
P/DV는 52/128, 41/128, 60/128로 모두 부적격이었다.
세 번 모두 Agg의 60초 완료 Goodput이 가장 높았다.
세 번 모두 PV/D의 Final p95가 가장 짧았다.
이 사례에서 두 목적의 최적 배치는 다르다.

마지막 도착 시점의 미종료 요청은 Agg가 38, 51, 42건이었다.
같은 시작의 PD/V는 53, 69, 50건이었다.
실제 마지막 종료까지의 시간은 Agg 84.824, 83.434, 89.023초였다.
PD/V는 92.235, 95.599, 95.726초였다.
가장 늦게 도착한 32건만 보면 Agg의 Final p95가 세 시작 모두 더 짧았다.
미종료 수에는 실행 중인 요청도 포함된다.
이 N128의 결과는 지속 용량 판정이 아니다.

PD/V의 Final p95 비율 중앙값은 Agg 대비 0.8667이었다.
시작 단위 95% CI는 [0.8520, 0.9981]이었다.
완료 Goodput 비율은 0.9269 [0.8728, 0.9300]이었다.
내부 TBT p99 비율은 0.5033 [0.5019, 0.5194]이었다.
평가한 시작은 세 개뿐이다.
PD/V의 Interactive Decode 최고 통과 수는 9/128이었다.
절대 Decode SLO를 충족하지 못했다.

PD/V의 Paired 정답 차이는 −1.8229%p였다.
문제 128개 단위의 95% CI는 [−3.9063, +0.2604]%p였다.
PV/D는 −2.6042%p [−4.9479, −0.2604]%p였다.
두 배치 모두 −3%p 비열등 하한을 통과하지 못했다.
PD/V의 제공 요청당 Generator Token 비율 중앙값은 Agg 대비 1.0027이었다.
Scoring Candidate 수 비율은 1.0037이었다.
관측한 비교에서 검증을 줄여 지연을 낮췄다는 근거는 없다.

K=3의 A0 Replay와 B6은 모두 N64의 짧은 실측으로 PD/V를 선택했다.
같은 Replay의 Realized QPS는 1.970이었다.
N64 완료 Goodput은 PD/V 1.0419, Agg 1.0141답/s였다.
독립 N128 세 시작의 PD/V Regret은 7.31%, 12.72%, 7.00%였다.
Replay 없는 A0와 B7 및 보조 가드는 세 시작에서 Agg를 선택했다.
따라서 이 셀에서는 더 많은 짧은 Replay가 선택을 개선하지 않았다.
짧은 Replay와 최종 실험은 문제, Horizon과 실현 도착률이 함께 다르다.
순위 역전의 원인을 Horizon 하나로 한정하지 않는다.

## 2GPU Beam: 동일 K=3의 초기 선택기 대조

M1과 M3의 여섯 독립 시작 중 다섯 시작에서 A0 Replay와 B6은 적격 배치를 놓치지 않았다.
두 정책은 여섯 시작에서 모두 같은 배치를 선택했다.
둘의 Median Regret은 7.16%, p95 Regret은 78.18%, Worst Regret은 100%였다.
Worst 사례는 M1 R2의 측정 중 JIT 실패였다.
실제로 사용한 고유 Native Replay는 정책당 6개다.
둘의 고유 실행 합집합은 8개다.
각 모델의 Replay를 세 시작에서 참조했다.
따라서 정책당 18개의 참조를 별도 실행 18개로 세지 않는다.

Replay 없는 A0는 6/6 시작에서 적격이었다.
Median Regret은 0%, p95는 5.14%, Worst는 5.58%였다.
B7과 보조 가드는 같은 선택이었다.
두 정책의 적격 누락은 각각 1/6이었다.
Median Regret은 0%, p95는 75%, Worst는 100%였다.
이 표본은 두 Workload의 반복이다.
서로 다른 Workload 여섯 개를 평가한 것이 아니다.

같은 여섯 시작의 K=1에서는 A0 Replay와 B6이 둘 다 Agg를 골랐다.
적격 누락은 0/6이었다.
p95 Regret은 5.14%였다.
각 정책의 Restricted Best Top-k 적중은 K=1에서 4/6, K=3에서 6/6이었다.
K=3의 최종 선택 p95 Regret은 78.18%였다.
이 비교에서는 더 넓은 Shortlist가 최종 선택을 개선하지 않았다.

자료: `review/core_2g_formal_0300`.
짧은 단계와 최종 단계의 순위 감사: `review/core2g_replay_audit_0306`.

실험당 K=3 예약 비용은 M1에서 A0 0.366, B6 0.376 GPU-hours였다.
M3에서는 A0 0.418, B6 0.436 GPU-hours였다.
같은 Arm을 두 정책에 쓸 때 실제 GPU 예약 합계에는 한 번만 센다.
두 Protocol의 고유 Replay 예약은 합계 1.088 GPU-hours였다.
이 비용에는 Server 시작과 종료 및 Warm-up이 포함된다.
Kernel Active Time으로 해석하지 않는다.
비용 Receipt: `review/cost_receipt_fixed_0302/budget.json`.

## M1 BoN4: 비교 목적의 독립 시작

GPU 0–1에서 Offered QPS 3.10으로 128건을 실행했다.
Realized QPS는 3.019였다.
대표 Wave와 Open-loop를 사용한 Warm-up을 적용했다.
네 Arm은 모두 128/128건을 30초 안에 검증했다.
모든 Arm에서 측정 중 JIT는 0건이었다.

| 배치 | Final p95 (s) | 30초 완료 Goodput (답/s) | 정확한 최종 답 / Offered | Interactive Decode 통과 |
|---|---:|---:|---:|---:|
| Agg DP2 | 13.909 | 2.4239 | 100/128 | 51/128 |
| PD/V | 15.998 | 2.2933 | 101/128 | 107/128 |
| P/DV | 23.633 | 1.9974 | 99/128 | 35/128 |
| PV/D | 15.568 | 2.3241 | 100/128 | 102/128 |

Agg의 성능은 이 유한 코호트의 두 주요 지표에서 가장 좋았다.
A0, A0 Replay, B6, B7 및 가드가 모두 Agg를 선택했다.
별도 Replay 유무는 이 결정에 영향을 주지 않았다.
Interactive Decode 통과율 95%를 충족한 배치는 없었다.
하나의 독립 시작이다.
BoN4 및 Beam의 최종 도착률도 서로 다르다.
Search만 바꾼 효과는 같은 부하의 보정 대조에서 평가했다.

자료: `review/m1_final_bon_0310`.

## M3 BoN4: 보정에서 고정한 튜닝 설정

GPU 2–3에서 Offered QPS 2.30으로 128건을 실행했다.
Realized QPS는 2.221이었다.
각 배치는 같은 노력으로 미리 선택한 Native 설정을 사용했다.
총 KV와 Replica가 같은 배치 직접 효과 대조는 아니다.
네 Arm은 Warm 및 Shape JIT 기준을 통과했다.
모두 128/128건을 60초 안에 검증했다.

| 배치 | Final p95 (s) | 60초 완료 Goodput (답/s) | 정답 / Offered | Interactive Decode 통과 |
|---|---:|---:|---:|---:|
| Agg DP2 | 23.025 | 1.7217 | 104/128 | 1/128 |
| PD/V | 41.347 | 1.2842 | 102/128 | 28/128 |
| P/DV | 51.051 | 1.1649 | 100/128 | 0/128 |
| PV/D | 43.414 | 1.2766 | 102/128 | 8/128 |

A0, A0 Replay, B6, B7과 보조 가드는 모두 Agg를 골랐다.
Agg는 두 유한 코호트 목표인 Final p95와 완료 Goodput에서 가장 좋았다.
Interactive Decode는 어떤 배치도 95%를 충족하지 못했다.
각 배치 1회 시작의 결과다.
새로운 선택기의 추가 이득을 확인한 셀이 아니다.

자료: `review/m3_final_bon_0329`.

## M1 2GPU N512: 짧은 Replay의 과부하 오판

Offered QPS 3.20, Beam 4, 검증 간격 1의 독립 요청 512건을 사용했다.
Realized QPS는 3.334였다.
각 배치는 동일 GPU 0–1 및 동일 Arrival Trace를 사용했다.
네 Arm이 모두 Warm 및 측정 중 JIT 기준을 통과했다.
30초 안에 90%를 완료한 적격 배치는 없었다.
세 내부 Window 기준에서도 네 배치는 `UNSTABLE_OBSERVED`였다.

| 배치 | Final p95 (s) | 30초 검증 완료 | 30초 완료 Goodput (답/s) | 내부 새 요청 → 유효 완료 | Drain (s) |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 53.296 | 261/512 | 1.3494 | 374 → 295 | 40.154 |
| PD/V | 47.495 | 269/512 | 1.3888 | 374 → 279 | 40.429 |
| PV/D | 95.662 | 90/512 | 0.3812 | 374 → 195 | 82.828 |
| P/DV | 203.998 | 32/512 | 0.0943 | 374 → 105 | 185.927 |

Agg는 최종적으로 512/512건을 검증했다.
이 배치도 30초 기준과 안정 조건을 충족하지 못했다.
이 예시는 최종 완료율과 지속 용량이 다른 이유를 보여 준다.

A0는 Agg를 선택했다.
K=3의 A0 Replay와 B6은 PD/V를 선택했다.
PD/V의 N64 Replay는 64/64건을 30초 안에 검증했다.
그 Replay의 Realized QPS는 3.301이었다.
실제로 두 정책이 사용한 적격 Replay는 각각 2/3개 및 3/3개였다.
따라서 이 셀은 두 정책의 완전 적격 Match Replay 부분집합에는 포함하지 않는다.
실제 선택을 센 전체 평가에는 포함한다.

B7과 보조 가드는 모두 추천을 보류했다.
두 방식의 결정은 동일했다.
실측한 적격 배치가 없으므로 Regret은 정의하지 않는다.
A0 및 두 Replay 선택의 부적격 선택은 각각 한 건으로 기록했다.
M1 QPS 3.10의 보정 근처에서 관측한 개선 가드만의 독립 이득은 아니다.

자료: `review/auto_m1_sustain_2g`.

## M2 생성형 Verifier: 다른 적격 배치

Qwen3-8B와 ThinkPRM-14B를 GPU 4–5에서 실행했다.
Beam 2, 검증 간격 4, Offered QPS 0.105 및 N48을 고정했다.
Realized QPS는 0.1061이었다.
Critique 한도는 4,096 Tokens였다.
세 배치가 Warm 및 JIT 기준을 통과했다.
모든 요청은 최종적으로 유효 검증을 완료했다.

| 배치 | Final p95 (s) | 180초 검증 완료 | 180초 완료 Goodput (답/s) | 240초 완료 | 정답 / Offered | Critique 한도 / 유효 검증 |
|---|---:|---:|---:|---:|---:|---:|
| Agg DP2 | 227.128 | 42/48 | 0.07165 | 46/48 | 35/48 | 17/48 |
| PD/V | 181.725 | 45/48 | 0.07568 | 48/48 | 33/48 | 19/48 |
| PV/D | 157.715 | 47/48 | 0.08358 | 48/48 | 33/48 | 18/48 |

180초의 최소 90%를 적용하면 Agg는 부적격이다.
PD/V 및 PV/D는 원시 품질 보류선과 같은 Deadline을 통과했다.
PV/D는 적격 PD/V보다 p95가 13.21% 낮았다.
완료 Goodput은 10.44% 높았다.
180초 정답 Verified Goodput은 PV/D 0.05869, PD/V 0.05550, Agg 0.05459답/s였다.
48문제에서 PV/D와 PD/V의 Paired 정답 차이는 0.00%p였다.
95% CI는 [−6.25, +6.25]%p였다.
−3%p 비열등 하한을 넘지 못했다.
실제 독립 시작은 한 번이다.

A0는 부적격 Agg를 골랐다.
A1은 적격 Restricted Best인 PV/D를 골랐다.
사후에 A1을 주 모델로 교체하지 않았다.
A6/A7 및 A14는 보류했다.
이 셀에는 적격 배치가 있어 이 보류는 100% Regret이다.
B7, 보조 가드, B6은 PD/V를 골랐다.
세 결정의 Regret은 9.46%였다.
B6은 실제 동일 부하의 Replay가 아니라 이전 Short 보정을 사용했다.

Agg는 도착 구간의 기준으로 `UNSTABLE_OBSERVED`였다.
PD/V와 PV/D의 지속 안정 여부는 `CAPACITY_UNCERTAIN`이다.
PD/V에서 내부 Generator Decode 기준을 통과한 요청은 46/48건이었다.
60초 최종 답변을 함께 요구한 Interactive Joint 통과는 같은 배치의 15/48건이었다.
생성 중 Token Gap 기준과 사용자용 완료 SLO를 구분한다.
240초 감도를 180초 판정에 적용하지 않는다.

자료: `review/auto_m2_think_2g`.

## M3 2GPU N512: 두 번째 장시간 과부하 대조

Qwen3-14B와 7B PRM에 Beam 4 및 검증 간격 1을 적용했다.
Offered QPS는 2.60, 최종 Realized QPS는 2.771이었다.
세 배치가 Warm 및 측정 중 JIT 기준을 통과했다.
세 적격 계측 Arm은 모두 `UNSTABLE_OBSERVED`였다.
P/DV는 측정 중 `_topk_topp_kernel` JIT 때문에 `DIAGNOSTIC`이다.

| 배치 | Final p95 (s) | 60초 검증 완료 | 60초 완료 Goodput (답/s) | 내부 새 요청 → 유효 완료 |
|---|---:|---:|---:|---:|
| Agg DP2 | 114.700 | 144/512 | 0.5257 | 356 → 219 |
| PD/V | 193.912 | 80/512 | 0.2272 | 356 → 137 |
| PV/D | 163.096 | 90/512 | 0.2733 | 356 → 158 |
| P/DV, Diagnostic | 297.792 | 22/512 | 0.04616 | 356 → 62 |

측정한 배치 중 60초 및 90% 완료 기준에 맞는 배치는 없었다.
동일한 사전 Offered QPS의 N64 Replay에서 Agg는 64/64건을 60초 안에 검증했다.
Short Replay의 Realized QPS는 2.037이었다.
N512의 도착률, 문제 Seed 및 관측 길이는 달랐다.
Horizon 하나의 효과로 해석하지 않는다.

Replay 없는 A0와 A1, K=3의 A0 Replay와 B6은 모두 Agg를 골랐다.
두 Replay 정책은 각각 등록한 세 Arm을 모두 유효하게 사용했다.
B7과 보조 가드는 둘 다 보류했다.
A6, A7 및 A14도 보류했다.
별도 가드의 추가 선택 이득은 없다.
실측 적격 배치가 없으므로 Regret은 없다.

자료: `review/auto_m3_sustain_2g`.

## M1 Beam: 사전 튜닝 배포 대조

M1의 Core R1와 같은 문제, Seed 927161 및 Arrival Trace를 사용했다.
Offered QPS는 2.00, Realized QPS는 1.788이었다.
GPU 0–1의 네 배치를 미리 고른 Native 설정으로 다시 실행했다.
각 배치가 사용할 KV와 Sequence Cap은 최종 Trace를 읽기 전에 고정했다.
네 Arm은 Warm 및 JIT 기준을 통과했다.

| 배치 | Final p95 (s) | 30초 완료 | 30초 완료 Goodput (답/s) | 정답 | Interactive Decode 통과 |
|---|---:|---:|---:|---:|---:|
| Agg DP2 | 26.641 | 126/128 | 1.6415 | 98/128 | 3/128 |
| PD/V | 18.411 | 128/128 | 1.6520 | 100/128 | 60/128 |
| PV/D | 19.053 | 128/128 | 1.6228 | 100/128 | 112/128 |
| P/DV | 45.401 | 99/128 | 1.0961 | 99/128 | 0/128 |

튜닝한 배포끼리 비교하면 PD/V의 Final p95가 Agg보다 30.89% 짧았다.
30초 완료 Goodput의 차이는 +0.64%였다.
30초 정답 Verified Goodput은 PD/V 1.2907, Agg 1.2767답/s였다.
문제 128개에서 Paired 정답 차이는 +1.5625%p였다.
95% CI는 [−2.3438, +5.4688]%p였다.
이 한 시작의 하한이 −3%p보다 높았다.
동일 설정의 세 시작 재현으로 간주하지 않는다.
공통 설정의 미충족 품질 결과를 바꾸지 않는다.
어느 배치도 Interactive Decode 95%를 충족하지 못했다.

A0 Replay와 B6 및 B7은 모두 PD/V를 골랐다.
Replay가 없는 A0는 Agg를 골랐다.
동일한 Trace를 쓰더라도 공통 및 사전 튜닝 설정을 같은 Arm의 반복으로 세지 않는다.

자료: `review/m1_tuned_0422`.

## 4GPU N1,024 첫 독립 시작의 앞선 세 배치

M1 Beam 4와 매 Step 검증을 GPU 4–7에서 실행했다.
Offered QPS는 4.65, Realized QPS는 4.426이었다.
아래 세 배치는 같은 1,024개 요청과 같은 Seed를 사용했다.
모두 Warm과 JIT 기준을 통과했다.
당시 나머지 네 배치는 실행 중이었다.
이 표에서 전체 후보의 최적 배치를 선언하지 않는다.

| 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) | 관측 상태 |
|---|---:|---:|---:|---|
| Agg DP4 | 30.674 | 967/1,024 | 3.9092 | STABLE_OBSERVED |
| 3PD/1V | 100.200 | 179/1,024 | 0.5729 | UNSTABLE_OBSERVED |
| 2PD/2V | 19.571 | 1,024/1,024 | 4.1821 | STABLE_OBSERVED |

2PD/2V의 p95는 Agg보다 36.20% 낮았다.
완료 Goodput은 6.98% 높았다.
30초 정답 Goodput은 3.1694에서 3.2387 답/s로 높아졌다.
유효하게 검증한 총 요청은 두 배치 모두 1,024개였다.
고유 문제 384개로 묶은 정답 차이는 +0.26%p였다.
95% Bootstrap CI는 [−1.30, +1.78]%p였다.
이 시작에서는 −3%p 품질 기준을 넘었다.
제공 요청당 생성 Token 비율은 1.0016이고, V 후보 수 비율은 0.9986이었다.
Interactive Decode는 2PD/2V에서 345/1,024건 통과했다.
95% 기준에는 미달했다.

2PD/2V는 A0 K=3와 B7이 공통으로 골랐다.
같은 셀의 B6 K=3 선택은 PV/PV/D/D다.
원본: `m1_final_sustain_4g_r1`의 첫 세 Arm.
부분 집계: `review/core4_partial_r1_0613/runs.json`.

### 같은 시작의 B6 선택과 비교

B6가 고른 PV/PV/D/D의 Final p95는 25.383초였다.
30초 유효 완료는 1,016/1,024건, 완료 Goodput은 4.0668 답/s였다.
모든 요청이 결국 유효 검증을 마쳤다.
Warm과 JIT 검사 및 관측 안정 조건을 통과했다.
2PD/2V의 p95는 이 배치보다 22.90% 낮았다.
30초 완료 Goodput은 2.84% 높았다.
두 배치의 Paired 품질 차이는 고유 문제 384개에서 +0.52%p였다.
95% Bootstrap CI는 [−1.22, +2.17]%p였다.
이 시작의 하한은 −3%p보다 높았다.

B6의 Interactive Decode는 555/1,024건 통과했다.
2PD/2V의 345/1,024건보다 높으나, 두 배치 모두 95%에는 미달했다.
Reasoning Deadline 및 Interactive 결과를 구분한다.
B7은 2PD/2V를 골랐다.
따라서 이 시작에서 B6보다 느린 답변을 줄였다는 증거와 B7을 이겼다는 주장은 다르다.
독립 시작 세 회의 재현으로 간주하지 않는다.
원본: `m1_final_sustain_4g_r1/pv_pv_d_d_g1v1/matched_online.json.gz`.

### 일곱 배치 전체의 최종 관측

이 Worker 집합에서 비교한 7개 배치를 모두 완료했다.
모든 배치가 Warm 및 JIT 기준을 통과했다.
Agg, 2PD/2V 및 PV/PV/D/D만 30초 적격과 관측 안정 조건을 함께 만족했다.
나머지 네 배치는 모두 관측 불안정이었다.
2PD/2V가 이 후보 집합의 Restricted Empirical Best였다.

| 추가 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) |
|---|---:|---:|---:|
| 1P/2D/1V | 102.317 | 174/1,024 | 0.5519 |
| 1P/1D/2V | 128.015 | 149/1,024 | 0.4388 |
| 2P/1D/1V | 129.833 | 131/1,024 | 0.3896 |

K=1의 두 Replay 선택기는 Agg를 골랐다.
이 경우 Regret은 모두 6.53%였다.
K=3와 K=5의 A0 Replay는 2PD/2V를 골랐다.
그 Regret은 0%였다.
같은 K의 B6은 PV/PV/D/D를 골랐다.
그 Regret은 2.76%였다.
경험적 B7, 별도 경험적 가드 및 고정 Hybrid B1도 2PD/2V를 골랐다.
세 기준선의 Regret은 0%였다.
A8은 보조 후보이며 이 셀에서는 2PD/2V를 골랐다.
A8을 최종 결과를 본 뒤의 주 선택기로 바꾸지 않는다.
집계: `review/collect_core_sustain4_confirm`.

K=3에서 정책별 짧은 Native Arm을 세 개씩 실행했다.
두 정책에서 세 Arm 모두 Warm 및 JIT 기준을 통과했다.
정책별 측정 Arm 예약 합계는 A0 0.652, B6 0.670 GPU-hours였다.
전체 K=5 합집합의 예약은 공유 Arm을 한 번만 세어 1.567 GPU-hours였다.
정책별 비용을 더해 실제 사용량으로 쓰지 않는다.

K=3 Shortlist에서 B6은 2PD/2V를 포함하지 않았다.
다른 정책의 Shortlist에서 같은 2PD/2V를 실제 실행했다.
N64에서 PV/PV/D/D와 2PD/2V의 완료 Goodput은 2.2385와 2.2196 답/s였다.
N1,024에서는 각각 4.0668과 4.1821 답/s였다.
두 실측의 순위가 바뀌었다.
실제 도착률은 N64에서 4.878, N1,024에서 4.426 req/s였다.
두 단계는 다른 문제와 도착 Seed를 썼다.
같은 Offered QPS에서 관측한 사례이며 길이만의 인과 효과는 아니다.
출처: `review/core4_k3_short_audit_0650` 및 `review/core34_budget_0650`.

## 3GPU N1,024에서 짧은 Replay 선택의 첫 반례

M1 Beam 4와 매 Step 검증을 GPU 0–2에서 실행했다.
같은 N1,024 Trace의 Offered QPS는 3.70, Realized QPS는 3.560이었다.
이 절에는 처음 완료한 두 Arm만 포함한다.
둘 다 1,024/1,024건을 유효하게 검증했다.
둘 다 Warm과 JIT 기준을 통과했다.

| 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) | 관측 상태 |
|---|---:|---:|---:|---|
| Agg DP3 | 32.750 | 931/1,024 | 3.0513 | STABLE_OBSERVED |
| 2PD/1V | 34.188 | 894/1,024 | 2.8352 | CAPACITY_UNCERTAIN |

Agg는 30초에 90% 이상 검증하는 적격 조건을 충족했다.
2PD/1V는 해당 조건을 충족하지 못했다.
Native V 평균 Queue는 Agg 23.48 ms 및 2PD/1V 1,168.59 ms였다.
두 Arm에서 기록한 Preemption은 0회였다.
서로 다른 Replica 구성의 비교다.
V만의 실행 간섭을 단독으로 분리한 대조는 아니다.

먼저 실행한 N64 Replay에서는 두 배치 모두 64/64건을 30초 안에 검증했다.
그때 2PD/1V의 p95는 17.764초, Agg는 24.245초였다.
K=3와 K=5의 A0 Replay 및 B6가 2PD/1V를 선택했다.
실행한 N1,024에서 이 선택은 실제로 부적격이었다.
N64와 N1,024의 문제 및 Seed가 다르다.
두 단계의 Realized QPS는 각각 3.264 및 3.560이다.
순위 변경을 Horizon 하나의 인과 효과로 해석하지 않는다.

Replay 없는 A0와 A14는 같은 Agg를 선택했다.
A6와 A7은 이 셀에서 선택을 보류했다.
이 중간 집계에는 B7이 고른 PV/PV/D가 아직 없다.
원본: `m1_final_sustain_3g_r1`의 첫 두 Arm 및 `m1_final_sustain_3g_replay`.
부분 집계: `review/core3_partial_r1_0622/runs.json`.

### 일곱 3GPU 배치 전체

일곱 배치가 같은 Trace를 실행했다.
모든 배치가 Warm과 JIT 기준을 통과했다.
Agg만 30초 적격과 관측 안정 조건을 함께 통과했다.
위 두 Arm을 제외한 실제 결과는 다음과 같다.

| 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) |
|---|---:|---:|---:|
| Full PDV | 60.109 | 443/1,024 | 1.3226 |
| P/DV/DV | 71.211 | 307/1,024 | 0.8964 |
| PD/V/V | 105.498 | 198/1,024 | 0.5357 |
| PV/D/D | 204.230 | 57/1,024 | 0.1264 |
| PV/PV/D | 61.657 | 444/1,024 | 1.3254 |

이 다섯 Arm은 모두 관측 불안정이었다.
B7 및 별도 경험적 가드는 PV/PV/D를 골랐다.
K=3의 A0 Replay와 B6는 2PD/1V를 골랐다.
이 네 선택의 Regret은 100%였다.
A6 및 A7이 보류한 선택의 Regret도 100%였다.
단계 비용 A0와 A14는 Agg를 골라 Regret 0%였다.
새로운 Feature의 독립 이득은 이 셀에서 확인하지 못했다.

K=3의 A0는 적격 짧은 Arm 3개를 사용했다.
B6의 짧은 Arm 3개 중 2개만 Warm 및 JIT를 통과했다.
두 선택기는 같았지만 세 개의 실제 유효 대조가 양쪽에 있었다고 계산하지 않는다.
유효 Trial이 모두 있는 별도의 4GPU 대조와 구분한다.
집계: `review/collect_core_sustain3_confirm`.

### 하나의 장시간 부하 안에서 관측한 순위 역전

같은 N1,024 Trace의 처음 96건에서 2PD/1V의 p95는 22.315초였다.
Agg는 31.602초였다.
마지막 96건에서는 2PD/1V가 36.545초, Agg가 27.155초였다.
같은 입력의 순위가 2PD/1V의 29.39% 우위에서 34.58% 열위로 바뀌었다.
처음과 마지막 하위 집합은 별도의 짧은 실행이 아니다.
도착 위치와 문제 구성이 달라질 수 있다.

세 내부 창의 끝에서 2PD/1V의 미종료 V RPC는 7, 48, 64건이었다.
Agg에서는 6, 6, 5건이었다.
두 배치의 세 번째 창 도착은 각각 245건이었다.
이 중 30초 안에 유효 검증한 수는 2PD/1V 151건, Agg 215건이었다.
2PD/1V가 V에 제출한 후보는 세 창에서 각각 12,769개, 12,639개, 12,686개였다.
완료 후보는 12,861개, 12,410개, 12,552개였다.
두 번째와 세 번째 창에서는 제출 수가 계속 증가하지 않아도 V 미종료 작업이 늘었다.
후보 수가 비슷하다는 사실은 입력 길이, Batch 모양 및 도착 시점까지 같다는 뜻이 아니다.
미종료 V RPC에는 대기, 서비스 및 전달이 포함된다.
이 수를 GPU Queue 또는 Kernel Active Time으로 해석하지 않는다.
Fig. 4-C의 CSV는 같은 원본 요청을 도착 순서의 4분위로 나눈다.

## Broad M4: 14B Generator와 생성형 검증기

GPU 6–7에서 M4의 세 배치를 동일하게 실행했다.
Search는 Beam 2, 검증 간격 4였다.
Offered QPS는 0.096, Realized QPS는 0.1083 req/s였다.
각 Arm이 같은 48개 요청과 도착 Trace를 사용했다.
세 Arm 모두 Warm 및 JIT 검사에 통과했다.
세 Arm 모두 최종 유효 검증은 48/48건이었다.
세 Arm의 지속 용량은 `CAPACITY_UNCERTAIN`이다.

| 배치 | Final p95 (s) | 180초 유효 완료 | 180초 완료 Goodput (답/s) | 정답 |
|---|---:|---:|---:|---:|
| Agg DP2 | 234.508 | 36/48 | 0.06190 | 35/48 |
| PD/V | 163.861 | 46/48 | 0.08292 | 34/48 |
| PV/D | 182.535 | 45/48 | 0.07818 | 35/48 |

PD/V의 p95는 적격 PV/D보다 10.23% 낮았다.
완료 Goodput은 6.05% 높았다.
Agg의 p95 대비 30.13% 감소도 관측했다.
Agg는 180초 적격 기준에 미달했다.
따라서 Agg를 강한 적격 기준선으로 쓰지 않는다.
PD/V와 PV/D의 Paired 품질 차이는 −2.08%p였다.
48문제의 95% Bootstrap CI는 [−10.42, +4.17]%p였다.
−3%p 비열등성은 확인하지 못했다.

A0, A1 및 고정 Hybrid B1이 같은 PD/V를 골랐다.
경험적 B7과 역사 Trace만 쓴 B6은 배치 추천을 보류했다.
이 비교에서 PD/V 선택은 `Restricted Empirical Best`와 같다.
그러나 적격 고정 배치보다 추가 이득은 없다.
첫 생성형 Pair M2에서는 A1과 A0의 선택이 달랐다.
M4에서 그 선택 차이를 반복하지 못했다.

PD/V의 제공 요청당 평균 V 입력은 2,850.58 Tokens였다.
Critique 생성은 10,471.13 Tokens, Verdict 입력은 13,324.94 Tokens였다.
17/48건에서 Critique 한도에 도달했다.
별도의 Critique 또는 Verdict 실행 비용을 무료로 보지 않는다.
출처: `review/broad_m4_complete_0733`.

## Broad M1: 6GPU N512

Qwen3-8B, 7B Scoring PRM 및 Beam 4의 매 Step 검증을 사용했다.
Offered QPS는 5.20, Realized QPS는 5.4047 req/s였다.
여섯 배치가 같은 GPU 0–5와 같은 512개 요청을 사용했다.
여섯 배치 모두 Warm 및 JIT 검사를 통과했다.
Native Preemption은 기록되지 않았다.

| 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) | 관측 상태 |
|---|---:|---:|---:|---|
| Agg DP6 | 25.453 | 506/512 | 4.5323 | STABLE_OBSERVED |
| 4PD/2V | 17.575 | 512/512 | 4.7368 | STABLE_OBSERVED |
| 3PD/3V | 18.279 | 512/512 | 4.7560 | STABLE_OBSERVED |
| 2P/2D/2V | 20.453 | 512/512 | 4.6020 | STABLE_OBSERVED |
| 1P/3D/2V | 19.739 | 512/512 | 4.6114 | STABLE_OBSERVED |
| 2PV/4D | 40.078 | 288/512 | 2.2449 | UNSTABLE_OBSERVED |

가장 짧은 p95는 4PD/2V였다.
관측 종료까지의 완료 Goodput으로 고른 Restricted Best는 3PD/3V였다.
두 배치의 30초 분자는 512건으로 같았다.
등록한 분모에서 3PD/3V가 4PD/2V보다 0.41% 높았다.
3PD/3V의 p95는 Agg보다 28.18% 낮았고, 완료 Goodput은 4.94% 높았다.
384개 고유 문제의 Paired 정답 차이는 +1.30%p였다.
95% CI [−1.17, +3.78]%p는 이 한 시작에서 −3%p 기준을 통과했다.
제공 요청당 Generator Token은 Agg의 1.0077배, V 후보는 0.9988배였다.
어떤 배치도 기존 Interactive Decode 기준 95%를 충족하지 못했다.

사전 선택 모델 A0와 역사 Replay만 쓴 B6은 Agg를 골랐다.
두 정책의 등록 Regret은 4.70%였다.
보조 Ablation A1, 고정 Hybrid B1 및 경험적 B7은 모두 3PD/3V를 골랐다.
이 셀에서 A1의 배치 선택은 A0보다 좋았다.
가장 강한 기존 비교보다 추가 이득은 없었다.
한 독립 시작에서 관측한 결과다.
출처: `review/collect_broad_first_confirm`.

## 완료 Goodput 분모의 민감도

등록한 완료 Goodput의 분모는 첫 도착 기준점부터 마지막 종료까지다.
같은 수를 Deadline 안에 완료해도 끝부분을 더 빨리 처리한 배치의 Goodput이 높다.
보조 진단은 마지막 예정 도착에 Deadline을 더한 시점에 공통으로 관측을 닫는다.
분자, 배치별 적격 판정 및 등록 선택은 변경하지 않았다.
공통 분모에서 완료 수가 같으면 짧은 Final p95를 먼저 표시했다.

6GPU에서 3PD/3V와 4PD/2V는 모두 512건을 30초 안에 완료했다.
두 Full PDV 배치도 같은 분자였다.
공통 분모에서 이 네 배치의 완료율 순위는 동률이다.
이들 가운데 p95는 4PD/2V가 17.575초로 가장 짧았다.
Agg 대비 3PD/3V의 완료율 우위는 공통 분모에서 1.19%였다.
등록한 4.94% 차이에는 더 빠른 Drain이 포함된다.

M3 2GPU Beam의 등록 Goodput은 세 시작에서 모두 Agg가 가장 높았다.
R1의 60초 완료는 Agg 127건, PD/V와 PV/D는 각각 128건이었다.
R2와 R3에서는 세 배치가 모두 128건이었다.
등록 Goodput의 Agg 우위를 지속 최대 용량 차이로 해석하지 않는다.

M1 4GPU N1,024에서는 공통 분모에서도 2PD/2V가 1,024건으로 가장 많았다.
Agg는 967건, B6이 고른 PV/PV/D/D는 1,016건이었다.
등록 Goodput의 순위는 유지됐다.
B6의 Regret은 등록 분모에서 2.76%, 공통 분모에서 0.78%였다.
공통 분모 분석은 사후 민감도이며 최종 판정 기준을 바꾸지 않는다.
집계: `review/denominator_core_batch1_snapshot` 및 `review/denominator_collect_broad_first_confirm`.

## Broad M1: 8GPU의 N1,024와 Warm 자격 제한

GPU 0–7에서 Beam 4, 매 Step 검증을 같은 Trace로 실행했다.
Offered QPS 6.25, Realized QPS 5.9461 req/s였다.
모든 Arm에서 실제 Warm 실행과 모든 Worker의 준비 Counter를 확인했다.
다섯 Arm의 측정 구간에 Triton JIT가 있었다.
이 다섯 Arm은 원본 수치는 보존하되 적격 비교에서는 제외했다.

| 배치 | Final p95 (s) | 30초 유효 완료 | 30초 완료 Goodput (답/s) | 측정 중 JIT |
|---|---:|---:|---:|---:|
| Agg DP8, DIAGNOSTIC | 23.640 | 1,019/1,024 | 5.4022 | 8 |
| 6PD/2V, DIAGNOSTIC | 17.979 | 1,024/1,024 | 5.4447 | 4 |
| 5PD/3V | 16.842 | 1,022/1,024 | 5.4650 | 0 |
| 2P/4D/2V, DIAGNOSTIC | 18.486 | 1,024/1,024 | 5.4660 | 4 |
| 2P/3D/3V, DIAGNOSTIC | 18.519 | 1,024/1,024 | 5.4556 | 1 |
| 4PD/4V, DIAGNOSTIC | 18.123 | 1,023/1,024 | 5.4582 | 1 |

5PD/3V는 한 요청 실패를 포함해 1,022건을 30초 안에 검증했다.
기존 Interactive Decode 통과는 572/1,024였다.
이 Arm은 측정한 부하 창 안의 `STABLE_OBSERVED`에 해당했다.
실행 자격까지 통과한 배치는 그 하나였다.
따라서 적격 배치 두 개의 Final p95 개선율을 이 시작에서 산출하지 않는다.

A0, A1 및 A4–A7은 측정 중 JIT가 있는 Agg를 골랐다.
이 선택의 등록 Regret은 100%다.
이 수치는 원시 Goodput이 100% 감소했다는 뜻이 아니다.
B6, B7 및 고정 B1은 5PD/3V를 골랐다.
B6은 이 셀의 동일 Native 짧은 Replay 대신 역사 Short 보정을 사용했다.
8GPU의 이전 적격 QPS 6.75 자료는 별도 보정이다.
그 수치를 이 비교의 부적격 Agg를 대신해 사용하지 않는다.
집계: `review/collect_broad68_confirm`.

## Broad M5: 34B Scoring Verifier와 TP 배치

Qwen3-14B와 Llemma Reward-34B를 BF16으로 실행했다.
물리 GPU 4–7에서 같은 Beam 2·매 Step 검증의 128요청을 사용했다.
Offered QPS는 3.25, Realized QPS는 2.5788 req/s였다.
다섯 Arm 모두 Warm 및 JIT 검사를 통과했다.
관측 길이가 짧아 지속 용량은 모두 `CAPACITY_UNCERTAIN`이다.

| 물리 배치 | Final p95 (s) | 60초 유효 완료 | 60초 완료 Goodput (답/s) | 정답 | V Queue 평균 (ms/Sequence) |
|---|---:|---:|---:|---:|---:|
| 2PD + 2V TP1 | 26.022 | 128/128 | 1.9222 | 100/128 | 7.937 |
| 2PD + 1V TP2 | 32.293 | 128/128 | 1.6725 | 100/128 | 528.069 |
| 1P/1D + 2V TP1 | 28.421 | 128/128 | 1.8423 | 102/128 | 7.716 |
| 1P/1D + 1V TP2 | 33.898 | 128/128 | 1.6532 | 101/128 | 479.200 |
| Agg 2개, 각각 G/V TP2 | 140.613 | 15/128 | 0.08764 | 97/128 | 4,702.043 |

같은 2PD에서 V를 두 개 복제한 배치의 p95는 한 TP2 V보다 19.42% 짧았다.
두 배치의 GPU 수와 V Rank당 명시 KV는 같았다.
V Worker당 Sequence 제한은 24개였다.
두 TP1 Worker의 논리 Sequence 제한 합계는 48개였다.
하나의 TP2 Worker는 24개였다.
따라서 이 차이는 이 구성의 배포 효과다.
Collective 통신에만 원인을 돌릴 수 없다.

적격 기준선 가운데 다음으로 높은 완료 Goodput은 1P/1D + 2V TP1이었다.
그 배치 대비 2PD + 2V TP1은 p95가 8.44% 낮았고 완료 Goodput이 4.33% 높았다.
네 적격 배치의 60초 완료 수는 모두 같았다.
이 Goodput 차이에는 Drain 길이 차이가 포함된다.
2PD + 2V TP1과 1P/1D + 2V TP1의 Paired 정확도 차이는 −1.56%p였다.
128문제의 95% CI는 [−6.25, +3.13]%p로 −3%p 비열등성을 확인하지 못했다.
어떤 배치도 절대 Interactive Decode 기준을 충족하지 못했다.

A0 및 A1, 역사 보정의 B6, 고정 B1이 같은 2PD + 2V TP1을 골랐다.
B7은 보류했다.
적격 고정 Hybrid 및 B6 대비 새로운 선택 효과는 없다.
메모리 때문에 제외한 단일 GPU G/V 상주는 평가한 다섯 배치의 성능 실패가 아니다.
집계: `review/final_broad`.

## Core 2GPU: 낮은 지속 부하의 두 독립 경계

M1과 M3 각각에서 같은 Trace의 네 배치를 N512로 실행했다.
M1의 Offered/Realized QPS는 2.15/2.0427이었다.
M3는 1.85/1.7819였다.
여덟 Arm 모두 Warm 및 JIT 검사를 통과했다.
측정한 Native Preemption은 0회였다.

| Pair, Deadline | 배치 | Final p95 (s) | Deadline 유효 완료 | 완료 Goodput (답/s) | 관측 상태 |
|---|---|---:|---:|---:|---|
| M1, 30초 | Agg DP2 | 28.818 | 490/512 | 1.8322 | STABLE_OBSERVED |
| M1, 30초 | PD/V | 20.022 | 512/512 | 1.9354 | STABLE_OBSERVED |
| M1, 30초 | P/DV | 113.605 | 49/512 | 0.1444 | UNSTABLE_OBSERVED |
| M1, 30초 | PV/D | 22.050 | 512/512 | 1.9037 | STABLE_OBSERVED |
| M3, 60초 | Agg DP2 | 45.542 | 511/512 | 1.6060 | STABLE_OBSERVED |
| M3, 60초 | PD/V | 58.125 | 492/512 | 1.4500 | CAPACITY_UNCERTAIN |
| M3, 60초 | P/DV | 260.734 | 52/512 | 0.1002 | UNSTABLE_OBSERVED |
| M3, 60초 | PV/D | 38.447 | 512/512 | 1.5964 | STABLE_OBSERVED |

M1에서는 고정 B1과 B6이 PD/V를 골랐다.
같은 시작에서 Agg 대비 p95는 30.52% 낮았고, 완료 Goodput은 5.64% 높았다.
그러나 정확도 차이는 −2.73%p였다.
256개 고유 문제의 95% CI [−5.27, −0.39]%p로는 −3%p 비열등성을 확인하지 못했다.
정답 Goodput도 PD/V 1.5158, Agg 1.5405답/s였다.
PD/V와 PV/D의 완료 수는 둘 다 512건이었다.
PD/V의 더 빠른 Drain은 등록 Goodput의 1.67% 차이를 만들었다.
A0는 적격 Agg를 골라 5.33% Regret이었다.
A6, A7 및 B7은 보류했다.

M3에서 A0와 B7은 같은 Agg를 골랐다.
고정 Hybrid 및 B6의 PD/V 대비 Agg의 p95는 21.65% 낮았다.
완료 Goodput은 10.76% 높았다.
256문제의 Paired 정확도 차이는 −1.17%p, 95% CI는 [−3.52, +1.17]%p였다.
Agg의 TBT p99는 PD/V의 약 2.00배였고, 양쪽 모두 절대 Decode 기준에 실패했다.
PV/D는 Agg보다 p95가 15.58% 낮고, 60초 완료 요청이 한 건 더 많았다.
등록 Goodput은 Agg가 더 높았으나 공통 분모에서 PV/D가 앞섰다.
단일 종료 구간의 분모 차이로 두 배치의 지속 최대 용량을 비교하지 않는다.
A6와 A7은 이 셀의 적격 배치도 보류했다.

두 셀의 짧은 Replay 예약은 GPU 사용 전에 대기 Timeout으로 끝났다.
A0 K=3 및 B6은 각각 모델 및 역사 보정으로 돌아갔다.
같은 예산의 실제 짧은 Replay를 끝낸 대조가 아니다.
원본과 집계: `review/core_boundary_confirm`.

## 4GPU 선택의 독립 R2: 비슷한 도착률에서도 짧은 비교가 놓친 V Queue

R1에서 고정한 2PD/2V, PV/PV/D/D 및 Agg DP4를 새 도착 Seed로 반복했다.
R2는 같은 1,024개 요청과 GPU 4–7을 사용했다.
세 배치 모두 Warm 및 JIT 검사를 통과했다.
세 배치의 Native Preemption은 0회였다.

| R2 배치 | Final p95 (s) | 30초 유효 완료 | 완료 Goodput (답/s) | Native V Queue 평균 (ms/Sequence) | 관측 상태 |
|---|---:|---:|---:|---:|---|
| Agg DP4 | 33.075 | 930/1,024 | 4.1194 | 28.922 | STABLE_OBSERVED |
| 2PD/2V | 20.534 | 1,024/1,024 | 4.6100 | 10.015 | STABLE_OBSERVED |
| PV/PV/D/D | 45.517 | 534/1,024 | 2.2049 | 1,956.485 | UNSTABLE_OBSERVED |

2PD/2V는 적격 Agg보다 p95가 37.92% 짧았고 완료 Goodput은 11.91% 높았다.
PV/PV/D/D는 이 시작에서 90% Reasoning 기준에 실패했다.
따라서 PV/PV/D/D 대비 차이는 적격 비교의 Speedup이 아니다.
2PD/2V도 기존 Interactive Decode 95% 기준에 미달했다.

사전 N64의 Realized QPS는 4.8777 req/s였다.
R2는 4.8835 req/s로 0.12% 더 높았다.
N64에서 두 Hybrid/Partial 배치가 모두 64/64건을 30초 안에 완료했다.
PV/PV/D/D의 등록 Goodput이 0.85% 높았다.
두 배치의 완료 수가 같았으므로 그 차이는 Drain 분모에서 왔다.
PV/PV/D/D의 V Queue 평균은 N64의 22.221 ms와 독립 R2의 1,956.485 ms로 달랐다.
서로 다른 문제 집합과 도착 Seed를 사용했다.
Horizon만 바꾼 인과 실험이 아니다.
비슷한 실현 부하에서도 짧은 유한 Goodput이 긴 부하의 적격성을 구분하지 못한 사례다.
출처: `review/r2_4g_prelim_0906` 및 봉인된 짧은 Replay.

## 4GPU 선택의 독립 시작 세 회

R1 이후에는 같은 세 배치만 반복했다.
선택기 재적합이나 재선택은 하지 않았다.
세 시작 모두 각 배치의 GPU는 4–7이었다.
원래 보류 문제를 사용했다.
도착 Seed와 배치 실행 순서를 바꿨다.
아홉 Arm 전부 Warm 및 JIT를 통과했다.

| 시작 | Realized QPS | Agg p95 / 30초 완료 | 2PD/2V p95 / 30초 완료 | B6 배치 p95 / 30초 완료 |
|---|---:|---:|---:|---:|
| R1 | 4.4258 | 30.674 s / 967 | 19.571 s / 1,024 | 25.383 s / 1,016 |
| R2 | 4.8835 | 33.075 s / 930 | 20.534 s / 1,024 | 45.517 s / 534 |
| R3 | 4.9436 | 33.859 s / 940 | 20.567 s / 1,024 | 45.793 s / 601 |

세 시작의 분모는 각각 1,024건이다.
2PD/2V와 Agg는 모두 세 시작에서 30초 Reasoning 자격과 관측 안정성을 충족했다.
2PD/2V의 Final p95를 Agg의 값으로 나눈 비율은 중앙값 0.621이었다.
독립 시작의 Bootstrap 95% CI는 [0.607, 0.638]이었다.
30초 완료 Goodput 비율은 중앙값 1.106 [1.070, 1.119]였다.
384개 고유 문제로 묶은 정확도 차이는 −0.12%p였다.
95% CI [−1.04, +0.83]%p는 사전 −3%p 비열등 기준을 통과했다.

B6의 PV/PV/D/D는 R2와 R3에서 불안정 관측이며 Reasoning 기준에 미달했다.
R3의 Native V Queue 평균은 PV/PV/D/D 1,721.766 ms, 2PD/2V 9.737 ms였다.
모든 Arm에서 Native Preemption은 0회였다.
세 시작 중 B6과 2PD/2V가 함께 적격인 비교는 R1 한 번이다.
두 부적격 시작을 포함한 지연 차이를 적격 기준선에 대한 개선율로 사용하지 않는다.

고정 Hybrid B1과 B7은 R1에서 같은 2PD/2V를 골랐다.
반복 결과는 이 배치의 이득을 지지한다.
동일 배치를 고른 기준선보다 새 선택기가 더 좋다는 결과가 아니다.
구 Interactive Decode 95% 기준은 모든 Arm이 놓쳤다.
반복은 원래 일곱 후보의 Restricted Oracle에 추가하지 않는다.
출처: `review/auto_4g_choice_confirmation/paired.json`.

## Core M1 3GPU: 검증 간격 4에서 Reasoning과 Interactive가 다른 배치를 고름

Beam 4, 검증 간격 4를 같은 GPU 0–2와 같은 128개 요청에 실행했다.
Offered QPS는 3.10, Realized QPS는 3.1931 req/s였다.
일곱 배치가 모두 Warm 및 JIT를 통과했다.
일곱 배치 모두 128/128건을 30초 안에 검증했다.
검증 후보 평균은 제공 요청당 6.930–6.945개였다.
Native V Queue 평균은 0.024–0.034 ms/Sequence였다.
이 유한 부하에서 지속 최대 용량을 판정하지 않는다.

| 배치 | Final p95 (s) | 30초 완료 Goodput (답/s) | Interactive 전체 통과 |
|---|---:|---:|---:|
| Agg DP3 | 15.094 | 2.5798 | 93/128 |
| 2PD/1V | 14.430 | 2.6345 | 115/128 |
| PD/V/V | 16.108 | 2.5231 | 88/128 |
| Full PDV | 14.473 | 2.5316 | 119/128 |
| P/DV/DV | 15.226 | 2.5166 | 98/128 |
| PV/D/D | 14.444 | 2.5366 | 125/128 |
| PV/PV/D | 15.209 | 2.5287 | 128/128 |

Reasoning의 등록 Goodput 최선은 2PD/1V였다.
Agg 대비 p95는 4.40% 낮았고 완료 Goodput은 2.12% 높았다.
A1, A0 K=3, B6 K=3, B7 및 고정 B1이 모두 이 배치를 골랐다.
A0 직접 예측은 적격 Agg로 Regret 2.08%였다.
Agg 대비 Paired 정확도 차이는 0.00%p였다.
128문제의 95% CI [−4.69, +4.69]%p로는 −3%p 비열등성을 확인하지 못했다.

Interactive에서 적격 배치는 PV/PV/D 및 PV/D/D였다.
PV/PV/D는 128/128건에서 기존의 모든 Token Gap 및 완료 기준을 충족했다.
이 기준의 완료 Goodput은 PV/PV/D 2.5287, PV/D/D 2.4771답/s였다.
같은 기준의 Agg는 1.8744답/s였지만 절대 적격 기준에는 미달했다.
Interactive 모델의 A0, A1, B6 역사 보정 및 B7은 적격 선택이 있었는데도 보류했다.
PV/PV/D의 실제 Decode 통과율은 100%였다.
A0는 42.52%, A1은 92.34%로 예측했다.
부하 수요를 반영한 A1도 사전 95% 제약에 못 미친다고 판단했다.
고정 Partial B3은 PV/D/D를 골랐다.
이 시작은 같은 Search에서 서비스 목적에 따라 적격 배치가 달라지는 실측이다.
검증 간격을 바꾼 것의 정확도 효과 또는 새 선택기의 개선으로 표시하지 않는다.
집계: `review/core_m1_g4_confirm`.

## Core M3 3GPU: 완료 수가 같을 때의 지연 차이

Qwen3-14B와 7B PRM을 GPU 0–2에 올렸다.
같은 Beam 4, 검증 간격 1과 N128 도착을 사용했다.
Offered QPS는 2.80이고 Realized QPS는 2.6621 req/s다.
다섯 배치 모두 Warm 및 JIT 기준을 통과했다.
다섯 배치 모두 128/128건을 60초 안에 검증했다.

| 배치 | Final p95 (s) | 60초 완료 Goodput (답/s) | 60초 정답 검증 Goodput (답/s) | 정답 |
|---|---:|---:|---:|---:|
| Agg DP3 | 39.731 | 1.74299 | 1.37533 | 101/128 |
| 2PD/1V | 28.837 | 1.74149 | 1.33333 | 98/128 |
| PD/V/V | 48.857 | 1.38595 | 1.10443 | 102/128 |
| Full PDV | 43.976 | 1.41735 | 1.08516 | 98/128 |
| P/DV/DV | 45.419 | 1.67944 | 1.25958 | 96/128 |

2PD/1V의 p95는 Agg 대비 27.42% 짧았다.
완료 Goodput은 등록 분모에서 0.086% 낮았다.
공통 분모에서 다섯 배치의 완료율은 같았다.
같은 문제의 두 답변을 짝지어 정확도 차이를 계산했다.
2PD/1V의 정확도 차이는 −2.34%p였다. 128문제의 95% CI는 [−6.25, +0.78]%p다.
−3%p 비열등성을 입증하지 못했다.
A0 K=3 및 B6 K=3는 모두 2PD/1V를 골랐다. A0 직접 예측은 Agg를 골랐다.
보정에서 이 모델 Pair의 3GPU 자료가 없어 고정 배치 선택기 일부와 B7은 보류했다.
고정 선택기의 보류는 실제 Agg 배치의 미실행이 아니다.
한 번의 시작이다. 지속 Capacity는 모두 불확실하다.
집계: `review/core_m3_3g_confirm`.

## Core M1 4GPU: Bursty Mixed Workload

같은 물리 GPU 4–7에서 Beam 307건과 BoN4 205건을 처리했다.
Offered QPS는 4.10, Realized QPS는 3.8761 req/s였다.
일곱 배치의 도착 Trace는 동일했다. 모두 Warm 및 JIT 기준을 통과했다.

| 배치 | Final p95 (s) | 30초 완료 | 완료 Goodput (답/s) | 지속 부하 |
|---|---:|---:|---:|---|
| Agg DP4 | 20.207 | 512/512 | 3.47941 | 안정 관측 |
| 3PD/1V | 16.575 | 512/512 | 3.47931 | 안정 관측 |
| 2PD/2V | 16.384 | 511/512 | 3.48647 | 안정 관측 |
| 1P/2D/1V | 17.919 | 512/512 | 3.44635 | 안정 관측 |
| 2PV/2D | 17.777 | 512/512 | 3.46675 | 안정 관측 |
| 1P/1D/2V | 73.344 | 260/512 | 1.42089 | 불안정 관측 |
| 2P/1D/1V | 74.692 | 263/512 | 1.42019 | 불안정 관측 |

2PD/2V는 Agg보다 p95가 18.92% 짧았다.
등록 완료 Goodput은 0.20% 높았다. 2PD/2V에서 연결 Reset 한 건을 실패로 셌다.
같은 관측 분모에서 512건을 완료한 네 적격 배치는 완료율이 같았다.
그중 지연이 가장 짧은 배치는 3PD/1V였다.
두 분모의 결과를 모두 보존했다. 등록 목적함수를 바꾸지 않았다.
A0 K=3, B1, B7은 등록 최선인 2PD/2V를 골랐다.
B6 K=3은 3PD/1V를 골랐다. Regret은 0.21%였다.
두 K=3 정책의 Short 후보는 모두 세 개를 실행했지만 두 개만 따로 적격이었다.
공통 Agg Short Arm은 측정 중 JIT가 있었다.
따라서 이 셀을 모든 후보가 적격인 Matched Replay 하위 집합에 넣지 않는다.

2PD/2V의 Paired 정답 차이는 Agg 대비 −1.76%p였다.
256개 고유 문제의 95% CI는 [−4.30, +0.78]%p였다.
−3%p 비열등성을 확인하지 못했다.
1P/1D/2V는 V Queue 평균이 2.636 ms였지만 D Queue가 2,168.524 ms였다.
1P/2D/1V에서는 D Queue가 15.414 ms였다.
P와 V의 배치도 함께 달랐다. 이 대조로 순수 D Replica의 효과를 확정하지 않는다.
집계: `review/core_m1_mixed_confirm`.

## 예약 실패 뒤 다시 기동한 데이터 및 Search 대조

원래 세 실행은 GPU 예약 전에 Lock Timeout으로 끝났다.
기존 봉인의 문제, Seed, 배치 및 GPU를 그대로 사용했다.
원래의 Lock 실패를 Model 결과로 처리하지 않았다.

| 조건 | 실제 도착률 | 요청 / 고유 문제 | 등록 최선 | 적격 결과 |
|---|---:|---:|---|---|
| M1 2GPU MATH-500, Beam 4, 간격 1 | 2.4198 req/s | 84 / 84 | PD/V | p95 23.115 s, 84/84건 @30 s, 1.69168답/s |
| M3 2GPU AIME 2026, Beam 4, 간격 1 | 1.4453 req/s | 128 / 30 | 없음 | Agg의 최대 60초 완료 96/128건 |
| M3 2GPU, Beam 4, 간격 4 | 2.8075 req/s | 128 / 128 | Agg DP2 | p95 25.872 s, 128/128건 @60 s, 1.98206답/s |

모든 셀의 네 배치가 Warm 및 JIT 기준을 충족했다.
각 셀은 독립 시작 한 번이다. 지속 Capacity는 확정하지 못했다.
이 세 셀의 B6는 역사 Short 보정이다. 새 Matched Replay는 없다.
실제 Science 및 SPEX-style 선택 대조는 Lock 대기에서 끝나 실행하지 못했다.
집계: `review/core_m1_math500_2g_confirm`, `review/core_m3_aime26_2g_confirm`, `review/core_m3_g4_2g_confirm`.

## Core M3 4GPU: 적격 Matched Replay의 반례

Beam 4와 검증 간격 2를 GPU 4–7에 고정했다.
Offered QPS는 3.30, 실제 도착률은 3.3987 req/s였다.
두 정책의 K=3 Short 후보 합집합 다섯 Arm을 모두 실행했다.
다섯 Short Arm이 Warm 및 JIT 기준을 통과했다.
이 Short 요청을 최종 N128에 재사용하지 않았다.

| 최종 배치 | Final p95 (s) | 60초 완료 | 60초 완료 Goodput (답/s) | 정답 |
|---|---:|---:|---:|---:|
| Agg DP4 | 27.380 | 128/128 | 2.27960 | 100/128 |
| 3PD/1V | 26.522 | 128/128 | 2.37900 | 99/128 |
| 2PD/2V | 28.548 | 128/128 | 2.22951 | 98/128 |
| 1P/2D/1V | 27.408 | 128/128 | 2.20210 | 100/128 |
| 1P/1D/2V | 42.949 | 128/128 | 1.76163 | 101/128 |
| 2PV/2D | 26.848 | 128/128 | 2.28020 | 97/128 |

여섯 최종 배치도 Warm 및 JIT 기준을 통과했다.
B6와 고정 Hybrid B1이 3PD/1V를 선택했다.
A0 K=3과 B7은 2PV/2D를 골랐다.
등록 분모의 Regret은 4.15%였다. 공통 분모에서는 완료 수가 같았다.
3PD/1V의 p95가 가장 짧았다. 해당 배치의 2PV/2D 대비 Paired 정답 차이는 +1.56%p [−2.34, +5.47]%p였다.
한 독립 시작의 반례다. 이 결과로 범용 배치 순위를 정하지 않는다.
집계: `review/core_m3_g2_4g_confirm`.
