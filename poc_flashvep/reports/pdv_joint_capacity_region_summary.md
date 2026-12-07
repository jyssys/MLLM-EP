# 고정 상주의 공동 처리 용량

## 검증 방식

두 모델을 같은 GPU에 상주시킨다.
Weight 및 KV 설정은 고정한다.
Native HTTP에 P, D, V의 단독 Wave를 먼저 제출한다.
같은 상주에서 P/D, P/V, D/V 및 P/D/V의 조합을 실행한다.
비교 대상은 같은 조건의 Host 완료 단위다.
물리 Kernel 시간이나 HBM 사용량으로 바꾸지 않는다.

공동 부하는 단독 Wave 처리율의 정규화 수요를 사용한다.
실제로 시험한 관측 점만 기록한다.
측정하지 않은 구간을 적격 영역으로 채우지 않는다.
Window 시작 전에 제출한 작업이 내부에서 완료될 수 있다.
그 경우 완료 수가 같은 Window의 제출 수를 넘을 수 있다.
이는 100%를 넘는 GPU Utilization이 아니다.

## M3의 Batch 대조

Qwen3-14B 및 Qwen2.5-Math-PRM-7B를 사용했다.
동일 Typical 입력 묶음의 고정 상주 조건이다.
아래 단독 Wave는 GPU 5의 Batch 32 공동 대조와 같은 실행에 있다.
각 측정 조건에서 Wave 9/9개가 성공했다.

| 단계 | 단위 | Batch 8 | Batch 32 |
|---|---|---:|---:|
| P | 입력 Token/s | 14,502.20 | 22,925.79 |
| D | 생성 Token/s | 625.13 | 2,175.84 |
| V | 후보/s | 108.38 | 159.91 |

D 입력 Context는 129 Tokens다.
D의 양의 Client TBT p99는 12.440 ms에서 16.125 ms가 됐다.
위 처리율과 TBT를 분리한다.
배치가 커지면 처리율이 늘 수 있지만 토큰 간 지연도 변한다.

P/D/V 혼합의 정규화 압력 1.30에서 Batch 32 제출을 시험했다.
내부에서 P 입력 148,320개 중 129,780개에 해당하는 작업이 완료됐다.
D 완료는 제출 20,480개 중 19,456개에 해당한다.
V는 내부 제출 후보 1,536개와 완료 후보 1,568개를 관측했다.
단독 Batch 32 처리율을 함께 달성한다고 가정할 수 없다.
이 점은 유한 부하 관측이며 무한 시간 경계가 아니다.

원본은 `m3_phase_envelope_b32/joint_capacity.json.gz`다.
별도 GPU 7의 Batch 8 공동 대조는 `m3_phase_envelope_typical/joint_capacity.json.gz`다.
두 공동 대조의 GPU와 관측 기간이 다르다.
공동 차이를 Batch의 순수 인과 효과로 해석하지 않는다.

## M1의 제출 폭 32와 유한 Window 반례

GPU 3에서 M1 모델 두 개를 고정 상주시켰다.
같은 실행에서 단독 Typical Wave의 제출 폭을 8과 32로 바꿨다.
각 조건의 Wave 9/9개가 성공했다.

| 단계 | 단위 | 제출 폭 8 | 제출 폭 32 |
|---|---|---:|---:|
| P | 입력 Token/s | 19,103.77 | 35,874.78 |
| D | 생성 Token/s | 1,026.16 | 3,286.11 |
| V | 후보/s | 95.08 | 147.39 |

D의 입력은 129 Tokens다.
P의 평균 입력은 두 조건에서 약 193 Tokens다.
V의 평균 입력은 약 220 Tokens다.
이 값은 고정 입력의 Native Client 처리율이다.
제출 폭과 실제 Engine Batch를 같다고 가정하지 않는다.

제출 폭 32의 공동 대조는 26초씩 부하를 제공했다.
P/D/V 혼합 압력 0.95의 세 내부 창에서 P Wave는 24개 제출, 21개 완료였다.
마지막 경계에 P Wave 3개가 남았다.
압력 1.30에서는 P Wave 27개를 제출했고 내부 완료도 27개였다.
낮은 한 점의 실패와 높은 한 점의 통과로 단조 Capacity 경계를 만들 수 없다.
유한 도착과 구간 경계가 공동 판정에 영향을 준다.

원본은 `m1_phase_envelope_b32/joint_capacity.json.gz`다.
별도 제출 폭 8 공동 대조는 GPU 6에서 실행했다.
장소와 관측 시간도 달라 두 공동 대조를 Batch만의 인과 대조로 보지 않는다.

### GPU 3의 같은 입력 대조

제출 폭 8을 GPU 3에서 다시 측정했다.
폭 32와 같은 모델, Source SHA, Seed 및 26초 부하 설정을 사용했다.
두 조건은 별도의 Native 시작이다.
정규화 압력은 각 제출 폭의 단독 처리율을 기준으로 한다.
같은 압력이 같은 절대 Wave 도착률을 뜻하지 않는다.

| 공동 압력 | 제출 폭 | P 제출 → 완료 | D 제출 → 완료 | V 제출 → 완료 |
|---:|---:|---:|---:|---:|
| 0.95 | 8 | 39 → 40 | 38 → 38 | 74 → 75 |
| 0.95 | 32 | 24 → 21 | 26 → 26 | 17 → 17 |
| 1.30 | 8 | 58 → 58 | 43 → 41 | 102 → 101 |
| 1.30 | 32 | 27 → 27 | 33 → 33 | 44 → 46 |

수는 P/D/V 혼합의 세 내부 창에서 집계한 Wave다.
창 밖에서 시작한 Wave가 내부에서 완료될 수 있다.
따라서 완료 수가 같은 창의 제출 수를 넘을 수 있다.
같은 GPU에서도 정규화 압력 하나로 부하 모양과 완료를 결정할 수 없다.
폭 8의 재측정은 별도 통제다.
보정 선택기의 표본을 추가했다는 이유로 성능이 좋아졌다고 주장하지 않는다.
원본은 `m1_phase_envelope_matched_b8_g3/joint_capacity.json.gz`다.

## 같은 상주 상태에서 활성 V 개수만 바꾼 대조

M1의 Generator는 GPU 4–5, V는 GPU 6–7에 상주시켰다.
모델 복제, 전체 KV, Sequence 제한 및 GPU 집합을 고정했다.
하나의 Native 시작에서 V Routing만 변경했다.
두 V 활성, GPU 6만 활성, GPU 7만 활성, 두 V 활성 순서로 실행했다.
네 Arm은 같은 Beam4 및 매 Step 검증의 N512 Trace를 사용했다.
Offered QPS는 4.50, 실제 도착률은 4.340 req/s였다.
모든 Arm이 Warm-up과 Shape JIT 검사를 통과했다.
Native Preemption은 0건이었다.

| 활성 V | Final p95 (s) | 30초 완료 | Native V Queue 평균 (ms) | G의 32 Tokens 이하 Iteration | 내부 창 완료/도착 |
|---|---:|---:|---:|---:|---:|
| 두 개, 처음 | 21.047 | 512/512 | 17.30 | 10,265/28,178 (36.43%) | 353/350 |
| GPU 6만 | 76.597 | 106/512 | 4,798.46 | 31,088/42,682 (72.84%) | 189/350 |
| GPU 7만 | 75.649 | 108/512 | 4,728.37 | 31,130/42,376 (73.46%) | 187/350 |
| 두 개, 마지막 | 21.093 | 512/512 | 18.92 | 10,354/28,120 (36.82%) | 352/350 |

두 V Arm은 모두 `STABLE_OBSERVED`였다.
한 V Arm은 모두 `UNSTABLE_OBSERVED`였다.
한 V에서 G의 평균 Native Queue는 0.45–0.55 ms로 줄었다.
두 V를 쓸 때는 4.34–5.36 ms였다.
그러나 한 V에서 Final p95는 더 길었다.
요청당 평균 채점은 네 Arm에서 54.80–54.96개였다.
G의 전체 Native Iteration Token Sum은 3.221–3.231 M이었다.

V 자원을 줄였을 때 G의 작은 Iteration 비중이 늘었다.
G는 같은 Weight와 KV를 유지했다.
이 대조는 V 처리 용량이 별도 G Worker의 실행 모양도 바꿀 수 있음을 지지한다.
Native Iteration의 Token 수는 계산한 Prompt와 생성 Token의 합이다.
Sequence Batch Size, 물리 D Idle 및 GPU Kernel 시간과 다르다.
기존 Interactive의 Decode 통과 수는 실행 순서대로 115, 150, 161, 116건이었다.
분모는 각각 512건이다.
네 Arm 모두 95% Decode 기준에 미달했다.
모든 Arm에서 풀링한 TBT p99는 34 ms보다 작았다.
풀링한 p99는 요청별 모든 양의 Gap에 적용하는 기준을 대신하지 않는다.
한 Native 시작의 앞뒤 대조는 Drift를 확인하는 데 썼다.
독립 시작의 재현이나 Feedback Feature만의 예측 이득은 아니다.

원본: `m1_dev_resident_4g`.
집계: `review/m1_resident_0030/runs.json`.
Figure: `fig06b_fixed_residency_v_count`.

### 활성 Generator 개수의 별도 대조

같은 M1의 네 Worker를 상주시켰다.
V 두 Worker는 항상 활성 상태였다.
BoN4, Constant QPS 3.50 및 N512 Trace에서 Generator Routing만 바꿨다.
두 Generator를 쓴 첫 Arm은 512/512건을 30초 안에 검증했다.
GPU 4만 쓴 Arm은 185/512건, GPU 5만 쓴 Arm은 181/512건이었다.
한 Generator에서 평균 Generator Queue는 31,582.27 ms와 32,207.68 ms였다.
평균 V Queue는 각각 4.01 ms와 3.29 ms였다.
두 Generator Arm의 평균 V Queue는 3.98 ms였다.

두 Generator Arm은 측정 중 JIT가 4건 발생해 `DIAGNOSTIC`이다.
단독 Generator의 두 Arm에서는 JIT가 없었다.
이 비교로 Generator 개수 변경의 적격 성능 이득을 판정하지 않는다.
위 V Routing 대조와 Search 및 QPS가 다르다.
따라서 양방향 상호 작용이 다르다는 결론에도 사용하지 않는다.

원본: `m1_dev_genroute_4g`.
집계: `review/m1_genroute_0044/runs.json`.

## 같은 상주 대조의 후속 생성 Gate

M1·QPS 4.50의 네 Route Arm을 다시 분석했다.
각 Arm의 Offered는 512건이었다.
같은 내부 82.419초의 활성 도착 구간을 사용했다.
Branch DAG에서 후속 Generator Event의 선행 조건인 Blocking V만 셌다.
같은 요청의 Generator 실행 구간과 겹치는 시간은 제외했다.
최종 평가만 하고 다음 생성이 없는 V는 제외했다.

| 활성 V | 전체 유효 검증 | 평균 미종료 요청 | 후속 V Gate 중인 평균 요청 | 해당 Gate의 요청 시간 비중 |
|---|---:|---:|---:|---:|
| 2개, 첫 Arm | 512/512 | 42.65 | 4.14 | 9.70% |
| GPU 6만 | 511/512 | 149.29 | 115.41 | 77.31% |
| GPU 7만 | 509/512 | 148.51 | 114.51 | 77.10% |
| 2개, 마지막 Arm | 512/512 | 43.25 | 4.55 | 10.51% |

네 Arm 모두 내부 관측 구간 내내 다른 요청의 Native Generation Stream이 하나 이상 있었다.
한 요청의 V 대기와 전체 D가 완전히 놀고 있는 상태를 구분해야 한다.
Stream이 열려 있다는 사실은 GPU가 계속 계산했다는 뜻이 아니다.
V Gate는 과거 Trace의 DAG로 계산했다.
아직 끝나지 않은 요청의 미래 의존성을 배치 예측 입력으로 사용하지 않았다.
이 실험은 물리 Weight와 KV를 유지한 한 Native 시작의 앞뒤 대조다.
Feedback 구조 자체를 바꾼 독립 인과 실험은 아니다.

감사: `review/m1_resident_feedback_0324/host_gates.json`.
그림: `fig06c_verifier_gate_residency`.

## 반례: 과부하가 항상 Verification 병목은 아니다

다른 3GPU M1 보정에서 Offered QPS 4.65 및 N512를 고정했다.
세 비교 Arm은 관측한 부하에서 모두 `UNSTABLE_OBSERVED`였다.
동일 물리 GPU 및 동일 도착 Trace를 사용했다.
배치에 따라 Generator 및 Verifier Replica 수가 다르다.
Full PDV는 측정 중 JIT가 있어 이 표에 넣지 않았다.

| 배치 | Gate의 요청 시간 비중 | Native G 평균 Queue (ms) | Native V 평균 Queue (ms) |
|---|---:|---:|---:|
| Agg DP3 | 9.94% | 799.47 | 105.02 |
| 2PD/1V | 78.63% | 0.79 | 4,840.49 |
| 1PD/2V | 0.96% | 5,208.07 | 2.10 |

Gate는 같은 세 내부 Window에서 계산했다.
Native Queue 평균은 각 실행 구간의 누적 Histogram에서 얻었다.
1PD/2V에서는 V Gate가 적었지만 미종료 요청의 평균 수가 194.04개였다.
2PD/1V에서는 172.22개였다.
미종료 수와 Search 모양만으로 어느 단계가 밀리는지 구분하지 못한다.
이 표는 물리 GPU 병목보다 Host에서 관측한 지연 위치를 보여준다.

감사: `review/m1_pressure_feedback_0326/host_gates.json`.
그림: `fig10b_feedback_bottleneck_counterexample`.

## 같은 Scoring 작업에서 도착 Burst만 바꾼 대조

이 결과는 `MEASURED_MICROBENCHMARK / FIXED_REPLAY`다.
GPU 3의 Native Qwen2.5-Math-PRM-7B로 이전 Live Beam의 실제 입력을 점수화했다.
Qwen3-8B도 같은 GPU에 상주시켰다.
이 대조에서 Generator는 실행하지 않았다.
GPU, Weight, KV 설정, Scoring 후보 순서 및 HTTP 제출 폭 8을 고정했다.

30초 Window 안의 예정 도착만 바꿨다.
일정 도착에서는 Group을 고르게 제출했다.
Burst에서는 0.50초마다 그 구간의 같은 Group을 동시에 제출했다.
80후보/s에서 각 Arm은 같은 300개 Group 및 입력 528,877 Tokens를 사용했다.
120후보/s에서 각 Arm은 같은 450개 Group 및 입력 793,368 Tokens를 사용했다.
각 부하에서 두 조건을 앞뒤 교차했다.
한 Native 시작에서 여덟 Arm을 측정했다.
측정 구간에 기록된 Shape JIT가 없었다.

| 평균 후보/s | Group p95, 일정 도착 (ms) | Group p95, Burst (ms) | Native 평균 Queue, 일정 도착 (ms) | Native 평균 Queue, Burst (ms) |
|---:|---:|---:|---:|---:|
| 80 | 82.50–84.29 | 278.57–288.33 | 0.037–0.039 | 53.05–53.32 |
| 120 | 73.79–83.29 | 408.23–412.12 | 0.030–0.033 | 104.69–105.51 |

모든 Arm에서 예정 Window 끝까지 모든 후보를 평가했다.
120후보/s의 Burst에서 Native Iteration당 평균 Token은 2,707.74–2,745.22개였다.
같은 부하의 일정 도착에서는 888.43–910.87개였다.
Native Prefix Query와 Preemption은 0건이었다.
모든 Group은 Score Contract를 통과했다.
같은 입력의 PRM 출력 최대 절대 차이는 0.005861이었다.
따라서 점수가 비트 단위로 같다고 가정하지 않는다.

후보/s와 전체 완료가 같아도 검증 응답 Tail은 다르다.
이는 실제 Scoring의 도착 타이밍 효과다.
이 대조는 D–V Feedback Loop, Live Search 품질, Placement 순위 또는 GPU Kernel 시간을 측정하지 않는다.
Burst를 기존 모델에 넣어서 최종 선택이 개선됐다는 증거가 아니다.
원본: `m1_fixed_replay_v_arrival_burst_g3/{native_burst.json.gz,native_burst_summary.json}`.
그림: `fig10d_fixed_verifier_burst`.

### 같은 상주 및 V 도착에서 Generator 실행을 켠 대조

별도 Native 시작 한 번에서 같은 M1 Weight 및 KV 설정을 유지했다.
120후보/s를 여덟 Arm 모두에 제공했다.
모든 Arm에서 동일한 V 입력과 Group 폭을 사용했다.
활성 Generator에는 30초간 동일한 Hot-prompt 요청 240개를 8개/s로 제출했다.
각 Generator 요청은 64 Tokens를 생성했다.
활성 Arm 네 개 모두 240/240건을 완료했다.
이 작업에는 짧은 Generator Prompt 처리도 있을 수 있다.
순수 Decode Kernel을 분리한 대조가 아니다.

| V 도착 | Generator 실행 | V 응답 Group p95 (ms) | Native 평균 V Queue (ms) | 30초 내 V 후보 완료 |
|---|---|---:|---:|---:|
| 일정 | OFF | 65.51–66.64 | 0.031–0.032 | 3,592–3,600 / 3,600 |
| 일정 | ON | 6,090.18–6,243.14 | 3,312.39–3,443.46 | 2,840–2,864 / 3,600 |
| Burst | OFF | 402.40–414.75 | 104.68–106.10 | 3,584–3,600 / 3,600 |
| Burst | ON | 6,295.22–6,691.87 | 3,497.71–3,869.41 | 2,824–2,856 / 3,600 |

범위는 조건별 두 Arm의 실측 최솟값과 최댓값이다.
V Queue는 Native의 Sequence 평균이다.
Group p95는 클라이언트가 받은 유효 응답만 센다.
활성 Generator의 양의 TBT p99는 일정 V 도착 27.50–27.94 ms 및 Burst 27.97–34.19 ms였다.
D-only 기준은 이 대조에 없다.
Shape JIT와 V Preemption은 기록되지 않았다.

여덟 Arm 가운데 세 Arm에 합계 네 Group의 `ServerDisconnectedError`가 있었다.
누락을 응답 지연 값으로 바꾸지 않았다.
30초 완료의 분모에는 그대로 남겼다.
활성 Generator의 일정 도착 두 Arm에서는 미완료 Group이 모두 Drain 뒤에 유효 완료됐다.
그 조건에서 큰 응답 Tail은 연결 종료가 없어도 관측됐다.
이 실험만으로 커널 실행 및 HBM 요인을 구분하지 못한다.
Source: `m1_fixed_replay_v_arrival_burst_decode_g3/{native_burst.json.gz,native_burst_summary.json}`.

### HTTP 연결 재사용을 끈 별도 시작

새 Native 시작에서 같은 Script, GPU, 입력 순서, 도착률 및 Candidate 수를 사용했다.
HTTP Connector에서 연결 재사용을 끄는 플래그만 바꿨다.
여덟 Arm 각각의 유효 완료는 450/450 Group이었다.
연결 종료로 빠진 Group은 없었다.

| V 도착 | Generator 실행 | V 응답 Group p95 (ms) | 30초 내 V 후보 완료 |
|---|---|---:|---:|
| 일정 | OFF | 75.51–79.03 | 3,592–3,600 / 3,600 |
| 일정 | ON | 6,101.42–6,238.69 | 2,840–2,864 / 3,600 |
| Burst | OFF | 407.55–414.33 | 3,600 / 3,600 |
| Burst | ON | 6,409.44–6,600.29 | 2,840–2,856 / 3,600 |

활성 Generator의 네 Arm에서 240/240 요청이 완료됐다.
일정 V 도착의 D TBT p99는 26.41–28.31 ms였다.
Burst V에서는 26.18–27.75 ms였다.
두 Native 시작을 비교하면 Burst 자체가 D TBT를 높였다는 방향은 반복되지 않았다.
반면 활성 Generator와 함께 실행된 V의 Tail 증가는 두 전송 설정에서 재현됐다.
이 비교에서는 시작과 전송 설정이 함께 바뀌었다.
연결 오류 때문에 V 지연이 전부 발생했다고 보지 않는다.
이 결과는 Native 동시 실행의 간섭 대조다.
물리 자원별 인과 분해나 Live Search의 최종 성능은 아니다.
원본: `m1_fixed_replay_v_arrival_close_http_g3/{native_burst.json.gz,native_burst_summary.json}`.
그림: `fig10e_verifier_colocation_timing`.

### 낮은 V 부하의 반례

같은 GPU, 동일 상주 설정 및 HTTP 연결 재사용 OFF로 새로 시작했다.
Generator 요청은 이전과 같이 활성 Arm당 240개였다.
V의 평균 도착률만 80후보/s 조건으로 낮췄다.
각 Arm은 후보 2,400개와 입력 528,877 Tokens를 사용했다.
조건마다 두 Arm을 실행했다.
모든 V Group이 유효 완료됐다.
모든 활성 Generator Arm에서 240/240건을 완료했다.

| V 도착 | Generator 실행 | V 응답 Group p95 (ms) | Native 평균 V Queue (ms) | 30초 내 V 후보 완료 |
|---|---|---:|---:|---:|
| 일정 | OFF | 77.66–84.13 | 0.037–0.043 | 2,400/2,400 |
| 일정 | ON | 133.67–137.50 | 0.044–0.047 | 2,392/2,400 |
| Burst | OFF | 277.51–277.67 | 53.53–55.06 | 2,400/2,400 |
| Burst | ON | 490.03–492.78 | 107.35–109.04 | 2,392–2,400 / 2,400 |

80후보/s의 활성 Generator 조건은 후보의 99.67–100%를 30초 안에 처리했다.
같은 Generator 설정의 120후보/s 조건은 78.89–79.56%를 처리했다.
80후보/s에서도 Tail 지연은 달라졌지만 높은 부하만큼 완료가 밀리지 않았다.
단일 고정 Colocation 감속 비율은 두 부하를 모두 표현하지 못한다.
두 Scoring 부하는 별도 Native 시작이며 정확한 용량 경계를 찾은 것은 아니다.
원본: `m1_fixed_replay_v80_arrival_decode_g3/{native_burst.json.gz,native_burst_summary.json}`.
그림: `fig10f_fixed_colocation_load_boundary`.
