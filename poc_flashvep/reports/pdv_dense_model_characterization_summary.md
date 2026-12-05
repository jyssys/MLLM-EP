# Dense Generator와 검증기의 실행 특성

## MATH-500 저부하 Screening

아래 표는 실제 Native vLLM Online 실행을 요약한다.
배치는 모두 2GPU `(PD)(V)`다.
PD는 하나의 Generator Worker다.
따라서 이 표에서 P와 D의 물리 수요를 분리할 수 없다.
시간은 완료 답변의 노출된 Host 경로에 대한 평균이다.
RPC에는 서버 대기와 응답 전송이 포함된다.

| Pair | Search | Offered req/s | 완료 / Offered | 검증 완료 | Final p95 (s) | PD (s) | V (s) | Coordinator 등 (s) | 검증 그룹 / 후보 중앙값 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1: 8B + 7B PRM | Beam 4, 간격 1 | 0.75 | 32/32 | 32 | 17.141 | 6.047 | 0.685 | 0.427 | 9 / 55 |
| M2: 8B + ThinkPRM | Beam 2 Pilot | 0.20 | 16/16 | 16 | 210.043 | 3.896 | 137.478 | 0.056 | 3 / 7 |
| M3: 14B + 7B PRM | Beam 4, 간격 1 | 0.75 | 32/32 | 32 | 27.079 | 10.069 | 0.653 | 0.793 | 9 / 55 |
| M4: 14B + ThinkPRM | Beam 2, 간격 1 | 0.20 | 16/16 | 16 | 165.111 | 6.684 | 85.555 | 0.053 | 3 / 7 |
| M5: 14B + Llemma 34B | Beam 2, 간격 1 | 0.75 | 32/32 | 32 | 25.050 | 9.078 | 1.766 | 0.189 | 9 / 31 |

M2와 M4에서 V RPC가 노출 경로의 대부분을 차지했다.
이 결과는 물리 GPU-seconds의 비율을 뜻하지 않는다.
M2에서는 Critique 20개와 요청 7건이 Cap의 영향을 받았다.
M4에서는 Critique 25개와 요청 8건이 Cap의 영향을 받았다.
이 요청도 설정된 후속 Yes/No 판정을 받았다.
Cap 없는 결과는 별도의 민감도 지표로 집계한다.

M5의 Scoring V는 이 표에서 Host 경로의 지배 단계가 아니다.
이 사실만으로 더 높은 QPS에서 V가 병목이 아니라고 결론낼 수 없다.
M2와 M4의 Horizon은 위 Scoring PRM Arm의 Horizon보다 짧다.
행 사이의 차이를 같은 Search Policy에서 모델만 바꾼 효과로 해석하지 않는다.

M2 Pilot에는 Worker별 Warm-up 전 Native Counter가 없다.
나머지 네 개 표본에서는 측정한 Worker의 Warm-up RPC와 Prompt Counter 증가를 확인했다.
모두 Screening이다. 새 배치의 성능 이득이나 품질 비열등성을 입증하지 않는다.

## 원시 실행 위치

| Pair | Raw Evidence |
|---|---|
| M1 | `m1_dense_calibration/pd_v/beam4_g1_low.json.gz` |
| M2 | `pilot_m2_pd_v/pd_v/beam2_low.json.gz` |
| M3 | `m3_screen_pair/pd_v/beam4_g1_low.json.gz` |
| M4 | `m4_characterization/pd_v/beam2_g1_low.json.gz` |
| M5 | `m5_characterization/pd_v/beam2_g1_low.json.gz` |

위 경로의 기준은 이번 실험의 Raw 디렉터리다.
각 파일의 모델 Revision, 검색 파라미터, 도착 Trace, 종료 이유와 후보 길이를 따로 보존한다.

### 길이 분포

같은 저부하 Screening의 입력 및 출력이다.
각 셀은 p50 / p95 / p99 / 최대값이다.
초기 입력과 전체 Generator 출력의 단위는 요청당 Token이다.
전체 생성에는 최종 답변에서 쓰지 않은 후보도 포함한다.
V 입력의 단위는 점수화한 후보당 Token이다.

| Pair | 초기 Generator 입력 | 전체 Generator 출력 | 후보당 V 입력 |
|---|---:|---:|---:|
| M1 | 78.0 / 123.15 / 198.72 / 226 | 1,449.0 / 3,101.50 / 3,632.67 / 3,770 | 184 / 381 / 576.48 / 2,155 |
| M2 | 72.5 / 104 / 106.40 / 107 | 558.5 / 1,270.75 / 1,294.15 / 1,300 | 133 / 754.25 / 1,400.48 / 1,475 |
| M3 | 78.0 / 123.15 / 198.72 / 226 | 1,539.5 / 3,253.15 / 3,835.31 / 4,021 | 187 / 410 / 516 / 2,068 |
| M4 | 72.5 / 104 / 106.40 / 107 | 598.0 / 1,335.25 / 1,609.45 / 1,678 | 132 / 829.25 / 1,322.43 / 2,051 |
| M5 | 78.0 / 123.15 / 198.72 / 226 | 921.0 / 2,453.70 / 2,679.39 / 2,720 | 185 / 483.15 / 854.27 / 2,534 |

M2 및 M4의 Critique 출력 중앙값은 후보당 각각 1,607 및 1,545 Tokens다.
각 p95, p99 및 최대값은 4,086 Tokens다.
V 판정의 입력 및 출력과 Critique 출력은 별도 지표다.
초기 입력이 짧아도 V에는 생성한 Reasoning Context가 쌓인다.
이 Token 수를 곧바로 GPU Service Demand로 쓰지 않는다.

## 34B Scoring Verifier의 물리 Kernel 대조

별도 Native Microbenchmark에서 Llemma Reward-34B를 GPU 7에 상주시켰다.
실제 M5 Beam 실행에서 가져온 Token 입력을 사용했다.
각 입력 길이와 Batch 조건을 24회 반복했다.
Clean/Profile/Clean의 p50 및 p95 차이가 모두 5% 이내인 6/12개 조건을 해석한다.
전체 Search의 V Service Demand로 합산하지 않는다.

| 입력 구간 | Batch | 평균 입력 Token / 후보 | Kernel Active p95 (ms / Batch) |
|---|---:|---:|---:|
| Short | 1 | 78.4 | 27.760 |
| Short | 32 | 73.0 | 266.932 |
| Long | 2 | 797.9 | 308.356 |
| Long | 8 | 681.9 | 723.104 |
| Long | 16 | 696.0 | 1,347.939 |
| Long | 32 | 708.5 | 2,602.529 |

Batch별 입력 길이가 다르므로 이 표를 동일 입력의 Scaling Law로 사용하지 않는다.
긴 입력의 Batch 시간이 증가하더라도 후보당 Kernel 시간이 같은 비율로 증가하지는 않았다.
GPU 7 단독, Native STEP Pooling, BF16 및 APC OFF 조건에 한정한다.
원자료는 `profile_v_m5_gpu7/scoring_profile.json`이다.

같은 모델을 별도 ProcessBench 수학 128문제에 적용했다.
첫 오답 Step 또는 무오류 판단의 Exact Match는 59/128이었다.
오류 검출 이진 F1은 0.5049였다.
TP 26, FP 3, FN 48, TN 51이다.
고정 0.5 Score Threshold를 사용했다.
이는 Verifier의 독립 진단이다. MATH-500 Search의 답변 정확도가 아니다.
원자료는 `profile_v_m5_gpu7/processbench.json.gz`다.

7B PRM도 같은 ProcessBench Manifest의 128문제를 실행했다.
두 Verifier는 같은 0.5 Score Threshold를 사용했다.
7B PRM은 첫 오답 또는 무오류를 110/128문제에서 정확히 찾았다.
오류 검출 F1은 0.9589였다.
TP 70, FP 2, FN 4, TN 52다.
두 Checkpoint의 Threshold Calibration은 따로 최적화하지 않았다.
따라서 34B의 수치가 낮다는 사실을 모든 작업에서 더 약한 Verifier라는 결론으로 확대하지 않는다.
이 결과에서 M5는 검증 계산량을 보는 대형 스트레스 대조로 사용한다.
7B 원자료는 `m1_secondary/pd_v/processbench128.json.gz`다.

## 8B Decode와 7B Scoring의 단독 계측

8B Generator를 GPU 7에서 단독 실행했다.
129 Token 입력에 Warm Prefix를 적용했다.
각 Sequence는 32 Token을 생성했다.
세 계측 구간 모두 APC Hit Token 비중은 99.22%였다.
측정에는 남은 입력과 첫 출력 계산이 포함된다.

| Native 작업 | Batch | 평균 입력 Token | Kernel Active p95 (ms / Batch) |
|---|---:|---:|---:|
| 8B Hot-prefix Decode | 4 | 129.0 | 225.745 |
| 8B Hot-prefix Decode | 16 | 129.0 | 231.569 |
| 7B Scoring, Short | 4 | 89.0 | 14.913 |
| 7B Scoring, Long | 1 | 488.6 | 20.435 |
| 7B Scoring, Long | 8 | 522.3 | 114.283 |
| 7B Scoring, Long | 32 | 544.4 | 395.252 |

Decode의 2/2개 조건과 Scoring의 6/12개 조건이 Observer Gate를 통과했다.
표는 Scoring의 적격 조건 중 일부를 표시한다.
서로 다른 입력, Batch 및 연산 경로를 비교한다.
이 수치의 합은 실제 요청의 P/D/V 수요 또는 Kernel Overlap이 아니다.
원자료는 `physical_m1_d_isolation/physical.json` 및 `profile_v_m1_gpu7/scoring_profile.json`이다.

## ThinkPRM의 Critique와 Verdict 분리

같은 ThinkPRM-14B Worker를 GPU 7에서 단독 실행했다.
M2와 M4의 실제 검증 Token 입력과 출력 길이를 가져왔다.
각 조건은 서로 다른 후보 8개를 처리했다.
Critique 길이의 상한은 1,024 Token이다.
원래 Online Search의 자연 종료 또는 품질을 재현하지 않는다.
표의 시간은 클라이언트 관측 중앙값이다.

| 입력 원본 | 제출 Width | Critique 출력 중앙값 | Critique 첫 Token (ms) | Critique 첫 Token 이후 (s) | Verdict 첫 Token (ms) |
|---|---:|---:|---:|---:|---:|
| M2 | 1 | 773.5 | 75.944 | 9.089 | 90.706 |
| M2 | 4 | 773.5 | 127.045 | 9.089 | 235.435 |
| M4 | 1 | 714.5 | 76.233 | 8.235 | 59.303 |
| M4 | 4 | 714.5 | 99.727 | 8.325 | 168.381 |

Verdict는 한 Token을 생성한다.
따라서 첫 Token 이후의 생성 구간은 없다.
Critique는 별도의 Autoregressive Decode를 실행한다.
이 관측은 Scoring PRM과 Generative Verifier의 요구사항이 다르다는 근거다.
물리 GPU Service Demand 비율을 제공하지 않는다.
Width는 Client가 함께 제출한 후보 수다.
Native Scheduler의 실제 Kernel Batch Size와 동일하다고 단정하지 않는다.
원자료는 `think_isolated_controls/{source_1,source_2}.json.gz`다.

### M2: 같은 QPS에서 Search와 배치 변화

Qwen3-8B와 ThinkPRM-14B를 2GPU에서 실행했다.
각 셀은 같은 32문제, Seed 및 도착 Trace를 썼다.
Offered QPS 0.18, 실현 도착률 0.195 req/s다.
Beam은 최대 8개 의미 단계를 실행했다.
Critique 상한은 4,096 Tokens다.

아래 각 셀은 Final p95 초와 유효한 120초 검증 완료 수다.
p95는 실제 완료한 요청으로 계산했다.
모든 완료율의 Offered 분모는 32다.

| Search | Agg DP2 | PD/V | P/DV | PV/D |
|---|---:|---:|---:|---:|
| BoN2, 최종 검증 | 123.291 · 29/32 | 73.112 · 32/32 | 148.541 · 27/32, JIT 진단 | 72.186 · 32/32 |
| Beam 2, 간격 2 | 387.738 · 4/32, JIT 진단 | 403.395 · 0/32 | 404.258 · 0/32 | 407.203 · 0/32 |
| Beam 2, 간격 4 | 269.742 · 11/32 | 216.853 · 16/32 | 346.038 · 2/32 | 208.303 · 17/32 |

BoN2의 모든 Arm은 32/32건을 완료했다.
간격 2의 전체 완료 수는 Agg, PD/V, P/DV, PV/D 순서로 30, 27, 19, 21/32건이다.
간격 4의 완료 수는 같은 순서로 32, 32, 31, 32/32건이다.
JIT 경고는 BoN2의 P/DV에 4건, 간격 2의 Agg에 12건 있었다.
이를 Warm 기준을 통과한 성능 우위로 해석하지 않는다.

PV/D의 BoN2와 간격 2의 평균 노출 V 시간은 완료한 답변당 27.778 및 333.680초였다.
같은 대조의 V Native Sequence 평균 Queue는 0.035 및 17,742.507 ms다.
간격 4의 평균 노출 V는 113.713초였다.
다른 검색은 Critique와 후보 수를 바꾼다.
이 표는 모든 설정의 답변 품질이 같다는 뜻이 아니다.
Peak GPU Busy가 아닌 V 경로의 서비스와 대기를 관측했다.

PD/V와 PV/D의 BoN2는 모두 32/32건을 120초 안에 마쳤다.
Critique Cap을 맞은 완료를 제외하면 각각 26/32 및 27/32다.
두 배치의 전체 정답 수는 각각 22/32였다.
PV/D의 0.926초 p95 이득은 한 시작의 작은 차이다.
두 Beam 정책에는 120초 기준의 적격 배치가 없었다.
따라서 이 실험은 V 부하의 차이가 큰 조건의 증거다.
Generative V에서 하나의 배치가 항상 낫다는 근거는 아니다.
원자료는 `m2_same_qps_matched`다.

### ThinkPRM GPU Kernel 대조

같은 Critique 입력을 256개 출력 Token으로 고정했다.
이 값은 실제 온라인 Critique 한도 4,096과 다르다.
단독 GPU에서 Clean/Profile/Clean 대조를 수행했다.
제출 Width 1과 4의 Kernel Union p95는 각각 2,973.418 및 3,030.388 ms였다.
Width 1은 8 Wave, Width 4는 2 Wave로 각각 후보 8개를 처리했다.
두 Critique 대조 모두 게이트를 통과했다.
짧은 Verdict의 두 대조는 Clean Drift 기준을 통과하지 못했다.
원자료는 `physical_think_m4_short/think_kernel_probe.json`이다.

M4 2GPU PD/V의 실제 Search에서도 두 Device를 함께 Capture했다.
세 구간은 각각 16건을 완료했다.
TTFT p95 Clean Drift는 24.89%였다.
TBT p99 Observer 오버헤드는 22.04%였다.
해당 동시 Capture는 `DIAGNOSTIC`이다.
이 값으로 물리 PD/V 비중 또는 V-heavy 판정을 내리지 않는다.
원자료는 `profile_m4_aggv/profile_summary.json`이다.

M4 전용 PD와 V GPU의 GPM Counter를 별도로 읽었다.
직접 읽기는 Device 설정을 변경하지 않았다.
실제 Search에서 Graphics Counter Window Cover는 각 GPU에서 99.8% 이상이었다.
그러나 TTFT p95와 TBT p99 차이는 각각 −21.59%와 −6.35%였다.
같은 입력 및 출력 길이를 고정한 Replay에서는 세 구간의 작업 Hash가 일치했다.
Replay의 TTFT p95 Observer 차이는 −0.92%였다.
TTFT p95 Clean Drift가 −8.81%이므로 전체 Gate는 여전히 통과하지 못했다.
두 결과 모두 `DIAGNOSTIC`이다.
이 Counter로 물리 Kernel 중첩이나 V 비중을 단정하지 않는다.
원자료는 `profile_m4_gpm_45`와 `profile_m4_gpm_fixed`다.

M1 Full PDV, QPS 2.5, 간격 4의 64요청 GPM Capture에서도 Gate에 실패했다.
각 Device의 Graphics Counter Window Coverage는 99.55% 이상이었다.
TTFT p95의 Observer 차이는 +8.80%, Clean Drift는 +8.89%였다.
TBT p99의 Clean Drift는 −6.06%였다.
따라서 충분한 Counter Coverage만으로 이 Capture를 물리 비교에 사용하지 않는다.
원자료는 `profile_m1_gpm_g4/gpm_summary.json`이다.

같은 정책의 마지막 대조는 500 ms마다 GPM을 읽었다.
Clean/Profile/Clean의 각 구간에서 128건을 실행했다.
세 GPU의 Graphics Counter Coverage는 각각 98.97% 이상이었다.
TTFT p95의 Observer 차이는 +6.95%, Clean Drift는 +22.79%였다.
TBT p99의 Clean Drift는 +10.63%였다.
이 Capture도 5% Gate를 통과하지 못했다.
원자료 `profile_m1_gpm_slow/gpm_summary.json`은 `DIAGNOSTIC`이다.

### 동일 Token ID에서 8B와 14B Cold Prefill

두 Generator의 Tokenizer 파일 SHA-256은 일치했다.
같은 실제 Prompt Pool, Batch 구성, APC OFF 및 한 Token 출력 설정을 사용했다.
측정은 모델마다 전용 H100 한 대에서 수행했다.
긴 입력의 평균은 Batch 16에서 794.55 Tokens다.
각 Capture 구간에서 72 Batch를 실행했다.

| Dense Generator | H100 | Kernel Union p95 (ms) | Observer p95 차이 | Clean p95 차이 |
|---|---:|---:|---:|---:|
| Qwen3-8B | 0 | 302.648 | +0.59% | +2.54% |
| Qwen3-14B | 1 | 556.767 | +0.24% | +2.00% |
| Qwen3-8B | 1, 교차 시작 | 295.838 | +2.16% | +1.33% |
| Qwen3-14B | 0, 교차 시작 | 562.752 | +0.09% | +1.11% |

14B 대 8B의 이 Batch p95 비율은 첫 시작에서 1.840이다.
GPU를 교차한 시작에서는 1.902다.
두 시작의 긴 입력 Batch 16은 모두 Observer Gate를 통과했다.
Batch 4와 짧은 입력에서는 두 모델이 함께 통과한 조건이 없었다.
이 대조는 첫 출력 Token의 실행을 포함한다.
GPU를 교차했으며 독립 시작은 모델당 두 번이다.
온라인 Prefill Phase 비중 또는 배치 개선율로 해석하지 않는다.
원자료는 `physical_matched_p_*` 네 실행이다.

## 34B STEP Pooling의 TP2 정합성

동일한 Llemma Reward-34B를 Native TP1 및 TP2로 실행했다.
두 GPU를 예약했다.
TP1 대조에서 한 Verifier에만 요청을 보냈다.
TP2는 두 GPU에 상주한 한 Verifier다.
실제 M5의 검증 Token을 사용했다.

두 실행의 입력이 같은 48개 Group에서 기대한 STEP Score를 모두 받았다.
확률 성분 10,990개의 절대 차이 p50은 0, p95는 0.00390625, p99는 0.0078125였다.
최대 차이는 0.01953125였다.
마지막 Step의 최고 점수 후보는 46/48개 Group에서 같았다.
다른 두 Group에서 TP1 최고점과 TP2가 선택한 후보의 TP1 점수 차이는 모두 0.01 이하였다.
이것은 Native 출력 정합성의 진단이다.
실제 Beam 선택이나 정답률의 일치를 보장하지 않는다.

긴 입력과 제출 Batch 32의 Client RPC 중앙값은 TP1 2,335.444 ms, TP2 1,436.049 ms였다.
각 값은 네 번의 제출에 한정한다.
TP2는 이 한 Verifier에 GPU 두 대를 사용했다.
이 시간만으로 같은 GPU 예산의 Online 성능이나 GPU 효율 개선을 주장하지 않는다.
원자료는 `m5_tp2_early_score`다.

## 보조 도메인과 수치 채점 검증

M1의 2GPU PD/V에서 보조 Dataset을 실행했다.
Search를 바꾼 대조다.
같은 Search의 배치 효과가 아니다.
수학용 PRM의 과학 및 코딩 검증 품질은 사전에 입증하지 않았다.
따라서 보조 수치는 일반화의 적격 근거가 아니다.

| Dataset | 확인한 정책 | 원래 정답 | 보조 채점 후 정답 | 제한 |
|---|---|---:|---:|---|
| AIME 2024 | CoT / Beam 4, 간격 2 | 2/21 / 3/21 | — | 고유 문제 21개다. |
| AIME 2025 I | Beam 4, 간격 2 | 2/8 | — | 검증 그룹 40개, 점수화 184회였다. |
| AIME 2025 II | Beam 4, 간격 2 | 1/8 | — | 검증 그룹 40개, 점수화 183회였다. |
| AMC 2023 | CoT / Best-of-4 | 0/32 / 0/32 | 18/32 / 19/32 | 정확한 수치 표현의 동등성만 다시 평가했다. |
| OlympiadBench Physics | CoT / Best-of-4 | 2/32 / 4/32 | 3/32 / 5/32 | 32개 정답 중 28개가 감사 도구의 수치 문법에 해당한다. |
| GPQA-Diamond | CoT / Best-of-4 | 2/32 / 3/32 | — | 선택 항목 문자로 채점했다. |
| LiveCodeBench | CoT / Best-of-2 | 8/16 / 7/16 | — | CPU 격리 환경의 제공 테스트로 채점했다. |

AMC의 초기 Judge는 `9`와 `9.0`을 서로 다른 문자열로 처리했다.
Dataset의 Frozen Manifest와 답변 파일의 SHA-256을 확인한 뒤 정확한 유리수 값만 비교했다.
예측 답을 새로 추출하지 않았다.
허용 오차나 Approximate Match를 추가하지 않았다.
원본 Trace, 온라인 지연 그리고 완료 시각은 바꾸지 않았다.
수정된 정답 수는 `CORRECTNESS_ONLY`다.
보조 Source는 `m1_secondary`다.
두 AIME 2025 Subset은 각각 8/8건을 완료했다.
Offered QPS 0.65에서 Final p95는 각각 17.738초 및 23.208초였다.
다른 배치의 대조가 없으므로 이 표에서 Placement 선택을 추론하지 않는다.

## ProcessBench: 임계값을 제거한 점수 순위 감사

7B PRM과 34B Llemma V의 같은 128개 Process를 대조했다.
첫 오류가 있는 Process는 74개다.
전체 단계가 맞는 Process는 54개다.
두 Head는 같은 Dataset Manifest와 Step Label을 사용했다.
토크나이저와 Prompt 형식은 각 Verifier에 맞게 달랐다.

| 고정 Native Score 지표 | 7B PRM | 34B Llemma |
|---|---:|---:|
| 오류가 있는 경우 정확한 첫 오류 | 58/74 | 8/74 |
| 오류가 없는 경우 정확한 무오류 판정 | 52/54 | 51/54 |
| 두 정확도의 조화 평균 | 86.42% | 19.40% |
| Process 단위 오류 검출 AUROC | 0.9747 | 0.7852 |
| 첫 오류 대 확인된 정상 Step AUROC | 0.9867 | 0.7522 |

처음 두 행은 기존 Threshold 0.5를 사용했다.
조화 평균은 [ProcessBench 논문](https://aclanthology.org/2025.acl-long.50/)의 지표 정의를 따른다.
이 표는 ProcessBench의 수학 Held-out Subset 결과다.
앞에서 보고한 Binary Detection F1과 조화 평균은 서로 다른 지표다.

AUROC는 임계값을 고르지 않는다.
Process의 위험도는 전체 Step의 최대 오류 점수다.
Step 대조는 확인된 정상 Prefix 525개와 첫 오류만 쓴다.
첫 오류 뒤의 Step을 레이블이 있는 것으로 간주하지 않았다.
Process 단위 Paired Bootstrap 4,000회에서 AUROC 차이 34B−7B는 Process 기준 −0.1896 [95% CI −0.2774, −0.1131]이다.
Step 기준 차이는 −0.2344 [95% CI −0.2954, −0.1772]다.

이 구성의 34B 성능 차이는 Threshold 0.5에만 의존하지 않았다.
기존 Prompt 및 Score 계약과 Checkpoint 자체의 효과를 분리하지 않았다.
34B의 다른 도메인 성능을 결론내리지 않는다.
새 Threshold를 맞추거나 Online Search를 수정하지 않았다.
34B 배치 결과는 대형 Verifier의 시스템 스트레스 대조로 남긴다.
