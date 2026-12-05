# Dense PDV: 실행 동기와 AS-IS / TO-BE

같은 2GPU 예산에서 **전용 Verifier를 둔 PD/V는 Agg DP2보다 최종 답변 p95를 27.6% 줄였다.**
이 결과는 Qwen3-8B, 7B Scoring PRM, 매 단계 검증 Beam 4, Offered QPS 2.5에 해당한다.
세 번의 독립 서버 시작에서 각각 같은 128문제를 비교했다.
그러나 30초 내 정답 Verified Goodput의 개선은 입증하지 못했다.
기존 Interactive Decode 기준도 충족하지 못했다.

같은 3GPU 예산에서는 Hybrid `(PD)(PD)(V)`가 Agg DP3보다 매 Step 검증의 최종 p95를 24.56% 줄였다.
Offered QPS 2.5의 세 독립 시작에서 확인했다.
30초 정답 Verified Goodput의 중앙 비율은 1.0630이었다.
더 높은 부하에서는 이 지연 순위가 유지되지 않았다.

추천은 **B. Verification-aware Hybrid PDV Placement**다.
전용 V의 가치와 V를 어느 단계와 함께 배치할지에 대한 동기를 확인했다.
Full PDV를 기본 배치로 추천하지 않는다.
별도의 Feedback-aware Optimizer가 필요하다는 결론도 보류한다.

[Advisor Figure 안내](pdv_advisor_motivation_figures.md) · [Interactive Timeline Viewer](../pdv_dense_motivation/figures/pdv_motivation_interactive.html) · [실험 계약](pdv_dense_motivation_poc_spec.md)

## 1. 측정 범위와 판정 기준

8대의 H100 SXM 80GB에서 Qwen3-8B와 Qwen3-14B를 BF16, Non-thinking으로 실행했다.
모든 Online 모델 실행은 Native vLLM `0.32.0+cu129`와 NIXL `1.4.1`을 사용했다.
Native Wheel의 보고 Commit은 `g5df63a720`이다.
전체 SHA는 [vLLM Commit](https://github.com/vllm-project/vllm/commit/5df63a7203cdb9328d824a27b682e77c7b9928be)이다.
Native Scheduler, KV Connector, Continuous Batching과 CUDA Graph를 대체하지 않았다.
검색 Controller의 대기와 HTTP 비용을 최종 지연에 포함했다.

같은 배치 비교에는 같은 모델 Revision, 검색 정책, 후보 예산 및 Open-loop 도착 Trace를 사용했다.
서버 시작을 성능 반복 단위로 삼았다.
같은 문제의 여러 응답을 독립 품질 표본으로 세지 않았다.
두 후보의 검색 결과까지 같다고 가정하지 않았다.
실패는 Offered 분모에 남겼다. Final p95는 완료한 요청에서 계산했다.

Reasoning Service의 Deadline은 별도 Calibration에서 정했다.
M1 Beam의 확인 비교에는 30초를 사용했다.
적격 Reasoning 대조는 Warm-up 기준과 Deadline을 충족해야 한다.
Offered 요청의 90% 이상이 Deadline 안에 유효한 검증을 완료해야 한다.
Agg 대비 원시 정확도가 5%p보다 많이 낮은 배치는 적격 순위에서 제외했다.
이 제한은 품질 비열등성 검정이 아니다.
30, 60, 120초 결과를 모두 보존했다.
Completion Goodput과 *정답인* Correct Verified Goodput은 두 지표다.
각각 해당 요청 수를 첫 예정 도착부터 마지막 종료까지의 관측 시간으로 나눈다.
이 값은 Finite Cohort의 실측이다. 지속 가능한 Serving Capacity의 추정치가 아니다.

이전 Interactive 대조는 TTFT 5초, TPOT 33 ms, 모든 양의 Token Gap 34 ms, Final Answer 60초를 유지했다.
Decode의 최소 통과율은 95%다.
내부 Reasoning Branch의 TBT를 사용자에게 전달되는 Streaming Gap과 동일하게 해석하지 않았다.

## 2. Verification은 언제 중요한가?

모든 행은 2GPU `(PD)(V)`의 Native Online Screening이다.
지연은 완료한 답변의 평균 노출 Host Critical Path다.
PD는 하나의 Aggregated Generator이므로 P와 D로 계측을 분리하지 않았다.

| Pair | Search · Offered QPS | 완료 / Offered | PD (s) | V (s) | 그 외 (s) | V 비중: 노출 Host 경로 |
|---|---|---:|---:|---:|---:|---:|
| M1: Qwen3-8B + 7B Scoring PRM | Beam 4 · 매 Step · 0.75 | 32/32 | 6.047 | 0.685 | 0.427 | 9.6% |
| M2: Qwen3-8B + ThinkPRM-14B | Beam 2 Pilot · 0.20 | 16/16 | 3.896 | 137.478 | 0.056 | 97.2% |
| M3: Qwen3-14B + 7B Scoring PRM | Beam 4 · 매 Step · 0.75 | 32/32 | 10.069 | 0.653 | 0.793 | 5.7% |
| M4: Qwen3-14B + ThinkPRM-14B | Beam 2 · 매 Step · 0.20 | 16/16 | 6.684 | 85.555 | 0.053 | 92.7% |
| M5: Qwen3-14B + Llemma Reward-34B | Beam 2 · 매 Step · 0.75 | 32/32 | 9.078 | 1.766 | 0.189 | 16.0% |

ThinkPRM은 Critique를 생성한 뒤 별도 Verdict를 낸다.
그 실행은 Scoring PRM의 단일 Forward와 달랐다.
M2와 M4 Screening의 Critique Cap은 각각 7건 및 8건의 사용자 요청에 영향을 줬다.
M2 Pilot에는 Worker마다 Warm-up 전 Native Counter가 없다.
행마다 검색 Horizon과 제공 부하가 다르다.
이 표로 모델 크기만의 인과 효과를 계산하지 않는다.

14B Generator와 34B V에서는 Offered QPS 4에서 V 대기가 크게 늘었다.
같은 4GPU 상주 조건에 활성 V를 하나에서 둘로 늘린 N64 대조에서 Native Sequence당 평균 V Queue는 3,023.469 ms에서 499.555 ms가 됐다.
최종 p95는 55.012초에서 32.533초가 됐다.
두 Arm은 각각 64/64건을 완료했고 후보 1,984개를 점수화했다.
이 Online Screening은 배치에 따른 활성 V 용량의 효과다.
물리 GPU의 V 수요 비율이 아니다.

같은 4GPU 상주 대조를 새 128문제와 두 독립 시작에서 반복했다.
V 한 개에서 두 개로 바꾸면 Final p95는 95.407→49.159초 및 91.752→43.821초였다.
60초 검증 완료는 30/128→128/128 및 34/128→128/128이었다.
V를 둘 사용한 Arm도 기존 Interactive Decode 기준은 충족하지 못했다.
이 비교에서 14B Generator와 두 34B Verifier의 개수 및 KV 용량을 유지했다.
활성 V만 바꿨다.
14B Generator와 34B V를 BF16으로 같은 H100 한 대에 올리는 구성은 메모리상 불가능했다.
이 결과는 선택한 대형 Scoring Verifier의 시스템 특성이다.
7B PRM 대비 검증 품질의 우위를 뜻하지 않는다.

물리 계측은 적격 단독 Microbenchmark와 통합 Capture를 구분했다.
예를 들어 동일 Token ID의 긴 Cold Prefill Batch 16에서 8B와 14B의 Kernel p95는 302.648 및 556.767 ms였다.
GPU를 교차한 시작에서는 295.838 및 562.752 ms였다.
이 값에는 첫 출력 Token이 포함된다.
단독 P, D 및 V 시간을 더해 전체 요청의 P/D/V GPU-seconds 비율을 만들지 않았다.
V가 노출 경로나 Queue의 병목인 경우는 확인했다.
통합 물리 계측에서는 Observer Gate를 통과한 P/D/V 수요 비중을 얻지 못했다.
128건씩 비교한 마지막 500 ms GPM Capture도 TTFT p95 차이 +6.95%, Clean Drift +22.79%로 실패했다.
노출 Host 경로를 GPU 수요로 대체하지 않았다.

상세 값과 Critique, 정합성, Profiler의 한계는 [모델 특성](pdv_dense_model_characterization_summary.md)을 참조한다.

## 3. 반복 Feedback과 검증 강도

Beam의 V 점수는 다음 확장의 부모 Branch를 결정한다.
M1 Full PDV, Beam 4, 간격 1의 64요청 실측에서 답변당 Blocking Gate 중앙값은 8개였다.
QPS 0.75, 2.5, 4에서 평균 노출 V RPC는 각각 0.721, 1.138, 1.338초였다.
같은 조건의 Gate 합집합 중 열린 D Stream이 없었던 비중은 1.92%, 0.00%, 0.22%였다.
한 요청이 기다려도 다른 요청은 실행을 이어갈 수 있다.
열린 Stream은 GPU Kernel 실행과 같지 않다.

M3의 같은 입력, 같은 QPS 2.5에서 Width 2를 4로 늘렸다.
Agg의 Scored Candidate 수는 1,984개에서 3,520개가 됐다.
Final p95는 PD/V가 29.843초에서 38.212초, P/DV가 42.047초에서 61.470초가 됐다.
이 N64 대조의 최저 p95 배치는 두 Width 모두 PD/V였다.
검증 강도가 대기와 최종 시간에 영향을 주더라도 최적 배치가 항상 달라지지는 않았다.

M1의 같은 64문제, QPS 2.5에서 BoN4와 Beam을 비교했다.
Agg의 후보 점수화는 BoN4 256회에서 매 Step Beam 3,520회로 증가했다.
Verifier 입력은 각각 217,632 및 858,698 Tokens다.
Generator 출력은 각각 187,023 및 125,189 Tokens다.
의존성과 작업량이 함께 변했다.
이 대조만으로 순위 변화가 Feedback 간선 때문이라고 판정할 수 없다.

고정 Replay는 Native에 같은 입력과 출력 Shape를 제출했다.
이 대조에서는 V의 순서를 유지하고 V→D 간선만 제거했다.
관측한 반복에서 최종 p95가 가장 짧은 위치는 간선 유무와 관계없이 전용 V였다.
TBT 순위 변화는 반복 간 일관되지 않았다.
Feedback이 실행 시점을 바꾼다는 근거는 있다.
Feedback만의 안정적인 최적 배치 변화는 입증하지 못했다.

점수 계산 뒤 125 ms 동안 전달을 보류한 Live 진단을 두 시작에서 실행했다.
같은 Trace에서 D Queue 및 TBT p99가 두 번 감소했다.
최종 p95의 감소는 각각 3.79% 및 0.46%에 그쳤다.
작업을 정확히 맞춘 고부하 Replay에서는 같은 지연이 D Queue를 늘렸다.
이를 범용 Feedback Pacing 최적화로 판정하지 않는다.

[검증 강도](pdv_verification_intensity_summary.md) 및 [Feedback과 통신 대조](pdv_recurrent_dependency_summary.md)에 원시 Trace의 위치를 기록했다.

## 4. 2GPU: Agg DP2에서 어디로 옮길 것인가?

M1 Beam 4·간격 1, QPS 2.5의 세 독립 시작에 한정한다.
각 시작에서 모든 Arm은 128/128건을 완료했다.
실제 도착률은 시작 순서대로 2.515, 2.232, 2.549 req/s였다.
같은 시작의 배치 간에는 도착 시각을 고정했다.
아래 p95와 TBT는 세 시작의 중앙값이다.
대 Agg 비율의 구간은 독립 시작을 재표집한 95% CI다.
세 시작이므로 구간을 장기 운용의 변동 범위로 해석하지 않는다.

| 배치 | Final p95 (s) | TBT p99 (ms) | Agg 대비 Final p95 비율 [95% CI] | 30초 검증 완료: 세 시작 | Agg 대비 정답 Verified Goodput 비율 [95% CI] |
|---|---:|---:|---:|---|---:|
| Agg DP2 `(PDV)(PDV)` | 36.160 | 45.876 | 1.0000 | 113/128, 116/128, 116/128 | 1.0000 |
| `(PD)(V)` | 26.119 | 20.990 | 0.7244 [0.7166, 0.7889] | 124/128, 127/128, 128/128 | 0.9780 [0.9368, 1.0753] |
| `(P)(DV)` | 71.372 | 42.775 | 1.9738 [1.9045, 2.0081] | 22/128, 23/128, 27/128 | 0.1177 [0.1080, 0.1270] |
| `(PV)(D)` | 28.198 | 22.627 | 0.7850 [0.7676, 0.8156] | 123/128, 127/128, 123/128 | 0.9795 [0.9367, 1.0199] |

PD/V가 세 시작 모두 최저 Final p95였다.
PD/V의 30초 검증 완료 Goodput 비율은 1.0732 [1.0569, 1.1272]다.
정답 Verified Goodput과 최종 p95는 다른 결론을 준다.
PD/V 및 PV/D의 문제별 Paired 정확도 차이는 각각 −1.30%p [−4.95, +2.34] 및 +0.52%p [−1.82, +3.13]다.
이 비교는 품질 비열등성을 입증하지 않는다.

PV/D는 Agg보다 빨랐다. PD/V보다 빠른 배치로 확인하지는 못했다.
P/DV의 적격 우위 예시는 확인하지 못했다.
이 결과를 다른 모델 및 QPS에 대한 실패로 일반화하지 않는다.
같은 GPU 2–3과 같은 도착 Trace의 128문제 확인에서도 Search에 따라 순위가 바뀌었다.
BoN4의 Final p95는 Agg 14.735초, PD/V 30.009초였다.
매 Step을 검증한 Beam은 Agg 38.071초, PD/V 30.476초였다.
각 정책의 두 배치를 같은 조건에서 비교했다.
BoN과 Beam은 서로 다른 검색 작업이다.

14B와 같은 7B PRM의 강화 Warm-up 확인 세 시작에서도 매 Step 검증의 최저 Final p95는 PD/V였다.
세 시작의 p95 범위는 PD/V 42.818–48.898초, P/DV 92.688–95.086초였다.
60초 안에 PD/V는 매 시작 128/128건을 검증했다.
P/DV는 45/128, 39/128 및 52/128건을 검증했다.
이 비교는 배치별 튜닝 설정을 허용했다.
KV와 Replica 수의 변화가 없는 인과 대조는 따로 해석한다.

같은 상주와 KV 용량을 유지한 별도 3GPU 대조에서도 활성 V 위치의 효과가 남았다.
M1 QPS 2.5의 세 128요청 시작에서 D+V의 Final p95는 74.722, 68.350, 75.659초였다.
전용 V는 27.691, 24.115, 29.759초였다.
P+V는 32.884, 26.941, 33.145초였다.
세 번째 시작은 P와 전용 V의 물리 GPU를 교차했다.
앞선 두 시작의 후보 점수화는 각 Arm 7,022회였다.
세 번째 D+V는 7,029회였다. 나머지 두 Arm은 7,022회였다.
고정 상주 Microbenchmark의 D-only→D+V TBT p99는 8B 8.031→19.706 ms, 14B 13.300→30.191 ms였다.
이 결과는 전체 Native Colocation Slowdown이다.
Compute, HBM 및 CUDA Context의 기여를 분리하지 못했다.

[2GPU 비교](pdv_two_gpu_asis_tobe_summary.md) · [고정 상주 간섭 대조](pdv_colocation_interference_summary.md)

## 5. 3GPU: Full PDV가 Hybrid보다 나은가?

아래 값은 M1 Beam 4·간격 1의 강화 Warm-up 확인이다.
각 Arm에 Held-out 요청은 128건이다.
같은 행의 세 배치는 같은 Open-loop Trace를 사용했다.

| Offered QPS | 독립 시작 | Agg DP3 Final p95 (s) | Full PDV Final p95 (s) | Hybrid `(PD)(PD)(V)` Final p95 (s) |
|---:|---|---:|---:|---:|
| 2.5 | R2 | 26.316 | 22.432 | 19.852 |
| 2.5 | R3 | 26.384 | 24.783 | 19.742 |
| 2.5 | R4 | 25.412 | 25.977 | 19.652 |
| 4.0 | R2 | 32.214 | 35.429 | 25.307 |
| 4.0 | R3 | 33.604 | 37.962 | 26.663 |

QPS 2.5의 R2 및 R3에서 Full PDV는 Agg보다 빨랐다.
R4와 QPS 4의 두 시작에서는 순위가 반대였다.
위 128건 비교에서 최저 Final p95는 Hybrid였다.
QPS 2.5의 세 시작에서 Hybrid 대 Agg의 p95 비율은 0.7544 [95% CI 0.7483, 0.7734]였다.
30초 정답 Verified Goodput의 비율은 1.0630 [1.0075, 1.0666]이었다.
정확도 차이는 −0.78%p [−3.91, +2.34]%p였다.
Full 대 Hybrid의 Final p95 비율은 1.2554 [1.1300, 1.3218]이었다.
이 비교의 세 배치는 기존 Interactive Decode 기준을 충족하지 못했다.
Full PDV의 D Sequence 평균 Queue는 부하가 증가하며 53.925 ms에서 634.952 ms로 증가했다.
같은 대조에서 Hybrid의 V Queue는 29.491 ms에서 503.615 ms로 증가했다.
GPU가 바쁘다는 추정 대신 어느 Native Worker에 대기가 쌓였는지 보고한다.
같은 검증 강도에서도 부하를 바꾸면 병목 위치가 달라질 수 있다.

검증 간격 4 및 QPS 2.5에서 Legacy Decode 95%를 통과한 배치는 R2에서는 Hybrid, R3에서는 Full PDV였다.
R4에서는 두 배치가 Decode를 통과했다.
그러나 같은 시작의 두 배치는 Agg 대비 원시 정확도의 −5%p 보류선을 넘었다.
같은 정책의 Interactive 기준에서도 한 배치가 일관되게 우위에 있지 않았다.
최저 p95, 검증 완료 Goodput 및 정답 Verified Goodput을 각각 보고했다.
어떤 3GPU 배치도 모든 지표와 부하에서 우위에 있다고 판정하지 않는다.

512요청·QPS 4에서는 Agg, Full 및 Hybrid의 Final p95가 46.219, 126.895, 64.139초가 됐다.
30초 검증 완료는 각각 396/512, 66/512, 186/512다.
30초 Reasoning 적격 배치는 없다.
Hybrid의 V 평균 Queue는 Native Sequence당 3,343.589 ms였다.
Full PDV의 D 평균 Queue는 3,548.008 ms였다.
긴 부하에서는 어느 역할의 대기가 쌓이는지가 달랐다.
짧은 Trace의 순위를 지속 가능한 처리량 판정에 사용하지 않는다.
이 대조의 512건은 같은 128개 고유 문제를 네 번 반복했다.
QPS 4의 첫 128건에서 Hybrid와 Agg의 p95는 28.752 및 42.477초였다.
마지막 128건에서는 67.095 및 41.928초로 순위가 바뀌었다.
각 128건 묶음은 같은 문제 집합을 사용했다.
검색 정책과 후보 예산은 동일했다.
예정 도착은 같은 묶음의 배치 간에 일치했다.
묶음 사이의 샘플 Seed와 도착 Burst는 다르다.
Native Sampling 결과와 Batch Shape까지 같다고 가정하지 않는다.

같은 N512·QPS 4의 Agg 및 Hybrid를 두 번 더 시작했다.
첫 128건의 Hybrid 우위와 마지막 128건의 Agg 우위가 세 시작에서 모두 나타났다.
전체 Trace의 Hybrid/Agg Final p95 비율은 1.3877 [95% CI 1.2749, 1.4276]이었다.
30초 정답 Verified Goodput 비율은 0.3710 [0.2312, 0.4978]이었다.
이 부하에서 두 배치가 모두 30초 적격 기준에 실패했다.
장기 관측의 순위 확인이지 지속 가능한 용량의 입증이 아니다.

[3GPU 비교](pdv_three_gpu_asis_tobe_summary.md) · [부하 및 배치 Crossover](pdv_dense_placement_crossover_summary.md)

## 6. GPU 예산과 SLO에 따라 Full이 필요한 조건

4GPU에서는 7B PRM의 활성 용량을 바꿔 긴 부하의 병목을 제어했다.
같은 두 Generator와 두 V를 상주시킨 상태에서 활성 V를 하나에서 둘로 바꿨다.
QPS 4의 512요청에서 V Queue는 Native Sequence당 3,201.883→8.078 ms였다.
Final p95는 62.274→20.937초, 30초 검증 완료는 192/512→512/512였다.
같은 예산의 Agg DP4는 33.160초와 457/512건이었다.
활성 V 둘은 Agg DP4 대비 Final p95를 36.86% 줄였다.
활성 V 둘의 Agg 대비 정답 Verified Goodput은 2.73% 증가했다.
이 대조는 고유 문제 128개를 반복한 한 시작이다.
지속 가능 용량 또는 독립 반복 일반화로 해석하지 않는다.

4GPU의 별도 QPS 5·N128 Screening에서도 Hybrid 2PD/2V가 21.201초로 가장 짧았다.
Agg DP4의 Final p95는 29.999초였다.
Full 1P/2D/1V에서는 V Queue가, Full 1P/1D/2V에서는 D Queue가 더 길었다.
같은 GPU 수에서 V의 수요를 고려하지 않고 P/D만 나누면 새 병목이 남을 수 있다.

6GPU, QPS 5, Beam 4·간격 4에서 Full 2P/2D/2V는 독립 시작 세 번 모두 128/128건의 기존 Decode SLO를 충족했다.
같은 조건에 해당하는 Hybrid 4PD/2V의 통과는 121/128, 109/128, 108/128건이었다.
Agg DP6와 Full의 Raw 정답 수는 각 시작에서 95, 91 및 94/128로 같았다.
두 번째 Agg의 지연 계측은 JIT 경고 때문에 적격 비교에서 제외했다.
Full과 Hybrid는 세 시작 모두 Warm 기준을 충족했다.

Full 2P/2D/2V가 Final p95를 일관되게 줄인 것은 아니다.
같은 예산에서 절대 Decode SLO를 유지해야 할 때 적격인 조건을 확인했다.
P와 D를 분리할 필요가 있는 영역과, Reasoning Final p95를 줄일 때 Hybrid가 유리한 영역은 다르다.

8GPU, 같은 QPS와 검증 간격의 Screening에서는 Hybrid 6PD/2V 및 Full 1P/5D/2V가 각각 124/128 및 127/128건의 Decode를 통과했다.
Final p95는 15.069초 및 15.697초였다.
이 큰 예산에서는 Full만 적격인 것은 아니었다.
8GPU 간격 1·QPS 5의 Agg에서 측정 중 JIT 경고 16건이 있었다.
그 셀을 정상 Warm 성능 기준선으로 사용하지 않았다.

## 7. 독립 판정과 다음 실험

| 관측 또는 가설 | 근거 | 판정 |
|---|---|---|
| Verification은 독립적으로 무시할 수 없는 실행 비용을 만든다. | 5개 Pair의 Native Trace. ThinkPRM의 긴 Critique와 34B의 고부하 V 대기. 통합 물리 계측과 분리한다. | GO_PHENOMENON_ONLY |
| D→V→D 반복은 실행 특성이 다르다. | Gate 중앙값 8개. 다른 D Stream이 대부분의 Host Gate 구간을 덮는다. | GO_PHENOMENON_ONLY |
| 동일 GPU 수에서 V를 분리할 동기가 있다. | 2GPU PD/V의 재현된 최종 p95. 같은 상주의 D+V 대 전용 V 대조. | GO_MOTIVATION |
| Full PDV가 적격인 조건이 있다. | 6GPU·간격 4에서 Full 2P/2D/2V는 세 시작 모두 Decode를 통과했다. 대표 3GPU Beam에서는 Hybrid의 Final p95가 더 짧았다. | GO_MOTIVATION |
| Search, 부하 및 V 수요를 고려한 Hybrid Placement가 필요하다. | 2GPU의 Search별 교체, 3GPU 긴 Trace의 순위 교체, 4GPU의 고정 상주 활성 V 대조. | GO_MOTIVATION |
| Feedback이 같은 수요에서 최적 배치의 독립 결정 요인이다. | 동일 Shape Replay는 지연과 Batch 구성의 변화를 보인다. 안정적인 최적 배치 교체는 없었다. | HOLD_MORE_EVIDENCE |
| 기존 TriInfer-style 최적화를 넘는 새 Cost Model이 필요하다. | 41개 적격 셀의 제한 후보 대조에서 중앙 Regret은 Phase 대조 1.68%, Calibration Replay 추가 1.67%였다. 원본 TriInfer 또는 새 Feedback Optimizer와는 비교하지 않았다. | HOLD_MORE_EVIDENCE |
| 과학 및 코딩에서 품질을 유지한 배치 효과가 일반화된다. | 보조 Screening은 실행했다. Domain Verifier 품질 대조가 부족하다. | HOLD_MORE_EVIDENCE |

배치가 원인임을 보여 주는 가장 강한 Advisor용 그림은 **Figure 3-B**다.
모델 상주와 KV 용량을 고정하고 활성 V 위치만 바꿨다.
D+V에서 커진 D 대기와 P+V에서 커진 V 대기를 함께 볼 수 있다.
Figure 6-G는 같은 물리 GPU와 입력에서 Search에 따라 배치 순위가 바뀐 대조다.
Figure 6-I는 같은 긴 Trace 안에서 대기가 쌓인 뒤 순위가 바뀐 결과를 세 독립 시작에서 보여 준다.
기존 Generator–Verifier 분리 자체를 새 기여로 주장하지 않는다.

[Figure 3-B PDF](../pdv_dense_motivation/figures/fig3b_verification_routing.pdf) · [Figure 6-I PDF](../pdv_dense_motivation/figures/fig6i_long_load_ranking_repeats.pdf) · [Figure 6-J PDF](../pdv_dense_motivation/figures/fig6j_four_gpu_long_control.pdf)

다음 단계에서는 같은 GPU 수의 **Agg, PD/V, PV/D, Hybrid, Full 중 적격 후보**를 먼저 비교하는 것이 좋다.
첫 기준선은 Phase 용량, 상주 메모리 및 SLO를 계측하는 [TriInfer-style 후보 축소](pdv_dense_motivation_prior_art_summary.md)다.
같은 GPU 및 Search에 새 Calibration을 적용한다.
그 기준선의 Held-out 선택이 반복되는 Feedback 제어 대조에서 실패할 때만 Feedback Feature를 추가한다.
Dynamic Role Switching이나 KV Cache 변경을 먼저 구현할 근거는 없다.

## 8. 실행 및 재현 범위

GPU 예약 기록은 2026년 12월 5일 15:21:11부터 12월 6일 02:00:53까지다.
시각은 KST다.
전체 예약량은 77.19 GPU-hours다.
여기에는 Native 시작과 대기 시간이 포함된다.
예약량은 GPU Kernel Active Time이 아니다.
Burner 가동 시간은 포함하지 않았다.
분석기는 완료된 기록 538개를 읽었다.
Live 기록은 508개이고 Fixed Replay 기록은 30개다.
이는 독립 서버 시작 수가 아니다.

마지막 4GPU Suite는 14개 측정 Arm을 모두 수집했다.
Host 및 NVLink 샘플러는 12월 6일 01:25:14 KST 이후 표본을 남기지 않았다.
이 프로세스의 종료 코드는 143이었다.
이 구간의 임대 기록과 Native Counter는 보존했다.
마지막 4GPU 측정에 공유 자원 간섭이 없었다고 단정하지 않는다.

분석 표, 영어 PNG/PDF 25쌍, 근거 CSV, 단독 실행 HTML을 저장했다.
브라우저에서 Viewer의 시간 이동, 요청 경로 및 Deadline 선택을 확인했다.
Viewer는 외부 HTTP 요청을 보내지 않았다.
[원자료 목록](../pdv_dense_motivation/evidence/raw/raw_receipts.json)의 3,176개 항목 중 924개를 Git에 보관했다.
Git에 넣지 않은 2,252개는 실험 서버에 보존했다.
전체 항목의 경로와 SHA-256을 목록에 기록했다.
원본 Checkout의 HEAD와 Index Hash는 변경하지 않았다.
종료 뒤 승인된 Burner를 GPU 0–7에 복원했다.
각 GPU에서 새 토큰 생성을 확인했다.
