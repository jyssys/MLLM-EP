# 배치 모델과 비교 범위

비용 모델은 매 요청의 GPU 역할을 바꾸지 않는다. 배치별 보정 결과를 사용해 다음 배치의 순위를 매긴다. 사용자 정답, Hold-out 생성 길이, Hold-out Feedback Stall은 예측 입력으로 쓰지 않는다.

## 모델 변형

| 변형 | 입력 |
|---|---|
| M0 | 보정한 P/D/V의 Host Service Proxy와 역할별 Worker 수 |
| M1 | M0와 Offered QPS 및 Queue 압력 |
| M2 | M1과 P/D, P/V, D/V의 상주 관계 |
| M3 | M2와 기준 NIXL 비용 및 사전 초기화에서 관측한 메모리 |
| M4 | M3과 보정 검색의 차단 검증 횟수 및 비중 |
| M5 | M4의 Latency 및 Goodput 예측에 희귀 양의 Gap 노출 모델을 추가한 Decode Gate |
| M6 | M4와 측정 전에 Prompt를 처리한 역할별 Worker 비율 |
| M7 | M3와 같은 Worker 준비 비율. Feedback Feature를 쓰지 않음 |

P/D/V Proxy는 실제 GPU-seconds가 아니다. D의 Queue 압력에 사용하는 유효 배치 계수는 고정한 근사다. 이 모델은 PREFILL, DECODE, VERIFY의 물리적인 포화 용량을 완전히 추정하지 않는다.

M5는 34 ms 초과 Gap의 비율을 보정 데이터에서 학습한다. 같은 데이터에서 Gap Cluster의 계수를 추정한다. 요청마다 여러 생성 Branch를 노출할 때의 위험도를 계산한다. 동일 요청의 Gap이 독립이라고 가정하지 않는다. 검증되지 않은 과학 또는 코딩 배치에 적용하지 않는다.

## 비교와 정보 접근

보정은 MATH-500의 초기 32문제, Beam 또는 Dynamic Search, Offered QPS 1.5 이하를 사용한다. 검증은 새로운 문제 또는 보정 범위를 넘는 부하를 포함한다. 모델은 후보의 실제 초기화가 통과한 경우에만 그 후보를 비교한다. 검증 데이터의 정답 또는 실제 Goodput은 예측 뒤 순위 평가에만 사용한다.

제한적 TriInfer 대조는 실제 논문의 배치 템플릿 제한, 단계 비용 기반 Worker 배분, 메모리 사전 검사, 보정 Trace 순위를 일부 재현한다. 원본의 SLO-aware Batch 탐색 전체를 재현하지 않았다. 기존 설정과 같은 후보 집합을 평가했다. 이 대조보다 좋다는 결과는 원본 TriInfer보다 좋다는 뜻이 아니다.

두 번째 대조는 같은 보정 Trace에서 실제 SLO를 통과한 부하를 사용한다. 어떤 배치와 부하에서 모든 시작의 Decode가 95% 이상이고 Verified Goodput이 양수인 경우에만 그 부하를 통과로 기록한다. 적격 부하에서 최저 관측 Goodput을 사용한다. 관측하지 않은 부하에서는 배치 실행을 보류한다. 이 방식은 포화 처리량을 추정하지 않는다. 품질 비열등성을 검증한 SLO 외삽도 아니다.

적격으로 예측한 후보가 없으면 배치 선택 값을 비워 둔다. 순위의 오류 분석에는 1순위 예측을 별도로 남긴다. 실제 측정 집합에 적격 배치가 없으면 Regret을 계산하지 않는다. 적격 배치가 있었는데 부적격 후보를 고르면 SLO 용량을 0으로 처리한다.

첫 데이터에서 QPS만 추가한 M1이 일부 셀에서 유리했다. 보정 자료를 늘리자 동일 셀의 M4 선택이 바뀌었다. Feedback Feature의 독립적인 성능 개선을 초기 결과에서 선언하지 않는다.

## Worker 준비 기록의 Ablation

M6에는 M4와 함께 각 Worker가 첫 측정 도착 전에 Prompt를 처리했는지를 입력했다. M7은 같은 준비 Feature를 유지하고 Feedback Feature를 제외했다. 설정한 준비 요청 수를 Kernel 준비 완료로 간주하지 않았다.

15개 Held-out 셀의 중간 분석에서 최종 p95 오차의 중앙값은 M3 28.37%, M4 29.96%, M6 8.06%, M7 7.72%였다. 준비 Feature를 추가한 두 모델 모두 적격 배치를 선택하지 못했다. 오차 감소와 실제 배치 이득은 별개다. 이 비교의 보정에는 모두 준비 요청 수 2개인 Cohort를 사용했다. 실제로 Prompt를 처리한 Worker의 비율만 달랐다. 준비 정책이 물리적으로 지연을 얼마나 바꿨는지는 별도의 Native 반복에서 검증한다.

## 고정 Replay의 DAG 모델

3GPU의 예전 24문제 Native Replay에서 생성과 검증의 Host 비용을 보정했다. 생성기와 V에 별도 FCFS 가상 Slot을 뒀다. Phase-only 변형은 검증에서 Selection으로 이어지는 간선을 모두 제거한다. DAG 변형은 각 Replay의 실제 간선을 사용한다. 두 변형은 같은 비용 자료와 가상 Slot 후보를 사용한다. 둘 다 GPU당 생성 Slot 4개와 V Slot 2개를 골랐다.

문제가 겹치지 않는 4GPU 고정 Replay 16개에 적용했다. 최종 p95의 절대 백분율 오차 중앙값은 Phase-only 321.24%, DAG 321.32%였다. 실제보다 가상 Queue가 크게 늘었다. 보정한 Host 실행 시간과 가상 Slot만으로 Native Continuous Batching을 설명하지 못했다. 이 모델에 간선을 추가하는 것만으로는 오류가 줄지 않았다.

Slot을 2배와 4배로 바꾼 표는 사후 민감도 분석이다. 그 결과는 검증한 예측기가 아니다. 이 예측에는 Replay 시작 전에 고정된 입력, 생성 길이 및 검증 입력을 사용했다. 실제 새 요청을 예측하는 Live Search 모델로 사용하지 않았다. [예측 오차 그림](../pdv_feedback_aware_placement/evidence/figures/24_fixed_replay_simulation_error.png).

## 고정한 최종 비교의 해석

기본 Native의 22개 Held-out 셀에서 p95 오차의 중앙값은 M3 23.85%, M4 23.75%였다. M3와 M4는 실제 적격 후보를 선택하지 못했다. 준비 상태를 추가한 M6 6.13%와 M7 5.90%는 적격 셀 3개 중 각각 한 곳에서 적격 배치를 선택했다. Feedback을 추가한 모델의 독립 이득을 확인하지 못했다.

같은 런타임에 Batch Invariance를 사용한 대조는 이 기본 집계에 섞지 않았다. `optimizer_summary.json`은 전체 집계와 모드별 집계를 같이 보존한다. Invariance의 계산 경로가 바뀌는 비용을 보정한 적은 없다. 별도 OOD 셀의 예측 오차는 이 한계를 보여 준다.
