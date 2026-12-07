# 이전 배치 선택기의 실패 원인

이 절의 결과는 모두 개발 자료다. 새 독립 평가로 세지 않는다. 원본은 [이전 최종 보고서](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_capacity_aware_placement_final_summary.md)의 Commit에 고정했다.

## 측정 장부 재구성

Native 실행 639개의 Trace SHA-256을 이전 집계와 대조했다. 기존 Trace에서 요청별 작업량 34,132건과 시점별 관측 1,365개를 다시 추출했다. 같은 Trace를 여러 배치에서 실행한 경우, 요청 수요 학습에는 대표 실행 하나만 사용했다. 시점별 관측은 과거 Trace를 자른 결과다. 그 시점에 실제로 배치를 중단했다는 뜻은 아니다.

이전 동일 비용 비교에서 A0+Replay와 TriInfer-style B6는 각각 4.026 및 4.041 GPU-hours를 예약했다. 두 방법의 Median/P95/Worst Regret은 0.043%/52.0%/100%였다. 각각 적격 배치를 1/12 시작에서 놓쳤다. 부적격 선택은 각각 2/13 시작이었다. 이것은 K=3 Replay를 맞춘 부분집합이다. 전체 Core 23개 시작과 섞지 않는다. [이전 선택기 자료](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_hybrid_placement_optimizer_summary.md)

## 확인한 실패 유형

| 유형 | 근거 | 해석 |
|---|---|---|
| F1 후보 수 | 이전 Core 106개 Arm에서 A0 → A1의 V 후보 수 오차가 36.98% → 0.29%였다. | 검증 간격과 Beam을 무시하면 검증 수요를 잘못 추정한다. |
| F2 생성 길이 | AIME 2026, M3에서 예측은 1,704.17, 실측은 3,313.03 D Tokens/request였다. | 후보 수 54.33 → 55.00만으로 길이 이동을 발견할 수 없었다. |
| F3 검증 길이 | 같은 대조의 V 입력은 12,326.40 → 20,897.35 Tokens/request였다. Agg p95는 예측 35.291 s, 실측 65.497 s였다. | 실제 Branch Context를 추정해야 한다. 측정한 2GPU 배치 네 개 모두 60초 기준에 미달했다. |
| F4 용량 | 이전 4GPU 고정 상주 대조에서 실제 V Worker를 늘리면 응답과 Queue가 개선됐다. 반면 추정 Batch 처리율은 일부 장기 Queue를 잘못 분류했다. | 단독 처리율의 합은 Native 연속 Batch의 공동 용량이 아니다. |
| F5 관측 길이 | 이전 3GPU N1,024의 처음 96건에서는 Hybrid의 p95가 Agg보다 29.39% 짧았다. 마지막 96건에서는 34.58% 길었다. | 처음 요청을 자른 순위는 장기 순위를 보장하지 않는다. |
| F6 V 누적 | 같은 대조의 세 구간 끝에서 미완료 V RPC는 Hybrid 7 → 48 → 64, Agg 6 → 6 → 5였다. | 이 수는 Host RPC다. GPU Queue 길이로 해석하지 않는다. |
| F7 G 누적 | 이전 4GPU 고정 상주 대조의 1G 실행 두 개에서 Native G Queue 평균은 31,582.27 및 32,207.68 ms였다. Native V Queue는 4.01 및 3.29 ms였다. | 긴 지연이 모두 V 병목은 아니다. |
| F8 SLO | AIME 2026에는 적격 배치가 없었다. | 이 경우 Regret은 정의하지 않는다. 적격 판정 오류만 평가한다. |
| F9 실행 설정 / F10 JIT | 이전 8GPU 사례에는 Native Sampler의 측정 중 Shape JIT가 있었다. M4는 별도 V 메모리 예약 설정을 사용했다. | 시작 또는 JIT 문제를 정상 배치의 용량 부족으로 분류하지 않는다. |
| F11 품질 | 이전 AIME 2024 대조에서 PD/V의 기록 정답률은 Agg보다 6.25%p 낮았다. | 지연 개선만으로 품질을 보존했다고 판단하지 않는다. |
| F12 순위 | 같은 적격 완료 건수라도 Drain 시간 차이로 최종 Goodput 순위가 바뀔 수 있다. | 공통 관측 분모와 Drain 포함 분모를 함께 보고한다. |

출처: [작업 수요](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_search_aware_demand_model_summary.md), [장기 부하](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_sustained_load_capacity_summary.md), [공동 용량](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_joint_capacity_region_summary.md), [Verifier와 GPU 수 일반화](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_method_ablation_generalization_summary.md).

수요 길이와 대기열 누적은 서로 다른 원인이다. 첫 원인은 서로 다른 문제에서 관측할 수 있다. 둘째 원인은 같은 Native 실행을 지속해야 관측할 수 있다.

## 새 개발 대조: 단독 처리율과 지속 부하의 차이

Qwen3-8B, 7B PRM, Beam 4, 간격 1에서 새 N1,024 개발 Trace를 실행했다.
네 배치는 같은 4개 H100, 같은 문제·Seed와 4.65 req/s 도착선을 사용했다.
아래는 도착 중간의 합계 154초에서 계측한 실제 완료율이다.
D는 Client에 전달된 모든 후보 토큰을 포함한다.
V는 완료한 후보 채점 수다.

| 배치 | D 토큰/s | V 후보/s | 검증 완료 요청/s | 시간 창의 안정성 |
|---|---:|---:|---:|---|
| Agg DP4 | 7,839.35 | 252.61 | 4.617 | STABLE_OBSERVED |
| 2PD/2V | 7,807.85 | 253.70 | 4.623 | STABLE_OBSERVED |
| 3PD/1V | 6,270.62 | 200.44 | 3.058 | UNSTABLE_OBSERVED |
| Full 1P/2D/1V | 6,276.58 | 199.97 | 3.065 | UNSTABLE_OBSERVED |

3PD/1V 실행의 전체 작업량을 요청당 환산하면 제공 부하에서 약 252.96 V 후보/s에 해당한다.
도착 중간에 관측한 실제 V 완료율은 200.44 후보/s다.
두 수치의 차이와 미완료 V RPC의 증가는 V가 지속 부하의 병목이라는 근거다.
이 처리율을 물리 GPU 실행 비율 또는 보장 최대 처리량으로 바꾸지 않는다.

D4의 등록 Forecast는 네 배치를 모두 유한 Trace의 적격 후보로 예측했다.
예측 Effective Capacity는 Agg 6.68, 2PD/2V 3.34, 3PD/1V·Full 2.34 req/s였다.
이 수치만으로 `Capacity < 4.65`인 배치를 제외하면 실제 적격 최선인 2PD/2V도 제외한다.
2PD/2V의 관측 D 토큰율 7,807.85 tokens/s는 단독 비용표의 두 Replica 합 6,501.59 tokens/s보다 컸다.
D4는 요청당 D 토큰도 1,946.04로 예측했다. 실제 2PD/2V에서는 1,681.73이었다.
길이와 유효 처리율을 둘 다 보정해야 하는 반례다.

원본은 `review/dev_4g_sustained_p1/runs.json` 및 `design/core4a.forecast.json`이다.
이 사례는 새로운 Optimizer의 독립 Final Hold-out 결과가 아니다.

## 새로운 4GPU Profile: 후보 누락과 관측 길이

같은 4.65 req/s에서 B6는 Agg, Full 및 3PD/1V를 각 N64로 측정했다.
세 후보의 Probe 완료율이 모두 100%였고 B6는 Agg를 선택했다.
2PD/2V는 실행 가능한 후보 목록에 있었다.
그러나 한 Template당 배치 하나만 선택한 B6의 세 후보에는 없었다.
이는 실행 불가능성이나 B6가 2PD/2V를 직접 측정한 결과가 아니다.

B6의 추정 P, D, V 서비스 비용은 요청당 0.11146, 0.52731, 0.38006초다.
세 단계에 최소 GPU 하나를 먼저 보장했다.
나머지 GPU 하나는 추정 비용이 가장 큰 D에 갔다.
PD를 합친 Template의 대표는 따라서 3PD/1V였다.
같은 분할 코드에서 P와 D의 추정치를 고정했다.
V 추정치가 D와 같아지는 경계는 기존 V의 약 1.38747배다.
이 경계 양쪽의 분할은 3PD/1V와 2PD/2V였다.
이 수치는 추정치와 구조상의 전환점이다.
GPU에서 측정한 서비스 비용이나 개선 폭이 아니다.

같은 3,220 GPU-s 상한에서 경험적 Profile과 일반 적응 Profile은 2PD/2V를 시험했고 선택했다.
Probe 길이도 B6의 N64와 달랐다.
따라서 선택 차이를 특정 Queue 신호 하나의 효과로 돌리지 않는다.
긴 개발 부하에서 유리했던 배치가 B6의 짧은 후보 목록에 없었다는 사실은 확인했다.
독립 Final에서도 그 후보가 유리한지는 별도로 판정한다.

## 3GPU 독립 시작: 수요 예측이 가까워도 적격을 잘못 예측한 사례

M1 Beam4 간격 1과 4.10 req/s의 N1,024 첫 시작에서 Agg DP3를 수요 기준으로 고정했다.
A1의 요청당 D 출력, V 후보 및 V 입력 오차는 각각 −3.73%, −0.66%, −2.50%였다.
D4의 같은 오차는 +9.29%, −0.66%, +6.10%였다.
이 시작에서는 새 길이 모델 D4가 A1보다 정확하지 않았다.

세 Hybrid 배치는 관측한 장기 창에서 불안정했다.
Agg는 안정적으로 관측됐지만 30초 검증은 880/1,024개였다.
90% 마감 조건을 충족한 배치는 없었다.
네 배치 모두 Warm/JIT 관문을 통과했다.
정확한 후보 수와 비교적 낮은 길이 오차만으로 장기 적격을 찾지 못한 반례다.
이 결과만으로 각 배치의 보장 최대 처리량을 추정하지 않는다.

출처는 `review/core3a_first_start_0441/forecast_accounting.json`이다.
SHA-256은 `f7bd4133299fa9325eeadc20b4440cfe471251d855671bc7e5a93b4cd533f297`다.
