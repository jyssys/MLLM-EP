# PDV Method II: Search 수요의 공동 예측

## 결론

개발 Trace 6개에서 D4는 이전 A1보다 D 출력과 V 입력을 잘 예측했다.
기본 Phase Cost D0는 같은 Trace에서 D 출력 오차가 더 작았다.
최종 배치 선택의 우위는 이 분석만으로 입증할 수 없다.

## 설계와 자료

D1은 이전 A1의 Search-aware 수요 예측이다.
D2는 예측 후보 수에 후보당 평균 V 입력 길이를 곱한다.
D3는 Round별로 살아남은 후보의 조상 경로를 사용한다.
누적 Generator 경로 길이를 Verifier Tokenizer의 입력 길이로 변환한다.
D4는 D3의 V 예측과 Shape 별 D 출력 예측을 결합한다.
폐기된 Branch의 토큰은 D 작업에 포함한다.
해당 Branch가 V로 전달되지 않으면 V 입력에 넣지 않는다.
P 입력은 최초 Prompt와 추가 입력을 보고한다.
P 토큰은 Prefix Cache 이후의 GPU 처리량을 뜻하지 않는다.

고정 보정 모델은 신규 개발 Trace로 다시 학습하지 않았다.
M1과 M3에서 각각 3개 Shape를 실행했다.
각 셀에는 다른 Scout 분할과 겹치지 않는 유효 문제 48개가 있다.
같은 데이터셋의 Shape는 문제를 공유할 수 있다.
MAPE의 단위는 셀이다. 288개의 독립적인 평가 셀이 아니다.
현재 표에서는 검색 전에 얻을 수 있는 최초 입력 토큰 수를 사용했다.
최종 Trace의 Branch, 점수, 정답, D/V 길이는 Predictor에 주지 않았다.

## 개발 MAPE

| 모델 | D 출력 | V 후보 | V 입력 |
|---|---:|---:|---:|
| D0: Phase Cost | 14.93% | 138.09% | 63.84% |
| D1: 이전 A1 | 49.07% | 22.77% | 39.08% |
| D2: 후보 × 평균 입력 | 49.07% | 22.77% | 31.88% |
| D3: Round 경로 | 49.07% | 22.77% | 28.01% |
| D4: D/V 공동 예측 | 34.08% | 22.77% | 28.01% |
| D4 + 완전 Scout 4개 | 29.76% | 15.29% | 28.62% |
| D4 + 완전 Scout 8개 | 23.40% | 11.56% | 27.28% |
| D4 + 완전 Scout 16개 | 15.39% | 7.82% | 15.25% |
| D4 + 완전 Scout 32개 | 8.92% | 4.74% | 8.50% |

Scout의 크기를 바꾼 표는 완전 Scout 32개의 부분 집합을 사용한다.
4·8·16개를 독립적으로 기동한 GPU 비용이 아니다.
32개 Scout 없이 D4의 최대 과소예측은 D 47.65%, V 입력 52.30%였다.
32개 Scout로 보정한 뒤 각각 6.11%, 8.56%였다.

## 불확실성과 반례

보정 분포는 Dataset·Model Pair 단위 잔차를 사용한다.
같은 잔차 벡터의 D 길이, V 후보 및 V 입력을 함께 재표본화한다.
상관관계를 제거한 주변 분포도 비교 대상으로 유지한다.

10–90% 경험 구간의 개발 Coverage는 D 3/6, V 후보 2/6, V 입력 3/6이었다.
상한보다 실제 수요가 더 큰 셀은 각각 1/6, 2/6, 1/6이었다.
평균 구간 너비는 실측 수요의 97.98%, 4.05%, 42.07%였다.
이 구간은 분포 밖 데이터에 80% Coverage를 보장하지 않는다.

M3 Omni-MATH Width 4, 간격 1에서 실제 후보는 55.00개/request였다.
D4는 54.33개/request를 예측했다.
그런데 실제 D는 2,888.13 tokens/request였고 D4는 2,001.93을 예측했다.
후보 수가 맞아도 생성 길이 또는 V 문맥이 맞는 것은 아니다.
동일한 Oracle 결과와 일치하는 방향이다.

## 재현

코드는 `poc_flashvep/pdv_uncertainty_aware_placement/{joint,uncertainty,trace_facts}.py`에 있다.
원본 Index와 Trace는 실험 루트의 `review/full_scout_dev_{index,facts}`에 있다.
예측 및 출처 SHA-256은 `review/frozen_joint_full_scout_development.json`에 있다.
보정 지문은 `design/calibration_joint_p1.json`에 있다.
이 절의 모든 결과는 개발 예측 또는 `MEASURED_NATIVE_SCOUT`이다.
독립 Final Hold-out 결과와 합치지 않는다.
