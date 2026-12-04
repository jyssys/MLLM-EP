# Salience 추정기 비교

BM25는 이번 계산 민감도 대조에서 가장 유용한 저비용 기준이었다. 같은 30% 보호 설정과 균일 FFN 축소에서 무작위, Drafter, 혼합 추정보다 높은 F1을 보였다. 이 순서는 보정 N32의 결과다. 모든 Task와 축소 기법에 일반화하지 않는다.

| 추정기 | F1 | 선택 및 Draft 평균 (ms) | 구조적 연산 감소 |
|---|---:|---:|---:|
| Full | 55.72% | 0.00 | 0.00% |
| BM25 | 52.49% | 6.25 | 21.29% |
| Random | 43.44% | 0.07 | 21.34% |
| 0.6B Look-ahead | 47.70% | 316.47 | 21.44% |
| BM25와 Draft의 불일치 보수 반영 | 47.46% | 322.80 | 21.44% |

BM25 비용은 CPU 시간이다. Look-ahead는 GPU Draft 및 선택 시간을 포함한다. 혼합 추정은 두 점수의 순위와 불일치 폭을 사용했다. 이 값을 통계적 신뢰구간으로 보지 않는다.

Draft-free는 끝의 9개 FFN을 축소하는 좁은 정책에서 충분했다. Held80에서 F1 차이는 +0.25%p, 95% CI [0.00, +0.54]%p였다. 더 많은 FFN을 생략하거나 앞 문맥 없이 KV를 만드는 경우에는 충분하지 않았다.

선행 Span 후보에서 System·질문·응답 시작 경계는 변경하지 않았다. 어떤 추정기도 정답 Label, 미래 도착, 미래 Decode 길이를 사용하지 않았다. 별도의 학습형 Encoder나 보정된 세 범주 Risk Model은 실행하지 않았다. 참고로 [CLAA](https://arxiv.org/abs/2602.16054)는 계층 간 Attention 순위의 불안정성을 다룬다. 이 PoC에서 측정한 FFN 민감도와 동일한 지표는 아니다.

[비교 입력 및 코드](../pd_salience_asymmetric_prefill/configs/ffn_estimator.json) · [품질/비용 표](../pd_salience_asymmetric_prefill/tables/quality.csv) · [Pareto 그림](../pd_salience_asymmetric_prefill/figures/estimator_quality_cost.png)
