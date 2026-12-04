# Token-preserving FFN 축소

## 판정

`GO_PHENOMENON_ONLY`. BM25 비중요 행의 마지막 9개 FFN을 생략하면, 검사한 Held80에서 모든 Prompt Token과 Attention을 유지하면서 계산량을 줄일 수 있었다. 같은 PyTorch/FA3 프로토타입보다 빠르다. 가장 강한 vLLM PD보다 빠르지 않다.

| Held80 정책 | F1 차이 (95% CI, %p) | Target 연산 감소 | P 평균 (ms) | MuSiQue 차이 (%p) |
|---|---:|---:|---:|---:|
| Full | 0 | 0% | 386.48 | 0 |
| 절반의 비중요 행, 균일 FFN 18개 생략 | −3.90 [−9.03, +0.98] | 15.23% | 339.66 | −10.22 |
| 절반의 비중요 행, 끝 FFN 9개 생략 | +0.25 [0.00, +0.54] | 7.61% | 363.30 | 0.00 |
| 절반의 비중요 행, 균일 18개 층의 FFN Width 반감 | −4.79 [−10.11, +0.48] | 7.61% | 370.32 | −12.72 |

기준 F1은 46.60%다. 마지막 9개 FFN 정책은 Qasper에서 +1.00%p였다. 나머지 세 Task의 F1은 같았다. 보정 N32와 Held80은 문서 해시와 요청 ID를 분리했다. 처음 9개나 가운데 9개를 줄인 비교에서도 마지막 층의 민감도가 낮았다. Layer 배치가 중요한 요인이었다.

연산 감소율은 실제로 제출한 Projection Row, FFN Neuron Row, 유효 Attention Pair를 사용한다. GPU 하드웨어 명령 수로 측정한 값은 아니다. Width 대조는 실제로 작은 행렬로 계산했다. 전체 FFN 결과를 뒤에서 Masking한 값이 아니다.

같은 Natural EOS Trace의 3개 독립 프로토타입 시작에서 TTFT p95 비율은 0.898, 95% CI [0.887, 0.909]였다. 상대 5% Decode 보호는 확인되지 않았다. TBT p99 비율 CI [0.812, 1.220], TPOT p95 비율 CI [0.899, 1.132]다. vLLM Native PD는 이 정책보다 상당히 빨랐다.

이 결과는 후기 FFN 축소가 유망한 단일 GPU 계산 원리라는 뜻이다. 비중요 Token을 D로 이동하면 추가 이득이 발생한다는 근거가 아니다. D까지 분산한 Causal Chain 대조는 온라인 Guard가 작동하여 상태를 재사용하지 못했다.

[요청별 품질 및 비용](../pd_salience_asymmetric_prefill/tables/quality.csv) · [독립 Start 비율](../pd_salience_asymmetric_prefill/tables/paired_starts.csv) · [품질–작업량 그림](../pd_salience_asymmetric_prefill/figures/ffn_quality_work.png)
