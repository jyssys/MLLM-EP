# Exact Cooperative Prefill — 정합성과 비용

## 판정

`CORRECTNESS_ONLY`. BF16 Qwen3-8B에서 동일 계층의 Attention을 먼저 계산했다. 그다음 FFN 입력 행을 P와 D에 분배했다. 두 결과를 원래 순서로 모은 뒤 다음 계층을 실행했다. 이 방식은 연산 이동이다. 전체 Target 연산량은 줄지 않았다.

| Prompt Tokens | Full P Forward (ms) | Local FFN Partition (ms) | Peer FFN Partition (ms) | Peer Activation Payload (bytes) |
|---:|---:|---:|---:|---:|
| 256 | 24.72 | 35.53 | 82.80 | 75,497,472 |
| 1,024 | 37.37 | 41.30 | 34.16 | 301,989,888 |
| 4,096 | 135.85 | 139.78 | 112.45 | 1,207,959,552 |
| 8,192 | 280.26 | 285.88 | 229.60 | 2,415,919,104 |

각 행은 단일 대조다. 시간은 Host 경계와 동기화를 포함한다. Gather, 복사, Barrier의 GPU-exclusive 시간을 각각 계측하지 못했다. 이 표로 안정적인 속도 이득을 주장하지 않는다.

Payload는 실제 선택 Row × 36층 × Hidden 4,096 × BF16 2 bytes × 왕복으로 다시 계산했다. 초기 JSON의 Payload 추정은 짝수 길이에서 정수 나눗셈의 위치 때문에 294,912 bytes를 더 셌다. 원자료와 측정 시간은 변경하지 않았다.

- 동일 FA3 대조와 비교한 Greedy16 일치는 Local FFN과 Peer FFN 모두 4/4다. 수집한 Hidden/KV 표본 및 첫 Logit의 상대 RMS 오차는 0이었다.
- 같은 가중치의 Transformers SDPA 대조와 직접 FA3 대조는 3/4 일치했다. 1,024 Tokens에서 달랐다. 이 차이는 독립 데이터에서 확인한 일반적인 품질 보장이 아니다.
- Exact D Prefix는 네 길이에서 Greedy16이 4/4 일치했다. 256 Tokens에서 첫 Logit 상대 RMS 오차는 0.01499였다. 다른 세 길이에서 0이었다.
- D가 연속 Prefix를 256-token Chunk로 만들어 네 번 게시한 별도 대조는 Greedy16이 8/8 일치했다. 동일 BM25 mask로 끝의 9개 FFN 계층을 줄인 분산 대조는 같은 P-only 정책에 대해 7/8 일치했다. 둘 다 계산 Row와 유효 Causal Pair의 중복 여부를 검사했다.
- 자연 출력 Held80에서 50% Exact Prefix의 F1은 46.60%에서 45.35%로 변했다. 차이는 −1.25%p, 95% CI [−3.75, 0.00]%p였다. 계산 의존성 보존과 서로 다른 BF16 실행 모양의 출력 일치는 다른 조건이다.

FFN 분할은 계층마다 Attention 결과가 필요하다. 대기 중인 뒤 요청을 독립적으로 준비하는 방식이 아니다. Exact Prefix에는 이런 교차 계층 왕복이 필요하지 않다. 대신 D가 가능한 작업은 문서의 앞에서부터 이어지는 범위로 제한된다.

[디버그 원자료](../pd_salience_asymmetric_prefill/evidence/c0_fidelity.json.gz) · [Causal Chain 대조](../pd_salience_asymmetric_prefill/evidence/causal_chain_control.json)
