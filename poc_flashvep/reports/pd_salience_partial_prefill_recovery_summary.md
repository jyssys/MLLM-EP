# Continuous Ahead-of-time Prefill 및 KV Recovery

## 구현과 관측 범위

실행기는 이미 도착한 FIFO 요청만 사용한다. P가 요청 A를 처리할 때 D는 B의 Span을 준비한다. B의 허용 작업이 끝나면 D는 도착해 대기 중인 C까지 준비할 수 있다. P의 입장 순서는 바뀌지 않는다.

CPU의 BM25 점수로 Token 구간을 정한다. D는 이미 실행 가능하거나 진행 중인 Decode가 없을 때만 짧은 Layer-group을 제출한다. 전 계층이 끝난 Span만 게시한다. Decode가 들어오면 유효한 중간 상태를 보관한다. 다음 적격 구간에서 Resume한다. P가 먼저 요청을 가져가면 기다리지 않는다.

P에서 원래 Token 위치를 유지한다. D가 만든 비중요 Span의 KV를 배치하고, 필요한 행만 다시 계산한다. 각 계층에서 갱신한 KV를 해당 계층의 Attention 전에 설치한다. D는 기존 로컬 KV와 P에서 바뀐 Row만 결합한다. 원래 위치는 누락한 앞 문맥을 복구하지는 못한다.

## Natural EOS 연속성

Qwen3-8B, H100 0–1, Held80, 실현 Offered 4.407 req/s. 아래는 독립 Calibration48과 고정 32,768-token 버퍼를 사용한 3개 시작이다. D의 비중요 Span에서 일부 FFN을 실제로 생략했다. 요청당 최대 8개 128-token Span을 계획했다. 각 Span의 Recovery 비율은 20%다.

| Start | 준비 완료된 요청 / 전체 | 재사용 요청 / 전체 | Pause / Resume | Resume 후 재사용 요청 | Fallback | D host-quiet 활용 | P 연산 감소 | 총 Target 연산 감소 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2/80 | 7/80 | 2 / 1 | 1 | 73/80 | 1.79% | 0.38% | 0.13% |
| 2 | 10/80 | 16/80 | 6 / 4 | 4 | 64/80 | 5.26% | 1.28% | 0.46% |
| 3 | 14/80 | 24/80 | 8 / 5 | 4 | 56/80 | 6.95% | 1.68% | 0.63% |

P가 가져가기 전에 Salience를 계산한 요청은 각 Start에서 79/80이다. D가 게시한 Span 수는 34, 112, 143개다. 표의 ‘준비 완료’는 요청의 제한된 계획이 모두 끝났다는 뜻이다. 일부 Span만 준비해도 재사용할 수 있다.

D host-quiet의 분모는 Decode 요청의 Host 구간을 합집합으로 빼고 남은 시간이다. 물리 GPU Idle 또는 보장된 시간창이 아니다. 세 실행에서 12ms Guard가 각각 한 번 작동했다. 최대 관측 quantum은 15.52, 25.26, 15.79ms였다. 초과 뒤에는 새 작업을 막았다.

같은 Full 대조의 평균 P 서비스는 405.06ms, 후보는 403.76ms였다. Host 제출, 통합, 동기화를 포함한다. 같은 대비의 전체 TTFT p95 비율은 0.997, 95% CI [0.962, 1.032]다.

Fixed16에서는 64건 중 20건이 Span을 재사용했고 Resume은 3회였다. P 연산은 1.59% 줄었다. 총 Target 연산은 0.10% 늘었다. Fixed32와 Fixed64에서는 각각 2/64건만 재사용했다. 절대 Decode SLO는 63/64와 58/64였다. 같은 프로토타입 Full 대조는 두 경우 모두 64/64였다.

Exact Prefix Fixed16 대조는 56/64건 재사용, Pause 5회, Resume 2회였다. 절대 Decode SLO는 64/64였다. P 연산은 3.26% 줄었다. 전체 연산은 폐기분을 포함해 0.09% 늘었다. 이는 연산 이동 대조다.

계산량에는 유효 KV로 이어지지 않은 D 작업과 P의 Recovery가 들어 있다. 원자료의 `unused_background_flop`은 설치된 Span으로 이어지지 않은 D 작업이다. 게시한 Span에서 일부 덮어쓴 D Row까지 이 수치에 합치지는 않았다. 해당 중복 연산은 총 Target 비용에 남는다.

## 정확도 및 복구 비용

8,192-token C0에서 Recovery 0%, 10%, 50%, 100%의 최종 Logit 상대 RMS 오차는 각각 0.3478, 0.1709, 0.0861, 0이었다. 100% Recovery는 Full-equivalent 대조다. 삭제한 D 계산을 비용에서 빼지 않았다.

| Held80 정책 | F1 차이 (95% CI, %p) | 구조적 총 Target 연산 감소 |
|---|---:|---:|
| 1,024-span / 85% 보호 / FFN 반감 / R20 | −4.49 [−10.23, +0.71] | 4.79% |
| 1,024-span / 70% 보호 / Anchor128 / R20 | −2.60 [−6.52, +0.53] | −3.20% |
| Causal 75% Prefix / 마지막 FFN 9개 생략 | −6.93 [−12.71, −1.97] | 11.51% |

첫 정책은 Qasper −10.24%p, MuSiQue −8.14%p였다. Anchor 대조는 MuSiQue −7.50%p였다. 독립 보정 Online에서 일부 Span만 썼을 때도 세 Start의 F1 차이는 −3.60, −3.70, −2.56%p였다. 95% CI 하한은 −8.43, −8.22, −6.18%p였다. 세 경우 모두 비열등성을 확인하지 못했다. Token을 보존해도 문맥을 놓친 KV로 품질을 보장할 수 없다.

## 결론

단발 Offload가 아니다. 여러 실제 요청과 여러 Decode 사이에서 준비·재개·재사용을 실측했다. 다만 기존 강한 기준선 대비 순이익, 품질, 상대 Decode 보호를 동시에 얻지 못했다. Broad한 Decode-safe Headroom은 입증하지 못했다.

[연속 실행 Timeline](../pd_salience_asymmetric_prefill/figures/online_fifo_timeline.png) · [요청별 원자료](../pd_salience_asymmetric_prefill/tables/online_requests.csv) · [KV/Hidden 오차](../pd_salience_asymmetric_prefill/figures/layer_state_recovery.png)
