# Salience-aware Asymmetric Prefill — 실험 계약

## 판정 범위

이 실험은 도착한 새 요청에 한정한다. 같은 문서를 재사용하는 APC는 본 효과에 포함하지 않는다. 이전 Token 제거 결과는 Exact Cooperative, 축소 FFN 또는 Partial KV Integration의 선행 Gate가 아니다.

- C0는 BF16 원본 Weight와 Attention을 유지한다. 한 GPU에서 원본 Transformers 경로와 직접 구현 경로의 자연 수치 차이를 먼저 기록한다.
- Exact의 기준은 동일 요청의 Greedy Token 일치다. Hidden 및 KV 상대 RMS 오차, 첫 Logit 오차도 기록한다. 보조 수치 허용 범위는 BF16 단일 GPU 대조의 최대 관측 오차의 2배 또는 바닥값으로 정한다. 바닥값은 상대 RMS 0.005, Logit 최대 절대 0.02다.
- C1은 실제 FFN Row 또는 중간 뉴런의 연산을 줄인다. Attention 및 모든 Prompt KV를 유지한다.
- C2에서 처음부터 연결된 Prefix만 Exact Continuation으로 분류한다. 격리한 Span의 KV는 원래 Position을 사용해도 근사다. P에서 복구한 KV는 해당 계층의 Attention 전에 갱신한다. 100% 복구 대조에서도 D가 버린 일을 센다.
- C3는 Random, BM25, Draft Look-ahead, 필요시 Estimator 간 불일치를 비교한다. Reference Answer나 미래 출력은 온라인 선택에 쓰지 않는다.
- C4는 이전과 같은 Drafter 및 더 큰 Drafter를 별도 검증한다. 실제 Draft 비용을 뺀 Arm은 Prepared 대조로만 표시한다.

## 품질과 성능

- 모델은 원본 BF16 Qwen3-8B를 우선 사용한다. 해당 모델의 고정 Revision은 `b968826d9c46dd6066d109eabc6255188de91218`이다. MoE와 64K는 지원 및 이득 확인 후 확장한다.
- LongBench v1의 네 Task를 사용한다. Qasper와 MuSiQue를 유지한다. 보정 세트와 검증 세트는 요청 ID와 문서 해시를 분리한다. 보정에서 정책 선택 후 후보를 고정한다.
- 초기 품질 기준은 평균 F1 −2%p 이내다. 최종 기준은 Task별로 짝을 유지한 95% Bootstrap CI 하한 −1%p 이상이다. 어느 Task도 점추정 −5%p 아래로 하락하면 안 된다. 짧은 선별 표본으로 품질 비열등성을 선언하지 않는다.
- Joint SLO는 TTFT ≤5,000ms, TPOT ≤33ms, 모든 양의 TBT ≤34ms다. Decode 기준은 완료한 적격 요청 기준이 아니라 전체 offered 요청의 95% 이상이다. 미완료는 실패로 센다.
- GO에는 가장 강한 적격 기준선 대비 온라인 TTFT p95 또는 Joint Goodput 15% 이상 개선이 필요하다. TPOT p95 및 TBT p99의 상대 5% 보호도 각각 확인한다. 독립 Start는 최소 3회다.
- P/D의 계산 타이밍, 가용 KV, 전송 및 비용은 각각 구분한다. FLOP은 실제로 제출한 Row와 유효 Causal Pair로 계산한다. 이는 하드웨어 Counter로 측정한 FLOP 인스트럭션 수가 아니다.

## 연속 선행 실행과 Decode 보호

선행 실행 Worker는 한 번의 Open-loop 실행에서 FIFO 대기 요청을 계속 확인한다. 미래 도착은 사용하지 않는다. P가 A를 처리할 때 B, 이후 C를 준비할 수 있다. 입장 가능한 Decode가 있으면 새 D Background 작업을 시작하지 않는다.

작업 경계는 짧은 Layer-group이다. 이미 제출한 CUDA Kernel의 선점을 가정하지 않는다. 안전한 상한을 확인하기 전에는 Active Decode에 삽입하지 않는다. 임시 상태는 별도 KV 예산에 넣는다.

P가 요청을 가져갈 때 그때까지 전 계층이 완료된 유효 Span만 가져간다. 진행 중인 Span은 완료할 때까지 P를 막지 않는다. 워커는 이미 유효한 상태를 남기고 정지하거나 Resumption을 한다. 부족하면 P가 더 계산하거나 Native로 돌아간다.

단일 A/B 중첩은 정합성 또는 기전 검사다. 연속 실행에서는 도착, P 시작, D 작업 경계, Decode 입장, 상태 준비, Resume 및 재사용을 기록한다. 각 요청에 대해 재사용률, 폐기된 작업, Fallback, 실제 P 계산 및 클라이언트 SLO를 보고한다.

증거 클래스는 `MEASURED_ONLINE`, `MEASURED_ONLINE_SCREEN`, `MEASURED_OFFLINE`, `CORRECTNESS_ONLY`, `STRUCTURAL_ACCOUNTING`, `OFFLINE_ORACLE`, `DIAGNOSTIC`, `NOT_MEASURED`다.
