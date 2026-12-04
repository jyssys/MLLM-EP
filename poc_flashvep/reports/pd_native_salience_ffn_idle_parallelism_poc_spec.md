# Native vLLM FFN 축소 및 D 선행 Prefill — 실험 계약

기준 커밋은 `06db259aac7115d0c8ac292541ff835ed7f6ceea`다. 기존 실험 자료를 수정하지 않는다. 최종 후보는 vLLM 0.32.0의 Native 스케줄러, Chunked Prefill, Paged KV, NIXL 및 HTTP 경로를 사용한다. 별도 PyTorch 실행은 품질과 정합성 대조다.

## 비교 조건

- Dense Qwen3-8B와 MoE Qwen3-30B-A3B는 원본 BF16이다. H100 Pair와 모델 Revision을 각 실행에 기록한다.
- Native 원본, 패치 OFF, 패치 ON을 분리한다. 동일 Runtime의 ON/OFF를 주요 인과 대조로 사용한다. Native 원본 대비 OFF 차이도 기록한다.
- 처음에는 16,384 입력과 Fixed16을 사용한다. 이후 8K/32K 또는 Fixed32/64를 기전 대조로 사용한다. 합성 입력은 품질 자료로 사용하지 않는다.
- 자연 출력 품질은 LongBench v1의 Qasper, MuSiQue, HotpotQA 및 2WikiMultiHopQA를 포함한다. 기존 Held80의 재현과 새 평가를 구분한다. 훈련 또는 보정에서 쓴 요청 ID와 문서 해시를 새 평가에서 제외한다.
- 도착률과 도착 시간을 고정한다. 유한 요청군의 처리량을 지속 용량으로 표시하지 않는다. Timeout과 실패를 전체 제공 요청 수에 포함한다.
- TTFT ≤5,000ms, 모든 양의 TBT ≤34ms, TPOT ≤33ms를 사용한다. 절대 Decode SLO 통과율은 전체 제공 요청의 95% 이상이다. 상대 TBT p99와 TPOT p95의 허용 악화는 각각 5%다.
- 품질 Gate는 짝지은 F1 차이의 95% CI 하한 ≥−1%p다. 각 Task의 F1 점추정은 −5%p 이상이어야 한다. 초기 선별에는 평균 −2%p 목표를 사용한다.
- GO는 강한 적격 비교군 대비 TTFT p95 또는 Joint Goodput 15% 이상 개선이 필요하다. 독립 시작 ≥3회와 Decode 및 품질 보호가 필요하다.

## 원인 분리

연산 축소, D로 이동한 연산, 재계산, 준비 중 폐기한 연산을 각각 센다. FFN의 실제 제출 행과 구조적 FLOP을 구분한다. Decode의 FFN은 줄이지 않는다.

정확한 D Prefix를 먼저 검사한다. Attention의 인과관계가 없는 임의 Span KV 결합은 사용하지 않는다. 동일 Mask의 P-only와 D+P를 짝지어 검증한다. 아직 도착하지 않은 요청을 사용하지 않는다.

KAIROS와 FluidPD 자료를 초기부터 병행한다. 원본 코드, 이식, 부분 재현을 구분한다. 강한 공통 조건의 실제 배열을 측정하지 못한 Arm은 미실행으로 기록한다.

GPU Busy, Host quiet, 실행 전 Guard 여유는 서로 다른 측정이다. Profiler가 주요 지표를 5%보다 많이 바꾸면 해당 관측은 진단 자료다.
