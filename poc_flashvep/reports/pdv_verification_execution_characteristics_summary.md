# 검증 실행 특성

Native vLLM이 Qwen2.5-Math-PRM-7B의 각 풀이 단계에 점수를 반환했다. 생성기는 Qwen3-8B BF16이다. 두 모델은 서로 다른 가중치와 KV Cache를 사용한다.

Native Verifier의 요청 한도는 4,096토큰이다. STEP Pooling은 순차 Decode를 실행하지 않는다. vLLM은 이 Worker의 CUDA Graph를 Piecewise로 설정했다. 이 실험의 Native PRM은 Chunked Prefill을 사용하지 않았다.

## 점수 검증

공식 [Qwen PRM](https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B) 템플릿을 사용했다. 단계 끝에 `<extra_0>`을 넣었다. Native `STEP` pooler에서 해당 위치의 두 클래스 확률을 읽었다. 단건과 배치 점수의 최대 절대 오차는 0.002224였다. 정답으로 끝난 오답 풀이에서도 앞 단계의 점수는 0.01967이었다. 이 세 예시는 `CORRECTNESS_ONLY`다.

## 실제 요청

| 구성과 검색 | 요청 | V 호출 | V HTTP p95 | 차단된 피드백 시간 p95 | 최종 답변 p95 | 정답 |
|---|---:|---:|---:|---:|---:|---:|
| (PD)(V), Best-of-4 | 32 | 32 | 160.00ms | 177.25ms | 6.95s | 18/32 |
| (PD)(V), Beam 2×2 + 최종 생성 | 32 | 287 | 91.12ms | 663.88ms | 10.03s | 18/32 |
| (PD)(V), 생성–검증–수정 | 32 | 64 | 56.07ms | 124.61ms | 11.85s | 18/32 |
| (PD)(V), Thinking Best-of-2 | 32 | 32 | 141.66ms | 173.74ms | 18.10s | 5/32 |

이 표는 `MEASURED_ONLINE_SCREEN`이다. 서로 다른 검색 알고리즘의 순위를 뜻하지 않는다. Thinking 입력은 별도의 어려운 문제 집합이다. Best-of-4의 실제 제공 부하는 1.912 req/s였다. Beam과 수정 실험의 실제 제공 부하는 1.161 req/s였다. V 지연은 클라이언트에서 점수를 받은 시간까지다. 서버 대기와 통신도 포함한다.

탐색의 문제 수는 GSM8K 16, MATH-500 12, AIME 2024 4였다. 2GPU Held64는 각각 32, 24, 8건이다. 3GPU Held128은 72, 44, 12건이다. 탐색과 Held-out은 서로 다른 문제다. Held64와 Held128을 합쳐 독립 192문제로 계산하지 않는다.

Best-of-4의 V는 128개 궤적과 2,934개 단계에 점수를 냈다. 최종 후보 외에 생성한 토큰은 46,634개였다. 전체 생성은 61,698개였다. 128개 생성 중 46개가 출력 제한에 도달했다. 이는 자연 종료가 아니다.

첫 Beam 설정은 5개 문단에서 종료했다. 이 설정에서는 답을 하나도 채점하지 못했다. 별도 설정은 8개 문단을 허용하고, 완료하지 못한 경로에 생성 기회를 한 번 주었다. 두 결과를 섞지 않았다.

## 물리 계측

전용 V의 커널 구간 합집합은 21.137초 중 7.48%였다. Nsight의 Clean/Profile/Clean 점검에서 TTFT p95 차이가 −59.46%였다. TBT p99 차이는 −5.73%였다. 최종 지연 p95 차이는 −0.51%였다. 이 캡처는 `DIAGNOSTIC`이다. V의 서비스 용량이나 안전하게 쓸 수 있는 여유로 해석하지 않는다.

생성기만 실행한 P와 D도 각각 캡처했다. TTFT p95가 깨끗한 대조 평균보다 각각 −38.06%, −39.65% 달랐다. 서로 다른 시작에서 수집했고 모두 Observer Gate를 통과하지 못했다. P/D/V의 물리적 중첩과 HBM 대역폭은 확정하지 않았다.

V는 생성과 달리 요청마다 여러 단계 점수를 한 번에 반환했다. Beam에서는 그 점수를 받을 때까지 같은 요청의 다음 생성이 대기했다. GPU 계산 제한, HBM 제한 및 물리적 간섭의 크기는 확정하지 않았다.

원본: [A 지표](../pd_verification_disaggregation/evidence/tables/A_summary.csv), [실행 및 추적](../pd_verification_disaggregation/evidence/raw/pdv/).
