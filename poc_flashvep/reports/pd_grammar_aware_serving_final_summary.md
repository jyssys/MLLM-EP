# Track C — Grammar-aware PD

판정: `HOLD_MORE_EVIDENCE`. 실제 문법 제약은 일반 요청의 지연에 영향을 줬다. 그러나 새로운 Native PD 배치는 검증하지 못했다. 검사한 구형 SGLang Jump-forward는 `NO_GO_ONLINE_BENEFIT`다.

## 답변

1. **결정 구간은 있었지만 연속 구간이 짧았다.** Native Qwen3-8B 응답 123건의 11,792토큰 중 201개 위치에서 유효 토큰이 하나뿐이었다. 연속 두 토큰 이상인 구간은 전체의 0.0933%였다.
2. **유효 토큰 하나를 기준으로 한 구간은 최대 5토큰이었다.** p50/p95/p99는 1/1/2토큰이었다. BFCL은 최대 1토큰이었다. 문자열 기준의 후보와 Tokenizer 기준의 결정 구간은 다르다.
3. **구형 Jump-forward가 D의 일을 줄였다고 결론낼 수 없다.** N32 진단에서 187번 점프했다. 187번 Extend로 재진입했다. 점프로 생긴 순증가는 447토큰이었다. 그 실행의 출력 길이와 배치 모양도 바뀌었다.
4. **Grammar-induced Prefill-heavy는 미확인이다.** Native NIXL PD에서 GPU 커널 실행을 단계별로 검증하지 못했다. 스케줄러 호출 수로 이를 대체하지 않았다.
5. **구형 Jump-forward는 일반 요청의 긴 지연과 함께 나타났다.** 같은 SGLang 빌드에서 일반 요청 TBT p99의 ON/OFF 비율이 1.433 [1.364, 1.505]였다. 각 비교에 128건, 독립 서버 쌍 세 개를 사용했다.
6. **기존 기법과 범위를 구분한다.** XGrammar는 문법 상태와 마스크 비용을 줄인다. Gram2Token은 토큰 유효성 확인을 GPU에서 가속한다. 구형 SGLang은 점프 뒤 요청을 재진입시킨다. 같은 기능이 아니다.
7. **별도 Append GPU의 실측 근거가 없다.** 현재는 D에서 기존 KV를 유지하는 방식을 우선한다. KV를 이동할 시간보다 절약한 계산이 크다는 증거가 없다.
8. **새로운 배치가 강한 기준선을 이겼다는 결과는 없다.** 공개 구형 SGLang에서는 Agg만 검증했다. 그 실행 경로의 PD를 재현하지 못했다. Native vLLM PD에서 신규 방식은 `NOT_MEASURED`다.
9. **문법과 내용 품질은 별도다.** Native 혼합 부하에서 문법 제약은 준수율을 높였다. 같은 조건의 구형 SGLang 점프는 준수율과 BFCL 인수 일치율을 유지했다고 입증하지 못했다.

## 공통 모델과 같은 GPU 예산

Native Qwen3-8B. 두 H100. 실제 제공 4.491 req/s. 아래는 구조화 요청 128건의 시작 1회다. NaN

| 배치 | 결정 토큰 비율 | 실제 Forward 수 | P/D Busy | TTFT p95 | TPOT p95 | TBT p99 | E2E p95 | 유효 + Joint Goodput | 스키마 준수 |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Native Agg Structured | 1.705% (Replay) | ― | ― | 136.31ms | 7.48ms | 20.75ms | 1.700s | 3.696건/s | 121/128 |
| Native PD Structured | ― | ― | ― | 430.45ms | 7.13ms | 11.16ms | 1.709s | 3.924건/s | 121/128 |
| PD + Jump-forward | ― | ― | ― | ― | ― | ― | ― | ― | NOT_MEASURED |
| 신규 Grammar-aware PD | ― | ― | ― | ― | ― | ― | ― | ― | NOT_MEASURED |

두 Native 배치가 같은 스키마 5건을 거부했다. 스키마의 미지원 키워드나 대체 Backend 오류를 전체 분모에 포함했다. 각 배치는 다른 GPU 쌍에서 실행했다. 이 표로 같은 GPU의 인과적 배치 차이를 판정하지 않는다.

동일 GPU 0–1에서의 새 혼합 비교는 [혼합 실행 보고서](pd_grammar_mixed_execution_summary.md)를 참고한다. Native PD의 일반 요청 TBT p99 비율은 1.090 [1.025, 1.158]이었다. Native Agg는 0.854 [0.651, 1.121]였다. 두 비율의 비는 1.276 [0.982, 1.657]이었다. 이 구간은 1을 포함한다. PD에서만 생긴 효과라고 확정하지 않는다.

## 같은 SGLang 빌드의 강한 비교

Qwen2.5-7B BF16. GPU 7 한 대. 실제 제공 4.491 req/s. 한 번에 일반 64건과 구조화 64건을 넣었다. 각 방식의 서버를 세 번 새로 시작했다. 표에는 세 시작에서 각각 나온 범위를 적었다.

| 구성 | 최종 p95 | 일반 TBT p99 | 스키마 준수 | 전체 Decode SLO |
|---|---:|---:|---:|---:|
| 점프 OFF, Overlap OFF | 10.30–10.55s | 188.01–216.37ms | 60–61/64 | 7–10/128 |
| 점프 ON, Overlap OFF | 20.92–21.25s | 275.38–304.91ms | 59/64 | 0–2/128 |
| Native Overlap, 점프 비활성 | 표 C 참조 | 표 C 참조 | 60–61/64 | 6–8/128 |

점프 ON의 최종 p95 비율은 OFF 대비 2.034 [1.925, 2.148]이었다. Native Overlap 대비 2.148 [2.114, 2.183]이었다. 스키마 준수율 차이는 OFF 대비 −2.60%p [−6.77, 0.00]%p였다. 그 차이가 품질 비열등성을 입증하지 않는다.

### 짧은 점프를 줄인 진단

같은 구형 XGrammar에서 후보 문자열 길이가 UTF-8 16바이트 또는 32바이트 이상일 때만 점프했다. 바이트 수는 토큰 수가 아니다. OFF, 제한 없는 ON, 16바이트, 32바이트의 E2E p95는 각각 10.21, 20.79, 11.39, 10.42초였다. 각 Arm은 N128, 시작 1회다.

32바이트 제한은 악화를 대부분 줄였다. OFF 대비 이득은 없었다. 전체 Decode SLO도 OFF 11/128, 32바이트 6/128이었다. 짧은 점프와 재진입이 비용에 기여한다는 진단이다. 실행하지 않은 Native vLLM 최적화의 효과로 바꾸지 않는다.

## 선행연구와 범위

[SGLang](https://arxiv.org/abs/2312.07104)의 Jump-forward 구현은 [이 PR](https://github.com/sgl-project/sglang/pull/4032)에서 제거됐다. 이 실험은 제거 전 Native 코드로 되돌아가 기능을 검증했다. 구형 빌드의 토큰 재분할, 재입장, 클라이언트 전송 비용이 합쳐진 결과다. CUDA Kernel 차원의 간섭 원인은 따로 확정하지 않았다.

[DOMINO](https://proceedings.mlr.press/v235/beurer-kellner24a.html)는 Tokenizer 경계를 포함해 제약을 적용한다. [XGrammar](https://arxiv.org/abs/2411.15100)는 문법 상태와 마스크를 빠르게 관리한다. [Gram2Token](https://proceedings.mlr.press/v306/hua26b.html)은 GPU 친화적인 문법 제약을 다룬다. 이 자료에서 Native PD Append Worker의 우위를 추론하지 않았다.

우선 순위는 D-local 실행이다. 긴 결정 구간의 비중이 실제로 커지는 도메인이 있으면, 같은 KV를 유지한 상태에서 배치 재입장 없이 실행할 수 있는지 확인한다. 구간이 짧은 현재 BFCL 샘플에는 별도 GPU를 권고하지 않는다.

[표 C와 모든 지표](../pd_verification_disaggregation/evidence/tables/C_summary.csv), [Paired CI](../pd_verification_disaggregation/evidence/tables/pairs.json), [재현](../pd_grammar_aware_serving/README.md).
