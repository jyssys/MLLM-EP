# PDV 및 Grammar-aware PD — 종합 결과

Native vLLM에서 P, D, V의 배치를 비교했다. 별도 실험에서는 구조화 문법이 일반 Decode에 미치는 영향을 확인했다. 새로운 Multi-GPU Method의 GO 기준은 충족하지 못했다.

## 첫 페이지 요약

- **PDV:** 3GPU·128건·독립 시작 3회에서 `(PD)(PD)(V)`의 TBT p99는 복제 Agg 대비 0.541배 [0.444, 0.659]였다. 최종 p95는 0.908배 [0.651, 1.266], Verified Goodput은 1.056배 [0.898, 1.242]였다. Decode는 최고 111/128로 95% 기준을 통과하지 못했다.
- **검증 중첩:** 반복적으로 발생하는 피드백 대기는 관측했다. 기존 Native STEP 경로에서 Verifier KV Prefix 적중은 0이었다. 한정된 추측 확장은 64건에서 최종 p95를 0.74% 낮췄지만 Decode SLO 통과를 53/64에서 46/64로 낮췄다.
- **Grammar:** 128건에서 완료한 123개 응답을 재생했다. 출력의 1.705%에서 유효 토큰이 하나였다. 연속 두 토큰 이상인 구간은 0.0933%였다.
- **Native 혼합 부하:** 128건과 독립 시작 3회에서 PD의 일반 요청 TBT p99는 제약 ON/OFF 비율 1.090 [1.025, 1.158]이었다. Agg 대비 효과 차이의 신뢰구간은 1을 포함했다.
- **구형 SGLang Jump-forward:** 같은 빌드에서 점프를 켜면 최종 답변 p95가 2.034배 [1.925, 2.148]가 됐다. 한 번에 여러 토큰을 처리하더라도 재진입 비용이 있었다. 현재 Native PD나 모든 Jump-forward 구현에 일반화하지 않는다.

| 방향 | 독립 판정 |
|---|---|
| A-I 전용 V Worker | GO_PHENOMENON_ONLY |
| A-II 자원 제약 Placement | HOLD_MORE_EVIDENCE |
| A-III 완전 분리 이상 | NO_GO_ONLINE_BENEFIT |
| C Grammar-aware PD | HOLD_MORE_EVIDENCE |

## 검증 계약

Native vLLM 0.32.0+cu129, NIXL 1.4.1과 H100 SXM 80GB를 사용했다. 각 비교에 해당 GPU 수, 모델 Revision, 데이터, 도착 Trace 및 출력 계약을 기록했다. 모든 GPU를 같은 Arm에 투입한 실험은 아니다.

예정 도착부터 첫 실제 토큰까지 TTFT를 계산했다. Track A의 TTFT는 후보 분기의 첫 토큰까지다. 최종 답변은 V의 점수까지 기다린다. TPOT는 첫 토큰과 마지막 토큰 사이 시간을 토큰 간격 수로 나눈 값이다. TBT p99는 양의 클라이언트 토큰 전달 간격의 분위수다.

Decode SLO는 요청별 TPOT ≤33ms와 모든 양의 TBT ≤34ms의 AND다. TTFT ≤5초를 더해 Joint SLO를 계산했다. Track A의 Verified Goodput에는 검증된 정답과 최종 지연 ≤60초도 요구했다. 실패와 Timeout을 제공 요청 분모에서 제외하지 않았다. Decode 통과율의 적격 기준은 95%다.

95% CI의 독립 단위는 서버 시작 쌍이다. 지연 비율은 Paired log-ratio Student-t 구간을 사용했다. 품질은 같은 요청의 차이를 Bootstrap했다. 요청을 서버 시작으로 세지 않았다. 그림은 아래 원본으로 재생성할 수 있다.

## 보고서

| 항목 | 원문 |
|---|---|
| A: 배치, 품질, 검증 비용 | [PDV 종합](pdv_disaggregation_final_summary.md) |
| A: 실행과 Profiler | [검증 실행](pdv_verification_execution_characteristics_summary.md) |
| A: 대조와 기존 방법 | [2GPU](pdv_two_gpu_interference_summary.md), [3GPU](pdv_three_gpu_architecture_summary.md), [배치](pdv_resource_constrained_placement_summary.md), [중첩](pdv_overlap_incremental_verification_summary.md), [원본 및 Proxy](pdv_specscale_spex_baselines_summary.md) |
| C: 결정 토큰, Mixed Decode, 점프 | [Grammar 종합](pd_grammar_aware_serving_final_summary.md), [결정 구간](pd_grammar_deterministic_run_summary.md), [혼합](pd_grammar_mixed_execution_summary.md) |
| 소스 및 재현 | [코드](../pd_verification_disaggregation/README.md), [Grammar 코드](../pd_grammar_aware_serving/README.md) |
| 근거 | [원본 인덱스](../pd_verification_disaggregation/evidence/raw/index.csv), [검증한 지표](../pd_verification_disaggregation/evidence/tables/), [그림](../pd_verification_disaggregation/evidence/figures/), [실패 기록](../pd_verification_disaggregation/failure_ledger.md) |

후속 우선순위는 생성 복제본과 전용 V를 두는 배치다. 빈번한 Step Verification에서 같은 품질과 95% Decode Gate를 먼저 확인한다. Grammar는 긴 결정 구간이 실제로 충분한 도메인을 찾은 뒤 D-local 실행을 검토한다. 이 데이터의 짧은 구간에는 새 GPU를 두지 않는다.
