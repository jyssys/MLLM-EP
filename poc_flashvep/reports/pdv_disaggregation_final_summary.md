# Track A — Prefill, Decode, Verification

전용 V와 P/D/V 완전 분리는 같은 선택이 아니다. 생성기를 두 GPU에 복제하고 V를 분리한 구조는 3GPU 탐색에서 가장 높은 Verified Goodput을 기록했다. P까지 분리한 구성은 같은 이득을 내지 못했다.

| 질문 | 판정 | 핵심 근거 |
|---|---|---|
| A-I 전용 V | GO_PHENOMENON_ONLY | Held128 세 시작에서 (PD)(PD)(V)의 TBT p99가 복제 Agg보다 45.9% 낮았다. 최종 p95와 Goodput은 GO 기준을 충족하지 않았다. |
| A-II 최적 배치 | HOLD_MORE_EVIDENCE | 탐색의 배치 순위가 3GPU Held-out에서 바뀌었다. 넓은 부하에서 학습한 배치 모델은 검증하지 못했다. |
| A-III 완전 분리 이상 | NO_GO_ONLINE_BENEFIT | 검사한 선검증, 추측 확장 및 지연 배치에서 재현 가능한 순이익을 확인하지 못했다. |

3GPU TBT p99의 Paired 비율은 0.541 [0.444, 0.659]였다. 최종 p95는 0.908 [0.651, 1.266], Verified Goodput은 1.056 [0.898, 1.242]였다. 후보의 최대 Decode 통과는 111/128이었다. 절대 95% 기준에는 미달했다. 이 비교는 고정 GPU 예산에서 전체 배치의 결과다. V 분리만의 인과 효과를 고정한 대조는 아니다.

## 핵심 질문

1. **실행 계약.** PRM은 Non-generative Forward로 각 단계의 점수를 한 번에 전달한다. D는 연속 토큰을 생성한다. P와 V 모두 Forward가 있지만 V의 응답이 다음 생성 단계를 차단할 수 있다. 물리적 Compute/HBM 제한의 차이는 확정하지 않았다.
2. **검증 수와 시간.** Best-of-4에서는 32건에서 V 호출 32회, Beam에서는 287회였다. (PD)(V)의 V HTTP p95는 각각 160.00ms, 91.12ms였다. Beam의 피드백 대기 p95는 663.88ms였다.
3. **(P)(DV).** 같은 2GPU 탐색에서 복제 Agg보다 TBT p99가 높았다. Low-load에서도 두 배치의 전체 SLO 준수율이 달랐다. Native 런타임의 물리적 Compute 간섭만 떼어낸 결과는 아니다.
4. **(PD)(V).** 분리한 V가 생성기의 P/D 영향까지 제거하지는 않는다. 입력과 Decode가 생성 Worker 내부에서 계속 경쟁한다. 실제 지연은 배치와 부하에 따라 달랐다.
5. **(PV)(D).** 탐색에서 최종 지연과 V 대기가 (P)(DV)보다 낮은 경우가 있었다. 모든 부하에서 일관되게 우수하지 않았다. P/V 우선순위 경쟁을 물리 계측으로 확정하지 못했다.
6. **완전 분리.** 3GPU 탐색에서 완전 분리가 최선이 아니었다. 반복 표의 비교는 같은 GPU와 같은 Trace에서 했다.
7. **전용 V의 동기.** V를 분리한 (PD)(PD)(V)에서 Decode Tail이 작아졌다. 이 결과는 V를 위한 GPU가 항상 필요하다는 뜻이 아니다. GPU 예산에 따른 생성 복제본 수도 고려해야 한다.
8. **예산과 배치.** 2GPU와 3GPU에서 다른 Pareto 순위를 관측했다. 두 표는 실측이다. 4GPU 이상에서의 조합은 메모리 추정에 한정한다.
9. **예측.** 탐색의 최종 p95를 기준으로 고른 배치를 Held-out에서 확인했다. 배치 오차와 관측 시작 수를 남겼다. 범용 Placement Model의 정확도를 입증한 결과는 아니다.
10. **중첩 및 재사용.** 완료 후보의 선검증은 N32에서 0.53–7.78%의 최종 p95 감소를 보였다. STEP Prefix Cache의 조회와 적중은 0이었다. 동일 점수의 재사용 가능성과 Native KV 적중을 혼동하지 않는다.
11. **SpecScale/SPEX 대비.** SpecScale의 중복 계산 제거·검증 배치와 SPEX의 추측 확장은 별도 알고리즘이다. 이번 연구는 GPU 배치가 미치는 효과를 분석했다. Proxy는 각 논문의 일부만 비교했다.
12. **강한 기준선.** 15% 이상의 개선과 품질·Decode Gate를 함께 충족한 새로운 구성은 없었다.
13. **품질과 GPU 효율.** 같은 모델, 검색 예산, 점수 집계를 유지했다. 샘플링 결과는 시작과 배치에 따라 달랐다. 경쟁 관계는 정확도, Verified Goodput, GPU·s/정답으로 구분했다.
14. **EPD와의 유사성.** 세 단계의 자원 요구와 우선순위가 다르다는 동기는 있다. 전용 단계의 범용 이득이나 MLLM EPD와 같은 수준의 신규성을 입증하지는 못했다.

## 비교의 경계

| GPU | 배치 | 온라인 범위 | 상세 |
|---|---|---|---|
| 2 | (PDV)(PDV) | Screening과 Held64 | [2GPU 표](pdv_two_gpu_interference_summary.md) |
| 2 | (P)(DV) | Screening | [2GPU 표](pdv_two_gpu_interference_summary.md) |
| 2 | (PD)(V) | Screening과 Held64 | [2GPU 표](pdv_two_gpu_interference_summary.md) |
| 2 | (PV)(D) | Screening과 Held64 | [2GPU 표](pdv_two_gpu_interference_summary.md) |
| 3 | (PDV)(PDV)(PDV) | Screening과 Held128 | [3GPU 표](pdv_three_gpu_architecture_summary.md) |
| 3 | (PD)(PD)(V) | Screening과 Held128 | [3GPU 표](pdv_three_gpu_architecture_summary.md) |
| 3 | (P)(DV)(DV) | Screening | [3GPU 표](pdv_three_gpu_architecture_summary.md) |
| 3 | (PV)(PV)(D) | Screening | [3GPU 표](pdv_three_gpu_architecture_summary.md) |
| 3 | (P)(D)(V) | Screening과 Held128 | [3GPU 표](pdv_three_gpu_architecture_summary.md) |
| 3 | PDV + 원본 SpecScale/SPEX, 같은 모델 | NOT_MEASURED | [지원 및 재현 범위](pdv_specscale_spex_baselines_summary.md) |
| 3 | PDV + 완료 순서 검증 | Screening | [중첩](pdv_overlap_incremental_verification_summary.md) |

A의 표는 Qwen3-8B BF16과 Qwen2.5-Math-PRM-7B BF16의 결과다. 30B-A3B는 별도 N32 Thinking 진단에서 32/32를 완료했다. 최종 p95는 41.44초였다. Decode SLO는 1/32만 통과했다. 생성 64개 중 53개가 출력 제한에 도달했다. 더 큰 모델의 품질 차이를 이 실행으로 판단하지 않는다.

## 후속 우선 순위

현재 구성은 P/D/V 분리보다 **두 생성 복제본과 전용 V**가 유력하다. 다음에는 V가 더 자주 호출되는 실제 검색에서 이 배치를 검증한다. 우선 두 모델의 GPU 상주 조건과 모델 수를 고정한 제어를 추가한다. 같은 Native 런타임에서 검증 스케줄링 개선과 GPU 배치 개선을 따로 비교한다.

[A 원본 지표](../pd_verification_disaggregation/evidence/tables/A_summary.csv), [Paired 결과](../pd_verification_disaggregation/evidence/tables/pairs.json), [재현](../pd_verification_disaggregation/README.md).
