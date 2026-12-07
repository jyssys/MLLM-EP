# 현실적인 중간 Verification 부하 검증

기존 Method 연구는 별도 Worktree에 보존한다. 이 검증에서는 모델이나 배치를 미리 승격하지 않는다. 목표는 실제 TTS에서 Verification이 무시할 수 없지만 전체 부하를 독점하지 않는 조건을 찾는 것이다.

## 측정 경계

1. 원래 다섯 Native Trace를 다시 읽는다. 의존 경로의 RPC 구간을 합집합으로 계산한다. Native Queue는 별도 Sequence Histogram으로 보고한다.
2. 기존 ThinkPRM 계약, 모델 카드 프롬프트, 자연 판정과 강제 판정을 같은 입력으로 비교한다.
3. 작은 공식 Checkpoint 및 Critique 상한을 비교한다. 낮은 상한에 도달한 출력을 자연 종료로 표시하지 않는다.
4. Scoring PRM에서는 실제 난이도, 후보 폭과 간격만 바꾼다. 인위적인 Padding 또는 반복 계산을 추가하지 않는다.
5. 품질을 통과한 부하에서 먼저 2GPU 또는 3GPU를 비교한다. 적격 결과만 장시간 부하와 세 시작으로 승격한다.
6. 가능한 경우 원래 Verification·최적화 Verification과 Agg·Hybrid의 2×2 대조를 한다.

Host 경로 비율과 물리 GPU 수요 비율을 따로 계산한다. 포화에 따른 Queue를 GPU 계산으로 계상하지 않는다. CUPTI의 중첩 Kernel 구간은 GPU별 합집합으로 계산한다. DMA만 실행한 시간은 Kernel 수요에 포함하지 않는다. Clean/Profile/Clean에서 Final p50, p95, 실행 시간의 차이와 Clean Drift가 각각 5% 이내여야 한다. Warm 및 Shape JIT 자격, 완료 건수, 검증 완료 건수도 유지해야 한다. 청구 가능한 실제 Kernel 비율이 없으면 `NOT_MEASURED` 또는 `HOLD_PHYSICAL_MEASUREMENT`로 보고한다.

## EPD 및 TriInfer 대조

[EPD v3](https://arxiv.org/html/2501.05460v3)는 Encoding을 분리해 경합과 상주 메모리 제약을 줄인다. [TriInfer Section 3, Fig. 2–5](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=3)는 Arithmetic Intensity, 단계의 Batch 효율, Token Stall 및 배치별 Worker 비율을 구분한다.

1. Generator P, D와 Scoring V, Generative V를 비교한다. 모델 파라미터로 계산한 FLOP/byte, 읽기 가능한 장치 지표 및 Native 지연을 별도 지표로 보존한다. 모델의 FLOP/byte 추정치를 실제 HBM Traffic으로 표현하지 않는다.
2. 제출 Width 1/2/4/8/16/32/64의 지연과 처리량을 측정한다. 제출 Width는 Native의 실제 Sequence Batch가 아니다. 가능한 경우 Native Iteration Token 수를 함께 보존한다. 최고 Width에서도 처리량이 계속 늘면 포화를 판정하지 않는다.
3. 같은 GPU의 독립 엔진에서 Affinity 라우팅과 V Pool 라우팅을 비교한다. 분리 배치는 같은 GPU 예산으로 비교한다. 상주 모델과 활성 모델 수를 유지하는 별도 대조가 있다. 별도 Weight 및 실행 계약을 한 Native Scheduler에서 처리하는 Arm은 `NOT_RUN`이다.
4. 같은 Search와 GPU 예산의 실측 완료 지연, Correct Verified Goodput 및 Decode SLO를 기준으로 판단한다. V-light에서 전용 V에 배정한 GPU의 기회비용도 측정한다.
5. 고정 작업량에서 D→V→D 간선을 제거하는 Replay를 Live Search와 분리한다. 이전 Scoring Replay는 Final p95의 순위 변화를 입증하지 못했다. 반복 의존성이 다른 검증 방식에서도 추가적 기회를 주는지 확인한다. E를 V로 이름만 바꾸는 것은 신규 기여가 아니다.

## 자격 및 승격

| 구간 | Verification 비중 |
|---|---:|
| V-light | 20% 미만 |
| Intermediate-low | 20% 이상, 40% 미만 |
| Balanced | 40% 이상, 60% 이하 |
| Intermediate-high | 60% 초과, 80% 이하 |
| V-dominated | 80% 초과 |

Final 품질은 같은 고유 문제에 대한 Paired 95% CI를 사용한다. 기존 −3 percentage points 비열등성 기준을 유지한다. 별도 합리적인 Search 기준선과 후보·Token 비용도 비교한다. 올바른 판정 없이 상한에 끝난 요청을 검증 완료로 계상하지 않는다. 정확도 차이를 구분할 표본이 부족하면 `HOLD_QUALITY_UNRESOLVED`로 남긴다.

기본 Reasoning 마감은 M1 30초, M3 60초를 사용한다. ThinkPRM 실험은 기존 120 및 180초 마감을 별도 표시한다. 신규 마감이 필요하면 최종 데이터에 접근하기 전에 선언한다. 기존 Interactive 기준은 별도 비교로 유지한다. 동일 예산의 강한 Agg 대비 Final p95 15% 감소 또는 Correct Verified Goodput 10% 증가가 목표다. 품질과 검증 계약을 유지해야 한다.

새 ProcessBench 프레임은 수학 도메인에서 기존에 사용한 정규화 지문을 제외한다. 원래 Math 프레임에서 새 고유 문제가 없으면 다른 수학 하위 집합을 사용한다. 실제 Reasoning의 Warm, Screen, Calibration, Held-out 및 Confirm 문제도 서로 분리한다. 다른 Seed의 복제는 새 고유 품질 표본이 아니다.

## 보존 및 복귀

Method 작업의 보류 Receipt는 `/home/esjung/external/pdv-uncertainty-aware-20261207/priority_handoff_20261207.json`이다. 이미 GPU를 예약한 실행은 그대로 완료한다. 예약하지 않은 Guard만 보류한다. 새 검증은 같은 승인 GPU Registry를 쓴다. 검증 결과를 별도 Branch로 Push한 뒤, 보존된 Method 계획에서 실행하지 않은 항목을 새 예약 ID로 재개한다.
