# Advisor용 PDV Motivation Figure 안내

핵심 그림은 고정 상주 조건에서 활성 V의 위치만 바꾼 Figure 3-B다.
이 그림은 D와 V의 대기열이 배치에 따라 달라지는지 보여준다.
여기서 보고하는 Queueing은 사용자 요청당 시간이 아니라 Native Sequence당 벽시계 시간이다.
전용 V가 항상 더 좋다는 결론으로 확대하지 않는다.

| Figure | 해석할 질문 | 근거와 제한 |
|---|---|---|
| 1. P/D/V Cost | 생성형 V와 Scoring V의 실행 경로가 어떻게 다른가? | Host Critical Path와 GPU Kernel 수요를 구분한다. 하나의 PD Worker에서 P와 D를 분리할 수 없다. |
| 1-B. Kernel Controls | 단독 P, D 및 Scoring V의 Kernel 시간은 얼마인가? | Observer Gate를 통과한 조건만 그린다. 서로 다른 실험의 시간을 더해 실제 온라인 작업 비중을 만들지 않는다. |
| 1-C. Device Activity, 미표시 | 전용 GPU의 연산 및 메모리 활동은 실행 중에 얼마나 큰가? | 통합 [NVML GPM](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlGpmEnums.html) 대조는 Observer Gate를 통과하지 못했다. 해당 Capture는 진단으로 보존했다. |
| 2. Recurrent Dependency | 검증 이후 다음 Generation을 기다리는 단계가 존재하는가? | 실제 DAG의 Verification→Generation 간선을 센다. 개념도와 실측을 나눠 표시한다. |
| 2-B. Matched Work | 같은 입력 및 출력 길이에서 Feedback 간선이 지연 또는 순위를 바꾸는가? | Fixed Replay다. 미리 기록한 후보를 사용한다. Live Search의 정확도 또는 성능으로 해석하지 않는다. |
| 2-C/D. Verification Type | 간격, 후보 수 및 Generative Critique가 실행 수요를 얼마나 바꾸는가? | 실제 호출 수와 입력 Token을 사용한다. Client 제출 Width를 GPU Batch Size로 사용하지 않는다. |
| 2-F. Feedback Release, 대조 완료 시 | 이미 계산된 점수의 전달을 늦추면 D Queueing이 변하는가? | 점수 전달만 바꾼 진단이다. Fixed Replay와 Live Search를 분리한다. |
| 3. Colocation | 동일 GPU에서 두 Phase를 활성화할 때 지연이 증가하는가? | 고정 Model Residency의 Native Microbenchmark다. HBM과 Runtime의 효과를 따로 분리하지 않는다. |
| 3-B. V Routing | V를 옮기면 어느 Phase의 대기열과 꼬리지연이 변하는가? | 같은 상주 조건의 Live Search다. 초점은 전체 Runtime 효과다. |
| 4. Two-GPU AS-IS/TO-BE | 같은 2GPU에서 네 배치의 장단점은 무엇인가? | 동일 Model Pair, Search, 도착 Trace 및 GPU 예산을 쓴다. 적격 근거가 없는 유리한 예시는 비워 둔다. |
| 5. Three-GPU AS-IS/TO-BE | Full PDV는 Agg DP3보다 유리한가? | 비교의 중심은 Agg DP3와 Full PDV다. 같은 GPU 예산의 강한 Hybrid도 성능 표에 남긴다. |
| 6. Placement Crossover | Offered QPS와 검증 간격을 바꾸면 측정 배치의 순위가 달라지는가? | p95, Deadline Completion Goodput 및 Correct Verified Goodput을 분리한다. 미측정 셀을 보간하지 않는다. |
| 6-C. Same-input Search Crossover | 같은 Offered 입력에서 최종 검증과 반복 검증의 유리한 배치가 달라지는가? | 64문제의 2GPU 실측이다. 정책 간 생성량과 Verification 작업이 다르다. Feedback만의 원인 대조는 아니다. |
| 6-D. Load and Queue Shift | 같은 Search에서 부하가 증가하면 어느 Worker에 대기가 쌓이는가? | 같은 예산의 Native Engine Queue다. Sequence당 평균 벽시계 시간이다. GPU Kernel 시간은 아니다. |
| 6-E. Long Cohort | 요청 수를 늘려도 배치 순위와 대기 차이가 남는가? | 128개 고유 문제를 네 번씩 실행했다. QPS 4의 한 Trace에서 앞부분과 뒷부분의 순위가 달랐다. 지속 가능 처리량이 아니다. |
| 6-F. Active V Capacity | 다른 자원을 고정하고 활성 V 수만 바꾸면 대기가 줄어드는가? | 같은 4GPU의 고정 상주 Routing 대조다. 다른 3GPU 구조와의 차이를 V 하나의 효과로 환산하지 않는다. |
| 6-G. Held-out Search Crossover | 같은 물리 GPU 쌍에서 검색별 순위가 재현되는가? | 같은 128문제와 도착 Trace의 Agg 및 PD/V 대조다. BoN은 별도 Shape Warm-up 이후의 적격 실행을 쓴다. |
| 6-H. Larger GPU Allocations | 같은 4/6/8GPU 예산에서 P/D/V 비율은 어떤 차이를 만드는가? | 같은 패널 안에서만 배치를 비교한다. Shape Warm-up이 부적격인 셀에는 빗금을 넣는다. |
| 6-I. Long-load Replication | 같은 긴 부하의 순위 교체가 독립 시작에서도 남는가? | 같은 128문제를 네 번 포함한 도착 묶음별 p95 비율이다. 한 선이 한 독립 시작이다. |
| 6-J. Four-GPU Long-load Control | 높은 부하의 V Queue를 활성 용량으로 줄일 수 있는가? | 같은 512요청의 Agg DP4와 두 Hybrid Arm이다. 상주 상태는 두 Hybrid Arm 사이에서만 고정했다. |
| 7. Potential Method | 다음 배치 선택 실험은 무엇을 측정해야 하는가? | 개념도다. 새 Optimizer를 구현했거나 개선율을 측정했다는 뜻이 아니다. |

영어 제목, 축 및 Caption은 PNG와 벡터 PDF에 동일하게 적용한다.
`figure_sources.csv`는 수치와 원시 Trace의 SHA-256을 연결한다.
Timeline의 빈 구간은 GPU Idle의 증거가 아니다.
Host RPC와 실제 CUDA Kernel 구간을 서로 바꾸어 쓰지 않는다.

## Interactive Viewer

[PDV Motivation Viewer](../pdv_dense_motivation/figures/pdv_motivation_interactive.html)를 로컬 브라우저에서 연다.
별도 서버 또는 외부 Script가 필요하지 않다.

View A는 같은 Trace에서 2GPU의 네 배치를 탐색한다.
View B는 검증한 경우에만 유리한 2GPU AS-IS/TO-BE 예시를 보여 준다.
View C는 Agg DP3와 Full PDV를 공통 시간축에서 비교한다.
요청을 선택하면 그 요청의 의존성 경로를 강조한다.
시간 Window와 Scrubber로 구간을 좁힐 수 있다.
30, 60 또는 120초의 Reasoning Deadline을 선택하면 같은 Trace의 검증 완료 및 정답 Goodput을 비교할 수 있다.
각 패널은 Native 실측 여부, Warm-up 상태 및 데이터의 출처를 표시한다.
