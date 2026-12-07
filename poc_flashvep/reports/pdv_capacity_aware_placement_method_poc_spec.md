# Verification Capacity-aware Hybrid PDV 실험 계약

## 질문과 비교 범위

같은 GPU 수와 검색 정책에서 검증 처리 용량을 사용하면 더 적합한 배치를 고를 수 있는가?
기존 Phase Cost와 강한 보정 Replay가 놓치는 조건부터 확인한다.
새 Optimizer의 추가 효과를 사전에 가정하지 않는다.
Runtime은 Native vLLM `0.32.0+cu129`와 NIXL `1.4.1`이다.
기준 소스는 [Motivation Commit](https://github.com/jyssys/MLLM-EP/tree/9e2a0c8edb7564452d462821ed8b8fa9620dcf36)이다.
모델 실행, Paged KV, CUDA Graph 및 NIXL을 그대로 사용한다.
새 작업은 별도 Worktree에 저장한다.

| Pair | Generator | Verifier | 범위 |
|---|---|---|---|
| M1 | Qwen3-8B | Qwen2.5-Math-PRM-7B | Scoring 주요 대조 |
| M2 | Qwen3-8B | ThinkPRM-14B | 생성형 V |
| M3 | Qwen3-14B | Qwen2.5-Math-PRM-7B | Scoring 및 모델 크기 대조 |
| M4 | Qwen3-14B | ThinkPRM-14B | 생성형 V 일반화 |
| M5 | Qwen3-14B | Llemma Reward-34B | 대형 V 및 TP |

모두 BF16이며 Generator 기본 모드는 Non-thinking이다.
M1 및 M3 기준선은 CoT, BoN4, Beam 4 및 검증 간격 1/4부터 측정한다.
동일성 대조에서는 검색 정책, Step 경계, Seed, 최대 길이, 출력 판정 및 Trace를 고정한다.
도달한 출력 한도와 정상 종료를 분리한다.
한 GPU에 상주하지 못하는 모델 조합은 `MEMORY_INFEASIBLE`로 기록한다.

## 데이터와 기준

이전 두 실험은 개발 및 재현 근거다.
이전 Manifest에 포함된 MATH-500 문제 416개는 새 Final Hold-out에서 제외한다.
남은 84문제는 새 독립 보조 평가에 쓴다.
128개 이상의 새 문제가 필요한 주 비교는 전체 MATH test에서 MATH-500 및 알려진 이전 문제를 제외해 마련한다.
보정, 개발 검증, 실측 Replay 및 최종 Hold-out을 별도 고정한다.
Hold-out 생성 결과와 정답은 배치 추천 후 평가에만 사용한다.

과거 검증 요청의 작업량은 예측 Feature에 쓸 수 있다.
미래 생성 길이, 실제 Held-out Branch 및 실제 V Queue는 쓸 수 없다.
반복 부하 Trace의 고유 문제 수와 요청 수를 각각 보고한다.
장시간 부하는 모델 선택의 개발 집합과 최종 집합에서 별도로 실행한다.

Reasoning의 기본 목적은 Deadline 내 유효한 검증을 완료한 Goodput이다.
M1의 기본 Deadline은 30초다.
적격 배치는 Offered의 90% 이상을 Deadline 내 검증해야 한다.
별도 30/60/120초 결과를 보존한다.
느린 검증기의 기본 Deadline은 최종 데이터를 보기 전에 보정에서 정한다.
최종 p95는 완료한 요청에서 계산하며 모든 Offered 요청을 Goodput의 평가 범위에 남긴다.
원시 정확도 하락 5%p는 최소 보류선이다.
정답 보존의 확인 기준은 문제 단위 Paired 95% CI 하한 −3%p다.
표본이 부족하면 비열등성을 입증하지 못했다고 기록한다.

Interactive 프로필은 TTFT 5초, TPOT 33 ms, 양의 Token Gap 34 ms 및 최종 답변 60초를 유지한다.
Offered의 95% 이상이 Decode 기준을 충족해야 한다.
Interactive의 적격 배치는 Offered의 90% 이상이 유효한 검증과 전체 Interactive 기준을 함께 충족해야 한다.
내부 Search Token Gap은 사용자에게 전송한 Token Gap과 다르다.

## Capacity 판정과 평가 경계

GPU Kernel 시간, Host 노출 시간 및 Native 유효 용량을 구분한다.
GPU Capture는 Clean/Profile/Clean의 지정 지표에서 차이 및 Drift가 각각 5% 이하여야 한다.
유효 용량의 단위는 Native 완료 작업 단위/초다.
PRM 후보 점수화 및 ThinkPRM 생성 Token을 같은 작업 단위로 합치지 않는다.

대표 수요의 장시간 검증은 최소 512건 또는 측정 가능한 느린 검증기에 대한 고정 시간 관측이다.
첫 도착 구간과 종료 뒤 Drain은 분석 창에서 제외한다.
도착 기간의 20%부터 90%까지를 같은 길이의 세 창으로 나눈다.
각 창이 20초 이상이고 최소 8개가 도착해야 판정한다.
512건 미만이면 도착 기간이 300초 이상이어야 한다.
세 창의 유효 완료 수가 도착 수의 90% 미만이면 Queue 증가를 검사한다.
두 창 이상에서 미정산 증가가 해당 창 도착 수의 10%를 넘으면 `UNSTABLE_OBSERVED`다.
세 창의 유효 완료가 도착의 95% 이상이어야 안정 관측으로 판정할 수 있다.
안정 관측은 전체 유효 완료율 98%와 각 창의 미정산 증가 한도도 요구한다.
각 창의 증가 한도는 도착 대비 15%다.
마지막 창의 한도는 10%다.
불충분한 관측은 `CAPACITY_UNCERTAIN`이다.
한 Trace의 완료율을 지속 가능한 최대 QPS로 해석하지 않는다.

상대 성능과 Regret의 비교는 같은 GPU 예산과 보정 자료를 사용한다.
적격 배치가 있는 셀에서 잘못 보류하거나 부적격 배치를 고르면 Regret을 100%로 둔다.
적격 배치가 없는 셀의 Regret은 정의하지 않는다.
3회의 독립 시작을 주요 Native 확인의 우선 기준으로 사용한다.
목표는 강한 대조 대비 최종 p95 또는 완료 Goodput 15% 개선이다.
기존 Phase Cost의 중앙 Regret 1.68%보다 단순히 낮은 임계값을 통과하는 것만으로 GO가 아니다.
Tail Regret, 잘못된 적격 판정 및 보정 비용을 나란히 비교한다.

### 보조 후보: 경험적 선택과 지속 부하 가드

2026-12-07 00:52 KST에 `P_EmpiricalCapacityGuard`를 보조 비교로 등록했다.
아직 독립 최종 응답을 측정하지 않았다.
정해 둔 A0–A14 선택 절차는 바꾸지 않는다.
새 비교도 B7과 같은 보정 자료 및 Replay 0개를 사용한다.
B7의 Ranking은 보존한다.
아래 경고가 있는 후보만 순위에서 제외한다.

1. 같은 모델 Pair, 배치, 검색 정책, Width, 검증 간격, Round, Fanout 및 Search Mix를 요구한다.
2. Controlled Reasoning이고 예상 도착 기간이 60초 이상일 때만 적용한다.
3. Offered QPS가 1.35배 이내인 과거 Native 관측만 사용한다.
4. 관측 불안정 Arm의 세 내부 창 완료 처리율이 양수여야 한다.
   창별 완료 처리율의 최대와 최소 차이는 중앙값의 25% 이하여야 한다.
5. 같거나 높은 Offered QPS의 관측 안정 사례가 있으면 가드를 적용하지 않는다.
6. 일치하는 관측의 가장 높은 창 완료율을 낙관적인 Proxy로 사용한다.
   도착 유형을 옮기는 경우에는 이 Proxy에 10% 여유를 더한다.
7. 이 Proxy에서도 유한 Queue의 예측 대기 p90이 Deadline을 넘으면 해당 후보를 보류한다.

관측 창의 최대 완료율은 물리 Capacity 상한이 아니다.
도착 유형을 옮긴 예측은 별도 표시한다.
새 가드는 보정 결과만 사용한다.
최종 Trace의 실제 생성, 정답, 대기 및 완료를 사용하지 않는다.
원래 B7, 가드, A계열 및 실제 Replay의 결과를 구분한다.
새 가드가 실제 적격 배치를 보류하면 False Prune으로 계상한다.

## 운영

GPU 0–7의 소유권을 확인한다.
임대 시작 때 대상 GPU의 승인 Burner만 정지한다.
사용하지 않는 GPU와 임대 종료 GPU는 승인 절차로 복원한다.
초기 2GPU 보정 네 그룹을 병렬로 실행한다.
같은 그룹의 배치를 같은 물리 GPU와 CPU Affinity에서 비교한다.
GPU 임대 시간과 실제 Kernel Active Time을 분리한다.
공유 자원 샘플러는 별도 Session에서 실행한다.
최종 결과, 보정·검증 구분, 실패 및 재현 절차를 새 브랜치에 보존한다.
