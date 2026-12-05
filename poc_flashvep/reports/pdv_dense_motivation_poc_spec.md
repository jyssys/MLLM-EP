# Dense PDV 실험 계약

## 목적

동일 GPU 예산에서 Dense Generator의 P/D/V 배치를 비교한다.
전용 V나 Full PDV가 유리하다고 먼저 가정하지 않는다.
이전 결과의 수치를 이번 실측으로 합치지 않는다.

## 환경과 범위

기준 Commit은 `7ecf9a604e5dac98ccda0025fb712b382cd3747d`이다.
새 브랜치는 `flashvep/pdv-dense-motivation`이다.
원본 Checkout의 Index를 변경하지 않는다.
모든 온라인 모델 실행은 Native vLLM이다.
GPU 0–7의 승인된 Burner만 실험에 필요한 범위에서 중단한다.
측정 범위에 Burner를 섞지 않는다.

M1은 Qwen3-8B와 Qwen2.5-Math-PRM-7B다.
M2는 Qwen3-8B와 ThinkPRM-14B다.
M3은 Qwen3-14B와 Qwen2.5-Math-PRM-7B다.
M4는 Qwen3-14B와 ThinkPRM-14B다.
M5는 Qwen3-14B와 Llemma Reward-34B다.
BF16과 Non-thinking을 기본으로 쓴다.

## 측정 계약

한 배치 대조에서 모델, 검색 정책, 후보 예산, 문제, Seed 및 도착 Trace를 고정한다.
생성 결과나 검증 횟수가 다른 경우 그 차이를 기록한다.
성능 CI의 반복 단위는 독립 서버 시작이다.
품질 CI의 반복 단위는 고유 문제다.

Interactive 기준은 TTFT 5초, TPOT 33 ms, 모든 양의 Token Gap 34 ms, Final Answer 60초다.
실패를 포함한 Offered 요청에서 Decode의 최소 통과율은 95%다.
Reasoning 기준은 최종 답변 Deadline을 사용한다.
내부 후보의 Token Gap을 사용자에게 전달한 간격으로 간주하지 않는다.
30, 60, 120초의 결과를 모두 보고한다.
별도 Calibration의 저부하 PD/V에서 완료율이 90% 이상이면 p95에 20% 여유가 있는 가장 짧은 Deadline을 선택한다.
구체적으로 p95가 Deadline의 80% 이하인 최초의 30, 60, 120초를 사용한다.
해당 조건이 없으면 120초를 쓰고 Calibration이 기준을 충족하지 않았다고 기록한다.
선택한 Deadline을 같은 Model Pair와 Search의 모든 배치에 적용한다.
대응 Calibration이 없으면 고정 Deadline의 민감도만 보고한다.
이 경우 맞춤 Deadline에서 성공했다고 판정하지 않는다.

Completion Goodput은 Deadline 내 유효한 절차를 완료한 요청 수를 관측 시간으로 나눈 값이다.
Correct Verified Goodput은 유효한 검증을 완료하고 정답인 Deadline 통과 요청만 센다.
CoT의 검증 없는 완료는 참고로 분리한다.
품질 비열등성의 −1%p 하한은 동기 확인 단계의 필수 Gate가 아니다.
정확도 하락, 판정 누락, 검증 및 검색 예산을 보고한다.
유의한 품질 손실 또는 검증 생략의 가속을 적격 개선으로 판정하지 않는다.
Finite Cohort 실측을 지속 가능한 처리량으로 해석하지 않는다.

## 근거 분리

Host RPC, GPU Kernel, Fixed Replay 및 개념도를 따로 표시한다.
겹치는 RPC 시간을 합산해 Critical Path를 추정하지 않는다.
Profiler 전후 대조에서 오버헤드가 5%를 초과하면 진단으로 남긴다.
메모리가 부족한 실행 배치는 `MEMORY_INFEASIBLE`로 표시한다.
미측정 Heatmap 셀은 채우지 않는다.

## 초기 실행

`configs/pilot_*.json`은 모델과 Search를 검증하는 Calibration이다.
이 단계의 배치 순위는 확인 실험이 아니다.
MATH-500 Calibration 문제 32개를 사용한다.
별도 문제로 대표 Warm-up을 실행한다.
각 역할을 실제 호출했는지 Counter 및 DAG로 확인한다.
독립 반복 전에 메모리와 부하를 검토한다.

## 확인 실험 및 대조 기준

초기 Pilot을 완료한 후 아래 기준을 적용한다.
이 기준으로 Pilot 판정을 소급 변경하지 않는다.

- 모델별 도착 Trace는 같은 GPU 예산 내에서 일치시킨다. CPU, GPU 집합 및 직전 동시 작업은 Receipt에 남긴다.
- Beam은 최대 8개 의미 단계까지 탐색한다. 각 검증 직후 Branch를 선택한다. 검증 간격 1, 2, 4는 서로 다른 Search Policy다. 같은 정책 안에서 배치를 대조한다.
- 기본 Branching Factor는 2다. 검증 전의 추가 단계에서는 각 후보를 한 줄기로 연장한다. 포맷만 포함한 단락에 한 번 연장 기회를 허용한다. 완료하지 못한 단계를 정상 검증으로 세지 않는다.
- Warm-up과 측정에 같은 문제를 사용하지 않는다. 측정에 사용한 Worker마다 완료 RPC와 양의 Native Prompt Counter Delta가 모두 필요하다. 첫 Pilot처럼 시작 전 Counter가 없는 데이터는 Screening으로 남긴다.
- Reasoning 적격 셀은 Offered 요청의 90% 이상이 고정 Deadline 내 유효한 절차를 완료해야 한다. 절대 기준을 모든 배치에 동일하게 적용한다. 기존 Interactive Decode의 95% 기준은 별도다.
- 유리한 배치 예시는 같은 조건의 Agg를 상대한다. 독립 서버 시작 3회와 회당 최소 128개 요청을 우선한다. 개선 목표는 Final p95 15% 감소 또는 Deadline 내 유효 완료 Goodput 15% 증가다. 각 회차 수치와 방향을 모두 보고한다.
- 정확도 차이가 −5%p보다 큰 원시 하락을 보이면 품질을 유지한 배치 예시로 채택하지 않는다. 이 보류선은 품질 비열등성 검정이 아니다. Paired 차이 및 CI를 별도로 보고한다.
- Phase Demand는 동일 관측 창과 같은 GPU-seconds 단위의 적격 GPU Trace를 사용한다. 한 Phase가 전체의 50% 이상이면 그 Phase 중심이라고 표시한다. D와 V가 각각 25% 이상이고 합계가 80% 이상이면 D/V 중심이라고 표시한다. 그 외에는 Balanced로 분류한다. Host Critical Path에는 이 분류를 적용하지 않는다.
- 세션이 다른 Profiler Capture와 Group별 RPC 합은 GPU Kernel Overlap의 근거가 아니다. 반복 피드백과 다음 생성이 DAG에서 연결됐는지 별도로 센다.

## Warm-up 대조 추가

첫 128문제 시작의 Agg DP3 QPS 2.5·간격 1에서 측정 중 Top-p 관련 JIT 경고가 발생했다.
이 Arm은 기존 RPC 및 Native Counter Warm-up 기준을 만족했다.
그 기준만으로 모든 측정 실행 형태를 준비할 수 없었다.
해당 Arm을 정상 Warm 상태의 성능 판정에서 제외한다.
원시 결과는 보존한다.

이후 독립 성능 반복은 32개 분리 Calibration 문제로 Warm-up한다.
한 Wave에 32개를 제출한다.
모델, KV 용량, Sequence Cap, 검색 및 측정 Trace는 기존 확인 실험의 계약을 유지한다.
기존 16개 및 32개 Warm-up의 확인 반복은 서로 다른 그룹으로 집계한다.
강한 Warm-up의 주요 QPS 2.5 셀은 독립 시작을 하나 더 추가해 최소 3회를 확보한다.
측정 시간과 겹치는 Generator JIT가 발견된 경우 적격 Warm 상태라고 판단하지 않는다.
JIT 경고가 없다는 사실만으로 모든 GPU Kernel이 준비됐다고 단정하지 않는다.

6GPU에서 32문제 Warm-up 뒤에도 Agg DP6의 QPS 5·간격 1에서 JIT 경고 4건이 있었다.
아직 시작하지 않은 8GPU의 모든 배치에는 분리된 64문제의 QPS 5 Shape 준비를 먼저 적용한다.
준비 Cohort는 다른 입력을 사용하며 결과 집계에서 제외한다.
128문제의 측정 Trace, 배치별 Runtime 및 적격 기준은 유지한다.

6GPU의 시작 오류와 JIT 미달 셀은 낮은 Port와 분리된 Shape 준비로 복구한다.
복구한 간격 4, Offered QPS 5에서 Full 2P/2D/2V만 기존 Decode 기준을 통과했다.
이 Screening을 바탕으로 Agg DP6, Hybrid 4PD/2V, Full 2P/2D/2V를 두 번 더 시작한다.
같은 128문제와 정책을 유지하고 도착 Seed와 실행 순서를 바꾼다.
기존 Decode 통과율 95% 및 원시 품질 보류선 −5%p를 그대로 사용한다.
간격 4와 간격 1의 답변 품질 또는 성능을 합산하지 않는다.

## 피드백 전달 지연의 원인 분리 대조

같은 상주 조건에서 전용 V로 바꾸자 V Queueing이 줄었다.
P+V보다 Final p95는 줄었지만 D Queueing은 늘었다.
한 가지 가설은 V의 응답을 더 빨리 받으면 D에서 실행 가능한 Branch가 더 빨리 모인다는 것이다.
이 가설과 단순한 Colocation 간섭을 구분한다.

M1 Full PDV의 모델, GPU, KV 용량 및 실제 점수 계산을 고정한다.
Native V RPC가 반환된 뒤 Controller에서만 Blocking Score의 전달을 늦춘다.
V Worker의 실행 Slot을 추가로 점유하지 않는다.
지연은 0, 125 및 245 ms다.
245 ms는 별도 64요청 Screening에서 P+V와 전용 V의 Verifier RPC p50 차이 약 245.2 ms를 참고한 값이다.
Warm-up과 마지막 비차단 판정에는 지연을 넣지 않는다.

같은 Offered QPS 2.5에서 실제 Search와 Fixed Replay를 실행한다.
Replay는 모든 입력 Hash와 출력 길이가 같아야 한다.
확인할 결과는 D Queueing, TBT, 실제 V 작업 수, 완료율 및 최종 p95다.
고정 작업량에서 Score 전달의 지연만으로 D Queueing 및 TBT가 크게 바뀌면 Feedback Timing의 영향을 뒷받침한다.
최종 지연의 개선을 목표로 하는 알고리즘이 아니다.
출력을 덜 생성하거나 검증을 생략해 얻은 효과를 포함하지 않는다.

첫 대조에서 Live의 D 대기 및 TBT는 줄었지만 Fixed Replay의 TBT가 같은 방향으로 달라지지는 않았다.
같은 Live 64건과 Offered QPS 2.5의 실행 순서를 반대로 한 독립 시작을 추가한다.
이 시작의 Fixed Replay는 64건, Offered QPS 4로 별도 설정한다.
하나의 고정 Branch 입력과 출력 Shape를 세 지연 값에 사용한다.
Live 대조와 Replay를 하나의 속도 비교로 합치지 않는다.

## 긴 부하에서 V 개수의 후속 대조

M1 3GPU의 N512·QPS 4에서는 Hybrid의 V Queue가 크게 늘었다.
이 원인을 추가로 확인한다.
4GPU에 Generator 두 개와 7B PRM 두 개를 상주시킨다.
같은 서버 시작에서 활성 V를 하나 또는 둘로 제한한다.
검색 정책, 512개 입력, 도착 Trace, KV 용량 및 Generator 자원을 고정한다.
Native RPC에서 실제 사용한 V Worker가 하나 또는 둘인지 검증한다.
같은 예산의 Agg DP4도 같은 N512 Trace를 처리한다.
V Queueing, 30초 검증 완료, 정답 Goodput 및 Decode 기준을 비교한다.
3GPU와 4GPU의 절대 차이를 V 위치만의 인과 효과로 해석하지 않는다.
512건은 고유 128문제를 네 번 반복한 부하 Trace다.
512개의 독립 정확도 표본으로 간주하지 않는다.

같은 N512·QPS 4에서 Agg DP3와 Hybrid를 두 번 더 시작한다.
원래 배치별 튜닝과 32문제 Warm-up을 유지한다.
도착 Seed와 물리 GPU 집합을 바꾼다.
한 시작에서는 Hybrid를 먼저 실행한다.
같은 시작의 모든 배치는 같은 입력과 도착 Trace를 받는다.
매칭한 독립 시작 단위로 p95와 30초 Goodput을 비교한다.
128개 묶음을 서로 다른 Start로 취급하지 않는다.
이 재검증은 긴 부하에서 Agg와 Hybrid 순위를 확인한다.
Full PDV의 초기 512건 결과는 한 시작의 관측으로 분리한다.
