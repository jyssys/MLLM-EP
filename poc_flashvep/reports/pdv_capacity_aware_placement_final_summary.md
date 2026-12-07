# Verification Capacity-aware Hybrid PDV Serving

## 핵심 실측

같은 H100 4대에서 Qwen3-8B와 7B PRM의 Beam을 비교했다.
2PD/2V는 독립 Native 시작 세 번에서 Agg DP4보다 Final p95를 짧게 했다.
짝별 p95 감소율의 중앙값은 37.9%였다.
30초 완료 Goodput의 증가율은 중앙값 10.6%였다.
정답 검증 Goodput의 증가율은 중앙값 2.7%였다.
−3%p 정확도 비열등 기준은 통과했다. 이전 Interactive Decode 기준은 통과하지 못했다.
고정 Hybrid와 경험적 선택기도 같은 배치를 골랐다.
입증한 결과는 이 조건의 배치 효과다.

## 연구 질문과 증거의 경계

기존 PD는 Generator의 Prefill과 Decode를 분리한다.
검증 기반 Reasoning Search에는 별도의 Verification 실행이 있다.
이 연구는 같은 GPU 수에서 V의 배치와 유효 용량이 Online Goodput을 바꾸는지 검증한다.
Search Policy, Verifier, 예산 및 Arrival Trace를 고정한 배치 비교를 우선한다.
Verifier를 다시 훈련하거나 검증을 생략하지 않았다.

2026-12-06 15:46:49 KST에 독립 Worktree에서 시작했다.
실행 환경은 H100 SXM 80GB 8대, Native vLLM 0.32.0+cu129 및 NIXL 1.4.1이다.
Native Scheduler, Paged KV, Continuous Batching, CUDA Graph 및 HTTP Serving을 사용했다.
새 코드는 배치 예측, 설정 생성, Controller 계측 및 검증을 담당한다.
별도의 Model Serving Runtime을 만들지 않았다.

다음 결과는 서로 다른 주장이다.

- `MEASURED_ONLINE`: 실제 Native 모델과 Controller의 실행.
- `MEASURED_MICROBENCHMARK`: 제한된 Phase 또는 Wave 실행.
- `FIXED_REPLAY`: 고정된 Search Trace의 원인 분리.
- `MODELED`: 학습된 비용, 수요 또는 Queue 예측.
- `DIAGNOSTIC`: Warm/JIT 또는 계측 기준이 실패한 실행.
- `CAPACITY_UNCERTAIN`: 실행은 관측했지만 지속 용량의 판정은 보류함.

최종 지연의 p95는 유효하게 완료한 응답을 대상으로 한다.
Deadline Goodput은 기준을 통과한 요청 수를 Drain까지의 관측 시간으로 나눈다.
정확도의 분모는 실패를 포함한 전체 Offered 요청이다.
Reasoning 적격 기준은 Deadline 안에 유효 검증을 마친 요청 90% 이상이다.
Interactive는 기존 TTFT 5초, TPOT 33 ms, 모든 양의 TBT 34 ms 및 Final 60초 기준을 따로 검사한다.
Interactive 적격에는 Decode 통과 95%와 결합 완료 90%가 모두 필요하다.
두 적격 기준은 Warm/JIT 및 Agg 대비 −5%p 원시 정확도 보류선도 확인한다.
이 보류선은 Paired −3%p 품질 비열등성 검정과 다르다.
Restricted Empirical Best는 실제로 측정한 적격 배치만 비교한다.
관측하지 않은 구조의 최적 성능을 주장하지 않는다.

Core에서 실제 시작 23개와 106개 Arm을 수집했다.
Arm별 Offered 요청의 합은 34,528건이었다.
106개 중 102개 Arm이 Warm 및 측정 JIT를 통과했다.
Broad는 별도 4개 시작, 20개 Arm 및 10,000건이었다. 15개 Arm이 Warm 및 JIT를 통과했다.
4GPU 확인의 추가 6개 Arm과 6,144건은 이 두 최종 집계와 분리한다.
이 요청 수는 고유 문제의 수가 아니다. 미예약 7개 Core Receipt는 성능의 실패로 세지 않는다.

## 1. 비용 모델과 선택기

Core의 배포 모델은 사전 등록한 규칙으로 선택한 A0다.
A0는 독립 Phase 비용과 보정으로 얻은 Latency 및 완료율 추정치를 사용한다.
A0를 새로운 Joint Capacity 모델로 표시하지 않는다.
검토한 A1–A14는 Search 수요, Verifier 유형, APC, 공동 용량, 통신, 지속 Queue 및 Feedback 등을 추가한다.
별도 경험적 가드는 B7의 최상위 선택에 역사적인 과부하 증거가 있을 때 적용한다.
가드는 GPU를 추가 프로파일링하지 않는다.

Core는 01:08 KST에 고정했다.
보정 295개, 개발 83개, 별도 대조 77개를 구분했다.
개발 20셀 가운데 16셀에 측정한 적격 배치가 있었다.
A0가 놓친 적격 셀은 3/16개였다.
부적격 선택은 7/20개, Median Regret은 2.40%였다.
B7 및 가드는 3/16개를 놓쳤다.
둘의 부적격 선택은 6/20개였다.
개발 결과만으로 새로운 선택기의 우위를 입증하지 못했다.

Core Bundle SHA-256:
`2f93fe6aaf1e334d0d82956009b52447522432d3b5a1ee571e933f323aac8e49`.

05:43 KST에 6/8GPU 및 M4 개발 자료를 포함해 Broad를 다시 적합했다.
A0 가족과 판정 규칙은 유지했다.
보정 321개, 개발 106개 및 별도 대조 80개를 사용했다.
개발 28셀 중 20셀에 측정 적격 배치가 있었다.
A0의 적격 누락은 4/20개, B7은 3/20개였다.
두 모델의 p95 Regret은 100%였다.
이는 개발 진단이며 최종 결과가 아니다.
Broad Bundle SHA-256:
`30acf5758d1501d00266cd58b22eafd5d88ee4a390e6fd5ece569d0e238dd4ea`.

## 2. 기존 비용 기준의 실패

짧은 Trace에서 관측한 순위는 장시간 순위와 다를 수 있다.
한 V만 활성화한 고정 상주 4GPU 대조에서 V Queue가 누적됐다.
같은 검색에서 V 두 개는 해당 유한 부하의 512/512건을 30초 안에 검증했다.
V 한 개는 두 Routing Arm에서 각각 106/512건과 108/512건이었다.
Generator와 Verifier Weight, KV 및 도착 Trace를 고정했다.
한 시작의 앞뒤 대조다.

M3의 2GPU Beam에서도 N64 Replay가 PD/V를 골랐다.
독립적인 N128 시작 세 번에서는 Agg의 60초 완료 Goodput이 더 높았다.
PD/V의 Final p95는 세 번 모두 더 짧았다.
이는 Goodput과 사용자 지연이 서로 다른 선택을 요구하는 사례다.
두 부하는 도착 강도 실현값과 문제 Seed도 다르다.
Horizon 하나의 인과 효과로 해석하지 않는다.

## 3. P/D/V 수요와 Capacity의 단위

P 수요는 최초 입력과 Search 과정에서 다시 제출한 Context를 포함한다.
APC 이후 실제 Miss와 제출 토큰 수를 구분한다.
D는 최종 선택하지 않은 Branch의 생성도 센다.
Scoring V는 평가한 후보 수와 입력 Context를 센다.
Generative V는 Critique 입력, Critique 출력 및 Verdict 입력을 분리한다.

Native 단독 Wave와 혼합 Wave의 유효 처리율로 Phase 비용을 보정했다.
배치별 부하 보정에서는 Server Queue와 실제 완료율을 관측했다.
Host RPC 시간, GPU Device Counter, 물리 Kernel Active Time을 구분했다.
통합 물리 P/D/V 수요를 모두 분리하는 데 성공하지 못했다.
적격 전용 GPU Counter 한 조건은 [유효 용량 보고서](pdv_effective_capacity_profiling_summary.md)에 기록했다.
물리 Kernel 시간의 대체 수치는 아니다.

## 4. 중요한 Verification Feature

M1의 낮은 부하에서 Beam Width 4와 8의 평균 V Group은 둘 다 8.896회였다.
평균 후보 점수화는 54.375개에서 93.708개로 늘었다.
Group 수는 V 연산량을 대표하지 못했다.
M2의 같은 QPS 0.14와 Agg에서 BoN2의 Critique는 요청당 3,142.02 Tokens였다.
Beam2·검증 간격 4에서는 13,847.60 Tokens였다.
같은 비교에서 Beam은 Generator Token을 더 적게 생성했다.
검색 방법을 바꾼 결과의 질이나 배치 개선으로 해석하지 않는다.

Scoring의 고정 Trace에서는 같은 120후보/s가 서로 다른 응답 Tail을 만들었다.
일정 도착의 Group p95는 73.79–83.29 ms였다.
0.50초마다 묶인 도착의 p95는 408.23–412.12 ms였다.
모든 후보는 30초 관측 끝까지 완료했다.
수요와 완료율을 맞춰도 도착 시점이 중요했다.
이는 단일 Native 시작의 `FIXED_REPLAY`다.
Live Search의 최종 답변 개선이 아니다.

## 5. Search 수요 예측

2GPU Beam의 M1/M3 최종 24개 Arm에서 최초 A0와 A1을 비교했다.
논리 D Token의 중앙 절대 상대 오차는 20.40%에서 0.55%로 줄었다.
V 후보 수의 오차는 40.00%에서 0.28%로 줄었다.
같은 검색 Shape의 다른 요청에 대한 검증이다.
두 Feature 집합의 실제 배치 선택은 같았다.
따라서 오차 개선을 새로운 Optimizer의 Online 개선으로 보지 않는다.

최종 Core 106개 Arm의 D Token 오차 중앙값은 A0 19.84%에서 A1 2.90%로 줄었다.
V 후보 수의 오차는 36.98%에서 0.29%로 줄었다.
V 입력 Token의 오차는 34.15%에서 2.31%로 줄었다.
이 장부는 논리 작업을 예측한다. GPU Kernel Active Time이 아니다.
오차를 관측하는 단위는 한 Arm이다. 같은 요청을 포함한 Arm은 독립 표본이 아니다.

Broad 6GPU의 3PD/3V에서 실제 V 후보는 요청당 평균 54.709개였다.
A0와 A1의 상대 오차는 각각 36.96%와 0.67%였다.
이 셀에서는 A1이 Agg 대신 3PD/3V를 골랐다.
경험적 B7과 고정 Hybrid B1도 3PD/3V를 골랐다.
논리 수요의 정확도가 실제 선택에 도움이 된 사례다.
가장 강한 기준선보다 추가 Goodput이 높아진 사례는 아니다.

AIME 2026의 보류 M3에서 분포 변화의 반례가 확인됐다.
같은 Beam Shape의 후보 수는 Agg에서 요청당 55.00개였다.
A1의 예측은 54.33개로 오차 1.21%였다.
그러나 A1은 D 생성 1,704.17 Tokens와 V 입력 12,326.40 Tokens를 예상했다.
실측은 각각 3,313.03 및 20,897.35 Tokens였다.
논리 D 수요를 48.56%, V 입력 수요를 41.01% 낮게 예측했다.
적은 후보 오차가 전체 수요의 정확도를 보장하지 않는다.
A1의 Agg Final p95 예측은 35.291초였고 실측은 65.497초였다.
이 조건은 Fig. 8-B에 별도로 표시한다.

이 구분은 GPU 예산을 바꾼 8GPU 보정의 전망에도 나타났다.
같은 Agg의 후보 수 상대 오차는 A0 36.96% 및 A1 0.66%였다.
A6/A14는 같은 수요 수준을 맞혔지만 Queue가 +44.48% 증가한다고 예측했다.
실제 내부 창의 미종료 요청 순 변화는 −0.28%였다.

## 6. 지속 부하와 Queue

Offered와 Completed를 세 개의 내부 관측 창에서 따로 센다.
최종 도착 시점의 미종료 수와 Drain 시간도 기록한다.
미종료 수에는 실행 중인 요청이 포함된다.
Native Engine Queue와 같지 않다.
최소 관측 시간이 되지 않거나 수요가 불분명하면 `CAPACITY_UNCERTAIN`으로 둔다.
관측 부하 내 안정과 최대 Serving Capacity를 구분한다.
상세 측정은 [지속 부하 보고서](pdv_sustained_load_capacity_summary.md)에 있다.

M1의 독립 QPS 3.20·N512에서 네 배치가 모두 관측 불안정이었다.
짧은 Replay가 고른 PD/V는 N64에서 64/64건을 30초 안에 검증했다.
실제 N512에서는 269/512건이었다.
B6과 A0 Replay는 PD/V를 골랐고, B7과 보조 가드는 보류했다.
추가 Queue Feature를 넣은 A6/A7과 A13/A14도 보류했다.
최종 A0는 부적격 Agg를 선택했다.
따라서 적격 분류의 부분 개선은 관측했다.
경험적 B7보다 더 잘 선택했다는 증거는 아니다.

별도 낮은 부하에서도 같은 모델의 배치 순위는 달랐다.
M1의 실제 2.0427 req/s에서는 PD/V가 512/512건을 30초 안에 완료했다.
Agg는 490/512건이었다.
반면 정답 Goodput은 Agg 1.5405 및 PD/V 1.5158답/s였다.
M3의 실제 1.7819 req/s에서는 Agg와 PV/D가 모두 안정 관측이었다.
60초 완료는 각각 511 및 512건이었다.
A6 및 A7은 두 낮은 부하에서 적격 배치가 있었는데도 보류했다.
높은 부하에서 과부하를 찾는 가드는 낮은 부하의 거짓 보류와 함께 평가한다.

M1의 별도 3GPU N1,024에는 같은 긴 Trace 안의 순위 역전도 있었다.
2PD/1V의 Final p95는 처음 96건에서 Agg보다 29.39% 짧았다.
마지막 96건에서는 34.58% 길었다.
세 내부 창 끝의 미종료 V RPC는 2PD/1V에서 7, 48, 64건이었다.
Agg에서는 6, 6, 5건이었다.
같은 Arrival과 요청 순서의 대조다.
처음과 마지막의 문제는 다르며, 독립적인 짧은 실험은 아니다.
Fig. 4-C는 도착 순서의 4분위와 V RPC 수를 표시한다.

8GPU 보정에서 5PD/3V는 같은 Agg의 p95를 27.482초에서 19.262초로 낮췄다.
30초 완료 Goodput은 6.1405에서 6.3956 답/s로 늘었다.
두 배치는 1,024건의 유한 Trace에서 `STABLE_OBSERVED`였다.
GPU 예산을 확대했을 때의 최적 선택과 최대 용량은 별도 문제다.
Core의 미리 봉인한 A0, A6 및 A14는 모두 Agg를 골랐다.
Agg 선택의 Regret은 3.99%였다.
A6/A14의 Agg Queue 성장 예측은 +44.48%였다.
관측한 내부 창의 순 변화는 −0.28%였다.
이 예산 전이 진단은 Broad의 후속 최종 Held-out이 아니다.

## 7. Colocation 및 공동 용량

A4는 P/D/V가 물리 GPU를 공유할 때 혼합 보정의 공동 용량을 반영한다.
2GPU Beam 24개 Arm에서 잘못 적격으로 예측한 Arm은 A0 8개, A4 2개였다.
A4의 최종 배치 선택은 A0와 같았다.
공동 용량은 이 조건의 적격 예측에 도움이 됐다.
같은 수치를 최종 Goodput 이득으로 적용하지 않는다.

Core의 Warm 적격 102개 평가 Arm에서 부적격을 적격으로 예측한 수는 A0 32, A1 27, A4 18개였다.
A0, A1 및 A4의 Final p95 중앙 절대 상대 오차는 각각 31.07%, 22.73%, 21.81%였다.
A6과 A7은 3개였지만 전체 예측에서 반대 방향의 오분류가 각각 10개였다.
장기 안정성 표본 36개에서 A0의 분류 정답은 27개였다. A6과 A7은 각각 22개였다.
A14는 26개였다. 미종료 증가율의 중앙 절대 오차는 A0 19.54%p에서 A14 13.17%p로 줄었다.
A14가 일부 Queue 예측을 개선해도 최종 선택의 Tail Regret은 개선하지 못했다.

## 8. Feedback의 독립 효과

A7은 A6에 반복 검증 의존성과 검색 변동성 Feature를 추가한다.
2GPU Beam의 A6와 A7은 모두 같은 배치를 선택했다.
공동 용량 대조에서는 V Routing만 바꿨다.
V 한 개에서는 G의 작은 Iteration 비중이 증가했다.
이는 V 용량이 다른 GPU의 G 실행 모양과 연관된 증거다.
후속 생성에 필요한 V를 기다리며 자체 생성이 없었던 요청 시간 비중은 두 V에서 9.70–10.51%였다.
한 V에서는 77.10–77.31%였다.
같은 시작의 네 Arm에서 관측했다.
모든 Arm의 내부 82.419초 동안 Native 생성 Stream이 하나 이상 열려 있었다.
요청 수준의 Feedback 대기는 전체 D GPU의 유휴 시간과 같지 않다.
Feedback Feature가 독립적으로 배치 선택을 개선했다는 증거는 아니다.

## 9. 실제 배치 알고리즘

T0–T4 Template의 Worker 비율을 열거한다.
Model Residency, KV 및 TP Group을 검사한다.
물리 GPU 수와 논리 Worker 수를 따로 센다.
적격 예상 배치에서 Deadline Completion Goodput을 비교한다.
예측 Goodput이 2% 안이면 Final p95가 짧은 배치를 우선한다.
선택, 비교 Arm 및 입력 SHA를 먼저 고정한다.
Native Launcher가 실제 선택과 강한 대조를 같은 요청으로 기동한다.
정답 및 미래의 Branch 점수는 추천에 쓰지 않는다.

Core 4GPU의 PV/PV/D/D에서 D 쪽 NIXL은 39,453번의 전송을 기록했다.
N1,024에서 전송량은 748,293,193,728 Bytes, 전송당 평균 Wall Time은 7.128 ms였다.
이는 Connector의 실제 Bytes이며 링크 Counter 또는 노출 지연의 합이 아니다.
같은 부하의 2PD/2V에는 P→D 전송이 없었다.
V의 Native Queue 평균도 PV/PV/D/D의 452.072 ms에서 2PD/2V의 5.822 ms로 달랐다.
배치를 바꾸면서 V Colocation과 KV 전송을 함께 바꿨다.
따라서 두 비용 중 하나만 최종 p95 차이의 원인으로 확정할 수 없다.

## 10. 후보를 줄이는 범위

TP1 Template의 전체 조합 수는 2/3/4/6/8GPU에서 4/8/13/26/43개다.
이 수는 실제 실행 수가 아니다.
각 정책의 Shortlist 상한은 등록한 1, 3 또는 5개다.
최종 비교에는 선택 후보 외에 강한 기준선과 Restricted Best를 위한 Anchor가 있다.
고유 예약과 다른 시작에서 재사용한 참조 수를 따로 기록한다.
[선택기 보고서](pdv_hybrid_placement_optimizer_summary.md)에 Memory Prune과 Risk Prune을 구분했다.

Core A0의 Restricted Best 포함은 K=1에서 9/17, K=3에서 19/20, K=5에서 2/2였다.
세 K는 실제 봉인한 시작 집합이 다르다. 한 집합의 K 변화로 해석하지 않는다.
K=3의 후보 목록에 최선이 있어도 최종 선택이 그 배치라는 뜻은 아니다.

## 11–13. 강한 비교, Regret 및 적격 선택

B6은 [TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7)에 따른 PDV Adaptation이다.
원본 TriInfer를 실행한 수치가 아니다.
Phase별 유효 처리율, Memory 제약, Template별 정수 배정 및 짧은 실측 Replay를 결합했다.
B7은 같은 보정 기반의 경험적 선택기다.
수요 모델이 추가 Feature를 사용한다는 이유만으로 두 기준선보다 강하다고 분류하지 않는다.

[기준선 상세 보고서](pdv_baseline_failure_analysis_summary.md)에 [FastTTS](https://arxiv.org/abs/2509.00195), [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong) 및 [SpecScale](https://arxiv.org/html/2609.39334v1)의 차이를 기록했다.
같은 Search를 고정한 배치 선택과 Search의 Pruning 또는 Speculation은 다른 최적화다.
공식 FastTTS의 별도 환경에서 Library 대조를 실행했다.
그 실행은 별도 Verifier와 요청 경계를 사용했다. 최종 Native Online 비교에 넣지 않았다.
SPEX-style의 Native 실행은 Lock 대기에서 끝났다.
동일 기준의 SPEX 또는 SpecScale Online Speedup을 측정하지 못했다.

초기 2GPU Beam의 독립 최종 시작은 M1과 M3에서 각각 세 번이다.
모든 Regret의 비교 범위는 실제 네 배치다.
아래 K=3 Replay의 양쪽 정책은 같은 최대 세 번을 사용했다.
두 Protocol의 고유 Replay 합집합은 여덟 Arm이다.
최종 구간에서 Warm 기준에 실패한 원래 선택도 표에 남겼다.

| 선택기 | 6개 시작의 Median Regret | p95 Regret | Worst | 적격 누락 |
|---|---:|---:|---:|---:|
| A0, Replay 없음 | 0% | 5.14% | 5.58% | 0/6 |
| A0, K=3 Replay | 7.16% | 78.18% | 100% | 1/6 |
| B6, K=3 Replay | 7.16% | 78.18% | 100% | 1/6 |
| B7 | 0% | 75% | 100% | 1/6 |
| B7 + 별도 경험적 가드 | 0% | 75% | 100% | 1/6 |

단일 시작의 크기와 반복 시작 수를 분리한다.
이 표는 서로 다른 부하 여섯 개가 아니라 두 부하의 반복이다.
A0 Replay와 B6은 같은 배치를 골랐다.
K=3의 Worst 사례는 측정 중 JIT가 있는 배치를 선택한 M1 R2였다.
이 부분집합은 새 정책의 우위를 입증하지 않는다.

Core 3GPU의 N1,024에서 Agg는 7개 측정 배치 중 유일한 적격 배치였다.
Replay 없는 A0 및 A14는 Agg를 골랐다.
B6 K=3와 A0 K=3는 부적격 2PD/1V를 골랐다.
B7과 별도 가드는 부적격 PV/PV/D를 골랐다.
같은 예산의 여러 부하에서 성능이 항상 같은 선택을 지지하지 않았다.

### 최종 Core 선택 결과

Core는 19개 등록 셀의 23개 실제 시작을 포함한다.
20개 시작에 하나 이상의 측정 적격 배치가 있었다.
M1과 M3의 2GPU 장기 과부하 및 AIME 2026에는 적격 배치가 없었다.
세 시작에서 Feasibility는 평가했다. Regret은 정의하지 않았다.

| 선택기 | 시작 | 적격 시작 | Median | p90 | p95 | Worst | 적격 누락 | 부적격 선택 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 23 | 20 | 0.10% | 7.41% | 19.58% | 100.00% | 1/20 | 4/23 |
| A1 | 23 | 20 | 0.00% | 5.67% | 6.97% | 15.35% | 0/20 | 3/23 |
| A4 | 23 | 20 | 0.10% | 7.41% | 19.58% | 100.00% | 1/20 | 4/23 |
| A6 | 23 | 20 | 1.36% | 100.00% | 100.00% | 100.00% | 4/20 | 1/23 |
| A7 | 23 | 20 | 1.36% | 100.00% | 100.00% | 100.00% | 4/20 | 1/23 |
| A14 | 23 | 20 | 0.00% | 23.81% | 100.00% | 100.00% | 2/20 | 2/23 |
| A0_R3 | 19 | 17 | 0.00% | 47.63% | 100.00% | 100.00% | 2/17 | 4/19 |
| B0_Agg | 23 | 20 | 0.42% | 23.81% | 100.00% | 100.00% | 2/20 | 4/23 |
| B1_FixedHybrid | 23 | 20 | 2.85% | 100.00% | 100.00% | 100.00% | 3/20 | 5/23 |
| B3_FixedPartial | 23 | 20 | 3.08% | 100.00% | 100.00% | 100.00% | 3/20 | 5/23 |
| B6_TriInferStyle | 23 | 20 | 0.04% | 21.45% | 100.00% | 100.00% | 2/20 | 5/23 |
| B7_Empirical | 23 | 20 | 0.00% | 100.00% | 100.00% | 100.00% | 4/20 | 3/23 |
| P_EmpiricalCapacityGuard | 23 | 20 | 0.00% | 100.00% | 100.00% | 100.00% | 4/20 | 3/23 |

A0_R3는 K=3 결정이 봉인된 19개 시작만 포함한다.
A0_R3 행에는 실제 Replay를 확보하지 못해 예측으로 돌아간 시작도 있다.
B6 전체 행은 실제 Replay와 역사 Short 보정을 모두 포함한다.
따라서 두 전체 행은 같은 Replay 예산의 효과를 나타내지 않는다.
고정 B0의 보류도 물리 Agg Arm의 미실행이 아니다.

두 정책의 요청 후보가 모두 Warm 자격을 갖춘 Matched K=3 비교는 13개 시작이다.
적격 시작은 12개였다.
두 정책 모두 Median 0.043%, p90 12.18%, p95 52.00%, Worst 100%였다.
두 정책 모두 적격 누락 1/12개와 부적격 선택 2/13개였다.
정책별 39개 Replay 참조는 서로 다른 27개 실제 Arm을 가리켰다.
같은 Replay를 반복 서버 시작에 사용했으므로 GPU 비용을 39배의 한 Arm 비용으로 계산하지 않는다.
M1 4GPU 장기에서는 A0_R3가 적격 등록 최선을 선택했다.
마지막 M3 4GPU에서는 B6가 최선을 선택했다.
같은 예산의 대조는 통합 선택기의 우위를 입증하지 않았다.

비교용 A1은 Core에서 누락을 1/20에서 0/20으로 줄였다.
Core p95 Regret도 A0의 19.58%에서 6.97%로 낮았다.
이는 미리 등록한 Ablation의 결과다. A1은 보정 단계의 최종 선택 모델이 아니었다.
A1으로 사후 교체하지 않았다.
아래 Broad에서는 A1도 큰 누락 한 개를 남겼다.

Broad의 최종 4개 시작과 20개 Arm은 Core와 분리했다.
네 시작마다 하나 이상의 측정 적격 배치가 있었다.
B6의 Broad 결과는 역사 Short 보정만 사용한 대조다.

| Broad 선택기 | Median Regret | p95 Regret | Worst | 적격 누락 | 부적격 선택 |
|---|---:|---:|---:|---:|---:|
| A0 | 2.35% | 85.71% | 100% | 1/4 | 1/4 |
| A1 Ablation | 0% | 85.00% | 100% | 1/4 | 1/4 |
| B6, 역사 Short 보정 | 2.35% | 85.71% | 100% | 1/4 | 0/4 |
| B7 | 50.00% | 100% | 100% | 2/4 | 0/4 |
| 고정 Hybrid B1 | 0% | 0% | 0% | 0/4 | 0/4 |

A0의 큰 누락은 8GPU의 측정 중 JIT가 있는 Agg 선택이었다.
B6의 누락은 M4에서 적격 배치가 있었으나 보류한 경우였다.
B7의 두 누락도 보류였다.
동일한 Regret이라도 실패 원인이 다르다.
B1은 각 모델 Pair와 GPU 예산의 보정에서 고정한 Hybrid 배치다.
최종 요청으로 B1의 배치를 선택하지 않았다.
B1은 등록 목적함수에서 네 시작의 제한된 최선과 일치했다.
네 시작의 Tail을 서비스 전체의 확률 분포로 해석하지 않는다.

## 14. 같은 GPU 예산의 초기 Online 성능

M1의 Warm 자격을 갖춘 두 Beam 시작에서 PD/V의 Final p95는 Agg 대비 중앙값 30.61% 짧았다.
30초 완료 Goodput은 중앙값 4.94% 높았다.
두 자격 짝만으로 독립 시작 세 회의 재현을 주장하지 않는다.
PD/V의 Paired 정답 차이는 −1.5625%p였다.
95% CI는 [−4.6875, +1.5625]%p였다.
−3%p 비열등 기준을 통과하지 못했다.

M3의 세 Beam 시작에서 PD/V의 수치는 Agg 대비 p95 비율 0.8667 [0.8520, 0.9981]이었다.
완료 Goodput 비율은 0.9269 [0.8728, 0.9300]이었다.
이때 Agg가 Restricted Best였다.
M1 BoN4의 독립 시작 한 번에서도 Agg가 13.909초 및 2.4239답/s로 두 지표 모두 가장 좋았다.
검색과 부하에 따라 유리한 배치가 달라진다.
기존 기준선과 동일한 선택은 새로운 Method의 인과 효과가 아니다.

M3의 3GPU 매 Step Beam은 Offered 2.80 req/s와 실제 2.6621 req/s에서 실행했다.
같은 N128 Trace로 측정한 다섯 배치가 모두 128/128건을 60초 안에 완료했다.
2PD/1V의 Final p95는 28.837초였다. Agg의 39.731초보다 27.42% 짧았다.
등록 완료 Goodput은 각각 1.74149 및 1.74299답/s였다.
0.086%의 차이로 Agg가 등록 Restricted Best였다. 공통 관측 분모의 완료 수는 같았다.
정답 검증 Goodput은 2PD/1V 1.33333, Agg 1.37533답/s였다.
정답 차이는 −2.34%p [95% CI −6.25, +0.78]%p였다.
−3%p 비열등성을 확인하지 못했다.
A0는 Agg, A0 K=3과 B6 K=3는 모두 2PD/1V를 골랐다.
이 모델 Pair와 GPU 수의 고정 배치 보정이 없어 B0, B1 및 B7은 보류했다.
이 보류를 실제 Agg를 이긴 결과로 해석하지 않는다.
다섯 배치 모두 지속 상태는 불확실했다. 기존 Interactive 기준에도 적격 배치가 없었다.

M3의 다른 2GPU 간격 4 대조에서는 4개 배치가 모두 128/128건을 60초 안에 완료했다.
Offered QPS는 2.90, Realized QPS는 2.8075 req/s였다.
제공 요청당 V 후보는 6.930–6.953개였다.
Native V Queue 평균은 0.023–0.033 ms였다.
Agg가 Final p95 25.872초와 완료 Goodput 1.98206답/s로 두 지표의 최선이었다.
PD/V는 27.836초와 1.97604답/s였다.
A0, A1, 역사 보정 B6 및 B7이 모두 Agg를 골랐다.
V 자원을 분리하는 배치가 언제나 유리하지 않다는 반례다.
검증 간격 1의 별도 결과와 GPU 수 및 부하를 맞춘 인과 비교는 아니다.

M1 4GPU QPS 4.65의 N1,024에서는 일곱 배치 중 2PD/2V가 가장 높은 적격 완료 Goodput을 기록했다.
같은 Trace의 Agg 대비 Final p95는 30.674→19.571초였다.
B6 K=3의 PV/PV/D/D 대비 p95는 25.383→19.571초였다.
완료 Goodput은 Agg 3.9092, B6 4.0668, 2PD/2V 4.1821답/s였다.
A0 K=3, B7과 고정 Hybrid B1은 같은 2PD/2V를 골랐다.
B7 또는 고정 Hybrid보다 독자적으로 개선한 결과가 아니다.
Paired 품질 기준은 이 시작에서 두 대조 모두 통과했다.
2PD/2V의 V 후보 점수화는 B6 배치의 0.9999배였다.
제공 요청당 D Token은 0.9979배였다.
이 시작의 모든 배치는 95% Interactive Decode 기준보다 낮았다.

이 4GPU 배치는 새 Arrival Seed 두 개에서 반복했다.
같은 GPU와 보류 문제를 사용했다.
세 Native 시작 모두 2PD/2V의 30초 완료는 1,024/1,024건이었다.
적격 Agg와 비교한 Final p95 비율의 중앙값은 0.621 [95% CI 0.607, 0.638]이었다.
30초 완료 Goodput 비율의 중앙값은 1.106 [1.070, 1.119]였다.
30초 정답 검증 Goodput은 세 시작에서 Agg의 3.169, 3.411, 3.481답/s 및 2PD/2V의 3.239, 3.570, 3.575답/s였다.
짝별 정답 검증 Goodput 비율의 중앙값은 1.027이었다.
완료 Goodput의 10.6% 증가를 정답 검증 Goodput에 적용하지 않는다.
384개 고유 문제의 Paired 정확도 차이는 −0.12%p [−1.04, +0.83]%p였다.
−3%p 기준을 통과했다.
PV/PV/D/D는 R2와 R3에서 각각 534건 및 601건만 30초 안에 완료했다.
그 두 경우로 적격 B6 대비 재현된 Speedup을 주장하지 않는다.
고정 B1과 B7이 선택한 2PD/2V의 성능을 독립적으로 확인했다.
새 선택기가 그 기준선보다 앞선 증거는 아니다.
모든 반복 Arm은 이전 Interactive Decode 95% 기준에 미달했다.

M1의 별도 4GPU Bursty Trace는 Beam 307건과 BoN4 205건을 포함했다.
Offered QPS는 4.10, Realized QPS는 3.8761 req/s였다.
모든 Arm에 같은 512개 요청을 사용했다.
2PD/2V의 p95는 16.384초였다. Agg의 20.207초보다 18.92% 짧았다.
30초 완료는 2PD/2V 511/512건, Agg 512/512건이었다.
등록 완료 Goodput 차이는 0.20%였다. 빠른 Drain이 한 건의 차이를 상쇄했다.
공통 분모에서는 512건을 완료한 네 적격 배치가 동률이었다. 그중 3PD/1V의 p95가 가장 짧았다.
A0 K=3과 B7 및 고정 B1이 같은 2PD/2V를 골랐다.
B6 K=3은 3PD/1V를 골랐다. 두 정책은 Short 후보 세 개 중 두 개만 Warm 자격을 갖췄다.
3PD/1V의 p95는 16.575초였다. 30초 완료는 512/512건이었다.
Agg 대비 2PD/2V의 정답 차이는 −1.76%p [95% CI −4.30, +0.78]%p였다.
이 시작에서는 −3%p 비열등성을 입증하지 못했다.
Full 1P/1D/2V의 Native V Queue 평균은 2.636 ms였다.
그러나 D Queue 평균은 2,168.524 ms였고 260/512건만 30초 안에 완료했다.
검증 자원을 두 개로 늘려도 D가 충분하지 않으면 배치가 불안정할 수 있다.
측정한 일곱 배치의 Prefill 역할과 D 수가 다르다. 순수 D 복제의 인과 효과를 분리하지 못했다.

마지막 M3 4GPU 간격 2에는 적격 Short Replay가 두 정책에 각 세 개 있었다.
Offered QPS 3.30, Realized QPS 3.3987 req/s의 새 N128에서 여섯 배치를 검증했다.
여섯 배치 모두 Warm/JIT 기준을 통과하고 128/128건을 60초 안에 완료했다.
B6와 고정 B1의 3PD/1V는 p95 26.522초, 등록 완료 Goodput 2.37900답/s였다.
A0 K=3과 B7의 2PV/2D는 26.848초와 2.28020답/s였다.
등록 Goodput에서 A0 K=3의 Regret은 4.15%였다.
공통 관측 분모의 완료율은 여섯 배치가 같았다.
3PD/1V가 p95도 짧았다.
3PD/1V와 2PV/2D의 Paired 정답 차이는 +1.56%p [95% CI −2.34, +5.47]%p였다.
이 쌍은 −3%p 비열등 기준에 적격이었다. Agg 대비 비열등성은 확인하지 못했다.
이 조건에서 같은 예산의 B6와 고정 B1이 새 선택기보다 나았다.
단일 시작이다. 지속 용량은 불확실하다.

검증 간격이 다른 Core M1 3GPU의 별도 N128에서는 두 배치가 Interactive에 적격이었다.
Beam 4와 검증 간격 4에서 PV/PV/D는 128/128건, PV/D/D는 125/128건이 통과했다.
Reasoning 완료 Goodput 최선은 2PD/1V였다.
그 배치의 Interactive 통과는 115/128건이었다.
같은 Search, GPU 및 도착 Trace에서도 서비스 목적에 따라 좋은 배치가 달랐다.
Interactive의 A0, A1 및 경험적 B7은 적격 배치가 있는데도 보류했다.
고정 Partial B3은 적격 PV/D/D를 선택했다.
이는 선택기의 제약 예측 실패다.
이 별도 Search 조건을 4GPU 매 Step의 Interactive 실패와 섞지 않는다.
등록한 Interactive K=3에서 적격 배치가 하나라도 있던 Core 시작은 23개 중 이 한 개였다.
Broad의 네 시작에는 적격 배치가 없었다.

Broad 6GPU에서는 M1의 동일 N512 Trace로 여섯 배치를 실행했다.
3PD/3V의 Final p95는 Agg 대비 25.453→18.279초였다.
등록 완료 Goodput은 4.5323→4.7560답/s였다.
두 배치는 `STABLE_OBSERVED`였다.
3PD/3V는 30초에 512/512건, Agg는 506/512건을 완료했다.
공통 관측 분모에서는 완료율 차이가 1.19%였다.
등록 분모에서의 4.94% 차이에는 더 빠른 Drain이 포함된다.
지연만 비교하면 4PD/2V가 17.575초로 가장 짧았다.
3PD/3V는 A1과 B7 및 고정 B1의 공통 선택으로 관측했다.
한 개의 독립 시작이다.

Broad 8GPU의 독립 N1,024에서는 여섯 배치를 실행했다.
다섯 배치는 측정 중 JIT 때문에 적격 비교에서 제외했다.
5PD/3V의 30초 유효 완료는 1,022/1,024건이었다.
Final p95는 16.842초, 완료 Goodput은 5.4650답/s였다.
이 시작에서 두 적격 배치 사이의 성능 이득은 입증하지 못했다.
A0는 부적격 Agg를 골랐다.
B6, B7 및 고정 B1은 적격 5PD/3V를 골랐다.
이 8GPU 셀은 현재 방식의 적격 선택 실패를 보여 준다.
물리 배치만 바꾼 속도 차이를 확인한 셀은 아니다.

## 15. Profiling 및 Replay 비용의 경계

Core의 보정, 개발 및 전용 Profile을 연결한 완료 Scope의 합계는 61.425 GPU-hours였다.
이 중 별도 전용 Profile Scope는 1.458 GPU-hours였다.
사용한 Native Client 구간의 합계는 46.309 GPU-hours였다.
Client 구간은 Warm-up을 포함하고 Server 시작 및 종료를 제외한다.
짧은 Client 구간은 262개 및 20.465 GPU-hours였다.
이 수는 별도로 실행한 B6 보정만의 비용이 아니다.
Core의 최종 Refit은 CPU에서 7.122초였다.

M1과 M3의 2GPU Beam 정책별 K=3 관측 예약 비용 합계는 A0 0.784, B6 0.812 GPU-hours였다.
공유 Arm을 한 번만 세면 실제 Replay 예약 합계는 1.088 GPU-hours였다.
이 비용은 Kernel Active Time이 아니다.
실패한 GPU 미예약 대기 시간은 GPU-hours로 부과하지 않았다.

출처: [독립 최종 온라인 보고서](pdv_method_heldout_online_summary.md), `review/cost_receipt_fixed_0302/budget.json`.

Broad의 입력과 연결한 전체 실측 Scope 예약은 78.079 GPU-hours였다.
이 중 같은 전용 Profile 예약은 1.458 GPU-hours였다.
입력 Client의 Warm-up 포함 시간은 60.796 GPU-hours였다.
그중 N128 이하 297개 Client Span은 29.399 GPU-hours였다.
CPU 적합은 8.357초였다.
Core와 Broad가 공유한 보정 및 Profile 비용을 두 번 합산하지 않는다.
두 수치는 통제된 독립 기준선의 비용 비교가 아니다.
집계: `review/broad_budget_at_0545/budget.json`.

별도의 CPU Timing에서 M1 A0의 Hot 선택 중앙값은 2GPU에서 6.46 ms였고, 8GPU에서 66.99 ms였다.
같은 8GPU에서 A1은 67.76 ms였다.
각 조건의 반복은 첫 호출을 제외한 6회다.
후보 구조 검사 및 기준선 Ranking을 포함했다.
GPU Profiling, Replay 및 모델 Weight를 여는 시간은 포함하지 않았다.
따라서 CPU 선택은 짧았지만, 보정에 필요한 실제 GPU 비용이 작다는 뜻은 아니다.

마지막 GPU 연구 실행은 2026-12-07 10:57:46 KST에 끝났다.
시작 시각부터 약 19시간 11분이었다.
116개 실제 예약의 합은 139.481 GPU-hours였다.
최종 Native 평가에 35.971 GPU-hours, Short Replay 예약에 9.975 GPU-hours를 사용했다.
재현 확인의 별도 예약은 2.756 GPU-hours였다.
같은 물리 GPU의 연구 예약이 겹친 구간은 장부에서 발견하지 못했다.
이는 CPU, NUMA 또는 NVLink의 간섭이 없다는 뜻이 아니다.
이 수치는 Burner 시간이나 GPU Kernel Active Time을 포함하지 않는다.
모든 요청 후보가 자격을 갖춘 Matched K=3에는 9개 고유 Replay Protocol이 있었다.
A0과 B6는 각각 27개 적격 Arm을 사용했다.
Arm 예약 비용의 합은 각각 4.026 및 4.041 GPU-hours였다.
두 정책이 공유한 Arm은 전체 예약 비용에서 한 번만 센다.
이 비교에서 보정 이력의 독립 비용 절감이나 최종 선택 품질의 우위를 입증하지 못했다.
10:59:08 KST에 GPU 0–7의 승인 Burner에서 새 생성 진행을 확인했다.
GPU 예약을 반환한 뒤 승인된 `run_utilize.sh`의 실행 상태를 복원했다.
공유 자원 Watch는 3,438개 표본을 기록하고 종료했다.
복원 근거: [GPU 확인 Receipt](../pdv_capacity_aware_placement/artifacts/restore_ready.json).

## 16. 모델, Verifier 및 다른 요청으로의 일반화

M1과 M3의 같은 Seed 비교는 동일 모델 안의 배치 대조다.
8B와 14B 각각의 독립 N512 과부하는 두 모델에서 짧은 Replay의 낙관을 확인했다.
Search와 V가 다른 경우에는 모델별 보정이 있었다.
새 Verifier의 Zero-shot Capacity 예측으로 해석하지 않는다.

사전에 분리한 MATH-500의 84문제로 M1 2GPU의 데이터 전이를 검사했다.
같은 Beam 4·간격 1의 Offered QPS는 2.20, Realized QPS는 2.4198 req/s였다.
PD/V는 30초에 84/84건, Agg는 77/84건을 완료했다.
Final p95는 23.115초와 31.520초였다.
다른 적격 배치 PV/D도 84/84건을 완료했다.
PD/V는 PV/D보다 p95가 8.97% 짧았고 등록 완료 Goodput이 10.91% 높았다.
정답 차이는 PV/D 대비 −2.38%p [95% CI −9.52, +3.57]%p였다.
−3%p 비열등성과 지속 가능 용량은 확인하지 못했다.
A0와 A1은 Agg를 골랐다. 고정 B1, B7, 역사 보정 B6는 모두 PD/V를 골랐다.
이 셀에는 실제 Matched Native Short Replay가 없다.

다른 연도의 AIME 2026은 M3 2GPU에서 신규 수학 분포의 반례였다.
30개 고유 문제를 반복한 N128 부하였다. 고유 품질 표본은 30개다.
Offered QPS는 1.35, Realized QPS는 1.4453 req/s였다.
Agg, PD/V, PV/D 및 P/DV의 60초 완료는 각각 96, 55, 57 및 16/128건이었다.
모두 Valid Verification을 완료했지만 네 배치 모두 60초 기준에 미달했다.
최종 정답은 Agg 18/128건과 PD/V 10/128건이었다.
이 수치로 Verifier의 정확도 효과를 분리하지 않는다.
지속 용량은 네 배치 모두 불확실하다.
A0, A1, B6 역사 보정과 B7은 부적격 배치를 선택했다.
이 셀에는 측정 적격 배치가 없다. Regret을 정의하지 않았다.
빠른 배치가 적격 선택과 같지 않다. 새 데이터의 검색 수요를 먼저 보정할 필요가 있다.

M2의 ThinkPRM 홀드아웃에서는 PV/D가 180초 47/48건으로 적격 최선이었다.
PD/V는 45/48건이었다.
Agg는 42/48건으로 기준에 미달했다.
PV/D의 완료 Goodput은 PD/V보다 10.44% 높았다.
A1이 PV/D를 맞혔다.
사전 선택한 A0는 Agg를 골랐다.
같은 주 모델을 유지했다.
한 시작으로 독립 재현이나 품질 보존을 입증하지 못했다.

M4는 Qwen3-14B와 ThinkPRM-14B를 사용했다.
2GPU에서 Beam 2와 검증 간격 4를 적용했다.
같은 48요청에서 PD/V의 Final p95는 163.861초였다.
적격 PV/D는 182.535초였다.
PD/V의 180초 완료 Goodput은 0.08292답/s였다.
PV/D의 0.07818답/s보다 6.05% 높았다.
Agg는 180초에 36/48건을 완료해 적격 기준에 미달했다.
A0, A1 및 고정 Hybrid B1이 같은 PD/V를 골랐다.
M2에서 관측한 A1과 A0의 선택 차이는 M4에서 반복되지 않았다.
PD/V와 PV/D의 정답 차이는 −2.08%p였다.
48문제에 대한 95% CI [−10.42, +4.17]%p는 −3%p 비열등성을 확인하지 못했다.
세 배치 모두 지속 용량은 `CAPACITY_UNCERTAIN`이다.

M5에서는 34B Scoring Verifier를 포함한 4GPU 배치 다섯 개를 실행했다.
2PD + 2V TP1과 2PD + 1V TP2의 p95는 각각 26.022초와 32.293초였다.
두 배치 모두 128/128건을 60초 안에 검증했다.
두 TP1 V의 전체 논리 Sequence 제한은 한 TP2 V의 두 배였다.
이 비교는 GPU 예산이 같은 Deployment 대조다.
TP 통신만의 인과 효과를 분리하지 못했다.
가장 강한 다른 적격 배치 1P/1D + 2V TP1 대비 p95 이득은 8.44%였다.
완료 Goodput 개선은 4.33%였다.
고정 B1과 B6이 선택한 배치는 A0와 같았다.
가장 강한 적격 대조에 대한 비열등성과 독립 반복은 확인하지 못했다.

8GPU 보정의 신규 예산 예측은 8GPU나 6GPU의 비용 자료 없이 만들었다.
Core의 사전 Agg 선택은 적격이었지만, 측정한 최선은 5PD/3V였다.
유효 용량의 일반화는 맞히지 못했다.
새 큰 예산 자료를 사용한 Broad와 이 결과를 섞지 않는다.

GPQA의 Science 보정에서는 BoN2의 정답이 CoT와 같은 10/24건이었다.
Beam2는 8/24건 및 JIT 관측으로 홀드아웃 기준에 미달했다.
이 품질 선별은 과학 도메인의 배치 일반화 결과가 아니다.

## 17. 검색 예산과 품질

같은 셀의 Native Arm은 모델, Verifier, 입력 순서, 샘플링 및 검색 예산을 고정했다.
각 Arm의 실제 생성 및 검증 작업을 따로 기록했다.
부하 때문에 미완료가 생기면 제공 요청당 작업량은 달라질 수 있다.

M3의 N128 Beam에서 PD/V의 Agg 대비 생성 Token 비율 중앙값은 1.0027이었다.
후보 점수화 비율은 1.0037이었다.
M2에서 PV/D와 PD/V는 제공 요청당 Verification Group과 후보 점수화 수가 같았다.
M2의 두 배치 정답 차이는 0.00%p, 95% CI는 [−6.25, +6.25]%p였다.
두 모델의 해당 대조에서 −3%p의 최종 비열등 기준을 충족하지 못했다.
M1 6GPU의 3PD/3V는 Agg보다 Paired 정답 +1.30%p였다.
384개 고유 문제의 95% CI는 [−1.17, +3.78]%p였다.
이 한 시작에서 −3%p 기준을 통과했다.
같은 비교의 제공 요청당 D Token과 V 후보는 Agg의 1.0077배 및 0.9988배였다.
절대 Interactive Decode 기준도 별도 평가한다.
유용한 Reasoning Deadline 결과를 Interactive Streaming의 성공으로 바꾸지 않는다.

## 18. 논문에 사용할 수 있는 증거

같은 Weight, KV, Search 및 도착 Trace에서 활성 V Routing만 바꾼 대조가 있다.
이 대조는 V 용량과 후속 생성 대기의 관계를 직접 보여 준다.
같은 GPU 예산의 다른 과부하 대조에서는 G Queue와 V Queue의 위치가 뒤집혔다.
단순한 총 요청 수와 그때의 GPU Busy만으로는 두 병목을 구분하지 못했다.
이 현상은 PDV 배치를 따로 최적화할 연구 근거다.
이는 Full PDV가 항상 최적이거나 A0보다 복잡한 모델이 필요하다는 증거가 아니다.

## 19. 아직 진단에 그치는 증거

Host에서 관측한 Verification Gate는 물리 GPU Idle이 아니다.
파악한 짧은 Trace의 최대 완료율은 지속 가능 Capacity가 아니다.
Native Wave의 추정 처리율은 통합 Online의 측정치가 아니다.
사후 Gate 분석을 미래 최종 요청의 입력으로 쓰지 않았다.
JIT가 있는 성능 Arm은 원본과 함께 진단으로 보존한다.
한 시작에서 비열등 하한이나 p95 목표를 통과해도 독립 시작 세 회의 성과로 세지 않는다.
H100 한 대의 Native Top-p 단독 대조에서는 준비하지 않은 Split Bucket의 첫 호출이 1.72–1.80초였다.
그 Bucket을 준비한 뒤에는 같은 호출이 0.521–0.832 ms였다.
합성 Logit의 동기화 Wall Time이다.
Online 전 요청의 Spike 크기나 경량 준비 정책의 속도 이득이 아니다.

## 20. 후속 연구에 필요한 핵심 대조

짧은 Replay와 독립 N1,024의 실현 도착률을 더 가까이 맞춘다.
동일 Search에서 실제 용량 경계 앞뒤의 부하를 비교한다.
V의 활성 Replica만 바꾸는 고정 상주 대조를 Model Pair별로 반복한다.
차후 선택기의 입력은 사전에 얻을 수 있는 Candidate Rate, Critique 수요 및 Queue 위험으로 제한한다.
검증 단계 없이 더 빠른 Search를 같은 품질이라고 가정하지 않는다.
같은 Profiling 예산의 B7 및 B6를 넘을 때만 신규 Placement 기여로 승격한다.

가장 유용한 후속 대조는 Replay 길이와 적격 판정의 최적화다.
짧은 Replay에서 Deadline 완료 수가 같으면 Drain의 작은 차이로 적격 용량을 판단하지 않는다.
V 미종료 수가 증가하는 후보에만 추가 관측 시간을 배정한다.
같은 Profile의 고정 Hybrid 및 같은 예산의 B6와 비교한다.
다른 Profile의 Decode 기준은 별도로 보정한다.
이미 관측한 Trace에서 새 규칙을 선택한 결과는 독립 검증으로 보지 않는다.

새 문제 분포에는 짧은 Scouting에서 Branch 길이와 V Context를 함께 보정한다.
후보 수만 맞은 예측이 60초 실행 가능 판정에 쓰이지 않도록 불확실성을 분리한다.
AIME 2026을 본 뒤 제안한 다음 단계다. 이번 봉인 선택기의 개선 결과가 아니다.

## 독립 판정

| 구성 요소 | 판정 | 근거와 한계 |
|---|---|---|
| 검증 용량과 고정 Hybrid 배치의 효과 | GO_PHENOMENON_ONLY | 4GPU 2PD/2V가 Agg 대비 세 번 재현됐다. Reasoning과 품질 기준을 충족했다. 고정 Hybrid도 같은 배치를 골랐다. |
| Search-aware 논리 수요 | GO_PHENOMENON_ONLY | 같은 Search Shape에서 생성 및 후보 수 오차를 줄였다. 분포 밖 AIME에서는 후보 수를 맞히고도 토큰 수와 적격 판정에 실패했다. |
| Colocation 공동 용량 | HOLD_MORE_EVIDENCE | 일부 적격 오분류를 줄였다. 최종 배치나 실측 Goodput의 독립 개선은 입증하지 못했다. |
| 지속 Queue 진단 | GO_PHENOMENON_ONLY | 긴 Trace 안의 순위 역전과 V 누적을 관측했다. Queue Feature는 적격 낮은 부하도 보류했다. 최대 지속 용량은 확정하지 못했다. |
| Feedback Feature 추가 | NO_GO_INCREMENTAL | 비교한 A6/A7에서 독립 선택 이득을 입증하지 못했다. 다른 Search나 Runtime으로 일반화하지 않는다. |
| 통합 배치 선택기 | NO_GO_INCREMENTAL | 독립 재현한 4GPU 배치는 강한 고정 기준선과 같은 선택이었다. M3의 적격 Matched Replay에서 B6가 더 나은 배치를 골랐다. 시험한 선택기에 한정한다. |
| 8GPU 적격 속도 비교 | HOLD_MORE_EVIDENCE | 여섯 배치 중 다섯 배치에서 측정 중 JIT가 있었다. 한 적격 배치로 상대 속도를 판정하지 않는다. |
| 과학·코딩 전이 | NOT_MEASURED | 과학의 품질 Screening은 수행했다. 과학 Held-out 및 코딩의 배치 일반화는 실행하지 못했다. |

## 결과 및 재현 파일

- [실험 계약](pdv_capacity_aware_placement_method_poc_spec.md)과 [재현 절차](../pdv_capacity_aware_placement/README.md).
- [Native Held-out 상세](pdv_method_heldout_online_summary.md), [Ablation과 전이](pdv_method_ablation_generalization_summary.md) 및 [선택기와 운영 비용](pdv_hybrid_placement_optimizer_summary.md).
- [Core Figure 목록](../pdv_capacity_aware_placement/figures/core/figure_manifest.json)과 [Broad Figure 목록](../pdv_capacity_aware_placement/figures/broad/figure_manifest.json). 같은 이름의 PNG, PDF 및 CSV가 한 Figure를 구성한다.
- [4GPU 독립 반복 Figure](../pdv_capacity_aware_placement/figures/core/fig19b_repeated_frozen_choices.pdf), [서비스 목적 대조](../pdv_capacity_aware_placement/figures/core/fig19c_service_profile_crossover.pdf) 및 [분포 전이 반례](../pdv_capacity_aware_placement/figures/core/fig08b_workload_transfer_failure.pdf).
- [배치 선택기 Viewer](../pdv_capacity_aware_placement/figures/pdv_placement_optimizer_interactive.html). 로컬 파일을 열면 예측과 실측을 따로 볼 수 있다.
- [원본 및 SHA-256 목록](../pdv_capacity_aware_placement/artifacts/raw_receipts.json), [Dataset Manifest](../pdv_capacity_aware_placement/artifacts/dataset_manifests.json), [Core 측정 Index](../pdv_capacity_aware_placement/artifacts/review/final_core/native/runs.json) 및 [Broad 측정 Index](../pdv_capacity_aware_placement/artifacts/review/final_broad/native/runs.json).
- [실패 장부](../pdv_capacity_aware_placement/artifacts/review/final_failure_ledger/failure_ledger.csv)와 [GPU 예약 장부](../pdv_capacity_aware_placement/artifacts/review/final_budget/gpu_reservations.csv).

대용량 원본은 실험 서버의 원래 경로에 유지했다.
Git에 포함한 요청별 압축 Receipt와 검증한 원본의 SHA로 연결한다.
Kernel 계측 원본을 생략한 값은 요약 표 및 근거 상태를 함께 확인한다.
보존 목록에 6,265개 원본이 있다. Git에 옮긴 2,747개 파일의 원본 바이트와 SHA-256을 검증했다.
Core Figure 49세트와 Broad Figure 39세트를 보존했다.
Viewer의 86개 선택 화면을 DOM 테스트로 검사했다.
분석 및 실행 계약의 단위 시험 44개를 통과했다.
