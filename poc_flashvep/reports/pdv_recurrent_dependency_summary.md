# 반복 D→V→D 의존성

## Live Search에서 확인한 간선

Beam에서는 현재 후보가 끝난 뒤 V가 점수를 낸다.
Controller가 점수를 받아 다음 확장의 부모 Branch를 선택한다.
이 단계가 이어지면 한 답변의 생성은 여러 번 V를 기다린다.
최종 결과만 검증하는 Best-of-N에는 다음 검색 확장으로 이어지는 같은 간선이 없다.

이 구조는 EPD의 기본 E→P→D 흐름과 다르다.
[SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong)도 Reward로 차단되는 검색을 다룬다.
D–V 의존성 자체를 신규 기여로 제시하지 않는다.

## Host Trace에서 관측한 반례

입력은 동일한 64개 MATH-500 문제였다.
모델은 Qwen3-8B와 Qwen2.5-Math-PRM-7B였다.
배치는 3GPU Full PDV였다.
Beam Width는 4였고 검증 간격은 1이었다.
한 서버 시작에서 부하를 바꿨으므로 독립 시작 3회의 증거가 아니다.

| Offered QPS | 생성 후속 간선이 있는 V Gate 중앙값 / 답변 | 평균 노출 V RPC (s) | V Gate 시간 중 열린 D Stream이 없었던 비율 |
|---:|---:|---:|---:|
| 0.75 | 8 | 0.721 | 1.92% |
| 2.50 | 8 | 1.138 | 0.00% |
| 4.00 | 8 | 1.338 | 0.22% |

현재 답변이 검증을 기다릴 때 다른 답변의 Decode Stream이 열려 있을 수 있다.
따라서 요청별 Feedback Waiting 전체를 D GPU의 유휴 시간으로 셀 수 없다.
열린 Stream은 CUDA Kernel 활동을 보장하지 않는다.
물리 GPU 동시 활동은 검증된 GPU Trace에서만 판정한다.

원시 파일은 `three_m1_online_screen/full/beam4_g1_{low,medium,high}.json.gz`다.
게이트 합집합과 Decode Stream 합집합을 같은 관측 창에서 비교했다.
서로 겹치는 요청의 대기를 두 번 세지 않았다.

## 다음 대조

같은 Generator Prompt, 출력 길이 및 Verifier 입력을 쓰는 Fixed Replay를 준비했다.
한 Arm은 검증 결과 간선을 유지한다.
다른 Arm은 미리 고정한 Branch를 사용해 Generator와 V가 겹쳐 실행할 수 있게 한다.
두 Arm에서 V의 순서는 유지한다.
Replay 결과로 자연 생성의 성능이나 정확도를 주장하지 않는다.

## 동일 Native 작업량의 Fixed Replay

동일한 모델 상주 조건에서 V를 P, D 또는 전용 GPU로 보냈다.
각 Arm의 32건이 모두 완료됐다.
여섯 Arm의 Generator Input Hash, Generator Shape Hash, V Input Hash 및 V Group Shape Hash가 일치했다.
각 Arm은 생성 호출 1,484회, 생성 Token 43,288개, 검증 그룹 224개 및 후보 점수화 1,248개를 실행했다.
V 입력은 237,925 Token이었다.
Replay의 V 호출은 요청 내부에서 순서를 유지했다.

| 활성 V 위치 | Blocking Final p95 (s) | Generator Overlap Final p95 (s) | Blocking TBT p99 (ms) | Generator Overlap TBT p99 (ms) |
|---|---:|---:|---:|---:|
| P와 같은 GPU | 12.635 | 11.371 | 21.143 | 17.018 |
| D와 같은 GPU | 18.246 | 17.039 | 45.614 | 37.535 |
| 전용 GPU | 11.995 | 11.279 | 16.446 | 25.105 |

이 대조에서 간선을 제거하면 세 배치의 최종 p95가 모두 줄었다.
최종 p95의 순위는 바뀌지 않았다.
TBT p99에서는 전용 V와 P+V의 순위가 바뀌었다.
D+V의 높은 TBT는 두 의존성 조건에서 모두 남았다.
따라서 같은 입력과 출력 길이에서도 의존성이 지표에 영향을 줄 수 있다.
GPU Kernel 시간까지 동일했다는 뜻은 아니다.

이 표의 모든 Arm은 실제 Native Worker를 사용했다.
하지만 미래 후보의 입력과 출력 길이를 미리 고정했다.
따라서 실제 Search의 속도나 정확도를 측정하지 않는다.
한 번의 서버 시작에서 관측한 결과다.
독립 반복에서 순위 변화가 재현되어야 한다.

원자료는 `controlled_v_placement_m1/resident/fixed_*.json.gz`다.

### 고정 작업의 두 독립 확인

독립 V Routing 시작 두 번에서도 각각 6개 Arm을 재생했다.
각 Arm은 32/32건을 완료했다.
각 시작 안에서 생성 및 검증 입력 Hash와 출력 길이가 일치했다.
두 시작 모두 Final p95 1위는 Feedback 간선의 유무와 관계없이 전용 V였다.
TBT p99의 전용 V 대 P+V 순위는 첫 시작과 두 번째 시작의 방향이 서로 달랐다.
가까운 쌍의 차이는 각각 0.061 ms와 0.018 ms다.
D+V의 높은 TBT는 두 시작과 두 간선 조건에서 남았다.
실행 순서가 지표에 영향을 줄 수 있다.
이 결과로 Feedback만의 안정적인 최적 배치 변화는 입증하지 않았다.
원자료는 `control_vroute_m1_r1` 및 `control_vroute_m1_r2`다.

세 번째 독립 시작에서는 P와 전용 V의 물리 장치를 교차했다.
동일 작업 32건의 여섯 Arm이 모두 완료됐다.
Blocking Final p95는 P+V 12.609초, D+V 17.778초, 전용 V 12.085초다.
Feedback 간선을 제거한 값은 각각 11.380초, 16.988초, 11.032초다.
이번에는 TBT p99 1위도 두 조건에서 전용 V였다.
앞선 서로 다른 TBT 순위 변화는 확인 비교에서 재현되지 않았다.
원자료는 `control_vroute_m1_r3`다.

### Native Engine 대기 지표

P+V에서 검증 간선을 제거하자 V의 요청별 평균 Queueing은 17.34 ms에서 103.84 ms로 늘었다.
이때 V의 평균 Iteration Token 수는 1,399.56에서 1,663.81로 늘었다.
V 입력과 Candidate Scoring 수는 같았다.
고정 작업량에서도 실행 순서가 V 도착과 Batch 구성에 영향을 줄 수 있음을 보여준다.
Engine의 Iteration Token 수는 Sequence Batch Size가 아니다.

Blocking 상태에서 P+V와 D+V의 D 평균 Queueing은 각각 23.98 ms와 191.07 ms였다.
두 Arm의 D 평균 Decode Wall Time은 각각 207.57 ms와 369.05 ms였다.
두 Arm에서 Native Preemption은 0이었다.
이 Wall Counter는 겹친 여러 Sequence를 포함한다.
따라서 해당 시간을 물리 GPU Service Demand로 합산하지 않는다.

## P→D와 D→V의 데이터 이동

3GPU Full PDV에서 QPS 2.5, Beam Width 4, 64개 Offered 요청을 비교했다.
P→D 값은 D Worker의 NIXL Counter Delta다.
D→V 값은 Native Client가 기록한 검증 요청 Body의 크기다.
이 합계는 TCP Header나 직렬화되지 않은 메타데이터를 포함하지 않는다.

| Pair | 검증 간격 | D의 NIXL 전송 (bytes) | 전송 수 | 평균 전송 Wall Time (ms) | D→V Body (bytes) |
|---|---:|---:|---:|---:|---:|
| M1 | 1 | 47,167,045,632 | 2,482 | 6.923 | 4,693,793 |
| M1 | 4 | 32,312,918,016 | 1,695 | 6.157 | 853,321 |
| M3 | 1 | 53,687,091,200 | 2,543 | 11.075 | 4,694,483 |
| M3 | 4 | 35,819,356,160 | 1,691 | 10.347 | 857,047 |

M1 간격 1의 NIXL 전송 p95 Histogram 구간은 10–25 ms였다.
이는 정확한 p95 값이 아니라 Bucket 경계다.
전송은 다른 요청의 전송과 계산에 겹칠 수 있다.
평균과 전송 수를 곱한 값을 최종 경로 지연으로 계산하지 않는다.
M1 간격 4는 63/64건을 완료했다.
Counter에는 실패한 요청이 완료 전 수행한 작업도 포함될 수 있다.
검증 간격 변경은 후보와 반복 Prefill 작업도 바꾼다.
따라서 표는 통신량의 차이를 보여주지만 Feedback 단독의 인과 효과를 보여주지는 않는다.

Generator 및 Verifier 모델 가중치는 다르다.
Host의 D→V 요청은 검증 Token 입력을 전달한다.
이 경로의 Payload를 Generator KV 전송으로 계산하지 않는다.
Verifier 응답의 실제 Wire Byte는 해당 Trace에서 계측하지 않았다.
원자료는 `three_m1_online_screen`과 `three_m3_online_screen`이다.

## 기존 Native Local Append 대조

같은 M1 Full PDV의 상주 구성을 유지했다.
이전 Client의 `--append-local --append-max-active 4`만 바꿨다.
새 KV 알고리즘을 구현하지 않았다.
각 Arm은 동일 조건의 64문제 중 64건을 완료했다.
아래 NIXL Byte는 10진 GB다.

| Offered QPS | 검증 간격 | Local Append 횟수 | NIXL OFF → ON (GB) | Final p95 OFF → ON (s) | TBT p99 OFF → ON (ms) |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 1 | 228 | 46.035 → 41.184 | 18.609 → 18.225 | 21.280 → 20.808 |
| 0.75 | 4 | 530 | 31.709 → 21.630 | 15.967 → 16.330 | 12.501 → 14.509 |
| 2.50 | 1 | 11 | 45.808 → 46.167 | 19.819 → 20.488 | 22.007 → 22.731 |
| 2.50 | 4 | 19 | 31.822 → 31.445 | 16.807 → 16.314 | 19.592 → 18.791 |

저부하 간격 4에서 P→D 전송량은 31.79% 줄었다.
같은 Arm의 TBT p99는 16.06% 늘었다.
고부하 간격 1의 정답은 OFF 48/64와 ON 43/64였다.
이 차이를 품질 보존으로 해석하지 않는다.
동일 모델과 검색 정책이 같은 생성 결과를 보장하지 않는다.
검사한 설정에서 전송량을 줄여도 지연이 항상 줄지 않았다.
고부하에서 이 Client Option은 Local Append를 드물게 사용했다.
다른 Admission Threshold나 AMPD/PPD 계열 구현 전체에 이 결과를 확대하지 않는다.
원자료는 `m1_existing_append_control`이다.

## 점수 전달 시점만 늦춘 대조

M1 Full PDV에서 이미 계산된 Blocking Score의 전달을 0, 125 및 245 ms 지연했다.
지연은 Native 요청이 반환된 뒤 Controller에서 발생했다.
V Worker의 실행 Slot을 붙들거나 검증을 생략하지 않았다.
모든 Arm은 예정한 요청을 완료했고 측정 중 JIT 경고는 없었다.

| 근거 | Offered | 설정 지연 (ms) | D Queue (ms/Sequence) | TBT p99 (ms) | Final p95 (s) | 정답 |
|---|---:|---:|---:|---:|---:|---:|
| Live 진단 | 64 | 0 | 199.038 | 29.939 | 26.116 | 43/64 |
| Live 진단 | 64 | 125 | 160.153 | 24.768 | 25.127 | 43/64 |
| Live 진단 | 64 | 245 | 134.951 | 24.788 | 26.273 | 44/64 |
| Fixed Replay | 32 | 0 | 26.292 | 19.992 | 12.224 | — |
| Fixed Replay | 32 | 125 | 23.446 | 17.154 | 12.458 | — |
| Fixed Replay | 32 | 245 | 23.667 | 20.065 | 13.345 | — |

두 대조 모두 Offered QPS 2.5다.
Live에서는 125 및 245 ms 지연의 실제 중앙값이 126.444 및 246.424 ms였다.
Live의 전체 생성 Token은 124,951, 126,356 및 124,714개다.
따라서 Live 대조는 요청 형태와 Batch가 모두 동일한 대조가 아니다.
Fixed Replay는 세 Arm의 전체 생성 Token 43,288개와 입력 및 출력 Shape Hash를 맞췄다.
그 대조에서는 낮은 TBT가 지연 크기에 따라 일관되게 나타나지는 않았다.
더 긴 Feedback 전달은 Fixed Replay의 Final p95를 악화시켰다.

이 결과는 점수 전달 시점이 D의 대기와 꼬리에 영향을 줄 수 있다는 근거다.
전달을 늦추는 방법이 항상 좋은 최적화라는 근거가 아니다.
원자료는 `feedback_release_control_m1`이다.

실행 순서를 반대로 한 독립 시작에서도 64건 Live Trace를 사용했다.
0, 125 및 245 ms의 세 Arm이 모두 64/64건을 완료했다.
각 Arm은 후보를 3,503회 점수화했다.
D Queue는 각각 171.342, 143.571, 147.921 ms/Sequence였다.
TBT p99는 27.647, 23.347, 22.651 ms였다.
Final p95는 25.364, 25.247, 26.000초였다.
낮은 D 대기와 TBT의 방향은 실행 순서를 교차해도 남았다.
최종 답변의 큰 개선은 나타나지 않았다.

같은 시작에서 QPS 4의 고정 작업 Replay도 실행했다.
각 지연은 같은 64건을 끝냈다.
전체 생성 Token 123,364개, 후보 점수화 3,520회 및 V 입력 856,868 Tokens의 Hash와 Shape를 확인했다.
0, 125 및 245 ms의 D Queue는 100.893, 111.370, 96.943 ms/Sequence였다.
TBT p99는 29.560, 30.962, 29.302 ms였다.
Final p95는 21.169, 22.279, 23.486초였다.
고정 고부하에서는 125 ms 지연의 대기 감소를 재현하지 못했다.
이 결과는 Score 전달 효과가 Workload와 Scheduler 상태에 따라 달라질 수 있다는 근거다.
최적 배치가 Feedback만으로 바뀐다는 근거는 아니다.
원자료는 `feedback_release_control_m1_reversed`다.
