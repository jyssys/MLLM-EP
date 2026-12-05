# 실험 중간 기록

## 2026-12-05 15:50 KST

선행 Commit은 `7ecf9a604e5dac98ccda0025fb712b382cd3747d`이다.
독립 Worktree는 `/home/esjung/MLLM-EP-pdv-dense`이다.
새 Raw Evidence는 `/home/esjung/external/pdv-dense-motivation-20261205`에 있다.
원본 Checkout의 HEAD와 Index Hash는 초기 값과 같다.
샘플링 기준과 Reasoning Deadline 선택법은 [실험 계약](../reports/pdv_dense_motivation_poc_spec.md)에 있다.

### 상태

| 단계 | Raw 디렉터리 | 상태 |
|---|---|---|
| M1 2GPU Pilot | `pilot_m1_*` | 완료. Native Counter Warm-up 시작점이 없다. |
| M2 Pilot | `pilot_m2_pd_v` | 완료. 생성형 Critique Cap을 관측했다. |
| M3 2GPU | `m3_screen_pair`, `m3_screen_split` | 실행 중. |
| M4 실행 특성 | `m4_characterization` | 실행 중. 첫 BoN2 완료. |
| M5 실행 특성 | `m5_characterization` | 2GPU PD/V에서 5개 Arm 완료. |
| M1 새 정책 Calibration | `m1_dense_calibration` | 4개 Arm 완료. |
| 3GPU 및 생성형 배치 | `three_m1_online_screen`, `three_m3_online_screen`, `m2_placement_gen_screen` | GPU Scope 대기 중. |
| 물리 V 및 간섭 | `profile_v_m5`, `interference_m1_gpu0` | GPU Scope 대기 중. |

물리 Kernel 증거와 Host 노출 비용을 분리한다.
HTML 초안은 Native Host Trace만 사용한다.
새로운 확인 실험에 대한 성능 표의 비교 단위는 독립 서버 시작이다.

### 다음 검증

1. 같은 3GPU 예산의 Agg, Full PDV, 강한 Hybrid를 대조한다.
2. 같은 모델, Search, 입력 및 도착 Trace에서 저부하와 포화 근처를 비교한다.
3. Phase Intervention에서 동일 상주 상태를 유지한다.
4. 물리 Capture의 Observer Gate를 검증한다.
5. 2GPU 및 3GPU의 유망한 셀을 Held-out N128에서 반복한다.
6. 동일 작업을 보존하는 Fixed Replay를 Live Search와 분리한다.

이 기록의 예시와 초기 수치는 최종 판정이 아니다.

## 2026-12-05 16:20 KST

다섯 Model Pair에서 최소 한 가지 Native Verification Search를 완료했다.
M1과 M3의 3GPU 세 가지 구조를 비교 중이다.
M2의 네 가지 2GPU 배치 실험을 시작했다.

가장 중요한 Screening은 M1의 QPS 2.5 비교다.
각 Arm은 64건이며 독립 서버 시작이 한 번이다.
간격 1에서 Agg DP3와 Full PDV의 최종 p95는 각각 20.724초와 17.984초였다.
간격 4에서 각각 13.348초와 14.338초였다.
검증 간격을 바꾸면 검색의 작업량도 달라진다.
이 순위 변화로 Feedback 자체의 독립 효과를 입증하지 않았다.
강한 Hybrid와 Held-out 반복이 남았다.

M2의 초기 Beam2는 Host Critical Path 대부분을 V RPC에서 보냈다.
Critique 20개가 출력 한도에 도달했다.
물리 GPU 수요 비율과 품질 보존은 이 수치에서 추론하지 않는다.

Held-out MATH-500 128문제를 현재 Calibration과 Screening에서 분리했다.
Manifest SHA-256은 `bf64fe9162d9f59463db928ed3fb4e732656bc16dc9bf75e83ac98f5f794501f`이다.
초기 AIME 2024 분할에서 공백 정규화 문제가 있었다.
원본 행 번호까지 대조하여 새 Held-out 21문제를 만들었다.
초기 분할은 실행하지 않았다.

`profile_all_m1`은 GPU 예약 전에 중단됐다.
고유 Nsight 세션의 시작과 종료를 점검했다.
물리 재시도 `profile_all_m1_retry`는 GPU Scope를 기다린다.
`controlled_v_placement_m1`은 같은 V Replica를 상주시키고 한 V의 위치만 바꾸는 대조다.
Live Search와 Fixed Replay를 둘 다 실행하도록 준비했다.

다음 우선순위는 QPS 2.5, 간격 1/4의 3GPU 확인이다.
Tuned Deployment와 Common Runtime 대조를 분리한다.
필요하면 M5의 4GPU V Replica 대조를 추가한다.

## 2026-12-05 16:56 KST

M1 3GPU Screening은 18개 중 17개 Arm을 수집했다.
마지막 Hybrid 고부하 Arm은 외부 작업 세션이 중단됐다.
완료한 Arm을 보존했다.
누락 Arm만 별도 시작으로 재실행하도록 예약했다.
M3 3GPU Screening은 18개 Arm을 모두 수집했다.

M1의 QPS 2.5·간격 4에서 Hybrid는 기존 Decode 기준을 62/64건 통과했다.
Agg DP3는 41/64건, Full PDV는 34/64건을 통과했다.
Hybrid와 Agg의 Final p95 차이는 0.024초였다.
단일 시작의 결과다.

동일 상주 대조에서 M1의 QPS 2.5·간격 1 TBT p99는 P+V 21.653 ms, D+V 41.705 ms였다.
Verifier 후보 수는 각각 3,519와 3,520이었다.
마지막 답변 p95는 전용 V가 P+V보다 짧았다.
TBT p99는 P+V가 더 낮았다.
독립 서버 반복과 Fixed Replay가 남았다.

통합 CUDA Graph Node Capture는 64/64 → 13/64 → 0/64건을 완료했다.
계측 결과를 DIAGNOSTIC으로 분류했다.
새 서버의 비 NIXL PD/V Capture와 단일 GPU 대조를 준비했다.
브라우저에서 2GPU 및 3GPU Viewer, 요청 선택, 확대와 빈 근거 표시를 검증했다.

현재 장시간 작업은 `jobs/*/spawn.json`을 남긴다.
GPU 종료 및 Burner 복원 결과는 `leases/*.json`에 기록한다.
예약 전 중단과 실행 중 실패를 구분한다.
확인 실험은 튜닝 결과 뒤에 실행하도록 예약했다.

## 2026-12-05 17:31 KST

M1의 3GPU 탐색에서 누락된 마지막 셀을 복구했다.
새 시작의 Hybrid 간격 4·QPS 4 p95는 14.561초다.
이전 시작의 Agg는 14.566초다.
이 셀은 독립 반복이 아니다.
M1 3GPU 설정을 고정했다.
Agg는 높은 Sequence Cap, Full PDV는 Reference, Hybrid는 작은 Prefill Chunk를 사용한다.
첫 128문제 반복을 시작했다.

GPU 7 단독의 동일 상주 Microbenchmark를 완료했다.
D의 Token Gap p99는 D 단독 8.031 ms, D+V 19.706 ms였다.
이는 같은 GPU의 전체 Native 및 Host 간섭이다.
물리 HBM 또는 CUDA Context 효과를 각각 분리하지 않았다.

34B Scoring V의 12개 조건 중 6개는 물리 Observer Gate를 통과했다.
7B Scoring V의 12개 중 6개도 통과했다.
8B Hot-prefix Decode는 2/2개가 통과했다.
8B 및 14B Cold Prefill은 각각 1/4개가 통과했다.
단독 계측은 동시 Online P/D/V 수요의 합이 아니다.
V Worker만 계측하는 Native 대조를 추가했다.

M2에서 네 가지 2GPU 탐색을 완료했다.
Best-of-2의 0.12 및 0.24 req/s에서는 PD/V가 최저 p95였다.
Beam 2, 간격 2, 0.10 req/s에서는 PV/D가 최저 p95였다.
Beam의 120초 정답 Verified Goodput은 PD/V가 더 높았다.
새 고정 QPS의 Held-out 탐색을 예약했다.

같은 상주 작업의 정확한 Token 입력과 길이를 보존한 Replay를 확인했다.
Verification에서 다음 Generation으로 가는 간선을 제거하면 TBT p99의 최저 위치가 달라진 첫 Screening이 있다.
Final p95의 순위는 그대로였다.
동일한 GPU 작업 시간이나 실제 Search 품질을 입증하지 않는다.
회차별 Replay와 Live Search를 따로 보존한다.

512요청 부하 검증은 128개 고유 문제를 네 번 사용한다.
추가 품질 표본으로 계산하지 않는다.
34B V TP2의 2GPU 배치와 Native Score 정합성 대조를 예약했다.
Worker나 Role을 GPU 수로 대체하지 않는다.
실제 예약한 물리 GPU와 사용 시간을 센다.

## 2026-12-05 17:53 KST

첫 128문제 동일 상주 V Routing 시작을 마쳤다.
간격 1, QPS 2.5에서 P+V, D+V 및 전용 V의 Final p95는 32.884, 74.722, 27.691초다.
TBT p99는 각각 22.033, 42.665, 25.168 ms다.
세 Arm의 검증 후보 점수화는 7,022회다.
D+V에서 D Queueing이, P+V에서 V Queueing이 크게 늘었다.
전용 V는 최종 p95에 유리했다.
P+V는 기존 Decode 통과율에 유리했다.
어느 배치도 이 시작의 기존 95% Decode Gate에 통과하지 못했다.

같은 시작의 Fixed Replay는 6개 Arm 모두 32/32건을 완료했다.
입력 Hash와 출력 길이를 일치시켰다.
Feedback 간선을 제거한 경우 TBT p99는 P+V 16.114 ms, D+V 39.955 ms, 전용 V 16.175 ms다.
P+V와 전용 V의 차이는 0.061 ms다.
이는 순위의 작은 차이다.
Feedback에 따른 실용적인 배치 우위를 아직 확정하지 않는다.

비 NIXL PD/V Capture의 Clean 간 TTFT와 TPOT p95 Drift는 각각 10.54%, 6.41%다.
물리 수요 비율로 쓰지 않는다.
고정 입력 및 출력 길이 Capture를 추가로 예약했다.
검증 완료와 물리 Observer Gate를 따로 확인한다.

V Routing의 마지막 반복에서 전용 V를 GPU 7에서 GPU 4로 옮긴다.
PV는 GPU 7, DV는 GPU 5를 사용한다.
모델과 메모리 설정을 유지한다.
이는 물리 GPU 위치의 교차 대조다.

M1 3GPU 128문제 첫 반복과 M3 2GPU 첫 반복이 진행 중이다.
M4 네 배치와 ThinkPRM 단독 Phase Probe가 시작됐다.
6/8GPU와 고정 작업량 Capture를 예약했다.
추가 실행은 기존 GPU Scope 종료를 기다린다.
현재 일정의 목표 종료는 2026-12-06 01:20–03:20 KST다.

## 2026-12-05 18:02 KST

첫 M1 Agg DP3 128문제 실행의 QPS 2.5·간격 1에서 샘플링 JIT 경고를 기록했다.
초기 도구는 Colocation의 일부 로그를 덮어썼다.
모든 Worker 로그를 함께 읽은 수정 결과는 JIT 경고 12건이다.
1초 초과 Token Gap 65개가 경고 시각과 겹쳤다.
시각 해상도가 1초이므로 JIT가 해당 Gap의 원인이라고 단정하지 않는다.
해당 셀은 적격 Warm 비교로 쓰지 않는다.

기존 16개 Warm-up 결과를 저장했다.
아직 시작하지 않은 확인 반복부터 다른 Calibration 문제 32개를 한 Wave에 사용한다.
Main 2GPU 및 3GPU QPS 2.5에는 독립 네 번째 시작을 추가했다.
16개 Warm-up과 32개 Warm-up의 성능 CI를 섞지 않는다.
GPU 7의 별도 Native Warm-up 대조를 예약했다.
실행 형태가 달라졌을 때 측정 중 JIT가 남는지 확인한다.

## 2026-12-05 18:28 KST

M1 3GPU 첫 독립 시작의 18개 Arm을 수집했다.
QPS 2.5·간격 1에서 Full PDV와 Hybrid의 Final p95는 25.871초와 19.231초다.
두 Arm은 128/128건을 완료했다.
측정 중 해당 두 Arm의 JIT 경고는 없었다.
Agg는 같은 셀에서 JIT 경고가 12건이다.
이 셀을 Warm 정상상태의 Agg 대비 가속률로 쓰지 않는다.
아직 한 서버 시작이다.

GPU 7의 단일 GPU Warm-up 대조에서는 16개 및 32개 Warm-up 모두 JIT 경고가 없었다.
이는 3GPU의 문제를 재현하지 못한 대조다.
Warm-up 변경으로 모든 3GPU Shape가 준비됐다고 주장하지 않는다.

M4의 기본 예약 설정에서 세 Colocation Arm이 시작 검사에 실패했다.
실제 여유는 40.73 GiB였고 V의 요청은 41.18 GiB였다.
KV 8/8 GiB를 유지한 채 V 시작 예약 비율을 0.47로 낮추었다.
네 배치의 재검증 `m4_adjusted_reservation`을 예약했다.
새 Agg Worker는 시작했다.

고정 입력과 출력 길이의 비 NIXL 온전한 Capture를 재시도했다.
세 구간의 작업 Hash는 일치했다.
TTFT p95의 계측 오버헤드는 9.40%, Clean Drift는 8.70%였다.
물리 역할 비중으로 해석하지 않는다.
별도 CUDA Graph 모드, Eager 및 한 Worker만 계측하는 대조가 남아 있다.

34B Native TP2의 STEP 출력을 검증했다.
48개 동일 입력 Group 중 마지막 Step의 1위는 46개에서 같았다.
다른 두 Group의 TP1 점수 차이는 1%p 이하다.
이는 Search 품질 판정이 아니다.
동일 2GPU 예산의 온라인 TP 구조 대조를 시작했다.

`feedback_release_control_m1`은 Blocking Score를 전달하는 Controller 시간만 0/125/245 ms 바꾼다.
이 대조는 V의 실제 계산을 늘리지 않는다.
D에서 실행 가능한 Branch의 공급 속도가 달라지는지 검증한다.
초기 기준은 고정 입력의 Replay와 실제 Generation을 분리한다.

목표 종료 시각은 그대로다.
6/8GPU 및 추가 독립 시작을 예약했다.
다음 판단은 실제 완료한 실험의 결과를 기준으로 갱신한다.

## 2026-12-05 19:03 KST

M3 2GPU 첫 128건의 QPS 2.5·간격 1에서 모든 배치가 128/128건을 완료했다.
60초 이내 검증 완료는 Agg DP2 127/128, PD/V 128/128, P/DV 40/128, PV/D 126/128이다.
Final p95는 각각 54.181, 52.147, 94.436, 57.752초다.
네 배치에 측정 중 JIT 경고는 없었다.
기존 Interactive Decode SLO는 모든 배치가 0/128이었다.
이 결과는 한 독립 시작이다.

M5는 2GPU에서 34B V를 단일 전용 GPU에 올린 PD/V를 실행했다.
같은 GPU 예산에서 TP2 Colocation과 TP2 V 교차 배치도 실행했다.
32건, QPS 0.75, Beam 2, 간격 1에서 세 배치의 Final p95는 각각 26.706, 55.203, 45.748초다.
세 배치 모두 후보를 992회 점수화했다.
이 결과를 다른 TP2 설정이나 고부하에 일반화하지 않는다.

ThinkPRM 고정 256-Token Critique의 물리 Probe를 완료했다.
단독 Width 1의 Kernel Union p95는 2,973.418 ms다.
Width 4에서는 3,030.388 ms다.
두 Critique Arm은 Observer Gate를 통과했다.
짧은 Verdict 두 Arm은 Clean Drift 기준을 통과하지 못했다.
256-Token 고정 Probe는 자연 Critique 길이나 Live P/D/V 수요의 대체가 아니다.

Nsight의 통합 계측 한계를 분리하기 위해 기존 Native 실행에 읽기 전용 NVML GPM 대조를 추가했다.
장치 Counter와 Kernel Trace를 별도 근거로 저장한다.
GPM은 전용 GPU에서만 Phase별로 분류한다.
100 ms보다 짧은 Quiet Window나 P/D/V Kernel 중첩은 GPM으로 판정하지 않는다.
이 대조에도 5% Observer Gate를 적용한다.

## 2026-12-05 19:20 KST

M4의 수정된 예약 설정에서 네 2GPU 배치의 두 정책을 모두 실행했다.
같은 QPS 0.16에서 BoN2의 완료 p95는 PD/V 63.442초, PV/D 65.668초다.
Beam 2, 간격 2에서는 각각 124.412초와 92.419초다.
Beam의 120초 이내 검증 완료는 각각 14/16과 15/16이다.
PV/D에서 HTTP 연결 오류 한 건을 완료율의 분모에 포함했다.
이 결과는 16건 Screening이다.
별도 32문제의 Held-out 대조를 예약했다.

GPU 4–5가 비었을 때 M4 GPM 측정을 해당 쌍으로 이동했다.
GPU 2–3의 기존 Scope는 예약 전에 취소했다.
M1의 네 2GPU 배치에서 BoN4 및 두 부하의 64건 대조를 시작했다.
이 대조는 짧은 Scoring V가 최종에 한 번만 실행되는 자연 Workload다.
P/DV가 검증 부담이 작은 조건에서 더 유리한지 확인한다.

## 2026-12-05 19:36 KST

M4의 읽기 전용 GPM 수집은 두 전용 GPU에서 작동했다.
Counter 수집 중 다른 CUDA Process를 관측하지 않았다.
두 Device에서 Graphics Activity의 측정 창 Cover는 99.8% 이상이다.
TTFT p95와 TBT p99 차이가 5%를 넘었다.
Clean 구간의 Generator Token 수 차이도 5%를 넘었다.
따라서 실제 Search의 GPM 결과를 `DIAGNOSTIC`으로 보존한다.
동일 입출력 길이만 재생하는 M4 GPM 대조를 시작했다.

M1 BoN4의 세 비 Agg 배치에서 각 셀을 64/64건 완료했다.
두 QPS 모두 P/DV의 Final p95가 세 배치 중 가장 높았다.
Agg의 첫 Worker는 포트 Bind에서 `Errno 98`로 실패했다.
이는 측정한 성능이 아니다.
같은 두 Agg Arm만 사용 가능 여부를 확인한 포트에서 재실행하도록 예약했다.

8B와 14B의 Tokenizer 파일 Hash가 같다.
두 Generator를 같은 실제 Prompt Token ID Pool로 Cold Prefill 계측한다.
이전 단독 대조는 긴 입력 Pool의 길이가 모델별로 달랐다.
동일 입력 대조는 이 차이를 제거한다.
GPU 실행 시간과 온라인 배치의 성능은 분리한다.

동일 Cold Prefill 대조에서 긴 입력 Batch 16의 두 모델이 Observer Gate를 통과했다.
같은 평균 794.55 Input Tokens에서 Kernel Union p95는 8B 302.648 ms 및 14B 556.767 ms였다.
GPU와 독립 시작을 교차하지 않았다.
이 결과는 해당 Native Microbenchmark에 한정한다.

## 2026-12-05 19:58 KST

M3 2GPU 두 번째 시작을 완료했다.
QPS 2.5와 간격 1에서 P/DV의 60초 검증 완료는 첫 시작 40/128 및 두 번째 45/128이다.
PD/V는 두 시작 모두 128/128이다.
두 번째의 해당 네 Arm은 결국 128/128을 완료했다.
간격 4의 Final p95 최저 배치는 첫 시작 Agg와 두 번째 PV/D로 달랐다.
차이가 작고 Warm-up 그룹도 다르다.
이 두 시작으로 간격별 최적 배치를 확정하지 않는다.

M1 Best-of-4의 누락 Agg 두 Arm을 새 포트에서 복구했다.
QPS 2.5의 네 배치는 측정 중 JIT 경고가 없었다.
각각 30초에 64/64건을 검증 완료했다.
Final p95는 Agg 14.101초, PD/V 20.579초, P/DV 25.767초, PV/D 19.970초였다.
P/DV가 낮은 V 호출률에서 가장 좋다는 사례를 이 대조에서 발견하지 못했다.

Cold Prefill GPU 교차에서 긴 입력 Batch 16의 14B 대 8B p95 비율은 1.902다.
첫 시작의 같은 조건은 1.840이다.
두 비교 모두 물리 Observer Gate를 통과했다.
M4 고정 작업 GPM 대조는 TTFT p95 Clean Drift −8.81%로 부적격이다.

## 2026-12-05 20:03 KST

M1 네 2GPU 배치의 첫 Held-out 128건 시작을 완료했다.
Beam 4, 간격 1 및 QPS 2.5의 Final p95는 Agg 36.160초, PD/V 28.528초, P/DV 71.372초, PV/D 29.491초다.
네 Arm 모두 측정 중 JIT 경고 없이 128건을 완료했다.
30초 검증 완료는 각각 113, 124, 22, 123건이다.
두 추가 독립 시작을 같은 Workload에 예약했다.
성능의 방향을 먼저 고정하고 독립 시작에서 확인한다.
동일 64문제 및 QPS의 BoN4와 Beam 대조도 시작했다.

8GPU는 세 작업에 배정했다.
GPU 0, 1, 7은 M1 3GPU 두 번째 시작을 처리한다.
GPU 2, 3, 6은 V Worker 단독 Observer 대조를 처리한다.
GPU 4, 5는 M1 Search 대조를 처리한다.

## 2026-12-05 20:21 KST

M1 2GPU의 Search 대조를 완료했다.
BoN4와 Beam 두 간격의 각 Arm은 같은 문제 64개, 도착 Trace 및 QPS 2.5를 사용했다.
모두 64/64건을 완료했다.
측정 중 JIT 경고는 없었다.
BoN4의 Agg와 PD/V Final p95는 14.101초 및 20.579초였다.
매 Step 검증 Beam의 두 값은 28.653초 및 23.809초였다.
같은 도착 부하에서 두 배치의 순위가 바뀌었다.
정책 사이의 물리 GPU 쌍과 실행 작업량도 달랐다.
이 결과로 Feedback만의 인과 효과를 입증하지 않았다.

M1 V 단독 Nsight 서버의 Capture를 마쳤다.
TTFT p95 Clean Drift 17.02%와 Final p95 Drift 7.01%를 기록했다.
측정 Kernel은 진단으로만 보존한다.

## 2026-12-05 20:33 KST

M1 3GPU의 두 번째 시작에서 Agg와 Hybrid의 QPS 2.5 비교를 마쳤다.
32문제 Warm-up을 사용했다.
두 배치의 검증 간격 1 및 4에서 측정 중 JIT 경고는 없었다.
간격 1의 Final p95는 Agg 26.316초, Hybrid 19.852초다.
두 Arm 모두 128/128건을 완료했다.
간격 4의 Final p95는 Agg 16.091초, Hybrid 16.172초다.
같은 간격에서 기존 Decode SLO는 Agg 104/128, Hybrid 128/128이다.
이 비교는 해당 Warm-up 그룹의 첫 독립 시작이다.
Full PDV 및 추가 독립 반복은 진행 중이다.

기존 Local Append Option의 8개 Arm을 모두 완료했다.
저부하 간격 4에서 NIXL Byte는 31.709 GB에서 21.630 GB로 줄었다.
TBT p99는 12.501 ms에서 14.509 ms로 늘었다.
이 조건에서 통신량 감소가 Decode 꼬리 개선으로 이어지지 않았다.

## 2026-12-05 20:37 KST

M1 2GPU의 QPS 2.5·간격 1 두 번째 독립 시작을 수집했다.
Final p95는 Agg 35.923초, PD/V 26.022초, P/DV 68.416초, PV/D 28.198초다.
30초 검증 완료는 각각 116/128, 127/128, 23/128, 127/128이다.
측정 중 JIT 경고는 없었다.
첫 시작과 같은 Final p95 순위다.
세 번째 시작은 GPU 집합을 바꿔 진행할 예정이다.

## 2026-12-05 20:49 KST

M1 3GPU 강화 Warm-up의 처음 18개 Arm을 모두 완료했다.
QPS 2.5·간격 1에서 Full PDV는 Final p95 22.432초, TBT p99 20.305 ms다.
같은 조건의 Agg와 Hybrid Final p95는 26.316초 및 19.852초다.
이 조건의 가장 낮은 Final p95는 Hybrid다.
그보다 Full PDV의 Decode 통과율은 더 높았다.
어느 배치도 간격 1의 기존 Decode 95%를 충족하지 못했다.
QPS 4·간격 1에서는 Full PDV가 Agg보다 느렸다.

4GPU 34B Verifier 비교를 시작했다.
GPU 0–1의 M3 세 번째 반복과 GPU 2–3의 M4 Held-out 대조가 함께 실행된다.
관측값은 독립 반복 전까지 해당 시작에 한정한다.

## 2026-12-05 21:02 KST

M5 4GPU에서 같은 G 및 V 상주 모델을 유지한 대조를 완료했다.
QPS 4에서 활성 V 하나 및 둘의 Final p95는 55.012초 및 32.533초다.
V Native Sequence 평균 Queue는 3,023.469 ms 및 499.555 ms다.
두 Arm은 64/64건을 완료했다.
후보 점수화는 각각 1,984회다.
측정 중 JIT 경고와 Native Preemption은 없었다.
이는 고부하 N64의 한 시작이다.
QPS 2.5의 활성 V 둘 Arm은 JIT 경고가 있어 동일 판정에 넣지 않는다.
새 128문제 및 두 독립 시작을 예약했다.

## 2026-12-05 21:10 KST

M4 Held-out 32문제의 두 정책과 세 배치를 완료했다.
같은 QPS의 Beam에서 PD/V와 PV/D의 Final p95는 127.887초와 134.298초다.
PV/D가 빨랐던 16문제 Screening의 순서는 재현되지 않았다.
120초 검증 완료는 각각 26/32 및 28/32다.
이 기준의 정답 Verified Goodput은 둘 다 0.0707답/s다.

4GPU M5 QPS 4에서 세 G·한 V의 Final p95는 52.665초다.
두 G·두 V는 32.533초다.
완료는 각각 63/64 및 64/64다.
동일한 모델 상주 수를 유지한 V Routing 대조와 별도다.

## 2026-12-05 21:32 KST

M1 2GPU QPS 2.5·간격 1의 세 번째 128요청 시작을 완료했다.
세 시작 모두 Warm 확인과 완료를 충족했다.
Final p95 대 Agg의 중앙 비율은 PD/V 0.7244 [95% CI 0.7166, 0.7889]다.
PV/D는 0.7850 [0.7676, 0.8156]이다.
세 시작 모두 PD/V의 Final p95가 가장 짧았다.
30초 정답 Verified Goodput 개선과 기존 Interactive Decode 기준 충족은 입증하지 못했다.
Viewer에는 두 구조를 Agg 대비 유리한 예시로 넣는다.
P/DV Favorable은 없음으로 표시한다.

M1 3GPU GPM 간격 1 Capture는 TTFT p95 Observer 차이 +10.05%로 부적격이다.
그 Capture의 Clean Drift는 −0.52%였다.
동일 5% Gate의 느린 Sampling 128건 대조를 예약했다.
기존 6/8GPU 검증보다 뒤에 실행한다.

## 2026-12-05 21:47 KST

같은 상주의 M1 V Routing 두 번째 128요청 반복을 완료했다.
QPS 2.5·간격 1에서 P+V, D+V 및 전용 V의 Final p95는 26.941, 68.350, 24.115초다.
D 평균 Queue는 각각 53.837, 1,439.864, 101.657 ms/Sequence다.
세 Arm은 모두 128/128건을 완료했다.
각각 7,022회 점수화했다.
같은 방향의 D+V 간섭 및 전용 V의 최종 지연 우위를 다시 관측했다.

같은 시작의 Fixed Replay 여섯 Arm은 모두 32/32건을 완료했다.
간선을 제거해도 Final p95의 최저 위치는 전용 V였다.
TBT의 최저 위치 변화는 이전 독립 시작과 반대 방향이다.
가까운 쌍에는 0.02 ms 미만 차이가 있다.
안정적인 Feedback 전용 배치 Crossover는 아직 확인하지 않았다.

## 2026-12-05 22:05 KST

M5의 두 번째 Native TP 비교를 완료했다.
QPS 2.5의 Final p95는 별도 PD/V 30.229초, 같은 장치의 G TP2·V TP2 62.926초, P/D와 V TP2 50.761초다.
같은 장치의 G TP2·V TP2는 TBT p99 369.695 ms였다.
각 Arm은 32건을 완료하고 992개 후보를 점수화했다.
이 결과는 검사한 공유 배치에 한정한다.

GPU 2–3을 비워 두지 않도록 대기 중이던 M3 네 번째 Scope를 예약 전에 중지했다.
이 Scope에서는 GPU 사용과 측정이 없었다.
같은 고정 튜닝의 세 번째 강화 Warm-up 비교를 `verify_m3_r5_tuned_2`로 먼저 실행한다.
현재 GPU 0–1은 M3 Width 2/4 대조를 처리한다.

## 2026-12-05 22:14 KST

M1 3GPU 강화 Warm-up의 두 번째 시작을 완료했다.
QPS 2.5·간격 1의 Agg, Full PDV 및 Hybrid p95는 26.384, 24.783, 19.742초다.
같은 조건에서 세 Arm 모두 측정 중 JIT 경고가 없었다.
QPS 4·간격 1에서 Full PDV가 Agg보다 느린 방향도 반복됐다.
간격 4의 Legacy Decode 통과율은 시작에 따라 다른 배치가 높았다.

M3 2GPU에서 Width 2 및 4의 같은 64문제·QPS 2.5 대조를 완료했다.
P/DV는 42.047초 및 61.470초였다.
PD/V는 29.843초 및 38.212초였다.
Width 증가로 TTA는 늘었으나 최저 p95 배치는 PD/V 그대로였다.

M1 512요청 부하, M1 V Routing 물리 위치 교차 및 M3 강화 Warm-up 독립 시작을 병렬 실행한다.

## 2026-12-05 22:27 KST

M1 BoN4와 Semantic Beam의 동일 GPU 쌍 확인을 예약했다.
Agg DP2와 PD/V를 GPU 6–7에서 실행한다.
두 배치와 세 검색 정책의 128문제, Seed 및 QPS 2.5를 맞춘다.
Warm-up은 분리 문제 32개다.
이전 N64 대조의 정책 간 물리 GPU 차이를 제거한다.
검증 간격 변경의 계산량 차이는 제거하지 않는다.

Viewer의 30/60/120초 Deadline 선택을 실제 Trace로 검증했다.
오프라인 브라우저의 세 View, Zoom 및 요청 선택이 동작했다.
외부 HTTP 요청과 JavaScript 오류는 없었다.

측정 전 6/8GPU의 모든 Arm에 같은 32문제, 한 Wave Warm-up을 적용했다.
128개 Held-out 문제와 겹치지 않는 Calibration 문제다.
이전 16문제 설정에서는 아직 실행하지 않았다.
M1의 4GPU도 같은 모델과 검색 정책으로 예약했다.
QPS 2.5 및 5에서 Agg, 두 Hybrid, 두 Full 비율을 대조한다.
QPS 5에는 두 G와 두 V를 그대로 상주시킨 활성 V 1/2 대조를 넣었다.
M5의 큰 V에서 관측한 병목을 7B Scoring V에도 적용할 수 있는지 확인한다.

## 2026-12-05 22:34 KST

M1의 세 번째 고정 상주 V Routing을 완료했다.
P와 전용 V의 물리 위치를 교차했다.
간격 1의 Final p95는 P+V 33.145초, D+V 75.659초, 전용 V 29.759초다.
같은 시작의 Fixed Replay에서 Feedback 간선을 제거해도 Final p95의 순위는 바뀌지 않았다.

M3의 세 번째 강화 Warm-up 시작을 완료했다.
8개 Arm에 측정 중 JIT 경고 및 Native Preemption은 없었다.
간격 1에서 PD/V와 P/DV의 Final p95는 42.818초 및 94.125초다.
60초 검증 완료는 128/128건 및 52/128건이다.

GPU 2–3이 비자 대기 중인 M1 정책 Crossover를 같은 설정으로 이 GPU에 재배정했다.
기존 6–7 Scope는 시작하기 전에 중단했다.
실측은 `m1_held_search_crossover_primary`에만 남긴다.

## 2026-12-05 22:53 KST

M1 512요청·QPS 4에서 Agg, Full 및 Hybrid의 Final p95는 46.219, 126.895, 64.139초다.
30초 검증 완료는 각각 396/512, 66/512, 186/512다.
세 배치 모두 그 Deadline의 적격 기준에 미달했다.
Hybrid의 V Queue와 Full의 D Queue가 각각 약 3.34 및 3.55초였다.
4GPU M1 대조에 같은 N512와 QPS를 붙였다.
상주 Model Pool을 유지한 활성 V 1/2 대조와 Agg DP4를 비교한다.

같은 GPU 2–3과 128문제의 Search 대조에서도 BoN과 Beam의 p95 순위가 반대였다.
BoN Agg의 측정 중 JIT 경고는 4건이다.
해당 BoN 셀을 정상 Warm 확인에 넣지 않는다.
같은 2GPU에서 같은 형태의 분리된 64문제 부하를 먼저 실행하는 대조를 시작했다.
예약 전에 이전 대기 Scope를 중지하고 빈 GPU 2–3에 바로 배치했다.

M1 간격 4의 N64 GPM Capture는 TTFT Observer +8.80%와 Clean Drift +8.89%로 부적격이었다.
128요청 및 500 ms Sampling 대조가 대기 중이다.

## 2026-12-05 23:08 KST

같은 512건 Trace의 QPS 4에서 앞의 128건과 마지막 128건을 대조했다.
각 묶음은 같은 128개 고유 문제를 부하로 사용한다.
Agg의 Final p95는 42.477→41.928초였다.
Hybrid는 28.752→67.095초였다.
서로 다른 Search의 효과 없이도 한 Trace 안에서 배치 순위가 바뀌었다.
이를 독립 반복으로 세지 않는다.

BoN Agg의 Shape 준비 대조를 완료했다.
분리된 트래픽으로 먼저 준비한 뒤 128문제를 다시 실행했다.
적격 BoN의 Agg와 PD/V p95는 14.735 및 30.009초였다.
같은 GPU 쌍의 매 Step Beam은 38.071 및 30.476초였다.
이 대조는 Search에 따른 순위 교체를 확인한다.
Feedback의 단독 인과 효과로 해석하지 않는다.

M3의 고정 상주 64건 대조도 완료했다.
간격 1의 Final p95는 P+V 37.966초, D+V 62.999초, 전용 V 35.476초였다.
세 Arm은 모두 3,519회 점수화했다.
14B에서도 D+V의 높은 D Queue와 TBT 꼬리를 관측했다.

M1의 Feedback 전달 대조가 GPU 2–3, 6을 먼저 예약했다.
아직 실행되지 않은 세 번째 강화 Warm-up 시작을 GPU 0–1, 7로 이동했다.
모델, Trace, 튜닝 및 평가 조건은 유지한다.
새 예약 영수증은 `verify_m1_r4_tuned_3_gpu017`이고 결과 Suite는 `verify_m1_r4_tuned_3`이다.
M2의 같은 QPS의 Native 비교는 GPU 4–5에서 실행 중이다.

## 2026-12-05 23:25 KST

세 번째 강화 Warm-up 3GPU 시작을 완료했다.
QPS 2.5·간격 1의 Agg, Full, Hybrid p95는 25.412, 25.977, 19.652초다.
네트워크나 Worker 실패는 없었고 측정 중 JIT 경고도 없었다.
세 시작의 Hybrid 대 Agg 최종 p95 비율은 0.7544 [95% CI 0.7483, 0.7734]다.
30초 정답 Verified Goodput 비율은 1.0630 [1.0075, 1.0666]이다.
간격 4의 R4에서 Full 및 Hybrid는 Legacy Decode를 통과했다.
그러나 두 Arm의 Agg 대비 정답 차이가 −5%p 보류선을 넘었다.

첫 Feedback Score 전달 대조에서 0/125/245 ms의 Live D Queue는 199.038/160.153/134.951 ms였다.
동일 Shape Fixed Replay의 TBT p99는 19.992/17.154/20.065 ms였다.
해당 Fixed Replay에서 지연 245 ms의 최종 p95는 악화됐다.
Live 순서를 반대로 하고 고정 작업 부하를 높이는 확인을 진행한다.

긴 512요청의 Agg 대 Hybrid 재현을 두 번 예약했다.
6GPU 대조와 34B V 고정 상주 확인이 끝나면 두 GPU 집합에서 실행한다.
같은 문제를 여러 번 실행해도 독립 품질 표본을 늘리지 않는다.

## 2026-12-05 23:40 KST

Feedback 전달 순서를 교차한 Live 대조도 완료했다.
125 ms의 전달 지연에서 첫 시작과 두 번째 시작의 D Queue가 모두 줄었다.
두 시작에서 Final p95 감소는 각각 3.79% 및 0.46%였다.
고정 64건·QPS 4 Replay에서는 125 ms 지연이 D Queue를 늘렸다.
검증 결과의 타이밍은 실행 상태에 영향을 주지만, 이를 범용 속도 향상으로 판정하지 않는다.

GPU 0–3 및 6–7에서 6GPU 비교를 실행 중이다.
GPU 4–5의 M2 비교가 진행 중이다.
Agg DP6의 QPS 5·간격 1은 측정 중 JIT 경고 4건을 기록했다.
해당 셀을 정상 Warm 성능 판정에서 제외한다.
8GPU의 모든 배치에는 Held-out과 분리한 고부하 64문제 Shape 준비를 추가했다.
8GPU의 실행 전 Preflight는 16개 Cohort의 분리를 확인했다.

## 2026-12-05 23:59 KST

6GPU 첫 실행의 2P/2D/2V는 Loopback 포트 충돌로 시작하지 못했다.
Agg DP6의 고부하 Shape 준비와 이 Arm의 시작을 같은 GPU 집합에서 다시 실행한다.
8GPU 및 대기 중인 신규 4GPU·N512 실험은 서로 다른 낮은 포트 범위를 명시한다.
이미 실행 중인 Native Worker 설정은 바꾸지 않는다.

M5의 두 128문제 고정 상주 확인을 완료했다.
활성 V 하나에서 둘로 바꾼 Final p95는 95.407→49.159초 및 91.752→43.821초다.
60초 검증 완료는 각각 30/128→128/128 및 34/128→128/128이다.
두 번째 시작은 실행 순서와 단일 V 물리 장치를 교차했다.
기존 Interactive Decode 기준은 통과하지 못했다.
6GPU 재시작과 M2 비교가 실행 중이다.

## 2026-12-06 00:36 KST

6GPU Port 복구와 Agg의 별도 Shape 준비를 완료했다.
QPS 5·간격 1의 Agg p95는 정상 Warm 시작에서 24.665초다.
Hybrid는 18.801초였다.
간격 4에서 Full 2P/2D/2V의 기존 Decode는 128/128건이 통과했다.
같은 Trace의 Agg, Hybrid, Full 1P/3D/2V는 각각 73, 121, 96/128건이 통과했다.
Agg, Hybrid 및 2P/2D/2V의 독립 확인을 두 번 더 실행한다.
첫 추가 확인은 끝났고 두 번째가 진행 중이다.

QPS 4의 N512 Agg 및 Hybrid의 두 추가 시작을 완료했다.
세 시작 모두 첫 128건에서는 Hybrid가 빨랐다.
마지막 128건에서는 모두 Agg가 빨랐다.
전체 Trace의 Hybrid 대 Agg p95 비율은 1.3877 [95% CI 1.2749, 1.4276]이다.
30초 정답 Verified Goodput 비율은 0.3710 [0.2312, 0.4978]이다.
같은 부하에서 적격 30초 배치는 없었다.

M2의 Agg DP2가 마지막 대조를 실행 중이다.
두 Scope가 끝나면 H100 8GPU 배치를 실행한다.
그 뒤 M5의 동일 2V Full Arm, M1의 4GPU 활성 V 제어 및 마지막 GPM 계측을 처리한다.

## 2026-12-06 01:20 KST

6GPU의 Full 2P/2D/2V가 QPS 5·간격 4의 세 시작 모두 128/128건의 Decode SLO를 충족했다.
정답 수는 각 시작에서 Agg 및 Full이 95, 91, 94/128로 같았다.
Full이 Hybrid보다 Final p95를 일관되게 줄인 것은 아니다.
이 조건에서는 절대 SLO를 적용할 때 Full이 적격이다.

M2 네 배치 및 세 정책을 완료했다.
QPS 0.18, Beam 간격 2 또는 4에 120초 적격 배치는 없었다.
BoN2의 PD/V와 PV/D는 각각 32/32건을 120초 안에 검증했다.
두 Beam의 높은 V 노출 시간은 짧은 BoN과 다른 실행 조건을 보여 준다.

8GPU의 네 배치 및 각 배치의 128문제 측정 셀 세 개를 완료했다.
QPS 5·간격 4의 Hybrid 및 Full 1P/5D/2V는 각각 124/128 및 127/128건의 기존 Decode를 통과했다.
같은 조건에서 Agg는 96/128건, 2P/4D/2V는 119/128건이었다.
간격 1·QPS 5의 Agg DP8에서는 측정 중 JIT 경고가 16건 있었다.
측정 시작 전의 별도 64문제 준비에도 그 셀은 적격 Warm 검증에 실패했다.

M5의 고정 V 수 Full 실행과 M1 500 ms GPM 대조를 시작했다.
다음은 M1의 4GPU 고정 상주 V 제어다.

## 2026-12-06 02:03 KST

GPU 실험을 종료했다.
마지막 4GPU Suite의 14개 Arm을 모두 수집했다.
N512·QPS 4의 같은 상주에서 활성 V 하나와 둘의 Final p95는 62.274 및 20.937초였다.
같은 예산의 Agg DP4는 33.160초였다.
30초 검증 완료는 활성 V 하나 192/512, 둘 512/512, Agg DP4 457/512건이었다.
한 시작의 부하 대조다.

마지막 500 ms GPM 대조는 Observer Gate를 통과하지 못했다.
Host 및 NVLink 샘플러의 마지막 표본은 01:25:14 KST다.
그 뒤의 4GPU 측정은 Native Counter와 임대 자료만 사용한다.
GPU 예약량은 77.19 GPU-hours다.
승인 Burner를 복원했다.
GPU 0–7 모두에서 새 토큰 생성을 확인했다.
