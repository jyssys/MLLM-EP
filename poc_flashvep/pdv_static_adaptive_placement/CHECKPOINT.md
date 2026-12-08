# Method III 실행 체크포인트

## 2026-12-08 15:31 KST

원래 Checkout의 HEAD 및 Index를 바꾸지 않았다.
Method II의 `7052ae3ae9bf506f556a409783f8256c1766e8b9`에서 별도 Worktree를 만들었다.
H100 80GB 8대와 Native vLLM 0.32.0+cu129의 이전 환경을 확인했다.
실험 할당 마감은 2026-12-09 11:10:49 KST다.

기존 지문은 6,781개다.
공식 MATH Test의 잔여 문제 21개로는 독립 분할을 만들 수 없었다.
같은 Revision의 공개 Train에서 배치 평가용 분할을 만들었다.
Omni-MATH는 지문 제외 뒤 정수 정답 388개가 남았다.
이 중 Warm/Profile/개발/Final/확인에 48/72/48/144/64개를 배정했다.
MATH와 AIME의 Final은 각각 고유 문제 256개 및 192개다.
기존 문제와 새 분할의 정규화 지문 교집합은 0개다.

GPU 0–1은 M1 도착률, 2–3은 M3 도착률, 4–5는 M1 Search 조건을 측정한다.
GPU 6–7은 ThinkPRM-1.5B 개발 실행이다.
2GPU 조건마다 세 배치를 모두 등록했다.
도착률 개발에는 Agg의 두 Routing도 포함했다.
현 시점에 네 Scope 모두 물리 장치를 확보했다.

GPU 4–6 및 0–2에 각각 M1/M3의 3GPU 여섯 배치를 등록했다.
아직 앞 선 2GPU Scope가 끝나기를 기다린다.
GPU 3과 7에는 ThinkPRM-14B 및 AIME의 별도 개발을 순서대로 등록했다.
두 장치의 NUMA는 다르다. 이 Scope 안에서 다른 배치도 같은 장치를 유지한다.

첫 완료 M1 Agg 2GPU, QPS 2.50, N64 Arm에서 Native D/PD 생성 카운터와 기록된 Branch 합은 각각 114,381 Token으로 일치했다.
이는 수집 경로 확인이다. 이 Arm 하나로 배치 우위를 판정하지 않는다.
GPU 없이 여섯 프로토콜 검사를 통과했다.
Lease 수집기와 승인 Burner 복구 감시를 시작했다.

원본 루트는 `/home/esjung/external/pdv-static-adaptive-20261208`이다.
실행 중인 GPU Scope의 명령과 로그는 `jobs/` 아래에 있다.
완료 Lease는 `leases/`에 있다.
다음 작업은 개발 QPS와 Agg Routing을 확정하는 일이다.
그 뒤 대표 Profile과 새로운 문제의 Final을 잠근다.

## 2026-12-08 15:44 KST

이전 Grammar/PDV의 두 Held Manifest와 공개 원본을 보수적으로 교집합 검사에 추가했다.
이전의 고유 문제 지문은 검증 뒤 6,853개다.
현재 15개 분할의 고유 문제는 총 1,672개다.
이전 자료 및 다른 분할과 겹친 정규화 지문은 없었다.
반복 Load Manifest의 모든 문제도 자기 분할에 속했다.
Final 선택 잠금은 `workloads/split_audit.json`의 지문을 요구한다.

M5 ThinkPRM-1.5B의 첫 2GPU 개발은 QPS 0.32와 Beam2 간격 4, N32다.
세 배치 모두 Warm/JIT 관문과 32/32 유효 검증을 통과했다.
Agg, PD/V, PV/D의 Final p95는 각각 65.214초, 39.220초, 44.371초였다.
세 배치의 공동 I 통과는 각각 5/32, 30/32, 31/32였다.
PV/D는 이 작은 화면에서 내부 전달 Tail에 유리했다.
PD/V의 Final p95가 가장 낮았다.
이는 한 N32 개발 화면이다. 독립 품질 비열등성을 입증하지 않는다.

같은 GPU 6–7에서 분리한 Profile 문제로 M5의 세 배치를 시험하기 시작했다.
검증 Critique 상한과 Search Budget은 변경하지 않았다.
관측 상한은 N128이다.
이 Profile과 다른 Final 문제에서 선택을 검증할 예정이다.
M5 3GPU의 두 Ratio 부하와 M1의 동일 QPS 3GPU Search 대조도 등록했다.

과거 2/3GPU 장기 추적 세 개에 현재 중지 규칙을 시점별로 대조했다.
세 투영은 모두 N256 상한까지 진행했다.
그 중 하나에는 작은 V Queue와 큰 D 정체가 있었다.
이 결과는 과거 Trace를 사용한 Offline 점검이다. 새 Native Profile 비용이 아니다.
CSV 수집기는 새 M5의 세 실측 행을 오류 없이 기록했다.

## 2026-12-08 16:07 KST

첫 세 개발 Scope에서 30개 Native Arm의 CSV를 만들었다.
세 Scope의 수집 실패는 0개다.
M1의 2GPU 개발 결과는 [2GPU 대조](../reports/pdv_static_two_gpu_architecture_summary.md)에 기록했다.
Beam4, QPS 1.95에서 검증 간격 4의 PV/D는 내부 공동 I를 64/64개 충족했다.
같은 도착률의 Beam8 N128에서는 PD/V가 122/128개를 30초 안에 검증했다. PV/D는 42/128개였다.
두 조건에서 서로 다른 G/V 작업량을 기록했다.

R 및 I의 중간 부하 Core, 고부하 TTFT 역전 대조, 검증 간격 4의 대조를 새 Final 전에 등록했다.
M1 QPS 2.50의 2GPU 및 3GPU에서는 Profile과 같은 분할의 고정 N512 대조를 별도로 실행한다.
고정 N512 대조는 사전 선택을 변경하지 않는다.
확정 배치는 분리된 Final에서 세 독립 Native 시작으로 시험한다.
M1의 3GPU Beam8과 M3의 2GPU Omni-MATH 중간 부하도 반복 대상으로 등록했다.
각 Scope 안에서는 같은 GPU 집합을 유지한다.
이 시점에 새 Final은 아직 시작하지 않았다.

## 2026-12-08 16:19 KST

M1 2GPU Core의 R 선택을 PD/V로 고정했다.
Profile은 776.374초와 1,552.749 GPU-s를 사용했다.
현재 코드로 Profile을 재계산했다. 잠금에 기록한 모든 후보와 선택이 일치했다.
M5의 N128 Profile도 PD/V를 R로 고정했다. I는 보류했다.
M5 Final의 첫 예약 대기를 시작 전에 취소했다.
등록한 CPU 범위가 Profile보다 넓었다.
CPU 범위 144–187과 Seed 814101을 유지한 새 Scope를 등록했다.
취소한 Scope에서는 GPU 예약과 Serving 실행이 없었다.
물리 GPU 4–6에서 M1의 3GPU Native 대조가 시작됐다.

## 2026-12-08 17:30 KST

M1 3GPU의 여섯 배치와 Agg Affinity의 개발 Arm 28개를 수집했다.
모든 Arm이 Warm/JIT 자격을 얻었다.
Beam4 QPS 3.75의 2PV/1D와 1PV/2D에서 Final p95는 24.119초 및 37.437초였다.
30초 마감 검증은 128/128 및 75/128이었다.
공동 I는 46/128 및 86/128이었다.
낮은 QPS 1.45에서는 두 비율의 Final 순서가 반대였다.
같은 GPU의 새 고부하 N512 독립 시작 세 번과 저부하 보조 확인을 등록했다.
아직 독립 Final은 시작하지 않았다.

M2 ThinkPRM-14B의 개발 Arm 세 개는 Warm/JIT 자격을 통과했다.
이 조건의 180초 마감 검증은 Agg 28/32, PD/V 30/32, PV/D 28/32였다.
새 Profile 및 별도 N128 확인을 AIME 개발 뒤에 등록했다.
M1 3GPU의 같은 QPS Search 대조와 M3 3GPU 개발은 실행 중이다.
M1 2GPU의 추가 저부하는 고정 N512 비교로 Profile 비용을 확인한다.

## 2026-12-09 00:27 KST

기존 Result와 선택 잠금을 유지했다.
M1 Beam4/K4의 I 선택은 첫 Profile 128건을 모두 통과했다.
같은 실행의 다음 128건은 106건만 통과했다.
후기 위반 22건은 모두 내부 TBT였다.
기존 Final의 세 시작 모두 이 선택의 공동 I가 95%에 못 미쳤다.

별도의 I 확인 규칙을 원래 Calibration에서 고정했다.
R 선택은 PV/D로 유지했다. I는 보류했다.
새 MATH 확인 분할에는 고유 문제 192개가 있다.
GPU 0–1의 세 독립 확인은 시작마다 256건과 기존 세 배치를 사용한다.
원래 I와 새 I를 같은 확인 결과에 비교한다.
새 잠금의 경로는 `design/m1_g4_2g_q195_iguard.decision.json`이다.
확인 뒤 같은 GPU에서 M1 QPS 3.05의 고정 N512 비용 대조를 등록했다.

ThinkPRM-14B의 PD/V 비율은 별도 개발 실행에서 확인한다.
GPU 2, 4, 5에서 2PD/1V와 1PD/2V를 비교한다.
등록 조건은 Beam2/K4, QPS 0.20 및 N64다.
검색 설정 및 Worker당 Runtime 설정은 같다.
다른 한 자리의 전체 배치 선택 결과로 이 대조를 보고하지 않는다.

Omni-MATH QPS 1.10의 3GPU Final에서 두 독립 시작을 수집했다.
두 시작에서 1PV/2D는 2PV/1D보다 Final p95가 짧았다.
남은 세 번째 시작의 예약 대기는 기존대로 유지한다.

0시 26분까지 닫힌 연구 예약은 63.781 GPU-hours였다.
진행 중인 예약과 승인 Burner는 이 값에 들어 있지 않다.

## 2026-12-09 03:33 KST

Interactive 확인 규칙을 별도의 MATH N256 시작 세 번에서 시험했다.
세 시작 모두 적격 배치가 없었다. 기존 선택은 부적격이었다. 새 확인은 보류했다.
M3 Omni-MATH QPS 1.10에서 1PV/2D의 Final p95는 2PV/1D보다 30.27% 낮았다.
세 시작의 묶은 품질 관문을 통과했다. 같은 조건의 사전 전체 선택은 품질 관문을 통과하지 못했다.
QPS 3.75의 M1 3GPU N512 시작 세 번에서는 사전 선택의 후기 V Queue가 늘었다.
R 적격을 얻은 배치는 없었다.
M2의 MATH 확인 N128에서는 1PD/2V가 Final p95를 40.76% 줄였다.
그러나 M2의 품질 비열등성은 확인하지 못했다.

AIME Final 첫 시작에서 Agg가 서버에 진입하지 못했다.
Agg가 검사하는 포트 24600은 동시에 실행한 M2가 사용했다.
기존 시작 및 실패 영수증은 보존했다.
포트 블록 31000으로 옮긴 별도 시작에서 Agg가 준비됐고 Native Arm을 완료했다.
회복 시작의 이름은 `m1_aime2g_k4_q12_recovery_s1`이다.
기존에 대기하던 두 번째 시작도 같은 분리한 포트 블록을 사용한다.
다른 Native 실행이나 선택 잠금은 변경하지 않았다.

GPU 4–6에서는 M1의 3GPU 낮은 부하와 검증 간격 실험을 이어간다.
GPU 3·7의 AIME가 끝난 뒤 M3 높은 부하와 M5 3GPU가 대기 중이다.
완료 전에는 원격 Branch를 갱신하지 않았다.
