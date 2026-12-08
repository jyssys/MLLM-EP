# 연구 체크포인트

## 2026-12-07 16:00 KST

이전 원격 SHA에서 새 Worktree를 만들었다.
원래 Checkout의 HEAD 및 Index SHA-256은 바뀌지 않았다.
Notion 실험 아카이브와 이전 두 캠페인을 읽었다.
이전 Core의 AIME 2026에서 후보 1.21%, 생성 길이 과소예측 48.56%, V 입력 과소예측 41.01%를 확인했다.
동일 Replay 13개 시작에서 이전의 두 선택기가 같은 Regret을 기록한 것도 확인했다.
기존 57개 Manifest 또는 원본 목록에서 서로 다른 문제 지문 2,678개를 제외했다.
MATH-test와 Omni-MATH의 새 보정, 개발, Scout, Profile, Final 및 확인 집합을 분리했다.
Final 문제로 실행하지 않았다.

GPU 0–1은 M1, 2–3은 M3, 4–5는 M2, 6–7은 M4의 Native 보정을 시작했다.
모든 예약에서 승인된 Burner만 반환했다.
이전 Scoring 및 ThinkPRM Worker 설정을 사용했다.
동일한 승인 Burner 경로를 예약 종료 뒤 복원한다.
원본 및 환경 Receipt의 위치는 `/home/esjung/external/pdv-uncertainty-aware-20261207`이다.

## 2026-12-07 16:33 KST

이전 Native Trace 639개의 SHA-256과 작업량을 일치시켰다.
Oracle은 수요와 장기 적격을 분리한다.
Core Level 2에서 O2의 p95 Regret은 19.58%에서 6.97%로 줄었다.
O2는 A1의 p95를 개선하지 못했다.
이 수치는 `OFFLINE_ORACLE`이다.

M1–M5에서 신규 Native 보정 14개 Arm을 수집했다.
M2 BoN의 한 Arm은 측정 중 JIT로 부적격이다.
M3의 Beam4 간격 1에서 두 문제군의 V 후보 평균은 약 55였다.
생성 평균은 1,580.875 → 3,053.719 Tokens/request였다.
V 입력 평균은 10,359.844 → 18,803.250 Tokens/request였다.

M1의 2GPU QPS 3.05 개발 Trace에서 N512 Agg와 PD/V가 완료됐다.
Final p95는 42.737 s와 24.830 s였다.
고정 Hybrid도 PD/V를 선택할 수 있으므로 새 선택기 이득은 아니다.
같은 실행의 관측과 Drain 후 재실행을 구분하는 코드를 검증했다.
첫 Observer의 p95 차이는 5%를 초과했다.
같은 Client 경로에서 관측만 끄는 독립 대조를 등록했다.

별도 비용 한도를 가진 두 신규 2GPU 비교를 등록했다.
하한 계산, 일반 다단계, 연속 관측, V 대기 위험과 경험 기반 기준선을 실제 Native 실행으로 비교한다.
3GPU 혼합 부하 및 4GPU 장기 부하도 등록했다.
Final 및 확인용 문제에서 실행을 시작하지 않았다.

## 2026-12-07 20:57 KST

우선 Motivation을 마쳤다. [Motivation 첫 원격 결과](https://github.com/jyssys/MLLM-EP/blob/9ead16a34d6ebd20db9c16b8f2493da74aef8c1f/poc_flashvep/reports/pdv_realistic_intermediate_verification_workload_final_summary.md)를 확인했다.
Source 및 기존 Forecast의 지문을 검증했다. 미예약 작업 17개를 새 ID로 재등록했다. 원래 완료한 B6 Profile과 Study 분할을 그대로 사용한다.

새 Study는 `design/core2a_after_motivation1.study.json` 및 `design/core2b_after_motivation1.study.json`이다.
실제 복귀 Receipt는 `/home/esjung/external/pdv-intermediate-verification-20261207/review/method_handoff_actual.json`이다.
Motivation에서 관측한 Host 및 물리 비중은 새로운 Method의 배치 성능으로 세지 않는다.
같은 Motivation의 작은 V Queue는 D 병목을 가릴 수 있었다. 이 반례는 개발 대조에만 사용한다. 원래 Method Final 분할에는 포함하지 않는다.

## 2026-12-07 21:24 KST

M1/M3의 두 Core 비교에 같은 Profile 한도의 전체 사용자 Queue 및 A1 수요 대조를 추가했다.
3GPU 및 4GPU 비교는 분리한 Profile 문제로 등록했다.
Final 문제는 아직 실행하지 않았다.
기존 Long Trace 184개의 재구성에서 전체 Queue와 V 추가 규칙의 종료 판단이 같았다.
이는 Native 최종 비교의 결과가 아니다.

M3의 독립 Cold 완전 Scout는 32/32개의 유효 관측을 얻었다.
실제 GPU 예약은 683.568 GPU-s다.
같은 1,860 GPU-s Profile 한도에서 이 비용을 차감한 비교를 등록했다.
이전 공유 Suite의 Cold-equivalent 비용 643.200 GPU-s와 혼동하지 않는다.

같은 Client에서 수행한 M1 Clean/Profile/Clean의 Final p95는 19.297/18.202/18.485초다.
세 Arm 모두 128/128 검증 완료 및 측정 JIT 없음이다.
이 검사는 Host Prefix 관측을 위한 것이다.
통합 P/D/V 물리 수요를 제공하지 않는다.

M1 Core의 한 Halving N128 재시작에서 D RPC가 밀리고 13개 전송 오류가 발생했다.
별도 N64 Probe에서 64/64가 30초 이내 완료된 결과와 구분한다.
이 N128 재시작 비용과 실패를 제외하지 않았다.
더 긴 동일 실행의 내생 지연이나 GPU Kernel 간섭으로 단정하지 않는다.

## 2026-12-07 21:53 KST

4GPU 개발 N1,024 및 3GPU 혼합 개발 N512의 Native Scope가 끝났다.
4GPU 3PD/1V의 마감이 지난 요청은 N256에서 116/117개, N512에서 202/373개, N1,024에서 203/884개가 30초 안에 끝났다.
같은 실행의 미완료 V RPC는 75, 168, 345개였다.
N256의 이전 일반 조기 승인 규칙만 재적용하면 이 배치는 통과한다.
전체 Queue 규칙과 V 추가 규칙은 모두 연장한다.
이 분석은 양쪽 규칙을 같은 비용으로 실행한 결과가 아니다.

3GPU 혼합 개발에서는 2PD/1V와 Agg의 Final p95가 19.879초 및 26.419초였다.
30초 안에 각각 512/512 및 501/512개가 완료했다.
두 배치의 지속 가능성은 CAPACITY_UNCERTAIN이다.

독립 관측으로서 Method base cohort 12개와 Motivation Manifest 32개를 정규화 지문으로 비교했다.
교집합은 없었다.
Source는 `review/post_motivation_split_audit.json`이다.
Final 실행 전 Seal에 해당 SHA-256을 저장한다.
독립 Method Final은 아직 실행하지 않았다.

GPU 0–1의 M3 간격 4, 2–3의 M3 Core, 4–5의 M2 Generative V, 6–7의 M1 Core Profile이 실행 중이다.
대형 M5 TP 개발과 3/4GPU Core 및 3GPU 혼합 Profile은 선행 Scope 완료를 기다린다.
6/8GPU는 비교 예산과 후보를 등록했으나 아직 실행하지 않았다.
원래 Checkout HEAD와 Index SHA-256이 그대로임을 확인했다.

## 2026-12-07 22:27 KST

M1 Core의 Fixed Long은 PD/V 한 배치를 N512로 측정했다.
512/512개가 30초 내 완료했다.
사용량 653.62 GPU-s에서 기존 일반 관측 및 V 관측과 같은 배치를 골랐다.
따라서 경험적 첫 후보를 안전할 때 더 빨리 채택하는 정책을 추가했다.
일반 및 V 관측의 두 대조에 같은 조기 채택 규칙을 적용한다.
두 정책은 M1/M3 2GPU와 M1 4GPU에서 별도 Scope로 등록했다.
아직 선택 확인 또는 Final을 시작하지 않았다.

M2 개발 N64에서 PD/V의 Final p95는 58.473초였고 Agg의 p95는 110.100초였다.
정확도 차이는 +1.56%p [−4.69, +7.81]%p였다.
품질 비열등성 및 지속 부하의 판정은 보류한다.
두 배치의 같은 QPS N512 Native Scope가 GPU 4–5에서 진행 중이다.

M4의 이전 0.52 메모리 설정에서 Agg의 V startup 검사가 실패했다.
Free 40.73 GiB와 요구 41.18 GiB를 서버 로그에 확인했다.
PD/V는 64/64 검증을 완료했다.
이전 확인된 0.47 메모리 설정과 Native TP1 Launcher로 두 배치의 대조를 다시 예약했다.
잘못된 Launcher의 대기는 GPU 예약 전 정확한 Guard만 취소했다.

예정 Final Family는 Core2a, Core2b, M3 간격 4, Core3a, Core4a, 3GPU Mixed, 6GPU 및 8GPU다.
Core2a·Core2b·Core4a의 새로운 Incumbent 비교를 해당 Family의 Supplement로 포함한다.
각 Family의 비교 Profile이 끝나면 독립 문제, 코드와 선택을 잠근 뒤 Native 실행을 시작한다.

## 2026-12-07 22:56 KST

M1 Core2a와 M3 간격 4의 Final 선택 및 실행 설정을 잠갔다.
M1의 N512 세 시작은 GPU 6–7에 별도 Scope로 등록했다.
M3 간격 4의 N512 Scope는 GPU 0–1에서 시작했다.
잠금 뒤에 들어온 Scope의 결과는 아직 판정하지 않았다.

M1 Incumbent 일반 및 V 위험 관측은 모두 PD/V 한 배치를 N128까지 검증했다.
실제 예약 비용은 각각 372.724 및 366.639 GPU-s였다.
같은 선택의 Fixed Long은 661.853 GPU-s를 사용했다.
고정 Hybrid도 PD/V를 골랐다.
별도 V 위험 신호의 이득은 아직 입증하지 못했다.

M4의 새 0.47 대조에서 두 배치의 Native 서버가 시작됐다.
Measured Client는 24개보다 작은 Open-loop Warm-up을 거부했다.
이 시작은 성능 측정이 아니다.
실패 예약을 포함했다.
같은 GPU 0–1, 같은 64개 측정 문제 및 도착선을 유지한다.
Warm-up만 32개로 고친 대조를 M3 간격 4 뒤에 등록했다.
6/8GPU 각 세 정책은 등록한 Plan의 Preflight를 통과했다.
이 검사는 실제 Weight 적재나 Native 결과가 아니다.

## 2026-12-07 23:10 KST

4GPU Core의 원래 대기 창은 동시 2GPU 실험이 끝나기 전에 만료될 수 있었다.
물리 GPU를 예약하지 않은 확인된 Guard 9개만 갱신했다.
기존 실험이나 Worker에 신호를 보내지 않았다.
동일한 Profile Plan, Forecast, 문제 분할, 선행 Scope와 GPU 집합을 유지했다.
새 Study는 `core4a_wait2.study.json`과 `core4a_incumbent_wait2.study.json`이다.
갱신 내역은 `review/core4a_wait_renewal_2305.json`에 있다.
이 취소는 GPU를 사용한 실패 실험이 아니다.

잠근 M1 N512 첫 시작의 PD/V는 512개를 모두 검증했다.
473개가 30초 안에 완료됐다. Final p95는 33.671초다.
같은 실행의 중간 세 창에서 V RPC는 6 → 8 → 4 → 7개였다.
전체 미완료 요청은 30 → 44 → 59 → 76개였다.
등록된 안정성 판정은 UNSTABLE_OBSERVED다.
이것은 단일 배치의 첫 시작이다. 같은 가족의 다른 배치와 반복을 아직 판정하지 않았다.

M3 Omni 간격 4 첫 시작의 Agg에서 Startup과 64개 Warm-up은 끝났다.
측정 중 첫 `S=2` Split-row Top-p Kernel의 JIT 경고를 확인했다.
이 Arm은 같은 지표로 수집하되 일반 성능 판정에서 적격으로 사용하지 않는다.
별도 개발 집합에서 Native HTTP Sampler Warm 대조를 등록했다.
Sampler 설정, 역할 및 측정 Search 동작은 그대로다.
제출할 Warm 폭을 바꾼다. 실제 Native Batch 폭은 추정하지 않는다.
기존 잠금이나 실행 코드는 바꾸지 않았다.

## 2026-12-08 00:02 KST

GPU 예약을 얻지 않은 3GPU Core 및 Mixed의 원래 Guard 15개를 갱신했다.
새 Scope의 접미사는 `_wait2`다.
GPU 집합, 측정 Plan과 Forecast를 유지했다.
실행 중인 서버에 신호를 보내지 않았다.
`review/core3a_mixed_wait_renewal_2315.json`에 변경 내역이 있다.
6GPU 및 8GPU의 세 Profile은 해당 Core 결과 뒤의 예약을 기다린다.

M1 Core2a의 두 번째 Native Start에서도 네 배치가 Warm/JIT 관문을 통과했다.
PD/V와 Agg의 p95는 33.620초 및 47.303초였다.
30초 완료는 472/512건 및 406/512건이었다.
PD/V가 유일한 유한 부하 적격이다.
지속 부하 적격은 없다.
세 번째 시작은 GPU 6–7에서 실행 중이다.

M3 Core2b의 세 Final 시작을 선택과 함께 잠갔다.
유료 Scout의 세 후보 계획은 첫 순위 Agg를 시험하지 못했다.
같은 순위 및 예산의 두 후보 개발 대조는 실제 Agg를 시험했다.
이 새 대조는 원래 Final의 선택에 넣지 않았다.
전체 Queue만 쓰는 Incumbent 대조도 별도 개발 Scope다.

M2 N512에서 PD/V는 Agg보다 p95가 51.48% 짧았다.
같은 128개 고유 문제에서 정확도 비열등성을 충족했다.
두 배치는 관측된 장기 창에서 안정적이었다.
M4 N64에서도 같은 메모리 설정의 두 배치를 실행했다.
M4의 지연 차이는 컸지만 품질 비열등성을 확인하지 못했다.
M2의 폭 4 단독 Capacity 추정은 장기 부하 관측보다 낮았다.
이 원인을 분리할 고정 작업 폭 4/8/16 대조를 GPU 3에 등록했다.

M3 간격 4에서는 이전 Agg의 측정 JIT 때문에 선택 자격이 바뀌었다.
새 Sampler Warm 대조의 두 N128 개발 Arm은 모두 자격을 얻었다.
서로 다른 문제의 N512 확인을 GPU 4–5에서 실행 중이다.
이는 Sampler 자격 대조다. 원래 선택기 평가에는 합치지 않는다.
M5의 동일 4GPU TP1/TP2 대조는 GPU 0–3에서 실행 중이다.

## 2026-12-08 00:25 KST

M1 Core2a의 세 잠근 시작과 총 12개 Arm을 수집했다.
모두 Warm/JIT 관문을 통과했다.
고정 PD/V의 p95 개선 중앙값은 28.93%다.
30초 정답 Goodput은 공통 분모에서 11.37% 높았다.
세 시작 모두 유한 코호트 적격은 PD/V뿐이었다.
지속 부하 적격은 없었다.
강한 고정 및 Profile 대조도 같은 PD/V를 골랐다.

M3 간격 4의 추가 확인은 새 문제와 GPU 4–5를 사용했다.
공통 Sampler Warm 뒤 세 배치가 모두 측정 자격 및 60초 기준을 통과했다.
이전 Agg의 측정 중 JIT 결격은 재현되지 않았다.
이 확인을 원래 Profile 비용의 반복으로 사용하지 않는다.
M5의 여섯 실제 Arm도 수집했다.
M5의 3.20 req/s에서는 두 Hybrid의 측정 JIT 때문에 적격 빠른 대조가 남지 않았다.

Hidden Demand 요청을 독립 Ablation으로 추가했다.
기존 Main Final의 잠금, 코드, 문제 및 예약은 변경하지 않았다.
151개 Arm의 N32 회고 비교에서 예상 제출량 차이는 오적격을 28개에서 13개로 줄였다.
이것은 전체 87개 장기 마감 실패 Arm의 분류 결과다.
반복 경로 항목 추가 시 오적격은 18개였다.
기존 Beam8 개발 대조에는 같은 Search의 과거 참조가 없어 새 수요를 추정하지 않았다.

과거 참조가 있는 M1 Beam4의 같은 Profile 계획과 1,470 GPU-s 상한을 사용한다.
일반 준비 상태, 예상 제출량 차이, 반복 경로 추가의 세 실제 Scope를 별도로 등록했다.
기존 B6, Empirical, Halving 및 고정 Hybrid의 선택과 실제 비용을 재사용한다.
새 MATH 확인 분할은 기존 최종 문제와 별개다.
3GPU D/V Capacity 축 대조 뒤 해당 추가 Profile을 실행한다.
현재 관련 대기와 확인 Scope는 독립적으로 등록돼 있다.

## 2026-12-08 00:55 KST

일부 등록 후 수집을 기다리던 Terminal Session이 Exit 143으로 종료됐다.
독립 GPU Scope의 Process는 유지됐다.
진행 중인 실험을 중단하거나 다시 제출하지 않았다.
`analysis.durable_release`로 기다리던 수집기만 복구했다.
이 수집기는 원래 Study, Profile 완료 Receipt 및 선택 잠금을 사용한다.
이미 등록한 Scope는 다시 제출하지 않는다.
살아 있는 기존 수집기를 기다린 뒤 필요한 경우에만 인계한다.
실제 GPU 예약 정책과 최종 시간 제한은 바꾸지 않았다.
복구 Receipt는 `controller_release_resume_0054/spawn.json`이다.

기존 Hold-out 잠금 네 개의 Source 지문 152개를 검사했다.
불일치가 없었다.
원래 Checkout의 HEAD와 Index SHA-256도 그대로다.
GPU Scope가 반환한 빈 장치의 승인 Burner를 다시 올리는 보조 감시를 넣었다.
기존 GPU Lock을 얻고 비어 있음을 확인한 경우에만 동작한다.
실행 중인 Process에 신호를 보내지 않는다.

같은 과거 Arm 151개에서 위험 점수의 변화가 조기 종료를 바꾸는지 확인했다.
일반 사용자 Queue는 잘못된 조기 성공을 7개에서 1개로 줄였다.
예상 제출량 차이를 더해도 그 한 개는 남았다.
이때 실제 장기 통과 Arm 두 개를 더 관측하도록 제안했다.
이는 회고 대조다. Native 선택 및 추가 비용을 측정한 결과가 아니다.

## 2026-12-08 02:23 KST

4GPU Core의 Profile 9개를 모두 닫았다.
Profile에 없던 Final 문제 집합으로 N1,024 독립 시작 세 개를 잠갔다.
첫 시작의 네 배치를 수집했다.
2PD/2V와 Agg의 Final p95는 19.899초와 31.216초였다.
두 배치는 실제 관측한 내부 창에서 안정적이었다.
고정 Hybrid와 경험적 기준선도 2PD/2V를 골랐다.

원래 Halving은 한 번 제외한 N64 후보를 마지막에 다시 받아들였다.
같은 Probe에서 마지막 Rung의 후보만 유지하는 대조를 3/4GPU Final 잠금 전에 기록했다.
4GPU 첫 시작에서는 원래 선택의 Regret 100%가 그 대조에서 0%가 됐다.
이는 새로운 V 관측의 이득이 아니다.

M3 첫 시작의 마지막 P/DV Arm이 부하 제출 뒤 Drain을 계속 처리했다.
뒤의 두 시작의 대기 시간이 먼저 만료될 가능성이 있었다.
둘 다 GPU를 예약하지 않은 상태를 확인했다.
해당 Guard만 같은 잠금, 같은 접수 이름과 같은 순서로 다시 걸었다.
첫 실행은 PID 3313597에서 계속 실행했다.
실제 Native 설정과 문제는 바꾸지 않았다.
기존 취소 Receipt와 Job Log는 `_waitrenew0222` 접미사로 보존했다.
작업 Receipt는 `review/m3_locked_waitrenew0222.json`이다.

비어 있던 GPU 0–1에서 PV/D의 D 한도 64 및 12를 추가 실측했다.
두 배치의 총 검증 후보 수는 요청당 62.992개였다.
64–128 Arrival의 V 제출은 각각 초당 121.905개 및 43.509개였다.
이 비교는 Hidden Demand의 방향을 분리한 개발 대조다.
새 선택기 및 3GPU 분리 대조는 아직 따로 검증 중이다.

## 2026-12-08 03:52 KST

4GPU Core의 세 등록 시작을 수집했다.
2PD/2V의 30초 내 검증은 각각 1,024/1,024개다.
Agg의 두 번째와 세 번째 시작은 측정 중 Sampler JIT로 결격이다.
따라서 양쪽의 자격을 갖춘 성능 비교는 첫 시작 한 번이다.
공통 Sampler 시작 호출을 더한 확인 세 번을 별도로 등록했다.
이 확인은 원래 결과의 자격을 소급해 바꾸지 않는다.

M3의 첫 두 등록 시작은 모두 네 배치의 Warm/JIT 관문을 통과했다.
Agg만 60초 유한 코호트와 관측 지속 부하에서 적격이었다.
유료 Scout를 포함한 정책은 길이 예측을 개선했지만 두 번 모두 PD/V를 선택했다.
세 번째 시작은 이전과 같은 봉인 조건에서 GPU 예약을 기다린다.

P, D, V를 물리적으로 분리한 3GPU 통제에서도 D 한도를 낮추면 V 제출이 감소했다.
같은 64–128 Arrival 구간의 V 제출은 초당 122.759개에서 43.966개로 줄었다.
같은 128 Arrival의 미완료 V RPC는 1개로 유지됐다.
V 한도만 낮춘 대조에서의 반대 방향은 확인되지 않았다.
이 차이는 새 선택기의 성능이 아니다.

일반 D/V 및 준비 상태를 사용하는 첫 Native Profile이 닫혔다.
예약은 1,432.407 GPU-s다.
별도로 등록한 예상 제출량 및 반복 경로 Profile을 순서대로 실행한다.
세 정책을 잠근 뒤 이전과 다른 문제에서 검증한다.
종료 선택을 보지 않고 등록한 절차다.

## 2026-12-08 04:12 KST

Hidden Demand의 세 Native Profile을 수집했다.
세 정책 모두 PD/V를 선택했다.
예상 제출량 또는 반복 경로가 실제 관측 연장을 만든 시점은 없었다.
별도 문제의 N512 확인 두 회는 선택과 예약을 잠근 뒤 제출했다.

Mixed3, 6GPU와 8GPU의 원래 대기 제한이 앞선 고정 실행과 겹쳤다.
GPU를 예약하지 않은 Guard 13개만 새 대기 기한으로 등록했다.
수집한 Mixed3 TriInfer-style Profile과 진행 중인 확인·Core3 Scope는 유지했다.
기존 모델, 계획, 분할, GPU 집합, 비용과 시작 순서를 바꾸지 않았다.
원래 기다리던 수집기는 예약 전 취소를 기록했다.
새 수집기는 보존된 계획과 새 Receipt만 연결한다.
원본은 `review/tail_scope_wait_renewal_0410.json`이다.
SHA-256은 `7c9739b4c6b3038b39646d3645339a5beb6c572d48cac1c875e2bdfe646b187b`다.

## 2026-12-08 04:57 KST

M3 마지막 시작의 원래 대기 제한은 진행 중인 3GPU 반복과 겹쳤다.
첫 두 시작의 완료 Receipt와 같은 Final 잠금을 유지했다.
아직 GPU를 예약하지 않은 세 번째 Guard만 대기를 갱신했다.
취소 Receipt를 보관할 동안 확인한 수집기만 잠시 보류했다.
진행 중인 GPU Scope는 보류하거나 종료하지 않았다.
기록은 `review/m3_last_waitrenew0456.json`이다.
SHA-256은 `25c11768087c0cf4bead826b557aa94256e613239b212eb386833f4cec9444b1`다.

## 2026-12-08 05:17 KST

Hidden Demand의 분리 문제 확인 두 시작을 닫았다.
두 시작 모두 30초 내 512/512개를 확인한 PD/V만 적격이었다.
일반 대조도 같은 배치를 골랐다.
새 신호의 배치 선택 이득은 관측하지 못했다.
상세 평가와 비용 파일은 `review/hidden_matched_heldout`에 있다.

3GPU Core의 처음 두 N1,024 시작에서 네 배치 모두 Warm/JIT 자격을 얻었다.
두 시작에서 30초 마감 기준에 적격인 배치는 없었다.
1PD/2V의 마지막 제출 시점 미완료 D/V RPC는 1,630/2개와 1,516/1개였다.
작은 V Queue와 큰 D Queue가 같게 관측됐다.
세 번째 시작은 GPU 0–2의 기존 순서로 대기한다.

M3의 마지막 봉인 시작은 05:12 뒤 GPU 2–3을 확보했다.
4GPU 공통 Sampler 확인은 GPU 4–7에서 별도로 실행 중이다.
Mixed3와 Scale6/8의 대기 전환 뒤 수집기 Receipt는 `controller_release_tail_0411/spawn.json`이다.

## 2026-12-08 06:53 KST

M3 2GPU, 1.25 req/s의 세 봉인 시작을 수집했다.
세 시작에서 Agg가 유일한 60초 적격이었다.
유료 Scout의 수요 예측은 좋아졌지만 실제 통합 선택은 세 번 모두 적격을 놓쳤다.

공통 Sampler 시작 호출을 적용한 4GPU 추가 세 시작도 닫았다.
여섯 Arm 모두 Warm/JIT 자격을 얻었다.
2PD/2V의 p95는 Agg보다 중앙값 기준 39.00% 짧았다.
고정 배치 확인이며 원래 Agg 결격을 소급 변경하지 않는다.

3GPU 4.10 req/s의 세 시작에서도 12개 Arm을 모두 수집했다.
세 시작 모두 30초 적격이 없었다.
1PD/2V의 말기 V 미완료 RPC는 1–2개였다.
같은 시점의 D 미완료 RPC는 1,516–1,630개였다.

원래 수집기는 할당한 결과를 모두 수집했다.
Tail 수집기는 혼합 부하와 6/8GPU의 등록 계획을 관리한다.
6GPU TriInfer-style Profile은 GPU 0–2 및 4–6을 이미 예약했다.
다른 연구 장치는 해당 Scope가 반환될 때 승인 Burner를 복원한다.

## 2026-12-08 07:23 KST

혼합 부하의 TriInfer-style, 경험적, Halving 및 사용자 Queue Profile을 닫았다.
같은 Halving Probe의 마지막 Rung만 유지하는 대조를 Final 잠금 전에 기록했다.
원래 선택은 Agg DP3였다.
마지막 Rung만 유지하는 대조는 같은 실제 비용 2,303.258 GPU-s에서 2PD/1V를 선택했다.
독립 Final 성능은 아직 확인하지 않았다.
대조 파일은 `design/mixed3a_strict_halving_prelock.json`이다.

계속 대기한 6GPU 사용자 Queue Profile에 한 번 먼저 예약할 기회를 줬다.
아직 예약하지 않은 혼합 부하 Scope의 Guard만 잠시 보류했다.
실행 중이던 GPU 작업을 중단하지 않았다.
6GPU Scope의 예약을 확인한 뒤 해당 Guard를 다시 진행시켰다.
기존 Plan, 물리 GPU 집합 및 Profile 비용 상한을 바꾸지 않았다.
기록은 `review/queue6_waiting_handoff_0721.json`이다.

## 2026-12-08 10:09 KST

Tail 수집기가 8GPU와 혼합 부하 Final을 닫았다.
등록한 두 Family의 네 배치가 모두 Warm/JIT 관문을 통과했다.
기존 Guard나 실험을 다시 기동하지 않았다.
기본 16개 시작, Hidden 확인 2개 및 Runtime 확인 4개를 각각 보존했다.
모든 GPU 예약을 반환했다.
GPU 0–7의 승인 Burner에서 새 Token 생성 진행을 확인했다.

미예약 대기와 승인 Burner를 제외한 예약은 84.193 GPU-hours였다.
Source 잠금 12개의 22개 시작 및 서로 다른 38개 Source 지문을 대조했다.
원래 Checkout의 HEAD와 Index를 보존했다.
Raw Trace 및 로그 루트는 이전과 같다.
[최종 보고서](../reports/pdv_uncertainty_aware_placement_final_summary.md)와 [증거 묶음](artifacts/README.md)에 판정과 재현 경계를 기록했다.
