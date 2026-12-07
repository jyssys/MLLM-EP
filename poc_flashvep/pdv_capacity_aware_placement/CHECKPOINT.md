# 연구 체크포인트

## 2026-12-06 16:14 KST

이전 [Motivation](../reports/pdv_dense_motivation_final_summary.md)과 [Feedback 모델](../reports/pdv_feedback_aware_cost_model_summary.md)을 개발 근거로 확인했다.
원본 Checkout의 HEAD와 Index는 유지했다.
GPU Scope와 Raw 경로는 별도 Worktree에서 관리한다.
실험 시작 시각은 2026년 12월 6일 약 15:47 KST다.
외부 Raw 경로는 `/home/esjung/external/pdv-capacity-aware-20261206`이다.
버전은 Native vLLM `0.32.0+cu129` 및 NIXL `1.4.1`이다.
GPU 8개에서 기존 승인 Burner를 확인했다.

### 데이터 분리

`cap_warm` 32문제, `cap_cal`, `cap_dev`, `cap_replay` 각각 96문제를 분리했다.
이 네 집합은 새 Final Hold-out이 아니다.
등록된 이전 MATH-500과 겹치지 않는 84문제를 `cap_math500_new`에 예약했다.
전체 MATH test에서 MATH-500 전체와 추가 이전 Manifest를 제외했다.
고정 Revision `0530c78699ea5e8eb5530600900e1f328b48acad`에서 새 주 검증 384문제와 추가 확인 256문제를 분리했다.
문제 일치는 공백 정규화 후 Hash로 확인했다.
의미가 같은 변형이나 모델 훈련 자료와의 중복을 없앴다고 주장하지 않는다.

### 첫 실측과 원인 분리

M1, M2, M3 및 M5를 각 2GPU에서 병렬로 시작했다.
첫 10개 기록의 집계에서 완료하지 못한 파일은 관측하지 않았다.
M1 Agg의 BoN4·QPS 2.5에서는 후보 점수화가 요청당 4회였다.
Beam4·QPS 1에서는 54.35회였다.
평균 Generation은 각각 2,512.69 및 1,753.56 Tokens였다.
이 두 부하는 Offered QPS가 다르다.
해당 수치만으로 동일 QPS의 배치 차이를 판정하지 않는다.

M1의 한 Agg Beam4 기록에서 Native Prefix Query 609,656개 중 402,048개가 Hit였다.
Query Miss는 207,608개였다.
전체 Native Scheduled Token과 Client 출력의 차이는 같은 값이었다.
이는 한 Arm의 Token 회계 대조다.
공유 Prefix를 고려하지 않는 Gross Prompt Token을 실제 Kernel Work로 쓰지 않는다.

M1과 M3의 동일 상주 Phase Microbenchmark를 완료했다.
두 실행이 고른 Long Context 집합은 서로 달랐다.
Long P Wave의 서비스율 순위를 8B 대 14B의 물리 속도 차이로 해석하지 않는다.
동일 입력의 Typical Context 대조를 따로 준비한다.
Joint Rate는 Host HTTP Wave 기준이다.

### 진행 중

M5의 첫 Native 2GPU Suite와 두 Phase Probe는 완료했다.
M1/M3의 네 2GPU 배치 보정과 M2 생성형 대조는 실행 중이다.
M4의 2GPU 생성형 대조를 시작했다.
M1/M3의 2GPU 장시간 Grid는 각 첫 Suite 종료 뒤에 실행한다.
최종 배치 선택 자료에는 새 Final Hold-out의 실제 응답을 넣지 않는다.
비용 모델과 런처는 검증 자료를 읽기 전에 별도 Receipt로 고정한다.

## 2026-12-06 16:54 KST

M1의 2GPU 네 배치에서 32개 Calibration Arm이 모두 실행됐다.
첫 수집은 71개 Native 기록을 읽었다.
Parse 실패는 0개였다.
이는 최종 Held-out이 아니다.
관측의 일부는 아직 독립 서버 시작이 한 번이다.

M1 2GPU, Beam 4 및 QPS 2.5에서 검증 간격 1의 Final p95는 PD/V 17.976초, Agg 21.880초, PV/D 22.456초, P/DV 37.803초였다.
같은 QPS에서 검증 간격 4의 Final p95는 PV/D 12.827초, Agg 14.847초, PD/V 15.642초, P/DV 17.102초였다.
배치 순위가 바뀌었다.
검증 간격 사이의 품질 또는 작업량이 같다고 주장하지 않는다.

M1 Agg·Beam4의 N512·QPS 3.5에서 지속 Queue 증가를 관측했다.
512/512건이 완료됐다.
30초 내 완료는 243/512건이었다.
Final p95는 59.146초였다.
전체 Cohort의 Agg Generator 평균 Native Queue가 V보다 길었다.
따라서 이 결과를 V 단독 병목의 증거로 사용하지 않는다.

M4 공동 배치 두 곳이 Native 시작 시 예약 Gate에 실패했다.
남은 40.73 GiB는 설정된 0.52에 필요한 41.18 GiB보다 작았다.
모델과 명시적인 KV 용량은 바꾸지 않는다.
TP1 Native Launcher의 예약 비율만 0.47로 고정한 재실행을 큐에 넣었다.
실행 전의 기존 예약 대조 하나를 중지했다.
이미 실행한 실패 로그와 그 Scope Receipt는 보존했다.

짧은 실측 Replay와 최종 평가를 별도로 등록하는 코드가 있다.
CPU Smoke는 사전 결정 및 Viewer 생성까지 확인했다.
Smoke에서 Native Held-out을 실행하지 않았다.
주 실험의 Feature 선택은 장시간 개발 결과를 수집한 뒤 고정한다.
선택 자료에 최종 Manifest의 실제 응답을 넣지 않는다.

## 2026-12-06 17:11 KST

M1 PD/V·Beam4의 N512·QPS 2.25에서 Final p95 20.435초를 관측했다.
같은 Trace의 Agg는 31.086초였다.
30초 완료 Goodput은 1.9212답/s에서 2.0631답/s가 됐다.
각 배치는 한 번만 실행했다.
두 배치는 Interactive Decode Gate를 통과하지 못했다.

QPS 3.50의 BoN4에서는 Agg만 512/512건을 30초에 완료했다.
PD/V는 320/512건을 완료했다.
PD/V의 G Queue 평균은 17,190.51 ms였다.
V Queue 평균은 9.13 ms였다.
같은 QPS의 Beam4는 Agg와 PD/V가 모두 Unstable이었다.
이 대조는 Search별 수요와 역할 용량을 모두 확인할 이유다.
Optimizer의 승리는 아직 측정하지 않았다.

격리 P의 동일 입력에서 14B의 Kernel Union p95가 8B의 1.904–2.005배였다.
조건은 Long 입력과 Batch 4 및 16이다.
짧은 입력은 관측 Gate를 통과하지 못했다.
7B Scoring V에서 12개 격리 조건 중 5개가 관측 Gate를 통과했다.
물리 계측 값과 Host 처리율을 합치지 않는다.

기존 기록에서 AIME 2024·2025 각 30문제와 AMC 2023의 40문제를 역사 대조로 준비했다.
[AIME 2026 고정 자료](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3) 30문제는 새로 예약했다.
문제를 반복한 128건은 부하 대조다.
품질의 독립 문제 수는 30개다.

## 2026-12-06 17:29 KST

M4의 0.47 예약 대조에서 네 Arm이 실제로 실행됐다.
각 Arm은 16/16건을 유효하게 검증했다.
PV/D와 Agg의 품질 결과가 다르므로 성능만으로 후보를 승격하지 않는다.
M2/M4의 격리 Critique 및 Verdict 지역 Wave를 보존했다.
M3의 Batch 32 공동 Wave를 수집했다.
해당 Batch 32의 검증률이 단독 처리율의 합을 보장하지 않는다.

짧은 Calibration 76개로 만든 제한된 4셀 진단에서 A1, A6 및 A11의 선택은 고정 Agg와 같았다.
확장 후보의 승리를 입증하지 않았다.
A8은 적격 셀 3개 중 2개를 놓쳤다.
새 A12는 같은 Shape에서 관측한 포화율을 사용한다.
A12의 이득도 아직 측정하지 않았다.

Native 2GPU 장시간 Scope 두 개가 실행 중이다.
오른쪽 4GPU Scope는 34B 격리 Profiler가 끝난 뒤에 시작한다.
3GPU, 4GPU, 6GPU 및 8GPU 보정과 정해진 개발 Replay 순서를 큐에 넣었다.
추가 Probe로 고정 V 상주 및 G 활성 수 대조를 등록했다.
SPEX Controller의 CPU 사전 검사를 통과했다.
Native 연결 대조는 다른 Scope가 끝난 뒤에 실행한다.

`workflow.py`는 독립 개발 Scope 후 Feature를 고른다.
`final_runner.py`는 짧은 Replay 뒤 실제 Held-out 요청 전 결정을 봉인한다.
일반 Native 및 TP Native의 CPU Preflight를 확인했다.
Viewer의 데이터 필터와 상세 표시를 오프라인 DOM으로 점검했다.
실제 Held-out Native 결과는 아직 없다.
원격으로 Push하지 않았다.

## 2026-12-06 17:52 KST

M1의 2GPU 장시간 네 배치를 모두 수집했다.
QPS 3.50 Beam에서 P/DV의 D Queue 평균은 6,680.129 ms였다.
PV/D의 V Queue 평균은 6,533.696 ms였다.
각 역할의 Native Preemption은 0회였다.
QPS 2.25의 PV/D는 501/512건을 30초 내 완료했다.
그 배치는 세 도착 창의 기준으로는 Unstable이었다.
Finite 적격 및 지속 적격을 코드에서 따로 집계한다.

오른쪽 4GPU의 M1 Screen을 시작했다.
왼쪽 M1은 Search Intensity를 측정한다.
왼쪽 M3는 장시간 2GPU를 측정한다.
34B V의 격리 Capture는 12개 중 7개 조건에서 관측 Gate를 통과했다.
Core 범위의 2GPU, 3GPU 및 4GPU 후보는 현재 개발 검증이 끝난 후 실행한다.
Source Revision과 동일 도착의 2/3/4/6/8GPU 대조를 추가했다.

Core Solver 대기는 Command Session `18825`다.
Core Hold-out Launcher 대기는 2GPU `28633`, 3GPU `66700`, 4GPU `24015`다.
큰 Budget과 별도 Verifier용 사전 지정 재보정 대기는 `43728`이다.
이 대기 Session은 현재 서비스 측정을 시작했다는 뜻이 아니다.
실제 GPU 실행은 `leases` 및 Native Raw 파일로 확인한다.
Core Solver는 기존 보정·검증 Scope 완료 뒤에만 실행한다.
큰 Budget과 별도 Verifier에는 Core에서 선택한 Feature를 다시 선택하지 않는다.
새 모델과 Budget의 보정만 추가한다.
최종 측정은 Calibration 집계에 읽지 않는다.

## 2026-12-06 18:30 KST

M3의 2GPU 장시간 보정을 완료했다.
같은 도착 Prefix에서 PD/V와 Agg의 Final p95 순위가 N96과 N512 사이에 바뀌었다.
N512·QPS 1.75의 PD/V Final p95는 54.651초다.
Agg는 44.939초다.
PD/V의 평균 G Queue와 V Queue는 각각 1,224.73 ms, 8.58 ms다.
각 배치는 1회 시작했다.
최종 Hold-out 판정에는 사용하지 않는다.

Core Solver 대기는 `39049`로 바뀌었다.
새 3/4GPU Pressure Calibration과 4GPU BoN Warm-up 대조를 기다린다.
큰 Budget 및 다른 Verifier 보정 대기는 `84044`로 바뀌었다.
같은 총 KV의 M5 TP2 Agg 대조를 해당 보정에 추가했다.
두 변경에서 GPU 실행에 신호를 보내지 않았다.
완료 Receipt 21개까지 예약 비용은 19.098 GPU-hours였다.
해당 값은 진행 중인 Scope와 Burner를 제외한다.

Replay 비용 장부는 Startup, Warm-up 및 Teardown을 포함한다.
한 Arm을 공동 실행한 경우 실제 예약에는 한 번만 청구한다.
정책별 대조에서는 각 정책이 요청한 Arm만 합한다.
Proposed와 B6만 같은 최대 개수의 Native Replay를 요청한다.
나머지 Feature ablation은 동일한 0회 Replay에서 평가한다.

2GPU의 안정 경계는 QPS가 더 낮은 두 셀에서도 측정한다.
M1은 QPS 2.15, M3는 QPS 1.85다.
두 셀은 새 256문제 집합으로 512건 부하를 구성한다.
기존 고부하 셀은 삭제하지 않는다.
두 경계 비교는 Core Bundle과 별도 Short Replay를 사용한다.
해당 Launcher 대기는 `9724`다.
Hold-out 결과를 읽기 전에 이 두 대조를 등록했다.

같은 배치라도 제공 부하에 따라 포화 구간의 실제 완료율이 달랐다.
A13은 멀리 떨어진 QPS의 관측률을 직접 적용하지 않는다.
같은 Search와 Arrival에서 가까운 포화 Window만 사용한다.
전체 QPS의 중앙 포화율을 사용하는 A12도 유지한다.
두 후보는 동일한 개발 및 Held-out 자료에서 비교한다.
Core 2GPU Design과 Launcher 대기는 `31977`이다.
큰 Budget과 다른 Verifier의 Solver 대기는 `57569`다.
아직 최종 봉인이나 실제 Held-out 시작은 없다.

## 2026-12-06 18:53 KST

Core Solver는 추가 M1/M3 2GPU Pressure 보정을 기다린다.
현재 Command Session은 `72617`이다.
새 QPS는 M1 2.70 및 M3 2.10이다.
두 보정에 각각 N512를 사용한다.
M1의 6/8GPU N512 초기 Trace는 일부 내부 창 관측 시간이 짧다.
기존 비교는 보존한다.
QPS 5.65 및 6.75의 N1024 보정을 추가했다.
8GPU의 QPS 6.25 최종 계획에도 N1024를 사용한다.
넓은 검증 Solver 대기는 `36716`이다.

같은 QPS를 뺀 Calibration 진단에서 A12는 적격 두 셀을 모두 골랐다.
그중 한 셀에서는 최적 배치를 고르지 못했다.
A6, A13 및 B7은 이 두 적격 셀에서 모두 보류했다.
이 진단의 문제 집합은 독립 Final Hold-out이 아니다.
주 결과의 확정 판정은 없다.

FastTTS 공개 코드는 별도 환경에서 Import를 확인했다.
기존 vLLM Checkout과 Python 환경을 수정하지 않았다.
GPU 3의 공식 Library 진단을 `m1_dev_fasttts`로 등록했다.
이 실험은 Native Online 비교에 포함하지 않는다.
GPU 0–1의 `m1_dev_cacheprobe_2g`는 APC 효과의 독립 진단이다.
이 진단도 모델 Fit에서 제외한다.

## 2026-12-06 19:04 KST

관리 도구에 연결된 대기 명령 두 개가 143으로 끝났다.
두 명령은 Freeze 또는 Serving을 시작하지 않았다.
GPU Scope는 계속 실행 중이다.
사전 조건 대기 8개를 별도 Process Session으로 다시 등록했다.
PID, 명령 및 종료 상태는 `orchestration` 아래에 기록한다.
2/3/4GPU 주 실험은 선택용 Calibration이 끝나면 시작할 수 있다.
별도 대형 Scaling 대조를 선행 조건에서 뺐다.
GPU Lease 및 Core 2GPU 뒤의 3GPU 순서는 유지한다.

새 `cap_extended_confirm_second`는 고유 문제 256개다.
기존 등록 Manifest를 제외한 뒤 생성했다.
Calibration이나 미리 보는 예측에 넣지 않는다.
방법을 수정해야 할 때 사용할 독립 자료다.
아직 이 자료의 Native 요청은 실행하지 않았다.

봉인 비교에서 Manifest SHA를 다시 확인한다.
같은 시작의 Arm에 다른 도착 Trace가 있으면 평가를 중단한다.
코드 정의의 변경 SHA도 보존한다.
여전히 실제 Held-out 수치는 없다.

## 2026-12-06 19:26 KST

M3 4GPU의 Beam7개 Arm을 완료했다.
QPS 4에서 2PV/2D의 Final p95가 가장 짧았다.
60초 완료 Goodput은 3PD/1V가 가장 높았다.
2P/2DV는 Loopback Port 충돌로 Weight 적재 전 실패했다.
해당 배치를 새 Port로 등록했다.
M3 4GPU BoN의 새 Warm-up 대조도 등록했다.
최종 후보군의 HTTP/NIXL Port 범위를 물리 Scope별로 분리했다.

M1의 2GPU Native 설정 보정을 완료했다.
Agg와 P/DV는 V KV 여유 확대를 선택했다.
PD/V와 PV/D는 공통 설정을 선택했다.
동일 Seed의 Tuned Beam4 2GPU 셀을 사전에 등록했다.
`orchestration/tuned_2g`는 해당 Native 실행의 별도 대기다.

P의 Cache Proxy에서 D의 Prefix 조회를 뺐다.
NIXL을 받는 D의 조회는 P 연산을 뜻하지 않는다.
M1 P/DV의 QPS 3.50 예시에서 Proxy는 1.282에서 0.453으로 바뀌었다.
보정 QPS를 한 번씩 뺀 네 진단 셀에서 배치 선택은 바뀌지 않았다.
수정은 최종 봉인 전에 했다.

공식 FastTTS의 Speculation OFF와 ON을 각각 8건 실행했다.
두 Arm의 정답은 각각 3/8건이다.
이는 H100 한 대와 구버전 vLLM의 Library 진단이다.
첫 Driver의 응답은 Extension 장부의 첫 Round만 보존했다.
전체 장부를 보존하는 동일 설정의 추가 실행을 `m1_dev_fasttts_trace`로 등록했다.
한 번의 긴 Native GPM 대조를 주 실험 뒤에 등록했다.
GPM은 Device Counter이며 Kernel 시간 합이 아니다.

CPU 테스트 23개와 `git diff --check`를 통과했다.
별도 확인용 새 고유 문제 256개의 생성이 끝났다.
해당 자료는 아직 모델 실행에 사용하지 않았다.
현재 왼쪽 3GPU와 오른쪽 4GPU 작업은 계속 진행 중이다.
최종 Hold-out의 실제 실행은 여전히 시작되지 않았다.

## 2026-12-06 19:51 KST

M3 4GPU의 2P/2DV를 새 Loopback Port에서 다시 실행했다.
기존 시작 오류는 Weight 적재 전 Port 충돌이었다.
이전 실패 기록은 유지한다.

M1 4GPU의 일괄 Warm-up을 64건으로 늘렸다.
8개 BoN 배치 중 5개만 측정 구간 JIT가 없었다.
세 배치에서 Warm-up을 통과한 Worker도 측정 중 Top-p Kernel을 다시 컴파일했다.
64건을 한 번에 내보내는 조건은 분산된 도착의 Batch Shape를 충분히 재현하지 못했다.
새 대조에서 같은 64개 Warm-up 문제를 사용한다.
8건씩 두 번 보낸 뒤 나머지 48건을 측정과 같은 Offered QPS로 보낸다.
측정과 다른 도착 Seed를 사용한다.
기존 결과의 JIT 판정을 바꾸지 않는다.

ThinkPRM-14B를 H100 한 대에서 독립 계측했다.
고정 512 Token Critique의 제출 폭 1과 4에서 Wave Kernel p95는 5,951.686 ms와 6,063.910 ms였다.
두 조건의 Profile HTTP p95 변화는 각각 +1.11%와 +1.14%다.
폭 4는 두 Wave뿐이다.
Verdict 폭 1은 Clean 중앙값 차이 −8.09%로 관측 Gate에 실패했다.
이 대조는 통합 Online의 물리 GPU 비중이나 실제 Verification 품질을 측정하지 않는다.

공식 FastTTS의 역순 대조도 완료했다.
8문제에서 Extension OFF와 ON의 평균은 9.548 s와 8.782 s였다.
정답은 3/8과 4/8이었다.
구버전 vLLM의 동기 Library 진단이다.
최종 Native Placement 측정에는 넣지 않는다.

CPU 계약 테스트 24개와 Verifier 물리 Figure 생성을 확인했다.
오른쪽 4GPU의 추가 장시간 보정은 진행 중이다.
최종 Hold-out은 아직 실행하지 않았다.

## 2026-12-06 20:27 KST

GPU 4–7에서 M1의 QPS 5.85·N512 보정 다섯 배치를 완료했다.
30초 내 완료는 Agg 449/512건과 2PD/2V 511/512건이었다.
Final p95는 39.325 s와 23.618 s였다.
2PD/2V는 유한 기준을 통과했다.
2PD/2V의 지속 상태는 `CAPACITY_UNCERTAIN`이다.

이 부하를 제외한 개발 진단에서 공동 용량 A4는 2PD/2V를 선택했다.
단계 용량 A3과 역사 Replay B6은 Agg를 선택했다.
경험적 B7과 고정 Hybrid도 2PD/2V를 선택했다.
A4의 2PD/2V 구조 추정 1.379 req/s는 실제 유한 완료율보다 낮았다.
이 부하에서 새 방법이 강한 경험적 기준선을 이긴 것은 아니다.

M1의 6초 Native Host Polling은 Full PDV·QPS 2.50·N96에서 관측 Gate를 통과했다.
이 결과는 물리 GPU 계측이 아니다.
M3의 4GPU Loopback 재실행은 Beam 두 조건의 기록을 복구했다.
해당 배치는 두 셀의 최고 배치를 바꾸지 않았다.
M1의 3GPU 보정에서 QPS 2.50·간격 1은 Hybrid 64/64, Agg 5/64의 Interactive 통과를 기록했다.
별도 시작 세 번의 강한 확인은 뒤로 예약했다.

GPU 0–1은 M1의 중간 부하 2GPU 보정에 쓴다.
GPU 2–3은 M3의 2GPU 설정 비교에 쓴다.
GPU 4–7은 오른쪽 장시간 비교에 쓴다.
원래 GPU Scope가 완료되면 Horizon 재시도는 실행하지 않는다.
보정 선택기는 실패한 GPU Scope 파일만 보고 실행을 시작하지 않는다.
최종 제어기는 한 셀의 Replay 실패가 다음 셀의 실행을 막지 않게 했다.
CPU 계약 테스트 27개를 통과했다.
최종 Hold-out은 아직 시작하지 않았다.

## 2026-12-06 21:02 KST

M1 중간 부하 QPS 2.70·N512를 마쳤다.
Agg와 PD/V는 내부 창에서 각각 345/361건을 완료했다.
30초 내 완료는 Agg 402/512건과 PD/V 474/512건이다.
두 배치가 관측 안정 조건을 충족해도 Deadline 결과는 다르다.

새 개발 A14는 가까운 과부하 Proxy와 실제 안정 창에서 달성한 처리율을 함께 쓴다.
목표 QPS를 뺀 다섯 보정 Fold에서 M1의 적격 두 셀을 모두 찾았다.
M3의 적격 셀 하나는 놓쳤다.
두 과부하 셀에서는 잘못된 적격 선택이 남았다.
최종 모델이라고 판정하지 않았다.
개발 선택기와 큰 GPU 예산의 고정 재학습이 A14를 처리할 수 있게 했다.
확인 파일은 `review/capacity_loadoff_mid5_floor.json`이다.

GPU 0–1에 앞당긴 APC 대조가 실행 중이다.
이전 대기 Scope는 자체 GPU를 확보하기 전에 취소했다.
두 작업의 Suite와 Seed는 같다.
M3의 설정 대조는 GPU 2–3에서 계속한다.
기존 왼쪽 장시간 Scope가 GPU 대기 기한을 넘겼다.
Weight Loading은 시작하지 않았다.
같은 GPU, Suite, Seed와 Port로 재시도를 등록했다.
기존 실패 Receipt를 남겼다.
오른쪽 4GPU 장시간 Scope는 계속 실행 중이다.
계약 테스트 29개를 통과했다.
독립 Final Hold-out은 시작하지 않았다.

## 2026-12-06 21:29 KST

오른쪽 4GPU의 QPS 5.00 장시간 보정에서 세 배치의 비교가 먼저 끝났다.
2PD/2V의 N1,024 Final p95는 22.750 s였다.
같은 Trace의 Agg는 39.910 s였다.
30초 내 완료는 1,024/1,024건과 860/1,024건이다.
2PD/2V는 내부 700/702건 완료로 `STABLE_OBSERVED`다.
같은 Trace의 3PD/1V는 짧은 96건 중 95건이 30초 기준을 통과했다.
긴 N1,024에서는 74건만 통과했다.
별도 Hold-out에서 QPS 5.30의 추가 세 시작을 조건부 예약했다.

왼쪽 2GPU의 APC 대조 8개 Arm을 완료했다.
같은 QPS 및 요청에서 OFF의 NIXL 전송량은 ON의 약 2.17–2.21배였다.
128건의 APC ON에서는 QPS 2.25에서 3.50으로 바뀌어도 전송량이 거의 같았다.
512건에서 관측한 QPS별 전송량 차이는 길이 및 Cache 상태와 구분해야 한다.
APC는 전송과 P 연산을 함께 바꾸므로 전송만의 효과는 아직 모른다.

M3의 2GPU 설정 대조 24개 Arm을 완료했다.
Agg와 PD/V는 공통 설정을 선택했다.
P/DV와 PV/D는 V KV 여유 확대를 선택했다.
GPU 0–2의 왼쪽 장시간 재시도가 실행 중이다.
GPU 3에서 M1 공동 용량의 제출 Batch 32를 측정 중이다.
GPU 4–7의 마지막 장시간 배치는 계속 실행 중이다.
Core 모델의 봉인은 아직 시작하지 않았다.

## 2026-12-06 22:04 KST

오른쪽 4GPU 장시간 Suite 25개 Arm을 모두 완료했다.
QPS 5.00·간격 1·N1,024에서 2PD/2V만 30초 적격과 관측 안정 조건을 함께 충족했다.
같은 QPS의 N512 BoN4에서는 3PD/1V의 유한 완료 Goodput이 가장 높았다.
다른 Search 및 Horizon의 차이를 배치만의 인과 효과로 해석하지 않는다.
오른쪽 개발 5셀의 중간 Fit은 A4를 선택했다.
B7도 적격 배치를 하나도 놓치지 않았다.
이 Fit은 최종 선택이나 독립 Hold-out이 아니다.

M1의 4GPU BoN4 Warm-up에서 혼합 도착을 대조했다.
이전에 측정 중 JIT가 있던 세 배치 모두 새 대조에서 JIT 0건이었다.
최종 BoN과 BoN 혼합의 모든 Arm 및 짧은 Replay에는 같은 혼합 Warm-up 규칙을 사용한다.
새 규칙은 최종 응답을 받기 전에 고정했다.
Open-loop 플래그와 Replay 동일성을 검증했다.
지원하는 Replay가 하나도 없으면 제안 모델은 원래 예측으로 복구한다.
B6은 역사 Short 보정으로 복구한다.
복구는 실제 Replay 사용으로 계상하지 않는다.

Native Iteration Histogram을 Warm-up 전후가 아닌 측정 직전·직후 차이로 집계한다.
QPS 5.85의 3PD/1V는 Generator Iteration의 86.86%가 32 Tokens 이하였다.
2PD/2V는 23.61%였다.
이 Counter는 계산된 Prompt와 생성 Token의 합이다.
실제 Sequence Batch 수나 GPU Kernel 비중은 아니다.
GPU 3에서 동일 입력의 제출 폭 8 공동 대조를 다시 실행 중이다.
앞서 완료한 폭 32 대조와 같은 물리 GPU를 사용한다.

왼쪽의 3GPU 장시간 재시도와 오른쪽의 혼합 부하 대조가 진행 중이다.
큰 GPU 예산의 대기는 `orchestration/broader_models_v14`다.
계약 테스트 30개 및 새 BoN Replay Preflight를 통과했다.
독립 Final Hold-out은 아직 시작하지 않았다.

## 2026-12-06 23:02 KST

왼쪽 3GPU 장시간 재시도가 20개 Arm을 완료했다.
M1 QPS 4.00의 긴 Beam에서는 4개 배치 모두 30초 완료 기준을 놓쳤다.
짧은 96개 요청에서는 모든 배치가 94건 이상을 30초 안에 완료했다.
같은 QPS의 4-Step 검증에서 관측한 N512 결과는 이 대조와 구분한다.

오른쪽 4GPU의 Search 혼합 대조 16개 Arm을 완료했다.
동일 Constant Arrival에서 3PD/1V의 30초 검증 완료는 순수 Beam 105/512건과 혼합 512/512건이었다.
혼합은 평균 V 채점을 줄였고 평균 생성량을 늘렸다.
혼합에서 3PD/1V의 Final p95가 가장 짧았다.
2PD/2V의 완료 Goodput이 가장 높았다.
배치마다 Native 서버를 한 번 시작했다.
같은 배치의 네 Arm은 순서대로 실행했다.
Bursty Arm의 관측 안정성은 Constant와 별도로 기록했다.

왼쪽에서는 3GPU 혼합 대조가 실행 중이다.
오른쪽에서는 같은 모델 Weight와 총 KV를 쓰는 M5 TP2 Agg 비교가 실행 중이다.
Core Fit은 3GPU M1과 2GPU M3의 사전 압력 보정을 기다린다.
최종 응답은 아직 수집하지 않았다.

## 2026-12-06 23:13 KST

M5 TP2 Agg 상주 실행을 완료했다.
QPS 2.50, N96에서 87건이 60초 안에 검증 완료됐다.
QPS 4.00, N512에서는 28건이 60초 기준을 통과했고 393건이 Timeout이었다.
긴 Arm의 내부 창은 22/379건 완료다.
이 배치의 Native Preemption은 0건이었다.
짧고 긴 Arm의 도착 Prefix가 같지 않다.
동일 장시간 Trace의 TP 분리 대조는 남아 있다.

21:49 중간 Bundle을 4GPU 혼합 대조의 네 셀에 적용했다.
A4와 A6은 두 순수 Beam 셀에서 적격 배치를 놓쳤다.
A1, A13, A14는 적격 배치를 놓치지 않았다.
이 네 셀에서는 B7과 고정 Hybrid가 측정 Goodput 순위 1위를 모두 골랐다.
제안 Feature가 B7보다 낫다는 결과가 아니다.

오른쪽 4GPU는 M3 BoN 대표 Shape를 준비 중이다.
왼쪽 3GPU의 혼합 대조는 계속 진행 중이다.
오프라인 계약 테스트 30개와 HTML DOM 시험을 다시 통과했다.

## 2026-12-06 23:56 KST

왼쪽 3GPU의 혼합 대조 16개 Arm을 완료했다.
QPS 3.50의 Constant와 Bursty 순수 Beam에는 30초 적격 배치가 없었다.
혼합에서는 2PD/1V가 두 도착 유형 모두 512/512건을 30초 안에 검증했다.
이전 중간 모델의 A1과 B7도 혼합 두 셀에서 이 배치를 골랐다.
순수 Beam 두 셀의 부적격 선택은 두 모델 모두 피하지 못했다.

오른쪽 M5의 동일 4GPU 및 N512 Trace에서 TP2 Agg와 TP1 분리를 비교했다.
60초 검증 완료는 28/512건과 185/512건이었다.
두 배치가 모두 관측 불안정이었다.
모델 상주 수와 총 명시적 KV는 맞췄다.
Colocation과 TP Degree는 함께 바뀌었다.

M3의 선택적 3GPU Short Screen은 GPU 예약 대기 시한에 도달했다.
예약하지 않았으며 성능 결과는 없다.
같은 시점에 GPU 0–1의 M1 QPS 3.10 Bridge와 GPU 2–3의 M3 QPS 2.10 보정이 진행 중이었다.
GPU 4–7의 TP1/TP2 분리 보정은 계속 진행 중이다.
이 차수의 M3 Short Screen 미실행은 Core Fit의 필수 보정을 막지 않는다.

## 2026-12-07 00:20 KST

M1의 QPS 3.10 Bridge를 완료했다.
QPS 2.70과 요청 순서, Prompt Hash 및 도착 Seed를 맞췄다.
2.70에서는 Agg와 PD/V가 모두 관측 안정이었다.
3.10에서는 두 배치 모두 관측 불안정이었다.
중간 Bundle에서 B7은 3.10을 보류했다.
A4, A6, A14 및 역사 Short 조합의 B6은 부적격 PD/V를 골랐다.

M5의 15개 TP Online Arm을 모두 확보했다.
같은 Generator 배치에서 한 Score Wave는 V TP2가 V TP1보다 빨랐다.
QPS 4.00·N512의 완료 Goodput은 TP1 V 두 Replica가 높았다.
동시에 모든 다섯 배치가 장시간 관측 불안정이었다.

이전 경시 문제의 대조 6개 Arm을 완료했다.
AMC23의 0/48은 정수 답과 소수 표기 정답의 비교에서 재현했다.
원본을 고치지 않고 별도 감사에서 두 배치 모두 30/48건을 확인했다.
정수 표기를 비교하는 감사 테스트를 포함해 CPU 계약 테스트 31개를 통과했다.

오른쪽은 동일 상주 Worker의 활성 V 개수 대조를 실행 중이다.
왼쪽은 M3의 네 2GPU 압력 대조 중 마지막 배치를 실행 중이다.
Core Fit과 독립 최종 응답 수집은 아직 시작하지 않았다.

## 2026-12-07 00:45 KST

M3의 QPS 2.10 2GPU 압력 대조를 완료했다.
Agg만 476/512건을 60초 안에 검증했다.
Agg의 지속 판정은 `CAPACITY_UNCERTAIN`이다.
B7의 중간 모델은 이 셀의 적격 Agg를 놓쳤다.
A0와 A14는 둘 다 Agg를 골랐다.

4GPU에서 같은 Weight 및 KV를 유지한 활성 V 대조를 완료했다.
두 V의 앞뒤 Arm은 512/512건을 30초 안에 검증했다.
V 한 개 Arm은 106건 및 108건이었다.
Generator의 32 Tokens 이하 Iteration 비중은 두 V에서 36.43–36.82%였다.
V 한 개에서 72.84–73.46%였다.
같은 Native 시작의 앞뒤 대조이며 물리 D Idle을 뜻하지 않는다.

필수 M1 3GPU 압력 보정이 GPU 0–2에서 실행 중이다.
GPU 6–7에서는 M2 생성형 검증을 실행 중이다.
빈 GPU 3–5에는 별도 GPM Observer 대조를 시작했다.
이 대조는 GPU Counter 표본이며 물리 Kernel Active Time 대체가 아니다.
이전 지정 대기 Probe와 중복 실행하지 않도록 새 대조 종료 후 확인한다.

## 2026-12-07 01:00 KST

초기 Snapshot에서 개발 비교 20셀이 모두 집계됐다.
A계열의 등록된 규칙은 A0를 선택했다.
B7은 적격 16셀을 모두 맞혔다.
세 장시간 셀의 부적격 선택을 줄일 보조 가드를 봉인 전에 등록했다.
현재의 일부 보정에서는 가드와 B7의 선택 차이가 없었다.
계약 테스트 32개와 가드를 포함한 HTML DOM 시험을 통과했다.

GPU 3–5의 통합 GPM 대조를 완료했다.
세 역할의 유효 창은 각각 447개였다.
Clean/Profile/Clean은 5% Observer 기준을 통과했다.
이 결과는 역할 전용 GPU의 Device Counter다.
Kernel Active Time으로 바꾸지 않는다.
같은 대조를 기다리던 기존 예약은 GPU를 잡기 전에 종료했다.

필수 3GPU 압력 보정은 네 배치 중 세 배치를 완료했다.
공식 Core Fit과 독립 최종 측정은 아직 시작하지 않았다.

## 2026-12-07 01:13 KST

필수 M1 3GPU 과부하 보정을 완료했다.
Full PDV는 측정 중 JIT 때문에 `DIAGNOSTIC`이다.
나머지 세 배치는 관측 불안정이었다.
같은 부하에서 2PD/1V는 V Queue가, 1PD/2V는 Generator Queue가 길었다.

01:08에 Core 모델을 고정했다.
등록한 A계열 규칙은 A0를 골랐다.
새 경험적 가드는 개발에서는 B7과 같았다.
Core Bundle SHA-256은 `2f93fe6aaf1e334d0d82956009b52447522432d3b5a1ee571e933f323aac8e49`다.
독립 시작과 Match Replay가 예약을 기다린다.
아직 독립 최종 결과는 없다.

GPU 0–5에서 6GPU 보정이 실행 중이다.
GPU 6–7에서 M2 생성형 검증을 계속 측정한다.
주요 Match Replay에 예약 우선순위를 주었다.
아직 GPU를 잡지 않은 6GPU 추가 압력, M4 및 SPEX 대기만 잠시 보류했다.
각 대기는 Replay Receipt 또는 Grace 시한에 도달하면 자동 복귀한다.
복귀 명령은 `orchestration/core_replay_reservation_priority`와 `orchestration/core_4g_replay_reservation_priority`에 있다.

## 2026-12-07 02:05 KST

6GPU 보정 18개 Arm을 완료했다.
QPS 5.75·N512의 3PD/3V는 Agg 대비 Final p95 30.003→20.114 s를 기록했다.
30초 완료 Goodput은 4.8402→5.2322 답/s였다.
내부 창이 각각 19.321초라 지속 용량은 아직 불확실하다.
별도 장시간 N1,024의 6GPU 압력 측정을 예약했다.

M1과 M3의 첫 2GPU Match Replay는 각각 네 실제 Arm을 완료했다.
A0 및 B6은 모두 양쪽 Beam 셀에서 PD/V를 선택했다.
M3의 B7은 Agg를 선택했다.
아직 최종 응답을 모두 수집하지 않았다.
두 셀의 N128 세 시작을 봉인했다.
첫 최종 시작은 M1이 GPU 0–1, M3이 GPU 2–3에서 실행 중이다.
6GPU 압력 대기는 두 Replay 종료 후 정상 복귀했다.

오른쪽에서 M2의 생성형 검증 대조를 계속 실행 중이다.
현재 보정의 M2 Agg 고부하 Beam은 최대 4,096 Critique Token 조건을 사용한다.
유효 검증 47건 중 24건에서 Critique 한도에 닿았다.
한도 도달을 별도로 집계했다.
이 부하의 180초 완료는 26/48건이다.

## 2026-12-07 02:36 KST

M1 및 M3의 첫 N128 최종 시작을 검증했다.
M1의 PD/V는 Agg 대비 Final p95 25.920→17.915 s였다.
30초 완료 Goodput은 1.5996→1.6630 답/s였다.
Replay A0, B6, B7 및 보조 가드는 이 셀에서 같은 PD/V를 선택했다.
첫 시작의 정답 비열등 하한은 기준을 통과하지 못했다.

M3의 PD/V는 Agg보다 Final p95가 짧았다.
60초 완료 Goodput은 Agg가 높았다.
Replay A0와 B6은 PD/V를 선택해서 동일하게 7.31% Regret을 기록했다.
Replay 없는 A0와 B7은 이 시작의 Restricted Best인 Agg를 선택했다.
이 수치는 한 시작씩의 중간 감사다.
자료는 `review/m1_held_r1_audit_0217`과 `review/m3_held_r1_audit_0222`에 있다.

M2의 생성형 검증 보정 9개 Arm을 완료했다.
두 Beam 부하에는 180초 적격 배치가 없었다.
QPS 0.09의 PD/V는 43/48건이었다.
240초 감도는 별도 기록했다.
GPU 4–7에서 4GPU의 실제 Match Replay를 시작했다.
M1은 세 번째 N128 시작, M3은 두 번째를 실행 중이다.
M4 원래 예약이 GPU를 잡기 전에 잠금 시한으로 끝날 경우를 대비해 같은 Suite의 한 번 재시도를 등록했다.
재시도 대기는 `orchestration/m4_lock_timeout_retry`다.

## 2026-12-07 02:56 KST

M1 2GPU Beam의 세 번째 시작을 완료했다.
PD/V와 Agg가 모두 Warm 기준을 통과한 시작은 두 개다.
두 시작의 Final p95 비율 중앙값은 0.6939였다.
문제 단위 정답 차이는 −1.5625%p, 95% CI는 [−4.6875, +1.5625]%p였다.
원래 두 번째 시작의 JIT 실패를 보존했다.
동일한 Suite와 Seed의 한 번 재시도를 별도로 등록했다.
집계 도구는 전체 시도와 Warm 자격 짝을 별도로 출력한다.
CPU 계약 테스트 33개를 통과했다.

M1 4GPU의 N64 Match Replay에서 일곱 배치가 모두 자격을 통과했다.
기존 A0 Replay와 B6은 서로 다른 배치를 선택했다.
B7은 A0 Replay와 같은 2PD/2V를 선택했다.
N1,024 결과는 아직 수집하지 않았다.

M4 생성형 검증의 원래 대기는 GPU를 예약하기 전에 끝났다.
같은 설정과 같은 GPU의 한 번 재시도는 GPU 6–7을 예약했다.
M1 2GPU BoN Replay와 M3 2GPU Beam의 세 번째 시작은 아직 실행 중이다.

## 2026-12-07 03:04 KST

2GPU Beam의 N128 최종 Trace는 총 24개 Arm이다.
모두 원래 Receipt에 맞춰 집계했다.
M3의 세 시작에서는 Agg가 60초 완료 Goodput이 가장 높았다.
짧은 N64 Replay의 A0와 B6은 둘 다 PD/V를 골랐다.
M3 세 시작의 Regret은 7.00–12.72%였다.
두 모델을 합친 평가에서 Replay 참조와 고유 실행을 분리했다.

예약 비용 감사에서 Native Suite와 TP Suite의 GPU 필드 형식이 달랐다.
원본은 변경하지 않았다.
장치 ID를 정규화하고 봉인 및 Lease와 비교했다.
계약 테스트와 실제 Receipt에서 집계가 통과했다.

M2 생성형 홀드아웃은 원래 설계와 요청 Seed를 유지했다.
Core Bundle로 봉인한 후 GPU 4–5에 예약했다.
Broad Fit의 GPU 미예약 대기는 `broader_models_v15`로 교체했다.
M2를 중복 기동하지 않는다.
M4 및 6GPU는 서로 겹치지 않는 집합에 대기한다.
보정 Lease가 07:12 KST까지 없으면 누락을 기록하고 이용 가능한 보정으로만 별도 Bundle을 만든다.

## 2026-12-07 03:12 KST

M1 BoN4 최종 시작은 네 배치 모두 30초 안에 128/128건을 검증했다.
Agg DP2가 Final p95 13.909초와 2.4239답/s로 가장 좋았다.
Replay가 있어도 A0, B6 및 B7의 선택은 바뀌지 않았다.
세 독립 시작 또는 지속 용량의 증거는 아니다.

GPQA 품질 Screen의 GPU 미예약 대기를 교체했다.
원래 Native Suite, Seed 및 Calibration Manifest를 유지한다.
M2 종료 뒤 GPU 4–5의 별도 Scope에 예약했다.
같은 세 Arm을 동일 물리 GPU에서 비교한다.
Held-out Science는 검증 완료 및 정확도 보류선을 확인한 뒤에만 사용할 수 있다.
등록 내용은 `design/core/science_validity_screen_scope.json`에 있다.

## 2026-12-07 03:29 KST

동일 상주의 4GPU 대조에서 후속 생성 의존성을 다시 계측했다.
한 V에서 자체 생성 없이 Blocking V만 기다린 요청 시간 비중은 77.10–77.31%였다.
두 V에서는 9.70–10.51%였다.
같은 내부 구간에서 적어도 한 Native Generation Stream은 계속 열려 있었다.
물리 D Idle의 수치가 아니다.

3GPU 과부하에서 2PD/1V의 같은 Gate 비중은 78.63%였고 1PD/2V는 0.96%였다.
앞 배치는 V Queue가 길었다.
뒤 배치는 G Queue가 길었다.
동일 Arrival Trace지만 Replica가 다른 배치 대조다.
`feedback_residency.py`의 SHA 결합 감사에서 확인했다.
계약 테스트 35개가 통과했다.

M1 N512 홀드아웃이 실행 중이다.
GPU 미예약 상태인 3GPU Replay 대기는 6GPU Match 예약까지 유예했다.
04:45 KST가 되면 예약과 무관하게 원래 대기를 자동 재개한다.
어떤 실제 실험도 이 조치로 중단하지 않았다.

## 2026-12-07 03:48 KST

M1 2GPU N512 홀드아웃을 완료했다.
네 배치는 모두 측정 자격을 통과했으나 `UNSTABLE_OBSERVED`였다.
PD/V는 N64 Replay에서 64/64건을 30초 안에 검증했다.
같은 Offered QPS에서 실제 N512의 PD/V는 269/512건이었다.
실측 적격 배치가 없어 Regret은 정의하지 않는다.
A0와 A0 Replay 및 B6은 부적격 배치를 골랐다.
B7과 보조 가드는 서로 같게 보류했다.
A6/A7 및 A13/A14도 사전 예측에서 보류했다.
Gate 기능의 추가 이득과 보류 자체를 구분한다.
자료는 `review/auto_m1_sustain_2g`에 있다.

M3 튜닝 BoN4의 4 Arm도 완료했다.
Agg가 Final p95 23.025초와 1.7217답/s로 가장 좋았다.
이미 M3 N512 홀드아웃을 시작했다.
GPU 0–1에서는 M1 튜닝 Beam Replay를 실행한다.
원래 R2의 정확한 재현은 같은 GPU가 풀릴 때까지 대기 중이다.
M2와 M4의 생성형 측정도 정상 예약에서 실행 중이다.

넓은 GPU 집합의 교차 비교를 위해 `matched68_reservation_priority`로 대기 순서를 갱신했다.
미예약인 3GPU Replay, 4GPU 장시간 최종 시작 및 6GPU 압력 대기만 잠시 보류했다.
실제 8GPU Match 예약 또는 05:12 KST에 자동 재개한다.
이후 `broader_models_v15`는 07:12 KST를 보정 Lease 수집 시한으로 사용한다.
모델과 Trace의 봉인은 바꾸지 않았다.
앞서 고정한 10개의 봉인에서 Runtime 소스 SHA를 다시 확인했다.

## 2026-12-07 03:52 KST

M2 ThinkPRM의 N48 최종 홀드아웃을 완료했다.
180초 완료는 Agg 42건, PD/V 45건, PV/D 47건이었다.
PV/D가 적격 Restricted Best였다.
A0는 부적격 Agg를 선택했다.
A1은 PV/D를 선택했다.
B6의 역사 Short 기준 및 B7과 가드는 PD/V를 선택했다.
한 번의 시작이라 A1을 새 주 모델로 채택하지 않는다.
M4에서 같은 A1의 예측을 볼 보조 기준을 실측 전에 등록했다.

M2가 GPU 4–5를 반환한 뒤 M4 GPQA 품질 Screen이 그 GPU를 예약했다.
다른 실험과 같은 GPU를 동시에 사용하지 않도록 Lock으로 관리한다.

## 2026-12-07 04:14 KST

8GPU 초기 확장 보정은 04:00 KST의 Lock 시한까지 GPU를 예약하지 못했다.
실행 시작과 GPU 실측은 없다.
같은 Trace의 6/8GPU 비교와 별도 N1,024 압력 보정은 원래 대기에서 계속 진행한다.

M1 Beam R2의 한 번 정확 재실행을 완료했다.
같은 요청 Trace 및 설치 설정을 확인했다.
PD/V에서 같은 `_topk_topp_kernel`의 측정 중 JIT가 다시 발생했다.
재실행도 성능 자격에 넣지 않는다.
기존 실패와 나머지 두 적격 쌍을 유지한다.
추가 재시도는 없다.
자료는 `review/auto_m1_repeat_beam/qualification_repeat.json`이다.

M4 GPQA 품질 선별을 완료했다.
CoT 및 BoN2는 각각 10/24건, Beam2는 8/24건이 정답이다.
Beam2는 품질 보류선과 JIT 기준에 실패했다.
BoN2만 별도 N32 Science 홀드아웃을 등록했다.
M5 최종 측정 뒤에만 GPU를 기다린다.
이는 Science 품질 보존의 최종 증거가 아니다.

## 2026-12-07 04:18 KST

M3 2GPU N512 독립 장시간 대조를 완료했다.
Warm 자격을 갖춘 세 배치가 모두 관측 불안정이었다.
P/DV는 JIT 때문에 진단으로 남겼다.
같은 Offered QPS의 N64에서 Agg는 64/64건을 60초 안에 끝냈다.
독립 N512에서는 144/512건이었다.
실제 도착률도 2.037에서 2.771 req/s로 달랐다.
A0와 실제 K=3 Replay의 두 정책은 Agg를 골랐다.
B7 및 보조 가드는 역시 둘 다 보류했다.
자료는 `review/auto_m3_sustain_2g`다.

미예약 SPEX-style 대기는 8GPU 우선 구간 뒤로 옮겼다.
원래 모델, Trace 및 실행 설정을 유지한다.
새 대기는 M5의 필수 최종 측정 Receipt 뒤에만 실행한다.
연구 GPU를 잡은 작업을 종료하지 않았다.

## 2026-12-07 04:36 KST

M1의 사전 튜닝 Beam 대조를 완료했다.
N128의 PD/V는 Agg보다 Final p95가 30.89% 짧았다.
완료 Goodput은 0.64% 높았다.
같은 시작의 정답 CI는 [−2.3438, +5.4688]%p였다.
이 한 시작은 −3%p 비열등 하한을 넘었다.
공통 설정의 실패나 독립 시작 수를 바꾸지 않는다.
사전 튜닝 대조에서도 B6, B7과 A0 Replay는 같은 PD/V를 골랐다.

GPU 0–5에서 6GPU의 같은 Trace 비교를 완료했다.
N128의 4PD/2V p95는 17.579초였다.
Agg는 21.835초, Full PDV는 19.688초였다.
세 배치 모두 128/128건을 30초 안에 검증했다.
짧은 Trace이므로 지속 Capacity는 불확실하다.
GPU 0–5에서 6GPU N1,024 압력 보정을 시작했다.
GPU 6–7의 M4는 남은 PV/D 보정을 실행 중이다.

대기한 4GPU 같은 Trace 작업은 8GPU 예약 구간을 방해하지 않도록 유예했다.
실행 중인 Scope와 봉인 설정은 바꾸지 않았다.
자동 복귀는 `orchestration/scale_pressure_matched4_companion`이다.
같은 Trace의 전체 집계는 8GPU 완료 Receipt 뒤에 실행한다.

## 2026-12-07 04:52 KST

M4 ThinkPRM Math 보정의 9개 Arm을 완료했다.
Warm 및 JIT 기준을 모두 통과했다.
BoN2 QPS 0.13의 세 배치는 180초 안에 48/48건을 검증했다.
같은 도착 Trace의 PD/V만 `STABLE_OBSERVED`였다.
Agg는 `UNSTABLE_OBSERVED`, PV/D는 `CAPACITY_UNCERTAIN`이었다.
Beam의 두 부하에서 180초 적격 배치가 없었다.
이 결과는 M4 최종 홀드아웃이 아니라 보정이다.
자료는 `review/m4_gen_complete_0449`다.

GPU 6–7은 승인 Burner로 복귀했다.
GPU 0–5의 N1,024 보정은 네 배치 가운데 두 배치를 마쳤다.
8GPU 같은 Trace와 다음 압력 보정은 전체 GPU가 풀릴 때 실행한다.
3GPU 및 4GPU의 미예약 대기만 조정했다.
공통 보정과 최종 Held-out은 계속 분리한다.

## 2026-12-07 05:02 KST

6GPU N1,024 압력 보정의 네 배치를 모두 완료했다.
네 배치가 Warm 기준과 유한 관측 안정 조건을 통과했다.
QPS 5.65, 실제 5.790이다.
4PD/2V의 p95는 Agg 대비 28.620→19.164초였다.
완료 Goodput은 5.1021→5.3595답/s였다.
정답 Goodput은 3PD/3V가 가장 높았다.
한 시작씩의 보정이며 최대 지속 용량이나 95% Decode SLO의 증거는 아니다.
마지막 6GPU에서 반환한 GPU와 오른쪽 GPU를 합쳤다.
8GPU 같은 Trace를 05:00 KST에 실제 예약했다.
이후 별도의 8GPU 압력 보정을 먼저 예약한 뒤 3/4GPU 대기를 복귀한다.
자료는 `review/auto_pressure6`이다.

## 2026-12-07 05:06 KST

8GPU에서 동일 Trace의 첫 Agg Case를 실제로 완료했다.
나머지 두 Case를 계속 실행한다.
8GPU의 별도 QPS 6.75·N1,024 원자료는 아직 없다.
Core Bundle의 보정에는 2, 3 및 4GPU만 들어 있었다.
이 Bundle로 8GPU 압력 보정의 후보 네 개를 실행 전에 예측했다.
A0, A1, A4, A6 및 A14는 Agg를 골랐다.
이는 새 GPU 예산으로의 사전 예측 진단이다.
향후 Broad Bundle의 최종 홀드아웃과는 별개다.
봉인은 `design/scale_eight_precalibration_forecast.json`이다.

별도 8GPU 압력 Receipt를 확인하는 평가 대기는 `collect_pressure8_and_budget_transfer`다.
3/4GPU 미예약 대기는 8GPU 압력 예약 때 자동 재개한다.
6GPU 대조, 생성형 M4 보정 및 GPU 잠금 실패의 Receipt는 보존했다.

## 2026-12-07 05:13 KST

8GPU 같은 Trace의 세 Case를 모두 완료했다.
모두 Warm 및 JIT 기준을 통과했다.
8GPU 5PD/3V p95는 17.273초였다.
같은 예산의 Agg는 20.902초였다.
같은 Trace의 6GPU 4PD/2V는 17.579초였다.
8GPU의 요청당 예약 GPU 시간은 6GPU보다 높았다.
이 비교는 N128 유한 부하다.
자료는 `review/auto_same_trace_scaling`이다.

GPU 0–7에서 이어서 8GPU N1,024 압력 보정을 예약했다.
미예약이었던 3GPU Replay, 4GPU 장시간 최종 시작 및 4GPU 같은 Trace 대기는 자동 복귀했다.
어떤 실제 실행도 중단하지 않았다.
8GPU의 압력 보정이 종료되면 Core의 작은 GPU 실험과 Broad 재보정이 진행된다.

## 2026-12-07 05:29 KST

QPS 6.75의 8GPU N1,024 압력 보정은 같은 물리 집합에서 실행 중이다.
Agg 및 6PD/2V의 원본 Trace를 작성했다.
나머지 두 Arm은 아직 마치지 않았다.
Broad Fit은 이 보정의 최종 Receipt를 기다린다.
이 Queue는 Core의 최종 결과를 Fit에 넣지 않는다.

8GPU 무프로파일 예측의 비교 도구는 `budget_transfer_audit.py`다.
준비한 Suite SHA와 예약 시각을 확인한다.
실측 시각이 봉인 이후인 경우만 결합한다.
Broad의 이후 최종 홀드아웃과 이 보정 대조를 분리한다.
특히 실제 6/8GPU 자료 없이 봉인한 예측이라는 조건을 기록했다.

## 2026-12-07 05:42 KST

8GPU N1,024 압력 보정이 종료됐다.
모두 GPU 0–7, M1 Beam 4·검증 간격 1, Offered QPS 6.75다.
실제 도착률은 7.112 req/s다.
네 배치가 Warm과 JIT 검사에 통과했다.
Agg, 5PD/3V, 6PD/2V 및 Full 2P/4D/2V의 Final p95는 각각 27.482, 19.262, 33.655 및 33.828초였다.
5PD/3V는 Agg보다 p95가 29.91% 낮고 30초 완료 Goodput이 4.15% 높았다.
두 배치는 `STABLE_OBSERVED`였다.
그 결과는 보정에 쓰는 한 시작씩의 측정이다.
어느 배치도 95% Interactive Decode 기준을 충족하지 못했다.

별도 사전 예측의 A0는 Agg를 골랐다.
관측된 적격 최고 배치 기준 Regret은 3.99%였다.
A6/A14도 Agg를 골랐으나, 선택한 배치의 Queue 성장 예측은 +44.48%였다.
같은 내부 창에서 관측한 미종료 요청의 순 변화는 −0.28%였다.
이 진단에서 8GPU의 절대 용량이나 개선된 모델을 입증하지 못했다.
원본은 `m1_cal_pressure_8g`다.
예측의 시각과 SHA를 검사한 비교는 `review/auto_pressure8/zero_budget_audit.json`에 있다.

첫 Core 3GPU Replay와 4GPU 동일 Trace 보정을 각각 물리 GPU 0–2와 4–7에서 시작했다.
4GPU의 Core 장시간 실험은 같은 오른쪽 집합을 기다린다.
나머지 GPU 3에서만 승인 Burner가 실행 중이었다.

## 2026-12-07 05:46 KST

05:43 KST에 Broad의 추정 값을 다시 적합했다.
Core가 고른 A0 가족을 그대로 유지했다.
Native 보정 321개, 개발 106개 및 별도 대조 80개를 사용했다.
개발 28셀 중 20셀에 측정한 적격 배치가 있었다.
Broad의 부하 보정에는 6/8GPU 자료와 M4의 늦은 개발 결과가 들어 있다.
Core의 최종 Held-out 및 최종 Replay는 넣지 않았다.
Broad Bundle SHA-256은 `30acf5758d1501d00266cd58b22eafd5d88ee4a390e6fd5ece569d0e238dd4ea`다.

독립 6GPU M1, 2GPU M4, 독립 8GPU M1 및 4GPU M5의 봉인을 모두 만들었다.
6GPU M1과 2GPU M4는 물리 집합이 겹치지 않는다.
두 시작의 종료 후 독립 8GPU를 실행한다.
4GPU M5는 그 뒤다.
이 네 셀의 B6는 역사적 짧은 보정만 사용한다.
Core의 Matched Native Replay와 강도를 구분한다.

독립 8GPU의 선점을 피하도록 3/4GPU 후속 Replay 중 미예약 대기만 잠시 보류한다.
대기 중인 선행 Receipt가 없는지와 해당 PID의 GPU Lock이 없는지를 함께 검사한다.
자동 복귀는 독립 8GPU 예약 시점 또는 08:30 KST 중 먼저 오는 시점이다.
실행 중인 GPU 작업은 보류하지 않는다.
예약 근거는 `orchestration/broad_capacity_priority_v1`이다.

05:45 KST까지 닫힌 86개 Scope의 예약 합은 102.103 GPU-hours다.
진행 중인 Scope의 예약 시간은 이 합에 아직 없다.
Broad 모델에 연결한 전체 Scope 예약은 78.079 GPU-hours다.
별도 전용 Profile은 1.458 GPU-hours다.
Native 입력 Client 시간은 60.796 GPU-hours다.
이는 Core와 겹치는 측정이 있으므로 두 모델의 비용을 합하지 않는다.
출처: `review/broad_budget_at_0545/budget.json`.

## 2026-12-07 05:50 KST

4GPU의 동일 Trace 세 Arm을 완료했다.
2, 3, 4, 6, 8GPU의 총 14개 Arm이 같은 128요청 및 도착 Hash를 사용했다.
모두 Warm과 JIT 기준을 통과했다.
4GPU 2PD/2V의 p95는 18.833초였다.
Agg DP4의 24.805초보다 24.07% 낮았다.
완료 Goodput은 2.2179에서 2.3785답/s로 높아졌다.
4GPU 최선에서 6GPU 최선으로 바꾼 같은 부하의 완료 Goodput 차이는 +0.61%였다.
GPU 시간은 유효 응답당 1.682에서 2.507 GPU-s로 늘었다.
측정한 부하의 유한 대조다.
범위와 원본은 `review/all_same_trace_0549/runs.json`에 있다.

Core 4GPU의 실제 장시간 시작은 05:49 KST에 GPU 4–7을 예약했다.
3GPU는 같은 시간에 미측정 후보의 짧은 Replay를 계속한다.

## 2026-12-07 05:54 KST

장시간 Trace의 등록 관측 상태를 다시 계산했다.
동일 Trace에서 세 내부 창의 시작과 끝만 조합 아홉 가지로 바꿨다.
8GPU의 Agg 및 5PD/3V는 각각 6/9 조합에서 안정, 3/9 조합에서 불확실했다.
6GPU QPS 5.65의 네 배치는 각각 9/9 조합에서 안정이었다.
이 결과는 관측 경계의 민감도다.
새 시작의 독립 반복이나 공식 판정 변경이 아니다.
출처: `review/window_sensitivity_0550`.

GPU 3을 사전에 등록한 단일 GPU 대조에 사용한다.
Native V는 고정 실제 Scoring Candidate를 같은 수와 같은 평균 도착률로 받는다.
고른 도착과 0.50초 단위의 묶인 도착만 바꾼다.
이 대조는 별도 Generator가 같은 GPU에 상주하지만 실행하지 않는 조건이다.
Live Search 또는 최종 Placement의 성능으로 사용하지 않는다.

## 2026-12-07 06:05 KST

GPU 3의 고정 Scoring 대조를 완료했다.
120후보/s의 일정 도착 p95는 73.79–83.29 ms였다.
0.50초 묶음 도착의 p95는 408.23–412.12 ms였다.
두 조건은 각 Arm당 450 Group, 입력 793,368 Tokens 및 3,600개 후보를 사용했다.
모두 30초 관측 끝 전에 완료했다.
평균 Native Queue는 일정 도착 0.030–0.033 ms 및 묶음 도착 104.69–105.51 ms였다.
이는 단일 서버 시작의 고정 Trace다.
추가 D 작업의 간섭 여부는 다른 고정 대조에서 확인한다.
두 대조는 배치 모델 Fit에 넣지 않는다.
출처: `m1_fixed_replay_v_arrival_burst_g3` 및 새 대조 `m1_fixed_replay_v_arrival_burst_decode_g3`.

Core 3GPU의 짧은 Native Replay는 일곱 Arm을 제출했다.
Full 및 P/DV Arm 두 개는 Warm/JIT 합격으로 셀 수 없다.
K=3 및 K=5의 A0 Replay와 B6은 모두 2PD/1V를 선택했다.
Replay 없는 A0는 Agg, B7은 PV/PV/D였다.
06:03 KST 이후 같은 GPU에서 독립 N1,024 장시간 일곱 Arm을 시작했다.

4GPU 선택의 독립 확인 두 시작을 별도 봉인했다.
기존 K=3 선택 2PD/2V, B6 선택 PV/PV/D/D 및 Agg만 반복한다.
원래 7개 배치와 같은 Restricted Best 집합이 아니다.
새 Arrival Seed는 927444와 927631이다.
추가 두 실행의 결과를 모델 적합에 쓰지 않는다.
동일 시작에 이들을 다시 측정해 전체 후보 Regret을 채우지 않는다.
봉인: `design/sustain_4g_choice_confirmation/confirmation.json`.
SHA-256은 `792bc5f315450d9477e6e62d2c6cd9181a5cce96d83a634182dc248ffce6526e`다.
Broad M5 정상 종료 후 예약 시간 안에서만 실행한다.

Broad 8GPU와 M5의 원래 GPU 대기는 약 08:31 KST에 만료할 수 있다.
GPU 예약 이전 Timeout이며 Native 결과가 없는 경우만 같은 봉인으로 다시 요청한다.
이미 실행한 경우에는 실패, SLO 또는 품질 결과에 따른 자동 재실행을 허용하지 않는다.
후속 예약 조건은 `orchestration/broad_timeout_only_retry`다.

## 2026-12-07 06:21 KST

Core 4GPU의 첫 Agg, 3PD/1V 및 2PD/2V Arm을 완료했다.
실제 도착률은 4.426 req/s다.
2PD/2V의 Final p95는 Agg 대비 30.674→19.571초였다.
30초 유효 완료는 967→1,024/1,024건이었다.
고유 문제 384개에 대한 품질 차이는 +0.26%p, 95% CI [−1.30, +1.78]%p였다.
이 시작의 품질 하한은 −3%p보다 높았다.
아직 B6가 고른 PV/PV/D/D는 끝나지 않았다.
집계 `review/core4_partial_r1_0613`는 부분 집계다.

4GPU 반복 계획의 사전 검사에서 재정렬한 첫 Arm에 Port 필드가 없음을 확인했다.
GPU를 예약하지 않았다.
같은 Port를 새 첫 Arm에 붙여 별도 봉인했다.
기존 봉인 파일과 최초 4GPU 실험은 그대로다.
새 SHA-256은 `e10c5e0c217bc4454cda2d67ab6480051ce43fe296358075fae87464fccf3edc`다.
원본과 실행은 `design/sustain_4g_choice_confirmation_v2` 및 `orchestration/choice_confirmation_4g_v2`다.
두 반복의 사전 검사는 통과했다.
오래된 CPU 대기만 중지했다.
현재 우선 예약은 `orchestration/m5_confirmation_priority_v3`다.
등록한 큰 GPU Scope나 실제 실험에 신호를 보내지 않았다.

같은 V 자료에서 Generator 실행을 켜면 Scoring p95가 일정 도착 65.51–66.64 ms에서 6.09–6.24초로 늘었다.
다른 Native 시작에서 HTTP 연결 재사용을 꺼도 75.51–79.03 ms에서 6.10–6.24초였다.
연결 재사용을 끈 실행에서 유효 완료는 여덟 Arm 모두 450/450 Group이었다.
이는 고정 Scoring 및 Generator Trace의 실측이다.
실제 배치 선택의 Live Search 성능이 아니다.
관련 원본은 `m1_fixed_replay_v_arrival_burst_decode_g3` 및 `m1_fixed_replay_v_arrival_close_http_g3`다.

## 2026-12-07 06:40 KST

Core 4GPU의 B6 선택 Arm까지 실제로 완료했다.
PV/PV/D/D의 p95는 25.383초 및 완료 Goodput은 4.0668답/s였다.
2PD/2V는 19.571초 및 4.1821답/s였다.
동일 Trace에서 p95 차이는 −22.90%, 완료 Goodput 차이는 +2.84%였다.
384문제 Paired 품질은 +0.52%p, 95% CI [−1.22, +2.17]%p였다.
B7도 2PD/2V를 선택했다.
두 배치 모두 Interactive Decode 95% 기준에는 미달했다.
4GPU의 마지막 Arm은 이번 시각에 실행 중이다.

Core 3GPU N1,024의 첫 두 배치를 확인했다.
Agg는 931/1,024건을 30초 안에 검증했다.
2PD/1V는 894/1,024건이었다.
N64의 matched Replay에서 A0와 B6는 2PD/1V를 골랐다.
독립 N1,024의 이 선택은 부적격이다.
B7이 고른 PV/PV/D 등은 당시 아직 실행 중이었다.
부분 집계는 `review/core3_partial_r1_0622`다.

GPU 3의 낮은 80후보/s 부하를 별도 확인했다.
Generator 활성 Arm에서 2,392–2,400/2,400 V 후보가 30초 안에 끝났다.
120후보/s의 같은 활성 Generator 설정에서는 2,840–2,864/3,600개였다.
Native Host의 유효 용량과 Tail이 입력 속도에 따라 달라지는 반례다.
최대 용량의 경계를 구한 것이 아니다.
실제 Live Search의 Worker별 V Burst 분포도 `review/live_scoring_arrivals_0632`에 보존했다.
해당 분포를 미래 예측의 입력으로 사용하지 않았다.

중간 Figure 36개 및 Viewer 10개 Decision View의 DOM 검사에 통과했다.
자료: `review/visual_preflight_0637`.
버전 고정 코드의 검증 결과는 아직 변경하지 않았다.

## 2026-12-07 06:50 KST

Core 4GPU N1,024 일곱 Arm의 독립 평가를 모두 수집했다.
세 배치만 현재 30초 Reasoning 적격과 관측 안정 조건을 함께 통과했다.
측정 후보 한정 최선은 2PD/2V다.
K=3 및 K=5에서 A0 Replay의 Regret은 0%, B6은 2.76%였다.
B7, 경험적 별도 가드 및 고정 B1의 Regret은 0%였다.
두 정책이 Agg를 고른 K=1의 Regret은 6.53%였다.
Core 4GPU 집계는 `review/collect_core_sustain4_confirm`이다.

오른쪽 4GPU Scope는 종료했다.
Broad M4가 GPU 6–7을 실제로 예약했다.
GPU 4–5에는 짧은 Dynamic Branching 대조를 등록했다.
M1의 Beam 및 prior Branching Controller를 두 배치에서 64요청으로 실행한다.
이후 두 GPU는 Broad 6GPU 예약에 합류한다.
새 Branching 대조는 `m1_new_branching_transfer_2g`이며 고정한 모델의 Fit이나 공식 Regret에 넣지 않는다.

## 2026-12-07 07:09 KST

Core 3GPU의 장시간 일곱 Arm이 실제 종료했다.
`collect_core_sustain3_confirm`과 전체 Core 중간 집계가 봉인 기준으로 수집 중이다.
GPU 0–2를 반환한 뒤 Broad M1 6GPU가 GPU 0–5를 실제 예약했다.
GPU 6–7에서는 Broad M4가 계속 실행 중이다.
이 시점에는 여덟 GPU 모두 실제 연구 Scope에 있다.
Broad 8GPU는 두 종료 Receipt를 기다린다.

오른쪽의 Branching 대조는 네 Arm을 모두 완료했다.
Branching 두 Arm의 Fanout 4 사용은 29/1,718 및 28/1,714였다.
모든 Arm이 64/64건을 유효 검증했다.
Agg Beam의 측정 중 JIT 8건은 진단으로 분리했다.
Scope와 원본은 `m1_new_branching_transfer_2g` 및 `review/new_branching_transfer_0701`에 있다.

4GPU의 K=3에서 정책별 짧은 예약 비용은 A0 0.652 및 B6 0.670 GPU-hours였다.
두 정책의 Arm 세 개는 모두 자격을 통과했다.
전체 K=5의 고유 합집합 예약은 1.567 GPU-hours였다.
3GPU K=3의 A0 세 Arm은 모두 적격 계측이었다.
B6 세 Arm 중 두 Arm만 Warm/JIT 합격이었다.
이 비용은 `review/core34_budget_0650`에 있다.

M4의 처음 끝난 Agg의 180초 유효 완료는 36/48건이었다.
48건 모두 이후 유효 완료됐다.
다른 두 배치의 결과는 아직 누락이다.
첫 Arm을 전체 M4의 판정에 쓰지 않는다.
원본 부분 집계는 `review/m4_broad_partial_0702`다.

## 2026-12-07 07:16 KST

Core 3GPU 일곱 배치의 독립 집계를 완료했다.
Agg만 30초 Reasoning 적격이었다.
Replay 없는 A0와 A14는 Agg를 골랐다.
B6 및 A0 K=3는 부적격 2PD/1V를 골랐다.
B7 및 가드는 부적격 PV/PV/D를 골랐다.
자료는 `review/collect_core_sustain3_confirm`이다.

Core 중간 통합의 K=3 표는 14개 시작, 그중 적격 배치가 있는 12개 시작이다.
Replay 없는 A0는 1/12의 적격을 놓쳤고 p95 Regret 48.59%였다.
A1은 0/12, p95 6.00%, Worst 6.53%였다.
B7은 2/12를 놓쳤고 p95 100%였다.
A1과 A0의 선택 차이는 M2 한 시작이다.
이는 한 조건에서의 추가 Search Feature 이득이다.
A0 가족은 고정했다.
자료는 `review/core_batch1_snapshot/r3/evaluation.json`이다.

M2 A1의 추가 확인은 다른 문제 48건과 같은 Offered QPS 0.105를 사용한다.
원래 M2 최종 집합과 문제 Hash가 하나도 겹치지 않는다.
A0 Agg, A1 PV/D 및 B7 PD/V를 같은 물리 GPU 4–5에서 비교하는 설계다.
M5와 4GPU의 추가 두 시작을 모두 완료한 뒤 09:56 KST 이전 GPU가 가능할 때만 실행한다.
새 확인은 주 Core 집계와 분리한다.
사전 확인은 통과했다.
봉인 SHA-256은 `7dd49e01948cd7cd25c202f3feb437fa005499a4e7e9c0cd966ede19d7832ddb`다.

## 2026-12-07 07:19 KST

Broad M4의 Agg 및 PD/V는 두 Arm 모두 Warm과 JIT를 통과했다.
실제 도착률은 0.1083 req/s다.
Agg의 180초 유효 완료는 36/48건이며 p95는 234.508초였다.
PD/V의 180초 유효 완료는 46/48건이며 p95는 163.861초였다.
둘 다 결국 48/48건을 검증했다.
A0 및 A1은 사전에 PD/V를 선택했다.
B6 역사 보정 및 B7은 보류했다.
마지막 PV/D가 완료되지 않아 M4에서 최선을 판정하지 않는다.
부분 집계: `review/broad_first_partial_0717`.

Broad 6GPU의 Agg는 실제 5.405 req/s에서 506/512건을 30초 안에 검증했다.
p95는 25.453초였고 관측 안정 조건을 통과했다.
다른 배치는 후속 실행 중이다.
최초 6GPU 압력 보정과 이 독립 평가를 구분한다.

Core의 장시간 14개 Arm을 관측 창 9개 조합으로 다시 계산했다.
각 Arm의 9/9개가 원래 관측 안정 판정과 일치했다.
독립 반복이 아니라 창 민감도 진단이다.
자료는 `review/core34_window_sensitivity_0711`이다.

## 2026-12-07 07:48 KST

Broad M4의 세 배치와 M1 6GPU의 여섯 배치를 모두 회수했다.
M4의 적격 최선은 PD/V였다.
A0, A1과 고정 Hybrid B1이 같은 것을 골랐다.
PV/D와의 p95는 182.535→163.861초, Goodput은 0.07818→0.08292답/s였다.
Paired 품질 CI는 −3%p 기준을 통과하지 못했다.
M4는 부하의 관측 안정성을 입증하지 않았다.

M1 6GPU의 등록 Goodput 최선은 3PD/3V의 4.7560답/s였다.
4PD/2V는 4.7368답/s였고 p95는 17.575초로 가장 짧았다.
두 배치와 Full 두 배치의 30초 분자는 모두 512/512였다.
공통 분모의 보조 진단은 네 배치가 같은 완료율임을 보여 준다.
A0와 B6은 적격 Agg를 골랐다.
A1, 고정 B1 및 B7은 모두 3PD/3V를 골랐다.
A1의 선택 변화는 B7보다 높은 성능이 아니다.

07:38 KST에 Broad 8GPU Scope가 GPU 0–7을 실제로 예약했다.
Agg Case를 끝낸 뒤 다음 Arm을 실행 중이다.
오른쪽 M5 예약 우선 Guard가 GPU를 예약하지 않은 Mixed Waiter를 중지했다.
왼쪽 Replay Waiter는 다시 진행되며 8GPU Scope의 반환을 기다린다.
6GPU 종료 Receipt는 `leases/m1_final_beam_6g_r1.json`이다.
Broad 집계는 `review/collect_broad_first_confirm`이다.
공통 분모 진단은 `review/denominator_core_batch1_snapshot` 및 `review/denominator_collect_broad_first_confirm`에 있다.
CPU Contract Test는 42개가 통과했다.

## 2026-12-07 08:00 KST

Broad 8GPU의 처음 세 Arm이 완료됐다.
처음 두 Arm에서 GPU Worker별 Warm 실행은 모두 확인했다.
Agg와 6PD/2V에서는 각각 8건과 4건의 Top-p JIT가 측정 시작 뒤에 기록됐다.
두 Arm의 Reasoning 성능은 현재 Diagnostic이다.
별도 QPS 6.75 보정의 Warm 상태를 이번 시작에 적용하지 않는다.
서버 원본과 두 Arm의 집계는 `review/broad8_partial_0754`에 있다.

8GPU 종료 이후 GPU 3에서만 Native Sampler Probe를 예약했다.
등록한 Scope는 `m1_native_sampler_bucket_g3`다.
모델 Forward와 HTTP를 사용하지 않는 Bucket 진단이다.
8GPU 시작의 측정 상태나 성능 자격을 다시 계산하지 않는다.

3GPU 장시간 Trace의 초기 N96과 마지막 N96에서 Agg와 2PD/1V의 p95 순위가 바뀌었다.
두 배치의 같은 도착 순서를 사용했다.
미종료 V RPC도 같은 Trace 안에서 함께 확인했다.
Fig. 4-C는 도착 사분위와 내부 창을 별도로 표시한다.

압축 Trace Export는 M4의 144건 및 Broad 8GPU의 2,048건으로 검증했다.
이는 전체 Raw를 덮어쓰지 않는다.
원본 SHA, Deadline 완료 수, Final 지연과 Interactive 통과 수를 확인한다.

## 2026-12-07 08:24 KST

08:18 KST에 Broad M1 8GPU의 여섯 Arm이 모두 끝났다.
5PD/3V만 측정 중 JIT가 없었다.
해당 Arm의 적격 완료는 1,022/1,024건이며 Final p95는 16.842초였다.
A0와 A1은 부적격 Agg를 골랐다.
B6, B7, 고정 B1은 같은 적격 5PD/3V를 골랐다.
초기 8GPU 집계는 `review/collect_broad68_confirm`이다.
8GPU에서 양쪽 모두 적격인 비교는 없었다.

M5는 GPU 4–7을 실제 예약했다.
GPU 0–1 및 2–3의 두 Boundary Scope도 실제 예약했다.
두 Boundary의 원래 Short Replay가 GPU를 잡기 전 대기 오류로 끝났다.
이들 최종 Native에 실제 Match Replay가 있었다고 보지 않는다.
8GPU 종료 이후로 Top-p Bucket 진단을 예약했다.
GPU 3은 현재 M3 Boundary가 사용한다.

M1 Math500, M3 AIME26 및 M3 간격 4의 세 원래 Scope는 GPU 예약 전에 종료됐다.
같은 설정, Seed, GPU 및 결정의 재시도 Receipt를 준비했다.
모든 Preflight가 통과했다.
원본이나 적합 입력은 변경하지 않았다.
실제 M3 3GPU 종료 이후의 여유가 있을 때만 재시도한다.
대기 상태는 `orchestration/left_timeout_only_retry`에 있다.

별도 8GPU 진단은 기존 봉인의 A0 및 B6/B7 배치만 다시 실행한다.
같은 Trace와 GPU에서 두 배치의 Warm을 64건과 Open-loop 구간으로 바꿨다.
원래 최종 성능 및 Regret은 유지한다.
두 4GPU 확인 및 M3 주요 검증 뒤 10:20 이전의 예약 여유가 있어야 시작한다.
진단 봉인 SHA-256은 `145054903da27b83108b2983f4a89933800e08308ac0a6e80250a55f1f24223d`다.
등록 위치는 `design/sampler_warm_recheck_8g` 및 `orchestration/sampler_warm_recheck_8g`다.

## 2026-12-07 08:45 KST

Broad M5 다섯 Arm이 모두 Warm 및 JIT를 통과했다.
예산 4GPU에서 2PD + 2V TP1의 60초 완료는 128/128건이었다.
Final p95는 26.022초, 완료 Goodput은 1.9222답/s였다.
한 TP2 V보다 p95가 19.42% 짧았다.
차상위 적격 Full의 p95는 28.421초였다.
고정 Hybrid B1과 B6이 모두 A0와 같은 배치를 골랐다.
Broad 최종 네 시작과 20개 Arm은 `review/final_broad`에 있다.

M5 종료 Receipt에는 GPU 6, 7의 Burner만 복원되어 있었다.
GPU 4, 5에 Compute Process가 없음을 확인했다.
08:44에 승인된 복원 경로로 GPU 4, 5의 Burner를 복구했다.
이후 R2 Scope가 GPU 4–7을 실제 예약했다.
R2와 R3의 집계는 `orchestration/auto_4g_choice_confirmation_collect`가 기다린다.
이 둘은 원래 일곱 배치 Regret에 중복 포함하지 않는다.

GPU 3에서 예약한 Sampler Scope는 Lock 대기만 하다 끝났다.
대기 재시도는 `orchestration/sampler_micro_wait_timeout_retry`에 있다.
기존 Interactive 3GPU의 선택 보조 Replay는 예약 전 대기 상태에서만 잠시 보류했다.
주 3GPU 시작 또는 09:04 KST에 되돌린다.
CPU Contract Test는 44개 통과했다.

## 2026-12-07 08:59 KST

Core의 두 낮은 2GPU 부하를 모두 수집했다.
M1에서 PD/V는 512/512건을 30초 안에 검증했다.
Agg는 490/512건이었다.
M1의 A0는 적격 Agg를 골랐고 B6 역사 보정은 PD/V를 골랐다.
M3에서 Agg와 PV/D는 모두 관측 안정이었다.
M3의 등록 분모에서는 Agg가 더 높았고 공통 분모에서는 PV/D가 앞섰다.
두 부하에서 A6와 A7은 적격 배치가 있어도 보류했다.
여덟 Arm의 자격과 실제 도착률은 `review/core_boundary_confirm`을 사용한다.
두 Boundary의 Native Short Replay는 미실행이다.

GPU 3의 Sampler 재시도가 실제로 완료됐다.
준비하지 않은 Split Bucket 4와 2에서 첫 호출은 1.72–1.80초였다.
세 Bucket을 준비한 대조의 첫 호출은 0.521–0.832 ms였다.
동일 Batch의 Output Mask Hash는 모두 일치했다.
합성 Logit의 동기화 Wall Time이므로 Online 성능이 아니다.
원본은 `m1_native_sampler_bucket_g3_wait_retry/physical_control.json`이다.
GPU 3의 승인 Burner가 자동 복원됐다.

왼쪽 M1 검증 간격 4의 3GPU Replay가 GPU 0–2를 실제 예약했다.
오른쪽 4GPU R2에서 2PD/2V와 PV/PV/D/D의 두 원본 결과가 먼저 돌아왔다.
R2의 Agg는 아직 실행 중이다.
독립 재현과 품질 판정은 R2/R3의 전체 Arm을 모은 후 수행한다.

Broad의 39개 영문 Figure를 `figures/broad`에 생성했다.
Broad의 압축 검증 Receipt는 20 Arm, 10,000요청을 포함한다.
원본 SHA와 별도 압축 파일은 `review/final_broad_requests.json.gz`에 있다.
Core 앞선 61 Arm, 23,184요청의 압축 Receipt는 `review/core_batch1_requests.json.gz`다.

## 2026-12-07 09:16 KST

4GPU의 확인 R2가 완료됐고 R3가 GPU 4–7을 실제 예약했다.
R2의 실현 도착률은 4.8835 req/s였다.
R2의 30초 유효 완료는 2PD/2V 1,024건, Agg 930건, PV/PV/D/D 534건이었다.
2PD/2V와 Agg는 적격이었다.
B6이 고른 PV/PV/D/D는 관측 불안정이었다.
같은 배치의 짧은 Replay도 비슷한 4.8777 req/s였으나 64/64건을 완료했다.
서로 다른 문제 및 Seed이므로 Horizon만의 인과 실험은 아니다.
R2는 `review/r2_4g_prelim_0906`, R3 이후 통합은 `review/auto_4g_choice_confirmation`이다.

왼쪽 M1의 검증 간격 4 Replay는 네 Arm을 완료했다.
A0의 직접 예측은 Agg, A0의 3개 Replay와 B6 및 B7은 2PD/1V였다.
두 짧은 정책의 세 Trial이 모두 자격을 갖췄다.
별도로 보류했던 Interactive 보조 Replay는 09:04에 다시 진행됐다.
그 보조 Scope가 잠시 먼저 GPU 0–2를 예약했다.
M1의 최종 검증 간격 4 및 M3의 3GPU Replay는 왼쪽 반환을 기다렸다.
09:17에는 M1의 최종 Scope가 GPU 0–2를 실제 예약했다.

오른쪽 우선 Mixed Replay의 원래 대기 종료 시각은 09:37:50 KST다.
R3가 실제 GPU 4–7을 보유한 동안 Science 및 SPEX의 미예약 Waiter만 잠시 보류했다.
Mixed 최종의 실제 예약 또는 09:52 KST에 두 Waiter를 복구한다.
기록: `orchestration/right_mixed_priority_optional_guard`.
실행 중인 GPU 작업은 중단하지 않았다.

Core 두 낮은 Boundary 부하의 압축 Receipt는 8 Arm 및 4,096 요청이다.
경로는 `review/core_boundary_requests.json.gz`다.

## 2026-12-07 09:30 KST

4GPU의 독립 R1/R2/R3를 모두 회수했다.
2PD/2V 및 Agg는 세 시작 모두 적격과 관측 안정이었다.
2PD/2V의 30초 완료는 모든 시작에서 1,024/1,024였다.
Agg 대비 p95 비율의 중앙값은 0.621 [0.607, 0.638]이었다.
완료 Goodput의 중앙값 비율은 1.106 [1.070, 1.119]였다.
384개 고유 문제의 Paired 품질 −0.12%p [−1.04, +0.83]은 −3%p 기준을 통과했다.
이전 Interactive Decode 95% 기준은 모든 Arm에서 미달이었다.
R2와 R3의 B6 배치는 부적격이었다.
고정 B1과 B7은 같은 2PD/2V를 골랐다.
지원하는 결론은 배치의 재현이다.
새 선택기의 우위를 입증한 결과가 아니다.
원본: `review/auto_4g_choice_confirmation`.
압축 Receipt: `review/confirmation_4g_requests.json.gz`의 별도 6 Arm, 6,144건이다.

오른쪽 Mixed Short Replay는 원래 Lock 기한 전에 GPU 4–7을 실제 예약했다.
왼쪽 M1 간격 4 최종의 일곱 Arm 중 다섯 Arm을 끝냈다.
M3 3GPU의 Replay가 왼쪽 반환을 기다린다.
왼쪽의 미예약 Interactive 최종 Waiter는 M3 진행을 우선하도록 일시 보류했다.
M3 실제 최종 예약 또는 09:56에 복원하는 Guard가 있다.
기록: `orchestration/left_m3_primary_vs_optional_final`.
오른쪽의 M2 추가 확인은 GPU 예약 전 Lock 대기 Timeout으로 종료했다.
A1의 새 Math 집합으로 Native 성능을 측정하지 못했다.

## 2026-12-07 09:43 KST

Core M1·3GPU·검증 간격 4의 일곱 Arm을 모두 회수했다.
모두 128/128건을 30초 안에 완료했다.
등록 Reasoning의 Restricted Best는 2PD/1V였다.
같은 요청의 Interactive에서는 PV/PV/D 128/128 및 PV/D/D 125/128가 적격이었다.
A0, A1 및 B7의 Interactive 선택은 모두 보류였다.
이 차이는 검증 간격을 고정한 상태에서 서비스 목적만 비교한다.
집계는 `review/core_m1_g4_confirm`이다.
`fig19c_service_profile_crossover`의 Render를 검사했다.

오른쪽 Mixed의 다섯 Short Replay Arm이 종료했다.
09:42에 Mixed 최종 N512의 일곱 Arm Scope가 GPU 4–7을 예약했다.
미예약 Science 및 SPEX Waiter를 다시 진행했다.
그 둘이 GPU를 확보했다는 뜻은 아니다.
M3의 4GPU 검증 간격 2 Replay도 오른쪽 Mixed 종료를 기다린다.
왼쪽 M3·3GPU Replay는 GPU 0–2에서 계속 실행 중이다.
M3 왼쪽 Final은 아직 시작하지 않았다.

4GPU 확인 및 Core Boundary 압축 Receipt를 모두 검증했다.
Broad의 Figure 39세트를 실제 저장했다.
Core Figure는 마지막 Core 수집 후 생성한다.
원격 실험 Branch는 09:17 확인할 때 아직 없었다.
아직 Commit 또는 Push를 하지 않았다.

## 2026-12-07 10:00 KST

M3의 3GPU Short Replay가 끝났다. 같은 GPU 0–2에서 5개 배치의 N128 최종 검증이 이어졌다.
처음 두 Arm을 수집했다. 아직 전체 배치 순위를 판정하지 않는다.
오른쪽 Mixed는 QPS 4.10과 BoN 비중 40%를 등록했다.
같은 GPU 4–7에서 N512의 일곱 Arm 중 세 Arm을 수집했다.
오른쪽 M3 검증 간격 2의 다섯 Replay Arm은 Mixed 반환을 기다린다.

4GPU 2PD/2V 확인의 30초 정답 검증 Goodput 비율 중앙값은 Agg 대비 1.027이다.
30초 완료 Goodput의 비율 1.106과 분리했다.
세 독립 시작의 품질 비교는 동일한 384개 고유 문제를 단위로 삼았다.

마지막 Core와 Broad를 분리해 수집할 배포 검증 경로를 준비했다.
원본 표와 압축 요청 Receipt의 포함 범위를 확인했다.
Core의 `fig19b`와 `fig19c` 미리보기를 확인했다.
단위 시험 44개를 통과했다.
원래 Checkout의 HEAD 및 Index SHA-256을 다시 비교했다. 변경이 없다.

## 2026-12-07 10:21 KST

M3의 모든 3GPU Arm과 M1의 모든 4GPU Mixed Arm을 수집했다.
M3의 2PD/1V는 등록 완료 Goodput에서 Agg와 0.086% 이내였다.
두 배치의 60초 완료 수는 128건으로 같았다.
M1 Mixed에서 2PD/2V의 p95는 Agg보다 18.92% 짧았다.
등록 완료 Goodput은 0.20% 높았다. 공통 분모에서는 Agg가 한 건 더 완료했다.
같은 시작의 1P/1D/2V는 V Queue가 2.636 ms였지만 D Queue는 2,168.524 ms였다.
이 차이를 순수 D 복제의 효과로 간주하지 않는다.

원래 GPU 예약을 얻지 못한 M1 Math와 M3 AIME의 정확 재실행이 GPU 0–1 및 2–3에서 각각 시작했다.
두 실험의 봉인, 요청, Seed 및 설정을 바꾸지 않았다.
Science와 SPEX-style 대기는 예약 전 Lock Timeout으로 끝났다.
M3의 4GPU 간격 2 Replay는 GPU 4–7에서 시작했다.

M3 간격 4의 기존 예약 조건이 너무 이른 상황에 대비했다.
이전 Watcher와 AIME가 끝난 뒤, GPU 2–3을 10:36 KST까지 얻을 수 있으면 같은 봉인으로 시작한다.
이전 Watcher가 시작했거나 종료가 늦으면 추가 실행하지 않는다.
추가 비교 결과를 확인하기 전 설정과 실행 순서를 고정했다.
기록: `orchestration/m3_gap4_exact_later_availability`.

## 2026-12-07 10:35 KST

M1 Math와 M3 AIME의 정확 재실행을 수집했다.
MATH-500의 84문제에서 PD/V가 가장 높은 적격 완료 Goodput을 기록했다.
같은 시작에서 A0와 A1은 Agg를 골랐다. 고정 B1과 역사 보정 B6 및 B7은 PD/V를 골랐다.
AIME 2026에서는 30개 고유 문제의 반복 N128을 사용했다.
네 배치 모두 측정 JIT는 없었지만 60초 적격 기준에 미달했다.
A1은 Agg의 V 후보 수를 1.21% 오차로 맞혔다.
D 생성 Token과 V 입력 Token은 48.56% 및 41.01% 낮게 예측했다.
이 반례의 Figure를 따로 렌더링해 확인했다.

같은 M3 간격 4의 봉인 실행이 GPU 2–3을 예약했다.
첫 Arm을 수집했다.
오른쪽 M3 간격 2의 다섯 Short Arm은 모두 Warm 및 JIT 자격을 통과했다.
같은 GPU 4–7에서 N128 여섯 배치의 Final이 시작했다.
A0 K=3과 B6 K=3은 각각 적격 Short 세 Arm을 사용했다.
실제 Final이 끝나기 전 이 선택을 성능 결과로 분류하지 않는다.

Core의 혼합 Preview에서 Replay 결정이 없는 M2를 Figure로 처리할 때의 예외를 수정했다.
선택하지 않은 Method에 0이나 보류 값을 임의로 넣지 않았다.
82개 View를 실제 DOM 테스트에서 선택했다.
보정 Bundle과 봉인한 배치 실행 코드는 변경하지 않았다.

## 2026-12-07 11:10 KST

마지막 M3의 4GPU 최종 실험을 수집했다.
같은 K=3 Short 예산에서 B6와 고정 B1이 3PD/1V를 골랐다.
A0 K=3과 B7의 2PV/2D는 등록 Goodput에서 4.15% 낮았다.
여섯 배치 모두 128/128건을 60초 안에 완료했다.

최종 Core는 23개 Native 시작, 106개 Arm 및 34,528개 Offered 요청이다.
Broad는 별도 봉인의 4개 시작, 20개 Arm 및 10,000개 요청이다.
동일한 적격 K=3 Replay 비교 13개 시작에서 두 선택기의 주요 Regret 통계가 같았다.
독립 세 번의 4GPU 2PD/2V 효과를 유지한다. 신규 선택기의 우위로 표시하지 않는다.
Core/Broad의 Figure와 실제 요청 Receipt를 저장했다.
86개 Viewer 상태와 44개 단위 시험을 검사했다.

실제 연구 예약은 139.481 GPU-hours였다.
GPU 0–7의 승인 Burner가 모두 새 Token을 생성하는 것을 확인했다.
Watch는 3,438개 표본을 남기고 종료했다.
보존 목록의 6,265개 원본을 식별했다. Git으로 옮긴 파일 2,747개를 검증했다.
출판은 새 실험 Branch에서 수행한다. 원래 Checkout의 HEAD와 Index SHA-256을 바꾸지 않았다.
