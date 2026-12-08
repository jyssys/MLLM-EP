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
