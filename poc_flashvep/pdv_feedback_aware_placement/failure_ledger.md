# 실패 및 제약 기록

이 기록은 실행 실패, 품질 실패, 진단, 미측정을 구분한다. 이전 연구 결과는 수정하지 않았다.

| 항목 | 관측 | 조치와 남은 제한 |
|---|---|---|
| 초기 3GPU 진행 파일 | 두 번째 케이스가 완료된 뒤 `FileExistsError`가 발생했다. 각 `case.json`과 원자료는 남았다. | 임시 파일을 만든 뒤 원자적으로 진행 파일을 교체한다. `--resume`은 기존 명령을 대조한 뒤 미완료 케이스만 실행한다. |
| Outcome Reward Model | 지정 후보 `Qwen/Qwen2.5-Math-RM-7B`의 공개 Hub 조회는 HTTP 401이었다. | 실제 공개 8B Skywork Reward로 변경했다. Native `/pooling`에서 Scalar 점수를 확인했다. 수학 전용 ORM과 동등하다고 주장하지 않는다. |
| Llemma7B 최초 생성기 | Native 기본 16,384-token 설정이 체크포인트의 4,096-token 한도를 넘었다. | 한도를 4,096으로 낮췄다. RoPE나 모델 설정을 바꾸지 않았다. |
| Llemma7B 두 번째 실행 | 생성 출력에 이미 `ки`가 들어 있었다. Scorer가 표식을 중복 추가했다. Beam과 BoN은 각각 0/32 완료였다. | 원본 Delimiter를 쓰고 번호를 다시 한 번만 붙였다. 고정 후보 32/32 재채점 뒤 Native Beam을 32/32 완료했다. |
| 34B Scoring 4GPU 배치의 첫 실행 | 4개 서버 배치는 모두 정상 기동했다. 12개 Client가 빈 예열 Split(`math500_followup_cal.json`, 0문제) 때문에 요청 제출 전에 종료 코드 2를 반환했다. | 같은 문제 64개와 Seed를 보존했다. 겹치지 않는 `math500_cal.json`의 16문제를 예열에 사용한다. `suite preflight`에서 각 Cohort의 크기와 분리를 확인한다. 최초 실행은 성능에 포함하지 않는다. |
| 초기 ThinkPRM | GPQA에서 Raw Score 생성은 완료했다. 일부 후보가 Yes/No 판정을 반환하지 않았다. | 누락이 있는 요청을 적격 검증에서 제외한다. 판정 누락과 출력 Cap을 따로 센다. 초기에 계산한 Verified Goodput을 적격 결과로 사용하지 않는다. |
| PRM Profiler | 12개 독립 배치 조건 중 9개가 5% 오버헤드 기준을 통과하지 못했다. | 3개 장문 배치만 물리적 조건부 근거로 사용한다. 나머지 Kernel 수치는 진단이다. |
| ThinkPRM Live GPU 계측 | 첫 비계측 16건은 완료했다. Nsight의 Graph Node Capture를 켠 Arm은 완료하지 못했다. | 소유한 계측 프로세스만 중단했다. 비계측 Client 및 Native Counter를 보존했다. 물리 V 사용률은 이 세션에서 보고하지 않는다. |
| 코딩 평가 | 초기 Chroot의 `setpriv`는 내부 `/proc`가 없어 실패했다. | 새 PID Namespace의 읽기 전용 Procfs를 마운트했다. 호스트 Home이 보이지 않고 Capability가 0임을 검증했다. 숨겨진 공식 테스트는 평가하지 않는다. |
| Figure 환경 | 별도 분석 Python에는 Transformers가 없었다. | Plot은 Raw JSON과 표만 읽는다. 모델 런타임은 필요하지 않다. |
| 원본 TriInfer | 확인한 공개 GitHub Commit은 안내 문서와 라이선스만 제공한다. | 검색 템플릿과 보정 순위의 일부만 구현한다. 원 논문 방법 전체로 표기하지 않는다. |

초기 Token 단락에 Markdown 구분선만 포함된 경우를 확인했다. 이 결과의 초기 통계와 수정한 Held-out 정책을 분리한다.
## 후속 진단의 실패

- `think_priority4_smoke`: 준비 서버가 생성기를 올리는 동안 앞 그룹의 GPU 7 Burner 복구가 겹쳤다. V 기동 시 8.81/79.19 GiB만 비어 있었다. 런타임은 41.18 GiB를 요구했다. 이 기동 실패는 Priority Runtime의 비호환이 아니다. 앞 그룹 두 곳의 종료를 확인한 뒤 같은 실행을 반복했다. `think_priority4_smoke_retry`는 4/4건을 완료했다. 6개의 논리 V 호출 중 한 호출은 Priority −1을 사용했다.
- `prof_warm_d`: 준비와 첫 비계측 Cohort는 완료했다. 계측 Client는 2분 동안 측정 파일을 완성하지 못했다. 관측 중 D의 토큰 진행이 멈췄고 P가 일부 NIXL Lease를 만료시켰다. 소유를 확인한 계측 Client만 중단했다. 미계측 시스템의 원인으로 일반화하지 않는다. 원자료의 `failure.json`에 디바이스와 프로세스 확인을 기록했다.
- 후속 예약 4개의 GPU 소유 확인이 새 Worktree에서 운영 모듈을 찾지 못했다. 대기 스크립트는 `ModuleNotFoundError`로 승인 조건을 넘지 못했다. 소유를 확인한 대기 Shell 4개만 종료했다. 소유 확인을 원본 Checkout에서 수행하도록 수정한 뒤 같은 실험을 다시 예약했다. 실행 중인 Native 서버와 기존 원자료는 그대로 유지했다.
- `floor3_left/r1`: Loopback Port 검사에서 `OSError: [Errno 98] Address already in use`를 반환했다. Client 요청을 제출하지 않았다. 실패 기록을 보존하고 나머지 시작을 실행했다. 같은 GPU, 설정, Seed를 사용하는 `floor3_retry_left`를 다른 Port에 예약했다. 다른 서버 또는 Process를 종료하지 않았다.
- `scale_confirm4_left/gen3_v` 및 `scale_confirm4_right/gen2_v2`의 첫 기동도 같은 Port 오류로 종료됐다. 두 Arm은 요청을 제출하지 않았다. 시작 전 실패만 새 Port에서 재실행한다. 완료한 Arm 및 그 실패 요청은 다시 측정해 교체하지 않는다.
- `feedback_density4_right/gen3_v1/blocking`은 준비 요청 한 건의 실패로 실제 측정을 시작하지 않았다. 새 Native 서버에서 차단, 일부 해제 및 전체 해제를 모두 재실행했다. 세 Arm의 실제 제출 작업 및 도착 해시가 일치했다. 원래의 준비 실패와 재실행 성능을 별도로 보존했다.
- `feedback_think_mechanism4_left/gen2_v2/blocking`의 첫 시도는 11/12건만 완료했다. 예외 그룹의 하위 원인은 처음 기록하지 못했다. 실패를 포함한 원자료를 보존하고, 새 서버의 같은 세 의존성 조건에 하위 예외 기록을 추가했다. 첫 시작의 불완전한 차단 Arm을 완료한 다른 Arm과 짝짓지 않는다.
- `scale_invariant4_left`에서는 Batch Invariance를 사용해도 검색이 완전히 일치하지 않았다. 차이는 첫 V 호출 전에도 발생했다. 단일 생성기의 제출 폭 대조로 동일한 불일치를 재현하지 못했다. 기본 실행과 Eager는 일부 샘플이 달랐다. Eager를 품질 보존 수정으로 적용하지 않았다. 해당 4GPU Online 결과를 정확히 같은 생성 경로의 비교로 사용하지 않는다.
