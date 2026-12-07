# PDV의 공동 검색 수요와 관측 예산 최적화

## 목표

같은 물리 GPU 예산에서 적격 Native vLLM 배치를 찾는다.
이전의 Hybrid 배치 이득과 이번 선택기의 이득을 구분한다.
Verifier, Search, 출력 상한과 정확도 예산은 바꾸지 않는다.
기본 목표는 Deadline 내 완료 Goodput이다.
실측 완료 수의 차이와 Drain 분모의 차이를 따로 기록한다.

## 환경 및 독립 작업 범위

기준 코드는 [이전 원격 Commit](https://github.com/jyssys/MLLM-EP/tree/15bfdae3107d0dd90833f524647cf8cf77402bf7)이다.
이전 Git Index, Checkout, 실험 파일 및 원본을 바꾸지 않는다.
새 Worktree 및 실험 Branch만 편집한다.
최종 온라인 비교는 vLLM 0.32.0+cu129, NIXL 1.4.1과 기존 Search Client를 재사용한다.
H100 SXM 80GB 8대를 사용한다. 실제 GPU 예약 시간과 Kernel Active Time을 구분한다.
2026-12-07 15:49 KST에 Campaign의 시간 장부를 시작했다.
2026-12-08 11:49 KST 이후 새 실험을 허용하지 않는다.
종료 전에 예약한 작업의 종료와 승인 Burner 복원을 검증한다.

## 반증 대조

| 가설 | 판정 입력 | 반례 |
|---|---|---|
| A. 같은 후보 수라도 누적 V Context가 달라진다 | 후보, D 토큰, V 입력 및 Critique를 Round별로 분리 | O2가 O1보다 적격 선택을 개선하지 않음 |
| A. 작은 Scouting으로 분포 이동을 보정할 수 있다 | 같은 정책의 고유 문제 N4/N8/N16/N32 | 길이 오차만 감소하고 동일 비용 선택이 같거나 나쁨 |
| B. 장기 측정의 가치가 후보별로 다르다 | 동일 Open-loop 실행의 Censored Checkpoint | 일반 다단계 기준선이 같은 비용에서 같은 Regret을 기록 |
| B. V 또는 D의 초기 미종료 증가가 유용하다 | 알려진 시각까지 제출·응답 시각만 사용 | 공통 미종료 요청 및 성숙 Deadline 정보만으로 충분함 |
| C. V Burst에 독립적인 정보가 있다 | 과거 또는 유료 Scout의 Placement-conditioned 통계 | 평균 수요 대조보다 적격 선택 또는 실측 Goodput 이득 없음 |

관측하지 않은 장기 결과는 적격이라고 가정하지 않는다.
짧은 실행 뒤 Drain을 한 새 실행은 연속 Prefix가 아니다.
미완료 요청을 성공으로 계산하지 않는다.
실험 목적이 다른 Oracle, Offline Reconstruction, Calibration 및 Native Held-out을 분리한다.

## 데이터와 봉인

기존 연구의 모든 자료는 개발 자료다. AIME 2026은 이미 확인한 반례다.
잠글 후보 집합, 소스 Revision과 문제 SHA를 먼저 저장한다.
신규 MATH-test 및 Omni-MATH를 문제 단위로 나눈다.
Omni-MATH는 공개 난이도 4 이상과 정수 정답의 문제를 사용한다.
그 선택은 이 Campaign의 예측이나 정확도를 참조하지 않는다.
과거 MATH-500 전체와 확인한 과거 Manifest의 정규화 문제를 제외한다.
Seed가 다른 같은 문제는 같은 품질 표본이다.
보정, 개발, Scout, Profile, Final, 확인용 문제를 별도로 예약한다.
가중치, 정답, 미래 Branch와 완료 상태를 배치 예측 Feature에 쓰지 않는다.
정확히 잠근 전략을 바꾸면 새 Final 문제를 사용한다.

## 비용과 합격 기준

비용에는 Native 시작, Warm-up, 재시작, Scout, 측정, Drain과 실패 시도를 포함한다.
공통 보정과 선택기 추가 비용은 분리한다.
Restricted Best를 구하기 위한 별도 최종 측정 비용을 선택기에 청구하지 않는다.
실제 지출 전부와 비용 제외 사유를 기록한다.

M1의 Reasoning 적격 기준은 30초 내 유효 검증 완료 90% 이상이다.
다른 모델의 Deadline은 보정에서 고정한다.
기존 Interactive 기준을 그대로 별도 평가한다.
최종 품질 비교는 고유 문제 단위 Paired -3%p 비열등성을 평가한다.
Warm 및 JIT 자격과 품질 자격은 따로 남긴다.
적격 배치가 있는 시작에서 부적격 선택 또는 보류는 Regret 100%다.
적격 배치가 없는 시작은 Feasibility만 평가한다.
미실행 배치를 Restricted Best에 포함하지 않는다.

강한 비교는 고정 Hybrid, B6, B7과 보통의 다단계 관측이다.
같은 예산에서 Regret이 낮거나 같은 자격을 30% 이상 낮은 비용으로 얻는지를 확인한다.
Online 목표는 같은 품질에서 Final p95 또는 완료 Goodput의 15% 개선이다.
대표 조건의 독립 시작 세 회가 필요하다.
처음 실패한 후보와 미측정 범위를 그대로 보고한다.
