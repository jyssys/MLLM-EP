# 중간 Verification 부하 체크포인트

## 2026-12-07 17:05 KST

이전 Method Worktree를 유지했다. 예약 전 대기 작업 17개를 보류했다. 이미 예약한 네 작업은 취소하지 않았다. 네 예약은 각각 Native 결과를 남긴 뒤 반환했다. 원래 브랜치, 실행 명령, 계획 SHA-256 및 미추적 파일 SHA-256은 `priority_handoff_20261207.json`에 있다. Method를 재개할 때는 보류한 작업에 새 예약 ID를 쓴다. 현재 연구와 같은 GPU Registry를 사용한다.

Dense 원본 다섯 파일을 읽었다. Host 임계 경로의 이전 비율을 모두 재현했다. 수치는 새 물리 GPU 계측으로 표시하지 않는다. 기존 14B ThinkPRM은 두 호출을 사용했다. 모델 카드 예제의 자연 판정과는 다른 계약이다. 첫 ProcessBench 재현에서 데이터의 태그를 빠뜨려 Legacy Arm만 시작 실패했다. 그 파일을 보존했다. 태그를 고친 독립 대조를 실행했다.

공식 ThinkPRM 1.5B 및 7B의 Revision을 고정했다. 기존 14B와 Qwen 7B PRM을 함께 측정 중이다. ProcessBench Math는 이전에 쓴 고유 문제를 제외한 뒤 새 표본이 없었다. 별도 OlympiadBench 및 Omni-Math 하위 집합을 사용한다. 각 집합은 정규화 지문 기준 고유 문제 220개다. 이 중 24개를 개발에 배정했다. 새 MATH 테스트의 고유 문제 256개를 최종 검증에 봉인했다.

8B + ThinkPRM 1.5B BoN2의 Native 개발 조건에서 V Host 비중은 51.25%였다. 32건 중 31건의 검증이 유효했다. QoS 및 품질 비열등성은 미입증이다. BoN4의 V Host 비중은 51.91%였지만 유효 검증은 28/32건이다. 이를 적격 결과로 보지 않는다.

TriInfer 대조를 추가했다. 원래 Agg는 이미 독립 Native G 및 V 엔진을 가진다. V를 Affinity로 연결하는 대조와 V Pool에 독립적으로 보내는 대조를 등록했다. 통합 단일 엔진은 구현하지 않는다. 장치 분리 대조와 상주 모델을 유지한 대조도 별도로 진행한다. NCU에서 GPU Counter 권한 오류를 확인했다. 설정을 변경하지 않는다. Native Kernel 구간을 기록하는 작은 CUPTI 수집기와 표본 장치 지표를 사용한다. 실제 성능 영향은 따로 검증한다.

원본 및 예약: `/home/esjung/external/pdv-intermediate-verification-20261207`.

## 2026-12-07 17:49 KST

2GPU Scoring PRM Beam8의 통합 CUPTI 측정이 5% 자격 기준을 통과했다. 같은 128건에서 V 노출 Host 비중은 10.67%였다. 물리 커널 활성 수요 비중은 33.22%였다. 두 GPU의 커널이 겹친 시간은 37.49/86.95초였다. 같은 GPU에서 두 엔진이 서로 보완한다는 증거는 아니다.

Scoring PRM의 실제 Long Context에서 제출 폭 4 이후 후보 처리량이 평탄했다. Typical Context는 폭 64까지 증가했다. P, D, V의 단독 Closed-wave Curve와 제한적 GPM Sample을 수집했다. NCU Event 접근 권한은 확인되지 않았다.

ThinkPRM-1.5B의 64개 독립 개발 문제에서 Host V 비중은 49.60%였다. 52/64건만 유효 검증을 완료했다. 2,048토큰 상한에서는 43/64건이었다. 별도 고유 문제 196개의 ProcessBench 첫 오류 위치에서는 Scoring PRM이 136/196개, 자연 4,096토큰 ThinkPRM-1.5B가 100/196개를 맞혔다. End-to-end 256문제 대조는 별도 봉인했다.

ThinkPRM 논문의 강제 Yes/No와 모델 카드의 자연 종료는 같은 계약이 아니다. 공개 API 코드의 중지 경계를 사용하는 Native 대조를 등록했다. 14B의 기존 대 자연 2,048토큰 2×2는 별도 실행이다. 알고리즘 효과와 배치 효과를 같이 해석하지 않는다.

64건 Beam의 두 GPU 대조에서 PD/V p95가 두 Agg Routing보다 낮았다. 가장 강한 Pool 라우팅과 비교한 정답 Goodput은 거의 같았다. 두 비교의 품질 비열등성은 미입증이다. 동일 QPS의 N512 장시간 비교를 별도 192개 고유 문제에 봉인했다. 한 실행은 새 문제를 만들지 않고 같은 문제군을 반복한다.

Method 복귀 Dry Run이 원래 Source Checkpoint 및 17개 엮인 미예약 작업을 검증했다. 새 Method 예약은 시작하지 않았다. 적용 결과는 `review/method_renewal_dry_run_1740.json`에 있다.
