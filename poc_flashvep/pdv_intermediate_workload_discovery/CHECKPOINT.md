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

## 2026-12-07 18:16 KST

Motivation의 첫 코드 및 측정 메모를 `aa5f7666b4dc368d3fbad6c6fee1191569337531`에 Commit했다. 실험은 완료되지 않았다. 원격에는 아직 Push하지 않았다. 원래 Checkout의 Index SHA-256은 `f7a95e3cc14b412d68a0e9960f253073da8a47626614ca93e934156ebeeee198`로 기존 스냅샷과 같았다.

ThinkPRM-14B의 Native 2×2를 완료했다. 0.18 req/s의 고유 문제 48개에서 기존 Agg와 PD/V의 Final p95는 114.887초와 66.812초였다. 둘 다 48/48건을 유효 검증했다. PD/V의 180초 정답 Goodput은 2.84% 낮았다. −3%p 품질 비열등성은 미입증이다. 2,048토큰 자연 검증에서는 Agg 32/48건과 PD/V 35/48건만 유효했다. 두 후보 모두 승격하지 않았다. 결과는 `review/think14_factorial_cal_1813.json`에 있다.

ThinkPRM-1.5B 전체 창 CUPTI는 8백만 Record 한도를 넘었다. 파일이 잘렸고 관측 변화 및 유효 검증도 자격을 통과하지 못했다. `DIAGNOSTIC`이다. Warm-up 이후 별도 30초 창을 미리 지정한 Scope를 등록했다. Scoring PRM의 앞선 33.22% 자격에는 영향이 없다.

같은 Beam4 입력의 첫 경로 차이는 PD/V 대 Agg V Pool에서 64건 중 45건이 동일 입력의 Verifier 점수, 19건이 동일 Prompt에서의 Generator 출력이었다. 이는 관측한 첫 차이다. 수치 변화가 모든 최종 답 차이의 직접 원인이라는 뜻은 아니다.

공개 API의 종료 규칙 대조, 자연 1.5B의 256문제 Quality Panel, 1.5B 2GPU 배치 및 14B Generator의 Omni-MATH 부하가 실행 중이다. API 대조에 적격 후보가 나오면 현재 결과에 노출되지 않은 별도 MATH 256문제를 사용한다. `workloads/pdvi_math_api_held_receipt.json`에서 그 분할을 먼저 고정했다.

대기 순서: 1.5B 배치와 Omni-MATH가 끝난 뒤 GPU 0–2의 Full PDV CUPTI를 시작한다. 그 뒤 GPU 0–1의 Agg 및 PD/V CUPTI와 N512 Scoring 비교, GPU 2–3의 별도 N512 라우팅 비교를 실행한다. GPU 4–5의 Quality Panel 뒤에는 자연 Verifier의 동일 작업량 Feedback Replay, 상주 대조와 Batching 대조를 진행한다. 공개 API 대조와 Batching 대조 뒤에는 GPU 4–7의 4GPU 검증 간격 대조를 실행한다.

## 2026-12-07 18:57 KST

자연 ThinkPRM-1.5B의 독립 256문제에서 49.33% Host V 비중을 다시 관측했다. 30초 내 유효 검증은 222/256건이다. Scoring PRM과 Self-Consistency 대비 품질 비열등성은 미입증이다. 이 정책을 적격 후보로 승격하지 않는다.

공개 API의 8,192토큰 계약은 별도 새 256문제에서 56.87% Host V 비중을 보였다. 231건이 유효 검증과 30초 기준을 만족했다. 이 후보의 정답은 196/256건이다. 512개 후보 중 39개가 Critique 상한에 도달했다. 점수 반환과 자연 종료를 구분한다. 같은 문제의 강한 품질 기준선은 아직 완료되지 않았다.

동일 작업량의 생성형 Feedback 대조가 완료됐다. 16건 Replay의 입력, 생성 길이 및 도착이 모두 일치했다. Agg DP2의 V 그룹 p95는 6.104초에서 9.810초로 바뀌었다. PD/V의 V 그룹 p95는 두 조건에서 약 3.92초였다. 두 조건 모두 PD/V가 더 짧은 요청 p95를 보였다. 배치 순위 역전이나 Live Search 개선으로 해석하지 않는다.

3GPU Full PDV 전체 창 계측은 D 레코드 누락과 3%p 정답 보존 기준에 실패했다. Agg DP2 계측은 레코드가 온전했지만 정답 보존 기준에 실패했다. 두 장치 결과는 `DIAGNOSTIC`이다. 3GPU의 별도 25초 구간 대조를 등록했다. 기존 2GPU의 33.22%는 별개의 자격 있는 측정이다.

실행은 GPU 0–1의 Scoring 장치 대조, 2–3의 N512 라우팅, 4–5의 고정 상주 비교 및 6–7의 API 2,048토큰 품질 대조에서 계속한다. 기존 Method는 아직 보류 상태다.

## 2026-12-07 19:17 KST

GPU 4와 5의 모델 상주를 유지했다. 한 G와 한 V가 실행되는 대조에서 활성 V를 다른 GPU로 옮겼다. 두 GPU 방향에서 Final p95는 39.741→18.397초, 37.991→19.018초였다. 겹치는 고유 문제 64개의 평균 Paired 정확도 차이는 0.00%p [−5.47, +4.69]%p였다. 이는 강한 두 Replica Agg와의 비교가 아니다.

GPU 2–3의 동일 QPS·동일 문제 N512에서 BoN4는 Agg Pool의 Final p95가 14.367초였다. PD/V는 15.209초였다. Beam4에서는 Agg Pool 36.370초와 PD/V 20.848초였다. Beam4 PD/V는 30초 안에 512/512건을 검증했다. 가장 강한 Pool 대비 정답 Goodput은 4.01% 늘었다. 첫 시작의 −3%p 품질 비열등성은 미입증이다. 사전 반복 기준에 따라 GPU 0–1 및 6–7의 독립 시작 두 건을 등록했다. 이 작업은 기존 비교의 고유 192문제를 반복 사용한다.

별도의 API 최종 256문제에서 2,048토큰 상한은 8,192토큰 상한 대비 Final p95를 30.921→15.724초로 줄였다. 정답은 196→191개였다. Paired 품질 CI는 [−4.69, +0.78]%p였다. 30초 정답 수는 모두 191/256이었다. 제한을 줄인 정책은 비열등성 기준을 충족하지 않았다. 같은 API 문제의 CoT, Self-Consistency 및 7B Scoring PRM 대조는 GPU 2–3에서 계속 중이다.

GPU 0–1의 2.65 req/s 전체 창 CUPTI는 p50 14.00%, p95 8.20% 계측 변화로 부적격이다. 전체와 같은 요청 구간 모두의 5% 기준을 적용할 24초 대조를 등록했다. 1.5B 자연 판정의 별도 물리 재시도만 품질 미충족으로 예약 전 취소했다. 해당 실행은 GPU를 예약하지 않았다. 공개 API 30초 대조는 유지했다. E-GRM과 CePRM의 공식 실행 가중치는 확인하지 못했다. 공개 R-PRM의 Native ProcessBench Screening은 GPU 7에서 별도 순서로 등록했다.

`review/method_renewal_rebind_dry_run_1900.json`은 Method의 기존 두 Study를 다시 확인했다. 보존된 TriInfer 측정은 이전 경로를 쓴다. 나머지 17개 미예약 작업은 복귀 시에만 새 ID를 받는다. 현재 제어 파일과 결과는 별도 Motivation 브랜치에 저장한다. 원래 Checkout과 Index는 바뀌지 않았다.

## Method 복귀에 연결할 대조

같은 N512 Beam8에서 P/DV의 Host V 비중은 3.72%였다. Native D Queue 평균은 5,046.037 ms였다. 가운데 Active-load 창에서 사용자는 107→157건 밀렸지만 미완료 V RPC는 9→3건으로 줄었다. PV/D에서는 D Queue 평균 18.975 ms였다. 이 실험은 작은 V Queue가 적격 배치를 보장하지 않는 반례다. 물리 단독 비용을 이 Host 수치로 추정하지 않는다.

기존 Method의 Phase 위험 신호는 이미 D, V 및 User Queue를 기록한다. 새로 발견한 수치만으로 Feature를 추가하지 않는다. 기존 일반 Multi-fidelity와 Phase 신호가 이 반례를 구분하는지 먼저 확인한다. V-only 대조가 필요하면 완료한 Motivation 자료는 개발에만 사용한다. 원래 Method의 Final Fold에는 실제 미래 실행량과 Queue 값을 입력하지 않는다.

4GPU 간격 변경의 개발 2×2에서는 간격 1의 배치 p95 이득이 28.44%였다. 간격 4에서는 2.83%였다. 품질 비열등성은 미입증이다. 새 고유 문제 512개와 같은 QPS의 4GPU 장기 대조를 GPU 0–3에 등록했다. 앞선 2GPU 반복 및 공개 API 품질 기준선이 끝나면 이 Scope를 시작한다.

## 2026-12-07 20:06 KST

공개 API 8,192토큰 ThinkPRM의 최종 Host V 비중은 56.87%였다. 같은 256문제의 Scoring PRM보다 정확도가 −0.39%p 낮았다. Paired 95% CI [−3.13, +2.34]%p는 사전 −3%p 비열등성 기준에 미달했다. 반대로 Scoring PRM은 비열등했다. Final p95는 10.914초와 30.921초였다. 두 ThinkPRM 상한을 장기 Online 후보로 승격하지 않는다.

공개 API의 30초 CUPTI 관측은 29/64건이 Timeout이었다. Profile 원본을 저장했고 마지막 준비 단계에서 해당 Controller만 닫았다. 이 실패를 물리 수요로 계상하지 않는다. R-PRM의 공개 문맥 한도 및 충돌하지 않는 포트를 사용한 뒤 실제 고정 판정을 수집했다. 15/24건의 첫 오류를 맞혔다. 같은 Scoring PRM은 18/24건이다. 두 실패와 수정 후의 원본을 모두 보존했다.

3GPU Full PDV의 25초 CUPTI 창은 자격을 통과했다. P/D/V의 활성 수요 비중은 각각 11.72%, 56.05%, 32.23%다. 같은 시각의 41 Arrival을 비교했다. 최종 p95의 최대 계측 변화는 2.80%다. 기록 누락은 없었다. 이는 2GPU P/D와 V의 33.22% 대조와 별개다.

GPU 0–1의 근포화 PD/V 계측 뒤에는 독립 N512 Beam 반복을 실행한다. GPU 6–7의 다른 반복은 이미 실행 중이다. GPU 4–5에서 같은 GPU의 G/V Kernel 점유를 구분하는 짧은 Agg 대조를 실행한다. GPU 0–3의 독립 4GPU 간격 대조는 장기 반복에서 사용하는 GPU가 반환된 뒤 시작한다. 기존 Method의 GPU는 아직 예약하지 않았다.

## 2026-12-07 20:53 KST

Motivation GPU Scope 57개가 모두 종료됐다. 예약 시간 합계는 27.356 GPU-hours다. 직후 승인 Burner 0–7의 프로세스 소유권을 확인했다. 원래 Checkout의 HEAD 및 Index SHA-256은 보류 때와 같다.

Beam4의 세 N512 시작에서 같은 Pool 대비 PD/V의 p95 개선 중앙값은 42.68%였다. 30초 정답 Goodput은 5.01% 높았다. 192개 고유 문제의 품질 차이는 −0.38%p [−1.56, +0.84]%p였다. `review/beam4_held512_vs_pool_all3_2028.json`을 보존했다. 별도의 256문제에서 장치 측정과 같은 Beam8은 CoT보다 정확도가 5.86%p 높았다. 두 강한 TTS 대조와의 비열등성은 미입증이다. `review/physical_region_quality_2032.json`에 있다.

4GPU 간격 대조에서 원래 정책의 배치 개선은 p95 38.56%였다. 검증 간격을 4로 늘린 정책 내부에서는 2.85%였다. 이 Policy-matched 비교는 품질을 보존했다. 30초 정답 Goodput 차이 0.58%는 목표에 미달했다. `review/scoring_held4g_frequency_verified.json`에 원본 지문, 사전 계약, 실제 Work 및 품질 차이가 있다.

HTML은 실제 22개 Native 추적과 두 장치 Timeline을 포함한다. 실패한 요청도 Host 선택 패널에 남긴다. 로컬 Viewer 제어, 10개 단위 대조와 A4 영문 PDF 1페이지를 확인했다. 40–60% Host 사례는 제시하지만 품질 통과로 변경하지 않는다.

최종 CSV/PDF와 원격 SHA를 확인한 뒤 Method를 재개한다. 기존 두 Study의 Forecast 및 Profile 계획은 그대로 사용한다. 새 ID는 `_after_motivation1`이다.

## 2026-12-07 20:57 KST

GitHub의 Motivation 브랜치에서 `9ead16a34d6ebd20db9c16b8f2493da74aef8c1f`를 확인했다. 보존한 Method Source 지문과 이전 Checkout을 검증했다. 미예약 작업 17개를 `_after_motivation1` ID로 재등록했다. 네 작업은 승인 GPU 예약을 얻었다. 기존 TriInfer Profile과 다른 종료 결과를 덮어쓰지 않았다. `review/method_handoff_actual.json`에 실제 복귀 시각, 이전 지문 및 두 Study 재연결이 있다.
