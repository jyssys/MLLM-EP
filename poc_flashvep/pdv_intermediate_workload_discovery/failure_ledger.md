# 실패 및 자격 장부

기록 경로는 외부 루트 `/home/esjung/external/pdv-intermediate-verification-20261207` 기준이다. 원본은 삭제하지 않았다.

추가 실패 및 재검증:

- `pdvi_rprm_contract_s1`은 16,384토큰 문맥 요청을 Native가 거절했다. 공개 Checkpoint 한도는 4,096토큰이다. 모델 설정 또는 환경 변수로 이를 강제 변경하지 않았다.
- 같은 문맥 한도의 첫 실행 `pdvi_rprm_contract_s2`는 예약한 포트의 충돌로 Native Worker를 시작하지 못했다. 기존 Socket을 종료하지 않았다. 다른 정확한 포트를 검사했다. `pdvi_rprm_contract_s3`에서 24개 Fixed 문제의 실제 판정을 얻었다.
- `pdvi_think15_api_device_s1`의 Profile은 29/64건이 Timeout이었다. G Capture의 종료 Receipt가 없었다. 두 원본이 저장된 뒤 마지막 Clean의 준비 단계에서 해당 Controller만 정상 종료 경로로 중단했다. Guard가 종료 코드 −2와 GPU 4–5 Burner 복원을 기록했다. 이 측정은 물리 V 수요로 사용하지 않는다. `review/think15_api_device_failure_1958.json`에 원인과 원본 지문이 있다.

| 범위 | 관측 | 처리 및 결론 |
|---|---|---|
| Scoring Search 초기 Preflight | 이전 CLI는 8-step 검증 간격을 받지 않았다. | GPU를 예약하지 않았다. 기존 Semantic Beam이 지원하는 간격을 Native 클라이언트에 등록했다. 수정한 Suite는 `pdvi_m1_scoring_screen_s2`, `pdvi_m3_scoring_screen_s2`다. |
| 14B ThinkPRM 첫 Legacy 고정 대조 | ProcessBench 행의 Task 필드가 없어서 Legacy Formatter가 입력을 만들지 못했다. | 실패한 실행을 보존했다. 수정한 독립 Scope에서 다시 실행했다. 새 원본은 `pdvi_think14_contract_s2`다. |
| NCU 이벤트 | 하드웨어 Counter 접근에서 `ERR_NVGPUCTRPERM`을 받았다. | 권한 상태를 바꾸지 않았다. 실제 FLOP/byte는 `NOT_MEASURED`다. 구조적 추정, 공개 NVML GPM, CUPTI 커널 실행을 구분한다. |
| Prefill Closed-wave 장치 준비 | 일반 길이의 제출 폭 2 중 한 Wave가 3.304초였다. 근접한 시간에 Native JIT 경고가 있다. | 해당 p95 2.492초는 `DIAGNOSTIC`이다. 자료를 보존했다. 준비 Wave 네 개를 사용하는 독립 대조를 등록했다. |
| 1.5B ThinkPRM 전체 창 CUPTI | 조건당 128건이다. 저장 한도는 Process당 8,000,000개 Kernel Record였다. G에서 23,983,038개, V에서 53,372,873개의 행을 저장하지 못했다. 측정 p50도 Clean 평균과 6.49% 달랐다. 유효 검증은 104, 110, 106건이었다. | `DIAGNOSTIC_DEVICE_KERNEL_INTERVALS`. GPU 비중을 계산하지 않는다. 독립 256문제에서 자연 판정 정책이 품질 및 완료 기준을 충족하지 못했다. 30초 재시도는 예약 전에 취소했다. 원래 진단과 별도 공개 API 계측 계획을 유지했다. |
| 3GPU Full PDV 전체 창 CUPTI | D의 487,632개 레코드가 누락됐다. 세 실행의 정답 차이는 최대 7/128건이었다. | `DIAGNOSTIC`. P와 V만으로 비중을 계산하지 않는다. 사전 지정 25초 구간을 수집하는 대조를 등록했다. |
| 2GPU Agg DP2 CUPTI | 기록 누락은 없었다. 측정 시간 변화는 5% 이하였다. 세 실행의 정답 차이는 최대 5/128건이었다. | 품질 보존 기준은 3%p다. `DIAGNOSTIC`. 공유 GPU의 Kernel 중첩으로 보완 효과를 주장하지 않는다. |
| PD/V Near-load CUPTI | 2.65 req/s에서 p50과 p95가 Clean 평균보다 각각 14.00%, 8.20% 높았다. | `DIAGNOSTIC`. 물리 비중으로 승격하지 않는다. 같은 부하에서 사전 지정 24초 구간을 재시도한다. 전체 부하와 구간의 동일 요청 모두에서 5% 기준을 적용한다. |
| 어려운 Omni-MATH 첫 Preflight | 새 Warm Panel은 32문제였다. 최초 Suite가 48문제를 요구했다. | 예약을 시작하지 않았다. 32개 준비 문제를 지정한 새 계획을 사용했다. 첫 계획과 수정 계획의 지문은 서로 다르다. |
| GenPRM 전체 공개 평가 | 공식 전체 코드에는 생성 코드를 실행하는 경로가 있다. | 실행하지 않았다. 모델 카드의 한 번 추론만 Native 품질 대조로 수행했다. 전체 GenPRM 품질 또는 Online Placement는 이 결과로 주장하지 않는다. |
| 공개 Short-CoT ThinkPRM 및 대안의 가중치 | ThinkPRM 논문은 Short-CoT 대조를 보고한다. 공식 Hub에는 1.5B, 7B 및 14B 기본 모델만 확인했다. CePRM-4B와 E-GRM의 공식 공개 체크포인트는 확인하지 못했다. | `NOT_RUN`. 기본 모델 토큰 상한을 줄인 Arm을 훈련된 Short-CoT 모델로 부르지 않는다. |
| 4GPU Frequency Held-out 첫 입력 장부 | 시작 전 추가 검사에서 과거 문제 15개가 겹쳤다. 첫 목록을 모두 제외하면 독립 문제 474개만 남았다. 첫 목록은 어느 Native Arm에도 제출하지 않았다. | 첫 목록을 보존했다. 실행하지 않은 목록은 과거 실험으로 세지 않았다. 과거 Manifest에 있는 고유 문제 지문 5,831개를 제외하고 512개를 고정했다. 실행용은 `pdvi_math_frequency_held_v2`만 사용한다. |
| 한 Runtime Scheduler의 G/V 통합 | 서로 다른 G/V 모델을 같은 Native Worker Scheduler가 직접 실행하는 최종 Arm은 없다. | `NOT_RUN`. 독립 Native 엔진의 Affinity, V Pool, 별도 Coordinator Batching과 전용 GPU를 각각 비교한다. |
