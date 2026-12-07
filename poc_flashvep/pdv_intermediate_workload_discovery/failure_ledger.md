# 실패 및 자격 장부

기록 경로는 외부 루트 `/home/esjung/external/pdv-intermediate-verification-20261207` 기준이다. 원본은 삭제하지 않았다.

| 범위 | 관측 | 처리 및 결론 |
|---|---|---|
| Scoring Search 초기 Preflight | 이전 CLI는 8-step 검증 간격을 받지 않았다. | GPU를 예약하지 않았다. 기존 Semantic Beam이 지원하는 간격을 Native 클라이언트에 등록했다. 수정한 Suite는 `pdvi_m1_scoring_screen_s2`, `pdvi_m3_scoring_screen_s2`다. |
| 14B ThinkPRM 첫 Legacy 고정 대조 | ProcessBench 행의 Task 필드가 없어서 Legacy Formatter가 입력을 만들지 못했다. | 실패한 실행을 보존했다. 수정한 독립 Scope에서 다시 실행했다. 새 원본은 `pdvi_think14_contract_s2`다. |
| NCU 이벤트 | 하드웨어 Counter 접근에서 `ERR_NVGPUCTRPERM`을 받았다. | 권한 상태를 바꾸지 않았다. 실제 FLOP/byte는 `NOT_MEASURED`다. 구조적 추정, 공개 NVML GPM, CUPTI 커널 실행을 구분한다. |
| Prefill Closed-wave 장치 준비 | 일반 길이의 제출 폭 2 중 한 Wave가 3.304초였다. 근접한 시간에 Native JIT 경고가 있다. | 해당 p95 2.492초는 `DIAGNOSTIC`이다. 자료를 보존했다. 준비 Wave 네 개를 사용하는 독립 대조를 등록했다. |
| 1.5B ThinkPRM 전체 창 CUPTI | 조건당 128건이다. 저장 한도는 Process당 8,000,000개 Kernel Record였다. G에서 23,983,038개, V에서 53,372,873개의 행을 저장하지 못했다. 측정 p50도 Clean 평균과 6.49% 달랐다. 유효 검증은 104, 110, 106건이었다. | `DIAGNOSTIC_DEVICE_KERNEL_INTERVALS`. GPU 비중을 계산하지 않는다. Warm-up을 제외한 사전 지정 30초 창으로만 재시도한다. 자격 기준은 바꾸지 않는다. |
| 어려운 Omni-MATH 첫 Preflight | 새 Warm Panel은 32문제였다. 최초 Suite가 48문제를 요구했다. | 예약을 시작하지 않았다. 32개 준비 문제를 지정한 새 계획을 사용했다. 첫 계획과 수정 계획의 지문은 서로 다르다. |
| GenPRM 전체 공개 평가 | 공식 전체 코드에는 생성 코드를 실행하는 경로가 있다. | 실행하지 않았다. 모델 카드의 한 번 추론만 Native 품질 대조로 수행했다. 전체 GenPRM 품질 또는 Online Placement는 이 결과로 주장하지 않는다. |
| 한 Runtime Scheduler의 G/V 통합 | 서로 다른 G/V 모델을 같은 Native Worker Scheduler가 직접 실행하는 최종 Arm은 없다. | `NOT_RUN`. 독립 Native 엔진의 Affinity, V Pool, 별도 Coordinator Batching과 전용 GPU를 각각 비교한다. |
