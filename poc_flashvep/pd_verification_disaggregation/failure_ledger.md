# 실행 및 근거 제한 기록

| 단계 | 상태 | 관측 | 조치 |
|---|---|---|---|
| PRM 첫 시작 | FAILED_EXECUTION | 16,384토큰 요청이 모델의 4,096토큰 제한을 넘음 | 원본 제한 4,096토큰을 유지 |
| 첫 2GPU 배치 | FAILED_EXECUTION | Python `-m`에 상대 모듈 이름을 넘김 | 패키지 이름을 명시하고 새 서버에서 재실행 |
| 3GPU Held128의 일부 시작 | FAILED_STARTUP 후 재실행 | 기존 포트를 일시적으로 Bind할 수 없음 | GPU와 Trace는 그대로 두고 별도 구간의 포트를 시작마다 지정 |
| Native 문법 초기 요청 | FAILED_EXECUTION | 공유 클라이언트의 `ignore_eos` 키 누락 | 값을 명시한 뒤 새 결과를 실행 |
| Native 문법 본 평가 | MEASURED_ONLINE | 일부 원본 스키마가 선택한 Backend에서 지원되지 않음 | 스키마를 결과에 맞춰 수정하지 않음. 실패를 분모에 포함 |
| 5라운드 Beam | DIAGNOSTIC | 모든 검색이 실행됐지만 채점할 최종 답을 찾지 못함 | 라운드 제한과 최종 생성 계약을 별도로 정의한 Arm을 평가 |
| V Prefix Cache | BLOCKED_SUPPORT | Native STEP 요청의 캐시 조회 및 적중이 0 | 점수 안정성과 KV 재사용 가능성을 분리 |
| 구형 SGLang 의존성 | FAILED_EXECUTION 후 복구 | 사라진 Wheel, cuBLAS 심볼 및 장치 UUID 파싱 오류 | 별도 환경에서 고정 소스 빌드, 서버 전용 라이브러리, PCI 순서 숫자 검증 |
| 구형 SGLang 첫 진단 | DIAGNOSTIC | 첫 Arm에 초기 커널 준비 비용이 포함됨 | 서버 준비 배리어를 추가. 같은 코드에서 로깅 없이 독립 반복 |
| Nsight V와 Generator P | DIAGNOSTIC | Clean/Profile/Clean의 한 가지 이상 지표가 5%를 벗어남 | 핵심 성능 수치와 분리 |
| 구형 Jump-forward + NIXL PD | NOT_MEASURED | 검사한 구형 빌드에 해당 Native PD 실행 경로가 없음 | 현대 Native vLLM PD와 구형 Agg를 각각 비교. 런타임 간 차이를 원인으로 쓰지 않음 |
| 원본 SpecScale | NOT_REPRODUCED | 정확한 시스템 코드나 실행 환경을 확인하지 못함 | 논문의 지연 배치 핵심만 제한된 Native Proxy로 대조 |
| 원본 SPEX 호환 실행 | 초기 FAILED_EXECUTION 후 복구 | 의존성, Router 포트 및 Event Loop의 버전 호환 오류 | 별도 환경과 최소 Patch를 사용. Llemma가 돌아가는 실제 Closed-loop 실행을 보존 |
| 동적 4/6/8GPU 배치 | NOT_MEASURED | 배치 조합과 메모리만 계산 | 추정 속도를 보고하지 않음 |

각 실패의 명령, 종료 상태와 로그는 [원본 실행](evidence/raw/)에 있다. 실패한 설정은 성공한 관측치와 합치지 않는다.
