# SD-PDV Phase XI — 용량 중심 이종 K P/DV 워커 배치

## 평가 범위

P/DV를 기본 구조로 고정했다. DV 워커마다 하나의 speculation length K를 설정했다. 실행 중에는 워커의 역할이나 K를 변경하지 않는다. 새 요청만 다른 DV 워커로 보낼 수 있다.

두 질문을 구분한다. 첫째, 같은 GPU 예산에서 이종 K 구성이 최선의 동종 K보다 나은가? 둘째, 같은 이종 후보군에서 HSWA의 요청별 진행량과 streaming tail 정보가 aggregate 라우팅보다 나은가? 둘 중 하나만 성립하면 해당 범위만 보고한다.

정합성 로그, 물리 비용, clean serving 측정, 모델 추정, 실측 후보의 offline oracle은 별도 증거다. 이전 Phase의 관측치는 재사용한 자료로 표시한다.

## 실행 및 평가 계약

공통 플랫폼은 Qwen3-8B BF16, DFlash K7/K15 또는 EAGLE3 K3/K5/K7을 사용한다. vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1이다. CUDA Graph와 Chunked Prefill을 켠다. APC는 끈다. 워커의 global token budget은 8,192로 고정한다.

주 기준은 TTFT 2초, TPOT 10ms/token, 요청별 양의 burst-gap p95 100ms다. 사전 등록한 혼합 workload의 TTFT 한도는 5초다. E2E 한도는 5초 + 허용 출력 토큰 수 × 33ms다. 정상 완료가 필요하다. Joint SLO attainment가 90% 이상이어야 한다. 기존 SLO인 TTFT 5초, TPOT 33ms/token, burst-gap p95 150ms는 별도로 계산한다.

지속 capacity에는 180초 이상의 도착 구간을 사용한다. 중간 20–85% 구간에서 실제 완료율이 같은 구간의 요청 도착률의 93% 이상이어야 한다. 허용 backlog 증가율은 0.10 requests/s와 해당 도착률의 5% 중 큰 값이다. 짧은 실행은 capacity 판정에 넣지 않는다. 실측 부하 사이를 보간하지 않는다.

정합성은 batch-invariant Greedy의 전체 토큰열로 판단한다. 같은 TP의 Target AR을 독립적으로 두 번 시작한다. 두 기준이 일치해야 SD 결과를 승격한다. Greedy 검증은 확률적 sampling의 동일성을 입증하지 않는다.

## 구현

각 DV 워커에 별도 Native speculation 설정을 전달한다. Prefill 워커가 Native NIXL KV descriptor를 반환하면 라우터가 DV 워커를 선택한다. KV descriptor, KV ownership, Target checkpoint 및 토큰 방출 경로는 수정하지 않는다.

H8과 H9는 K별 과거 서비스 수요와 현재 queue를 사용한다. H9는 요청군별 round 진행량, 노출된 round 간격 및 streaming tail 위험을 추가로 본다. 이 round 간격은 물리 GPU 시간이 아니다. 피드백 대조는 완료된 이전 요청의 TPOT와 진행량만 사용한다. 평가 요청의 미래 acceptance 및 출력 길이는 사용하지 않는다.

기본 곡선은 같은 구성을 여러 QPS에서 유지하는 Protocol A다. 개발 자료와 동결된 시험 입력은 분리했다. 새 입력에는 시험 문서 372개가 있다. 개발 문서는 288개다. 과거 자료 및 개발 자료와의 시험 문서 ID와 prompt hash 교집합은 각각 0이었다.

설계, 원자료 위치, SLO와 판정 규칙은 [구현 문서](../sd_pdv_phase11/README.md)와 [평가 계약](../sd_pdv_phase11/EVALUATION.md)에 있다.

## 실제 이종 K 실행과 정합성

5GPU의 2P/3DV에서 DFlash의 DV K 벡터 [7, 15, 7]과 EAGLE3의 [3, 5, 7]을 각각 실행했다. Prefill은 각각 K15와 K5였다. 새 개발 문서의 두 독립 Target AR 시작은 LongBench, 8K/256, 혼합 입력에서 각각 24/24건, 합계 72/72건이 일치했다. 두 이종 실행도 각 AR 기준과 72/72건이 일치했다.

각 workload에서 여섯 P→DV 경로를 모두 사용했다. 시작 인자와 실제 speculation 카운터의 K가 일치했다. 알고리즘별 LongBench 24건 중 17건이 EOS로 정상 완료했다. 두 알고리즘은 각각 72/72건에서 draft rejection을 보고했다. 전체 출력 일치는 검증한 Greedy 범위에서만 성립한다. 장치 내부의 모든 상태 전이를 직접 관측한 것은 아니다.

초기 별도 문서 은행에서는 첫 Agg AR과 반복 Agg AR이 64건 중 4건에서 달랐다. 불일치의 원인은 확정하지 못했다. 해당 실행은 진단으로 보존했다. 같은 은행의 독립 P/DV AR 두 시작은 64/64건이 일치했다. 위의 새 문서 은행에서는 두 AR을 모두 요구했다.

DFlash 취소 대조에서 LongBench와 혼합 입력은 DV 경로마다 한 건씩, 총 세 건을 각각 중단했다. 두 조건에서 중단 전 prefix와 재실행 출력이 AR과 일치했다. 각 조건의 정상 동시 요청 21건도 완료했다. 초기 8K/256 대조에서는 한 요청의 Prefill HTTP 연결이 DV 배정 전에 종료됐다. 그 요청의 재실행은 정확했지만 초기 취소 대조 전체를 통과한 것으로 집계하지 않았다.
