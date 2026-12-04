# 구조화 요청과 일반 Decode의 혼합 실행

BFCL 32건, JSONSchemaBench 32건, GSM8K/MATH-500 일반 요청 64건을 같은 Trace에 넣었다. 일반 요청의 입력과 토큰 제한은 그대로 뒀다. 구조화 요청의 문법 적용만 바꿨다. Native vLLM은 토큰별 제약을 적용했다.

| 2GPU 배치 | Grammar | 일반 TBT p99 | 일반 TPOT p95 | 전체 TTFT p95 | 스키마 준수 | BFCL 인수 일치 |
|---|---|---:|---:|---:|---:|---:|
| Agg | OFF | 24.84ms | 7.55ms | 63.07ms | 48/64 | 18/32 |
| Agg | ON | 22.74ms | 7.41ms | 68.70ms | 59/64 | 29/32 |
| PD | OFF | 11.56ms | 7.22ms | 138.13ms | 47/64 | 17/32 |
| PD | ON | 11.03ms | 7.18ms | 139.80ms | 59/64 | 29/32 |

위 값은 초기 1회 측정이다. 실제 제공 부하는 10.779 req/s다. Agg와 PD는 다른 GPU 그룹을 썼다. 각각의 ON/OFF는 같은 서버에서 실행했다. OFF는 제약 없는 참조다. 스키마 품질이 달라 최종 구조화 기준선으로 사용하지 않는다. ON에서 두 배치 모두 스키마 4건을 거부했다. 실패를 전체 요청 분모에 남겼다.

이 토큰별 경로에서는 한 번에 여러 결정 토큰을 실행하지 않았다. 따라서 이 표를 Jump-forward의 간섭 결과로 해석하면 안 된다. 구형 SGLang은 점프된 요청을 다시 Extend 배치에 넣었다. 점프 성공 횟수와 Native Scheduler 구간은 별도로 저장했다.

## 동일 GPU 그룹의 3회 재실행

GPU 0–1에서 배치마다 서버를 세 번 새로 시작했다. 시작마다 같은 128건과 도착 Trace를 사용했다. Native PD의 일반 요청 TBT p99 ON/OFF 비율은 1.090이었다. Paired 95% CI는 [1.025, 1.158]이었다. 일반 TPOT p95 비율은 0.996 [0.992, 1.001]이었다.

Native Agg의 일반 TBT p99 비율은 0.854 [0.651, 1.121]이었다. 일반 TPOT p95 비율은 0.983 [0.940, 1.029]이었다. 초기 1회 결과를 이 반복 결과로 대체한다. 다만 Grammar ON은 구조화 요청의 실제 출력 길이와 완료 상태도 바꾼다. 일반 요청의 TBT 차이를 Grammar Mask 커널 하나의 비용으로 해석하지 않는다.

실제 GPU 커널로 P/D 부하 이동을 확인하지 않았다. 요청 길이와 Scheduler의 Forward 수로 GPU Busy를 대체하지 않았다.

원본: [Native 반복 실행](../pd_verification_disaggregation/evidence/raw/grammar/native_repeat_mixed/), [구조화 지표](../pd_verification_disaggregation/evidence/tables/C_summary.csv).
