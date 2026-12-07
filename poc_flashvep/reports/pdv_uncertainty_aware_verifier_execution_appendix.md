# Generative Verifier의 Native 처리량 대조

ThinkPRM-14B의 효과적 처리량은 독립 V Worker에 동시에 제출하는 후보 수에 민감했다.
이 대조는 Capacity 모델의 보조 근거다.
새 배치 정책의 성능이나 물리 GPU 서비스 수요를 측정한 결과가 아니다.

## 동일 입력 및 출력 작업량

Native vLLM 0.32.0+cu129에서 H100 GPU 3에 ThinkPRM-14B V Worker를 배치했다.
같은 입력 형태 16개를 사용했다.
각 Critique의 출력 길이를 원래 보정 길이와 1,024 토큰 중 작은 값으로 고정했다.
각 조건에서 생성 토큰 합계는 16,244개였다.
같은 서버에서 제출 동시 수를 4, 8, 16으로 바꿨다.
두 번째 관측에서는 실행 순서를 뒤집었다.
네이티브 Batch의 실제 Sequence 수와 클라이언트의 제출 동시 수는 다를 수 있다.

| 제출 동시 수 | 첫 순서 출력 토큰/s | 역순 출력 토큰/s |
|---:|---:|---:|
| 4 | 333.51 | 333.88 |
| 8 | 637.22 | 636.76 |
| 16 | 1,218.76 | 1,218.86 |

단위는 순차 Wave들의 클라이언트 관측 시간으로 나눈 생성 토큰 수다.
이 시간에는 최초 입력 처리 및 RPC 비용도 포함한다.
Wave마다 후보가 시작한 최초 시점부터 마지막 후보의 응답까지 측정했다.
물리 GPU Kernel 시간, 최대 지속 Capacity 또는 검증 정확도를 뜻하지 않는다.
EOS를 무시하는 고정 작업 Replay였다.
같은 서버에서 반복했으므로 독립 서버 시작은 한 번이다.

## Native Online과의 관계

별도 M2의 N512, BoN2, 0.30 req/s 전용 V에서 대표 관측 창의 완료 Critique 출력은 약 860, 806, 787 토큰/s였다.
이 수치들은 당시 관측한 Work Rate다.
실제 모델의 최대 Capacity가 아니다.
작은 보정 대조의 4개 동시 제출만 사용한 Rate는 해당 Work Rate를 설명하지 못했다.
이번 고정 Workload는 같은 입력에서도 높은 동시 제출 수에 더 큰 Rate가 가능함을 보였다.
이 결과만으로 Online의 최적 Batch나 새 Method의 Placement 개선을 판정하지 않는다.

## 측정 자료

실험은 243.303 GPU-s를 예약했다.
예약에는 모델 시작과 정리가 포함된다.
실험 루트의 `m2_dev_pdvu_fixed_width_replay/fixed_width_receipt.json`이 실행 설정 및 집계다.
SHA-256은 `c4e9f750c48e49091af55655e1ecf54cd2ccaf21f58185e18485aa4fdc7306e2`다.
동일 디렉터리의 `fixed_width_traces.json.gz`에 후보별 응답 시점을 남겼다.
SHA-256은 `ffdf720dd8ea9ddfb8166625ef7a3d4f3484785c5a30d3b32ce34e1d9db1b20a`다.
