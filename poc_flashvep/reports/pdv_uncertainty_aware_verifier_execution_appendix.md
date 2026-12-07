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

## Generative V: 고정 배치의 개발 부하

아래 비교는 새 선택기를 검증한 최종 부하가 아니다.
각 Pair에서 같은 물리 H100 두 대와 BoN2를 사용했다.
모델이나 Search를 배치 간에 바꾸지 않았다.
각 비교는 독립 시작 한 번이다.

| Pair, QPS, 코호트 | Agg Final p95 | PD/V Final p95 | Agg 검증, 정답 | PD/V 검증, 정답 |
|---|---:|---:|---:|---:|
| M2, 0.30, N512 | 137.346초 | 66.634초 | 510, 432 | 512, 435 |
| M4, 0.24, N64 | 147.145초 | 68.417초 | 64, 54 | 64, 51 |

M2의 두 Arm은 Warm/JIT 관문을 통과했다.
고유 문제는 128개다.
관측한 N512 내부 부하 창에서 두 Arm의 안정성을 확인했다.
PD/V의 p95는 51.48% 짧았다.
paired 정확도 차이는 +0.59%p [95% CI −1.17, +2.34]%p였다.
−3%p 기준을 충족했다.
고정 180초 기준에서 정답 Verified Goodput은 1.08% 높았다.
60초 기준에서 검증 완료는 357/512개 및 469/512개였다.
같은 60초 기준에서 정답 Verified Goodput은 27.76% 높았다.
이 두 마감의 결과를 섞어 해석하지 않는다.

M4의 두 Arm도 Warm/JIT 관문을 통과했다.
paired 정확도 차이는 −4.69%p [95% CI −12.50, +1.56]%p였다.
−3%p 품질 비열등성을 확인하지 못했다.
요청당 실제 Critique 출력은 2,990.33개 및 2,700.19개였다.
이 차이를 제거한 처리량 효과나 지속 부하의 성공을 주장하지 않는다.

## 대형 Scoring V: 4GPU 통제

M5는 Qwen3-14B와 Llemma Reward-34B다.
같은 H100 GPU 0–3, Beam2 간격 1 및 N128에서 비교했다.
집약 배치는 G와 V 모두 TP2다.
Hybrid의 Generator는 TP1을 두 개 사용한다.
Verifier는 TP1 두 개 또는 TP2 한 개를 사용한다.
두 QPS에서 고유 문제는 각각 96개다.

| QPS | 배치 | Final p95 | 60초 검증 / 128 | Warm/JIT 자격 |
|---:|---|---:|---:|---|
| 1.60 | Agg TP2 | 49.134초 | 127 | 측정 JIT |
| 1.60 | Hybrid V TP2 | 24.774초 | 128 | 통과 |
| 1.60 | Hybrid V TP1 두 개 | 23.636초 | 128 | 통과 |
| 3.20 | Agg TP2 | 143.412초 | 18 | 통과 |
| 3.20 | Hybrid V TP2 | 37.379초 | 128 | 측정 JIT |
| 3.20 | Hybrid V TP1 두 개 | 33.158초 | 128 | 측정 JIT |

낮은 부하에서 두 Hybrid의 비교가 가능했다.
측정 JIT가 다른 Agg와 Hybrid 사이에는 일반 성능 승자를 선언하지 않는다.
N128에서 장기 Capacity를 확정하지 않았다.
14B와 34B를 한 H100에 함께 뒀다는 뜻이 아니다.
대형 Pair에서 새 선택기의 우위는 입증하지 못했다.

실험 루트의 `review/m2_sustained_index/runs.json`, `review/m4_v047_w32_index/runs.json`, `review/m5_tp_transfer_index/runs.json`에 원시 Trace 지문, 출발 조건, 계측값과 실패가 있다.
