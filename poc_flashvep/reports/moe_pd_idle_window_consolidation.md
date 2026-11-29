# Direction C. Decode 배치와 Prefill에 사용할 유휴 구간

## 독립 Stage 측정

16K N128의 독립 Prefill에서 B8192와 B16384의 중앙 측정 구간 처리율은 각각 2.514와 2.560 req/s였다. 같은 Native PD의 Fixed16 N128에서는 2.314/3.215에서 각각 2.119/2.456 req/s, N512의 2.314에서 2.392 req/s였다. 가장 빠른 독립 reference 대비 82.8/95.9/93.4%다. 해당 Native 세 사례에서 P/D preemption 카운터 증가는 0이었다. 여기에 표시한 독립 P 값은 실제 KV를 만든 유한 실행의 완료율이며 KV export와 지속 가능한 동시 serving capacity는 별도다.

실제 P에서 만든 16K KV를 D로 NIXL handoff한 뒤, 고정 요청 수를 동시에 제출하는 D 보정도 실행했다. 각 셀은 유한 완료율과 절대 Decode 통과 수다. 표의 B는 같은 시점에 제출한 요청 수다. 실제 동시 실행 B는 별도의 Native scheduler 관측 및 물리 forward에서 확인했다.

| 출력 | B1 req/s · 통과 | B2 req/s · 통과 | B4 req/s · 통과 | B8 req/s · 통과 | B16 req/s · 통과 |
|---|---:|---:|---:|---:|---:|
| Fixed16 | 5.93 · 3/3 | 4.69 · 6/6 | 6.10 · 12/12 | 7.05 · 24/24 | 7.36 · 35/48 |
| Fixed64 | 2.32 · 3/3 | 3.14 · 6/6 | 3.81 · 12/12 | 4.49 · 22/24 | 4.84 · 32/48 |
| Fixed128 | 1.32 · 3/3 | 1.87 · 6/6 | 2.53 · 12/12 | 3.11 · 24/24 | 3.78 · 25/48 |

Fixed128의 B1과 B2는 독립 P의 속도에도 못 미쳤다. 이 보정은 미리 준비된 P KV에 대한 짧은 실행이어서 P와 D가 동시에 동작하는 온라인 tail을 포함하지 않는다. [Stage 원시 요약](../moe_pd_expert_aware_idle_consolidation/results/summary.json)

## 온라인 창과 보호

16K 입력의 공통 N64 Poisson trace에서 예정 부하는 2.314 req/s였고 측정 시작 시각 기준 실현 부하는 1.977 req/s였다. 높은 부하의 예정·실현 값은 각각 3.215·2.747 req/s다. 아래 D request-free는 D HTTP 제출에서 마지막 SSE까지의 요청 구간을 합친 뒤 여집합을 구했다. 중앙 도착 구간을 사용했다. 그 안에는 CUDA 커널 상태, KV import가 소유한 시간, 다음 Native Decode의 예정 작업이 별도로 존재한다.

| 16K workload | D request-free 비중 | 복수 요청이 실행된 post-first-token step | P/D SM Activity | clean 절대 Decode |
|---|---:|---:|---:|---:|
| Fixed16 · 2.314 | 50.26% | 0/705 | 70.96% / 6.26% | 64/64 |
| Fixed32 · 2.314 | 39.18% | 0/1449 | 70.43% / 12.45% | 64/64 |
| Fixed64 · 2.314 | 21.44% | 461/2496 | 70.29% / 23.05% | 39/64 |
| Fixed128 · 2.314 | 8.63% | 2032/2975 | 69.55% / 38.69% | 12/64 |
| Fixed256 · 2.314 | 0.25% | 1832/1921 | 70.75% / 53.93% | 2/64 |
| Fixed64 · 3.215 | 4.59% | 292/2344 | 90.78% / 30.31% | 4/64 |
| Fixed128 · 3.215 | 0.64% | 1661/1792 | 89.80% / 44.63% | 2/64 |

표의 유휴 비중, SM 및 실행 step은 함께 기록한 관측 모드의 값이다. Fixed64 2.314와 Fixed128 2.314는 TTFT p95, TPOT p95, TBT p99와 처리량의 clean 대비 차이가 각각 1.5%·1.6% 이내였다. 나머지 비교에서 5%를 넘긴 변동이 있었으므로 해당 스케줄러/SM 사례는 DIAGNOSTIC으로 읽는다. 별도 clean Prom 카운터에서 Fixed16과 Fixed32의 총 D iteration은 각각 1,024와 2,048이며 둘 다 1 token row를 초과한 iteration이 0이었다. 같은 clean 카운터에서 Fixed64는 514/3,582, Fixed128은 2,726/3,833 iteration이 1 row를 초과했다. 이 카운터에는 첫 토큰 생성이 포함된다.

Fixed64 2.314에서 64/64 요청을 독립 SSE 수신 시각과 EngineCore token-ready 시각으로 대응시켰다. SSE TBT가 34ms를 넘은 28개 구간 모두 EngineCore에서도 34ms를 넘었고 모두 다른 요청의 D submit–first-token 구간과 겹쳤다. Fixed128 2.314에서도 88개가 같은 관계를 보였다. 이 구간은 KV 입력, 스케줄러 대기 및 다른 요청의 첫 실행을 포함한다. 관측된 상관관계를 NVLink 물리 전송만의 인과 효과로 해석하지 않는다.

Fixed64 N128에서 NIXL 관측기는 128건을 대응시켜 READ 128건과 206.16 GB를 계상했다. READ 게시부터 D worker의 KV-ready 관측까지 p95는 203.2ms였고, READ enclosure 합집합은 동일한 중앙 관측 시간의 31.1%였다. 이 동시 실행은 clean 대비 최대 14.61% 차이와 output parity 80/128 때문에 관측 자격을 잃었다. D CUPTI 버퍼에서도 346,194건이 누락돼 이 실행의 D kernel idle은 계산하지 않았다. 이 수치의 증거 수준은 DIAGNOSTIC이다.

Fixed16 N128 3.215의 독립 kernel-only 재계측은 128/128 토큰 일치 및 손실 없는 P/D 기록을 확보했다. 동일한 36.24초 구간에서 P/D kernel busy는 95.44/16.49%, P busy ∩ D kernel idle은 79.45%였다. D HTTP request-free도 함께 요구한 교집합은 26.77%였다. 관측 시 이전 clean 대비 TPOT p95가 53.64%, TBT p99가 60.82% 증가해 이 재계측도 DIAGNOSTIC이다. [실제 P/D 공동 커널 타임라인](../moe_pd_expert_aware_idle_consolidation/results/figures/10-kernel-and-request-free-trace.png)

고정 출력별 FIFO의 측정된 D-local 요청 시간을 적용한 상한에서는 Native handoff 및 첫 토큰 시점을 보존한다. 반사실적으로 첫 토큰 이후의 Decode 시간을 전부 제거해도 Fixed16/32/64/128 N64의 P HTTP backlog proxy가 겹친 창에 해당 FIFO 작업의 중앙 지속 시간을 넣을 수 있는 추가 창은 0개였다. Natural EOS는 원래 조건에서 11개 창이 들어맞았고 Decode 제거 후에도 11개였다. FIFO가 실제로 수행한 작업에는 후속 handoff와 경쟁할 수 있는 시간이 포함되며, 필요한 경우 Native D 제출을 지연시켰다. 50–750ms 가상 실행 단위와 request-free만 적용한 범위는 별도 상한 자료에 남겼다. 이 계산은 `OFFLINE_ORACLE`이다.

| Fixed16 clean 실행 | D HTTP request-free | P backlog proxy가 겹친 창 p50 / p95 | FIFO D-local 서비스 p50 | 2행 이상인 D iteration |
|---|---:|---:|---:|---:|
| N128 · 2.314 | 44.30% | 104.7 / 294.3ms | 472.0ms | 0/2048 |
| N128 · 3.215 | 36.17% | 102.2 / 282.4ms | 471.1ms | 0/2048 |
| N512 · 2.314 | 38.35% | 99.3 / 281.5ms | 471.5ms | 0/8192 |

위 세 조건에서도 첫 토큰 뒤의 Decode 시간을 전부 제거한 계산에서 해당 전체 FIFO 작업을 넣을 창은 0개였다. 더 짧은 작업이 들어갈 수 있는 시간은 관측했으나 어떤 Expert batching도 실제로 수행할 수 없었던 Fixed16에서 그 수를 늘리는 메커니즘은 확인되지 않았다.

같은 16K N64의 개선된 Packed NIXL Native에서 Fixed64 절대 Decode는 64/64를 통과했다. D HTTP request-free는 39.04%였으나 복수 token row를 포함한 iteration은 0/4096이었다. Fixed128은 2,425/5,767 iteration이 복수 행을 실행하고 절대 Decode도 통과했다. 그 조건의 P backlog proxy가 겹친 D request-free 창은 p95가 382.6ms, 최대 422.2ms였고 실제 FIFO cap2 D-local 중앙값은 954.1ms였다. 절대 SLO를 고친 Generic transport를 기준으로도 같은 제약을 확인했다. [Packed NIXL 대조](moe_pd_expert_aware_online_serving.md)

높은 부하 3.215의 128건을 Packed Native에서도 확인했다. Fixed64에서 P는 2.456 req/s를 완료했고 D HTTP request-free 비율은 20.13%였다. 절대 Decode는 128/128이었고 복수 행 iteration은 0/8192였다. Fixed128에서 P의 완료율은 2.483 req/s였고 실제 복수 행 iteration은 6,693/9,691이었다. 절대 Decode는 127/128이었다. 그때 D는 0.49%만 request-free였고 P backlog proxy와 겹친 최장 창은 149ms였다. 실제 D-local 중앙값 약 953ms가 들어갈 추가 창은 사후 상한에서도 0개였다.

[출력 길이와 관측 배치 크기](../moe_pd_expert_aware_idle_consolidation/results/figures/04-output-length-and-batching.png) · [유휴 창과 가상 실행 단위의 분포](../moe_pd_expert_aware_idle_consolidation/results/figures/05-idle-windows-and-quantum-fit.png) · [실제 Native·FIFO 타임라인](../moe_pd_expert_aware_idle_consolidation/results/figures/06-native-and-fifo-serving-timeline.png) · [창 상한 수치](../moe_pd_expert_aware_idle_consolidation/results/window_upper_bound.json)
