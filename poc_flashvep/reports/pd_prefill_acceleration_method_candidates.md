# PD + Prefill Acceleration: 후속 방법의 선택 기준

이번 PoC의 단위는 같은 체크포인트와 같은 도착 시각으로 실행한 온라인 비교다. 개별 가속률이나 전송 바이트 절감만으로 새 방법을 채택하지 않는다. [성능 결과](pd_prefill_acceleration_online_pareto.md)와 [원인 분해](pd_prefill_acceleration_bottleneck_attribution.md)는 증거 수준을 구분한다.

## 후보와 필요한 증거

| 후보 | 먼저 적용할 대조군 | 새 방법을 평가할 조건 |
|---|---|---|
| Hybrid KV와 recurrent state의 독립 전송 | 같은 Qwen3.5-9B 체크포인트의 Native NIXL, DS layout, APC 위치 전환 | 출력 정합성을 해결한다. 그 뒤 recurrent state의 독립 준비 시점과 KV가 노출하는 동기화 지연을 확인한다. 전송을 나눴을 때 버퍼 회수와 최종 state가 동일해야 한다. |
| PCP와 KV Handoff의 통신 스케줄 | 같은 GPU 수의 P-side DP, TP, PCP, 기본 NIXL | PCP Collective와 KV 전송의 겹침을 실제로 계측한다. 분리된 시간대나 같은 토폴로지의 대조에서 경합이 재현되어야 한다. PCP의 다른 배치 구조나 release 오류는 해당 증거가 아니다. |
| Dense KV descriptor 묶음 | 동일 바이트에서 native block size와 layout을 조정한 NIXL | 기존 native 설정으로 제거할 수 없는 비용이 남아야 한다. 단일 포스트 시간이나 descriptor 수 감소는 TTFT 개선을 입증하지 않는다. |
| Prefix state의 위치 선택 | P-local, D-local, 양쪽 cache, native cache-aware routing | 어느 위치에서 실제 hit가 났는지 확인한다. 현행 [Dynamo](https://docs.dynamo.nvidia.com/dynamo/v1.5.0/advanced-customizations/conditional-disaggregation)와 [PPD Disaggregation](https://arxiv.org/abs/2603.13358)이 지원하는 재사용으로도 해결되지 않아야 한다. |
| D-side Prefill 실행 | Strong Native PD와 가용한 FluidPD/KAIROS 방식 | Decode가 실행 가능할 때는 추가 작업을 시작하지 않는다. Headroom을 주장하려면 전송·admission·비선점 커널까지 포함한 안전 실행 시간이 필요하다. |
| Native Sparse Indexer 협력 | 동일 체크포인트와 정밀도의 공식 Sparse 경로 | 지원되는 체크포인트를 한 번에 P와 D에 상주시켜야 한다. [IndexServe](https://arxiv.org/html/2611.41127v1)의 Decode 결과를 Prefill 성능 대조군으로 쓰지 않는다. |

## 공통 중단 조건

기존 옵션 변경으로 현상이 사라지면 신규 실행 메커니즘을 구현하지 않는다. CUDA Stream Priority만으로 이미 실행 중인 GPU 커널의 선점이나 Decode SLO를 보장하지 않는다. GPU 사용률이나 변동 폭만 보고 선택하지 않는다.

실제 방법을 채택하려면 독립 서버 시작과 새 요청 조건에서 결과가 재현되어야 한다. 가장 강한 적격 기준선 대비 온라인 TTFT p95 또는 Joint Goodput을 15% 이상 개선해야 한다. 다른 주요 지표, 기존 생성 품질, 절대 Decode SLO 및 5% 상대 보호 조건을 함께 확인한다.

## 가장 유용한 후속 한 단계

새 GPU 분할을 설계하기 전에 Hybrid PD의 D Admission 경계를 계측한다. 반복 Prefix와 실제 재사용 요청 Trace를 분리한다. 두 종류의 Trace에서 도착 Seed와 출력 검사를 먼저 고정한다. 현행 Native D Sequence Cap과 기본 정책을 포함한다. 기존 Cap이 Tail을 완화하는 만큼 TTFT를 얼마나 늘리는지 확인한다.

동일 요청의 D 제출, Remote READ 게시·완료, Worker 첫 Token과 Client 전달을 구분한다. 환경이 허용하면 좁은 CUDA Trace에 Clean/Profile/Clean을 적용한다. Observer 영향이 5%를 넘으면 진단으로만 쓴다. Native 정책을 넘어서는 조치의 여지가 있는지 확인하기 전에는 새 GPU Offload를 실행하지 않는다.
