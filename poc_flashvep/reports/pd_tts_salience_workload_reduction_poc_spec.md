# PD + Test-time Scaling 및 Salience Workload Reduction — 실험 계약

이 문서는 두 Track의 실험 계약이다. 실행 완료 또는 성능 개선의 근거로 사용하지 않는다.

## 자원과 증거

- H100 8개, GPU 0–3은 초기 A, GPU 4–7은 초기 B. 재할당 전 물리 GPU UUID와 소유권을 확인한다.
- 병렬 실행을 허용한다. 경쟁하는 프로세스와 NVLink 누적 Payload를 기록한다. 공유 자원의 영향을 제거했다고 가정하지 않는다.
- 실험 브랜치는 이전 실험 Remote SHA `c78568bb533ef6119afd30c07392a3d456db18fb`에서 분리한다. 기존 Checkout과 Index를 수정하지 않는다.
- 실측, 진단, 구조적 비용, Oracle, 정합성 전용 실행, 미실행을 구분한다. 초기 단일 Start는 `MEASURED_ONLINE_SCREEN`이다.

## Track A: 동일한 N으로 비교

- Qwen3-8B와 Qwen3-30B-A3B의 원본 BF16 Thinking 경로를 사용한다. Temperature 0.6, Top-p 0.95, Top-k 20, Min-p 0을 고정한다.
- MATH-500 및 AIME24에서 실제 Prompt를 가져온다. Discovery와 Held-out에는 같은 문제를 넣지 않는다. 첫 단일 서버 샘플링은 모델당 32개 Prompt와 N=8이다.
- 분기별 RNG는 Prompt Seed + 전역 분기 번호다. 자연 EOS를 허용한다. 출력 Cap은 시작 전에 기록한다. Length Cap은 EOS가 아니다.
- Final Answer Latency는 예정 도착부터 모든 분기 완료까지다. CPU 투표 시간은 별도다. `Pass@N`과 Majority 정확도를 구분한다. 파싱 실패율을 보고한다.
- 비교 대상은 Native Agg DP4, 가능한 Agg TP2×2, Native PD 2P/2D 또는 1P/3D 및 집중·분산 배치다. 각 요청은 N 전체를 유지한다.
- Native KV 원격 Descriptor를 여러 소비자에게 복제하지 않는다. 각 D에 별도 Producer 예약을 확보한다. 필요한 경우 첫 실제 분기의 수신 이후 D-local APC로 나머지 분기를 실행한다. 실제 Cache Hit와 중복 계산을 확인한다.
- 60초 Final Answer, TTFT 5초, 요청의 모든 분기 TPOT 33ms 및 모든 양의 TBT 34ms를 SLO 기준으로 기록한다. 상대 TPOT/TBT 보호 기준은 5%다.
- GO에는 가장 강한 적격 기준선 대비 15% 이상 Online 개선, 품질 계약 및 독립 Server Start 3회가 필요하다. 실측보다 낙관적인 Oracle은 성능 결과가 아니다.

## Track B: 압축 품질 먼저

- 같은 Qwen3-8B 원본 BF16 Target과 Qwen3-0.6B 초안으로 시작한다. 실제 Token ID 어휘를 대조한다.
- LongBench v1의 HotpotQA, MuSiQue, Qasper, 2WikiMultiHopQA를 사용한다. 4,096–32,768-token 범위에서 원문을 자르거나 반복하지 않은 서로 다른 문서를 고른다. 각 Task에서 보정 12개와 별도 Held-out 12개를 동결한다.
- Context의 내부 토큰만 제거할 수 있다. 원래 순서와 Query, Instruction, Special Token을 유지한다. Compact Position Online Proxy와 원본 Position을 보존하는 Offline Control을 같은 구현으로 부르지 않는다.
- 보정은 Full, 무작위, Head/Tail, Query, Draft Attention을 사용한다. Keep Ratio 70/50/30/20/10%를 탐색한다. 분모는 실제 전체 입력 Token 수다.
- 자연 EOS의 정규화 F1과 EM을 측정한다. 초기 선별은 Full 대비 평균 F1 하락 2%p 이내다. Task 중 5%p가 넘는 하락이 있으면 그 정책을 보류한다. Final Gate는 별도 Held-out F1 1%p 비열등성과 Task별 악화를 함께 확인한다.
- 고정 출력 성능은 16/32/64 Token을 별도로 사용한다. TTFT 5초, TPOT 33ms, 모든 양의 TBT 34ms 및 절대 Decode Attainment 95%를 사용한다. 자연 출력에서 1개 Token 요청은 별도로 센다. 관측하지 못한 후속 간격에 수치를 부여하지 않는다.
- APC는 주 비교에서 끈다. P/D에는 동일 KV 바이트 예산을 준다. Draft Weight와 추가 Buffer는 무료 장치로 계산하지 않는다.
- Host에서 D 제출이 비어 있어도 GPU 실행 가능 구간이라고 단정하지 않는다. Decode가 대기하거나 실행 가능한 경우 Draft를 넣지 않는다. 안전한 실행 시간과 Held-out 품질이 확인되지 않으면 D-side 삽입을 실행하지 않는다.
- GO에는 적격 Online Baseline 대비 15% 이상 TTFT 또는 Goodput 개선과 실제 Target Prefill Token 30% 이상 감소가 필요하다. Decode 절대·상대 Gate, 품질 및 독립 Start 3회도 통과해야 한다.

## 실행 범위

초기 실험이 품질이나 안전 Gate를 통과하지 못하면, 영향을 구분하는 최소 대조를 수행한다. 불가능한 설정은 `BLOCKED` 또는 `NOT_MEASURED`로 기록한다. 검증되지 않은 방법의 실측치를 채우지 않는다.
