# PDV Method II: 선행 연구와 신규성의 경계

## 배치 최적화

[TriInfer](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf)의 Algorithm 2와 §4.4는 역사 Trace의 E/P/D 작업량을 계산한다.
TTFT와 TBT 제약으로 Batch 한도를 정한다.
Decode KV 메모리 제약을 적용한다.
그 한도에서 Phase별 서비스 처리량을 프로파일링한다.
Phase별 실행 시간에 비례해 Worker 수를 배분한다.
세 가지 합성 배치를 Native Replay로 비교해 Goodput이 가장 높은 배치를 선택한다.
이번 B6는 이 구조를 PDV에 적용한 **TriInfer-style Adaptation**이다.
원본 TriInfer를 실행한 비교가 아니다.
B6는 동일한 후보 메모리 제약, Phase Capacity 보정 및 제한적인 신규 Replay를 사용한다.
기존 EPD에서는 E가 P와 D 앞에 놓인다. [EPD](https://arxiv.org/html/2501.05460v3).

[DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)는 P/D 분리와 SLO 중심 자원 최적화를 다룬다.
[TaiChi](https://arxiv.org/abs/2508.01989)는 TTFT·TPOT 제약에 따라 P/D 집약과 분리의 중간 배치를 사용한다.
[EAServe](https://pact2026.github.io/program/papers/pact26-final633.pdf)의 HAS는 Stage Capacity로 후보를 줄이고 Bayesian Optimization으로 GPU 할당, Encode Batch 및 Prefill Offload를 함께 선택한다.
EAServe는 이미 3단계 용량과 후보 측정 비용을 배치에 반영한다.
EAServe의 Encode는 처음 입력을 처리한다. 반복적인 Search의 V와는 실행 위치가 다르다.
[AlpaServe](https://www.usenix.org/conference/osdi23/presentation/li-zhouhan)는 여러 모델을 같은 자원에 배치할 때 Burst와 병렬화 비용의 관계를 다룬다.
[OServe](https://arxiv.org/abs/2602.12151)는 시계열 부하 예측으로 Serving 배치를 바꾼다.
[ConServe](https://arxiv.org/abs/2606.01839)는 Agent 대화에서 첫 Turn과 이후 Tail을 분리한다.
ConServe는 비용 예측 대신 관측 가능한 입력 길이와 Decode KV 점유를 사용한다.
[Presage](https://arxiv.org/abs/2611.36851)는 의존 Stage의 남은 서비스를 예측하고 모델 Demand 시점에 따라 GPU 자원과 모델 배치를 조절한다.
따라서 의존성이 있는 워크플로를 관측하거나 자원을 배분한다는 점만으로는 신규성이 없다.

## Verification

[FastTTS](https://arxiv.org/abs/2509.00195)는 엣지에서 TTS 실행 최적화를 다룬다.
[SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong)는 Reward Dependency를 명시한다.
후보 추측 확장, 요청 간 예산 배분, 조기 종료를 사용한다.
[SpecScale](https://arxiv.org/abs/2609.39334)은 Search 가지치기, 중복 연산 제거 및 검증 연기를 다룬다.
반복 검증과 Feedback 지연의 존재 자체는 새 발견이 아니다.
이 연구는 Search와 Verifier를 고정하고, 같은 GPU 예산의 Native 배치 선택을 검증한다.
다른 Runtime의 속도 차이를 이 연구의 Placement 속도 차이로 사용하지 않는다.

## 길이·불확실성·측정 예산

[Efficient LLM Scheduling by Learning to Rank](https://arxiv.org/abs/2408.15792)는 출력 길이 순위가 Scheduling에 도움이 된다고 보인다.
[Uncertainty-Aware Output Length Predictions](https://arxiv.org/abs/2604.00499)는 길이의 불확실성을 Scheduling에 사용한다.
[Hyperband](https://jmlr.org/papers/v18/16-558.html)는 Successive Halving을 이용해 평가 예산을 배분한다.
출력 길이, 불확실성 또는 다단계 탐색 자체는 신규 기여가 아니다.

검증할 차이는 두 가지다.
첫째, 가지의 누적 경로가 D 출력과 V 문맥의 서로 다른 변화를 설명하는가?
둘째, 동일 비용에서 V의 독립적 관측이 모든 요청의 대기열 관측보다 더 나은 배치를 선택하는가?
두 번째가 확인되지 않으면 일반적인 부하 관측의 효과를 V 전용 Method의 효과로 부르지 않는다.

## Hidden Demand의 직접 관련 연구

[Presage §4.2.2](https://arxiv.org/html/2611.36851v1#S4.SS2)는 Ready Queue에 없어도 후속 모델 수요가 발생한다는 문제를 이미 다룬다.
현재 실행 상태로 선행 Stage의 완료 시점을 예측한다.
그 값으로 선행 의존성이 풀릴 시점과 구간별 모델 수요를 추정한다.
목적은 실행 중 모델 GPU 할당과 전환이다.
이번 대조는 같은 TTS 정책의 고정 PDV 배치를 선택할 때 어느 후보의 측정을 연장할지 결정한다.
가려진 수요의 존재나 미래 수요 예측 자체는 신규 기여가 아니다.

[Dyserve §4.1–4.2](https://arxiv.org/html/2607.02942#S4)는 모델과 검증 정책 쌍의 토큰 수 및 품질을 먼저 측정한다.
직렬 및 병렬 검증 호출의 구조를 사용해 물리 실행 계획을 선택한다.
실행 중 부하에 따라 아직 제출하지 않은 노드의 모델·검증 정책·백엔드를 바꿀 수 있다.
이번 비교는 검증 정책 및 Search Budget을 고정한다.
두 연구의 동작 범위가 다르다는 점만으로 이번 Method의 실측 이득을 주장하지 않는다.

[InferLine](https://arxiv.org/abs/1812.01776)은 Stage별 프로파일링과 시뮬레이션으로 복제 및 Batch 설정을 선택한다.
단계별 부하 및 마감 목표로 Serving 자원을 최적화한다는 점은 선행 근거가 있다.
[Herschel §5](https://arxiv.org/html/2609.40247v1#S5)는 운영 중인 LLM 서비스에 관측을 붙이고 필요한 구간만 수집한다.
운영 중 병목 진단의 관측 비용을 줄이는 목적이다.
이 연구의 Profile 예산은 후보 Native 배치를 시작하고 부하를 유지하는 실제 예약 비용이다.
이 네 연구를 현재 PDV 예산 실험에서 실행한 기준선으로 간주하지 않는다.
