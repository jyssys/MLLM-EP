# PDV 연구의 선행 근거와 차별화 범위

기존 연구는 검증 피드백, Generator–Verifier 분리, 단계별 GPU 배치를 이미 다룬다.
이번 실험은 이 개념들의 최초 제안을 검증하지 않는다.
같은 Dense 모델, Search Policy, H100 예산에서 배치의 성능이 어떻게 달라지는지 검증한다.

| 근거 | 해당 연구의 실행 구조 | 이번 실험과의 경계 |
|---|---|---|
| [FastTTS](https://arxiv.org/html/2509.00195v2), [공개 코드](https://github.com/ihc-fan-lab/FastTTS) | Fig. 2는 CoT, Best-of-N, Beam, Diverse Selection, Dynamic Branching, Varying Granularity를 구분한다. 논문은 같은 장치에서의 실행 최적화를 다룬다. | 의미 단계 1, 2, 4개의 고정 검증 간격은 제한된 대조다. 공식 구현이나 동일 Search 결과로 간주하지 않는다. |
| [ThinkPRM](https://arxiv.org/abs/2504.16828), [공개 코드](https://github.com/mukhal/thinkprm) | 검증기가 여러 단계의 Critique와 판정을 생성한다. | Native Critique 및 후속 Yes/No RPC를 별도로 기록한다. Critique Cap과 유효 판정을 구분한다. |
| [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong), [공개 코드](https://github.com/shuzhangzhong/SPEX) | Reward에 의존하는 Tree Search에서 검증과 추측 생성을 중첩한다. | Feedback Barrier나 Overlap 자체는 신규 기여가 아니다. 같은 Search에서 검증 Worker의 위치를 바꾸는 대조가 핵심이다. |
| [SpecScale](https://arxiv.org/abs/2609.39334) | 추측 검색에서 중복 작업, 가지 평가 시점 및 검증 배치를 함께 다룬다. | 검색을 바꿔 절약한 계산을 배치 이득으로 세지 않는다. 공식 시스템보다 빠르다는 주장을 하지 않는다. |
| [REBASE](https://arxiv.org/abs/2410.22480) | Reward에 따라 제한된 검색 계산을 배분한다. | Search Budget의 선택과, 고정 Budget을 실행하는 물리 GPU 배치를 분리한다. |
| [EPD](https://proceedings.mlr.press/v267/singh25d.html) | Encoder, Prefill, Decode를 별도 자원에서 실행한다. 자원 배분과 Role Switching을 제안한다. | E→P→D는 이 대조의 기본 경로다. PDV에는 V가 다음 Generator 확장을 막는 간선이 추가된다. 반복 경로가 있다고 Dedicated V가 더 빠른 것은 아니다. |
| [TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7), [HydraInfer](https://arxiv.org/abs/2505.12658) | Phase 수요, SLO별 용량과 메모리를 계측한다. 배치 후보를 줄인 다음 Trace로 평가한다. | 단순 수요 비례를 TriInfer 전체 재현으로 표시하지 않는다. 같은 수요에 Feedback 간선만 바꾸는 대조가 순위에 미치는 영향을 검토한다. |
| [EAServe](https://arxiv.org/abs/2609.31551) | Encoder를 유입 제어에 사용한다. 단계 용량과 부분 오프로딩을 고려한다. | Burst 제어나 단계별 배치 자체는 기존 주제다. Verification 결과가 후속 계산을 결정하는 간선의 필요성을 별도로 검증한다. |
| [DistServe](https://arxiv.org/abs/2401.09670), [TaiChi](https://arxiv.org/abs/2508.01989) | P/D의 SLO, 배치 및 실행 경로를 다룬다. | 기본 P/D Queue와 Verifier로 인해 추가된 변화 모두를 측정해야 한다. |
| [AMPD](https://arxiv.org/abs/2602.14516), [PPD](https://arxiv.org/abs/2603.13358) | 반복 생성의 Append 또는 Round 간 KV 사용을 고려한다. | 기존 KV 알고리즘을 새로운 PDV 기여로 편입하지 않는다. |

기존 사내 수치는 [고정 GitHub 보고서](https://github.com/jyssys/MLLM-EP/blob/7ecf9a604e5dac98ccda0025fb712b382cd3747d/poc_flashvep/reports/pdv_feedback_aware_placement_final_summary.md)에서 확인했다.
[Notion 아카이브](https://app.notion.com/p/1062a9a81d8641f895f0bdf6c0702489)의 연관 기록에도 접근했다.
기존 측정과 새 측정을 합산하지 않는다.

## 제한된 Phase Cost 대조

선행연구의 논문과 공식 구현을 검토했다.
이번 실험에서는 원본 TriInfer를 재현하지 않았다.
대신 별도 Calibration의 Native RPC 및 Token Counter로 단계별 Host Cost Proxy를 만들었다.
제한된 배치 후보와 이미 수행한 Calibration Replay만 사용했다.
Held-out 측정에 포함된 배치들 사이에서 선택 결과를 평가했다.

적격 배치가 있던 Reasoning 셀 41개의 중앙 Regret은 Phase Cost의 경우 1.68%, 제한 Replay의 경우 1.67%였다.
이 값은 측정한 배치 집합의 최고 검증 완료 Goodput과 비교한다.
정답만 세는 Verified Goodput이 아니다.
적격이 아닌 배치 선택은 Regret 계산에서 Goodput 0을 배정했다.
두 방법의 최악 Regret은 모두 100%였다.
Phase Cost만 사용했을 때 적격 배치를 놓친 셀은 5개였다.
제한 Replay를 추가했을 때는 2개였다.

이 셀은 모델·부하·서버 시작의 조합이다.
41개 독립 Dataset을 뜻하지 않는다.
Stage Proxy를 원본 TriInfer의 GPU Service Demand와 같은 값으로 해석하지 않는다.
여러 셀의 낮은 중앙 Regret과 제한된 셀의 큰 오류를 모두 보존한다.
이 결과는 Feedback-aware Cost Model의 추가 이득을 입증하지 않는다.
