# 검증 시스템 선행연구와 재현 범위

별도 검증 Worker 또는 겹쳐 실행한다는 이유만으로 신규성을 주장할 수 없다. 이번 캠페인의 주요 비교 축은 같은 예산에서 P, D, V를 어느 GPU에 둘지다.

| 선행연구 | 실제 방법 | 이번 비교에서의 범위 |
|---|---|---|
| [Training Verifiers](https://arxiv.org/abs/2110.14168) | 여러 풀이 중 검증 모델의 점수로 답을 선택 | Best-of-N 검증 품질 기준 |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) | 결과뿐 아니라 중간 단계에 대해 학습하고 점수를 부여 | PRM과 ORM을 구분하는 근거 |
| [FastTTS](https://arxiv.org/abs/2509.00195), [코드](https://github.com/ihc-fan-lab/FastTTS) | 생성/검증의 다른 배치 요구를 활용. Prefix-aware 배치와 LookAhead | 직접 관련. 전용 검증이나 별도 배치를 최초로 주장하지 않음 |
| [SpecScale](https://arxiv.org/html/2609.39334v1) | 추측 실행의 중복을 줄이고 검증을 늦추거나 후보를 일찍 제거 | 원문과 알고리즘 감사. 공식 실행 코드는 확인하지 못함 |
| [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong), [공식 아티팩트](https://github.com/shuzhangzhong/SPEX) | REBASE/ETS·RSTAR-MCTS에서 점수 전 분기 확장. 요청 간 예산 및 조기 종료 | 공식 드라이버와 patched SGLang 의존성을 확인. 자체 Proxy와 구분 |
| [PPD](https://proceedings.mlr.press/v306/li26dq.html) | 멀티턴의 최초 Prefill과 후속 Prefix 재사용 경로를 분리 | V의 서로 다른 가중치와 피드백 의존성은 별도의 문제 |

SPEX 아티팩트는 `6333f10f1ef9b637bd7e5accb7dcc6447a334ee4`에서 확인했다. README는 SGLang submodule을 지정했다. 해당 Git 트리에는 고정 gitlink가 없었다. 공개 reward-model 브랜치 `9e9974d49e64739b5210b1195aa64305ec8687d1`를 별도로 확인했다. README의 [생성기](https://huggingface.co/tkitsers/Llemma-metamath-7b)는 7B, [검증기](https://huggingface.co/tkitsers/Llemma-reward-model)는 34B다. 공식 API는 `forward_only`와 단계별 `scores`를 사용한다. Qwen PRM의 Native `/pooling`과 그대로 호환되지 않는다.

완료한 후보부터 PRM에 보내는 대조는 다음 단계의 생성을 추측하지 않는다. 별도 Beam Proxy는 한 번에 한 탐색 작업을 허용한다. 예상한 부모가 실제 1위일 때만 결과를 사용한다. 조기 종료나 SPEX 전체 알고리즘을 재현한 것이 아니다.

SpecScale 원문은 단일 A100 80GB에서 Qwen2.5 3B·7B와 Llama 계열 3B·8B를 평가했다. 자체 Continuous Batching과 Paged Attention을 사용했다. 검증의 토큰 기준, 형제 요청 완료 및 최대 지연 횟수로 Verify Queue를 비웠다. 이번 Native Proxy는 그중 토큰 기준과 짧은 시간 제한만 사용했다. 모델과 GPU가 다른 논문 수치는 비교 표에 넣지 않았다.

## 원본 SPEX 드라이버 실행

위 공개 reward-model 브랜치에서 vLLM 0.3.3과 Torch 2.1.2를 사용했다. Router 포트를 명시적으로 분리했다. Detokenizer가 Event Loop를 만드는 호환 Patch를 적용했다. 검색 코드는 수정하지 않았다. 정식 Llemma 생성기와 34B PRM을 H100 한 대씩에 올렸다. PRM의 단계 점수 API를 먼저 확인했다.

| 원본 Closed-loop Arm | 완료 | 정답 | 전체 시간 | 처리량 |
|---|---:|---:|---:|---:|
| BFS, Spec OFF | 16/16 | 7/16 | 37.04s | 25.92문제/min |
| BFS, Spec ON | 16/16 | 5/16 | 55.04s | 17.44문제/min |

이 대조는 폭 4, Thread 4다. 조기 종료는 두 Arm 모두 껐다. 서버를 공유하므로 두 번째 Arm에 워밍업 이력이 있다. 실행은 각 한 번이다. 이 수치로 SPEX 원문의 성능을 반증하지 않는다. Qwen3-8B PDV와 직접 비교하지도 않는다.

같은 검색 Coroutine에 Open-loop 도착만 연결한 별도 대조를 실행했다. 같은 Llemma 모델 및 같은 문제 32건을 사용했다. 제공 요청은 각 Arm에서 모두 완료됐다.

| Open-loop Arm | 최종 답변 p95 | 정답 | 완료 처리량 | 기록된 생성 호출 |
|---|---:|---:|---:|---:|
| Spec OFF | 18.55s | 18/32 | 0.420건/s | 832 |
| Spec ON | 13.67s | 19/32 | 0.415건/s | 1,715 |

추측 실행은 이 Trace에서 완료 지연을 26.32% 줄였다. 완료 처리량은 늘지 않았다. API는 결과를 한 번에 반환했다. TTFT, TPOT, TBT 및 전체 Decode SLO는 미측정이다. 이 결과의 근거 수준은 Native Open-loop 시작 1회다. 두 Arm은 같은 서버를 이어서 사용했다.

원본: [Closed-loop 로그](../pd_verification_disaggregation/evidence/raw/pdv/spex_official_driver_safe_ports/), [Open-loop Trace](../pd_verification_disaggregation/evidence/raw/pdv/spex_official_open_loop/).
