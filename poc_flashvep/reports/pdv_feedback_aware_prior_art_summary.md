# 선행연구와 비교 경계

이번 연구는 검색 정책을 고정한 채 P, D, V의 GPU 배치를 비교한다. 검증이 검색을 차단한다는 사실이나 검증을 별도로 실행한다는 사실은 새로운 주장이 아니다.

## TTS 및 Verification

| 연구 | 원문에서 확인한 범위 | 이번 비교와의 관계 |
|---|---|---|
| [Training Verifiers](https://arxiv.org/abs/2110.14168) | 여러 후보를 생성하고 별도 검증기로 순위를 매긴다. | 마지막 점수만 사용하는 대조의 근거다. GPU 배치 비교가 아니다. |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) | 과정 및 결과 감독을 비교한다. | Intermediate Score의 품질 동기다. 배치에 따른 품질 보존을 별도로 검증한다. |
| [FastTTS](https://arxiv.org/html/2509.00195v2) · [코드](https://github.com/ihc-fan-lab/FastTTS/tree/1c01d54efe41d9b503895385fdbe08393fa2c513) | Figure 2와 §3.1은 CoT, BoN, Beam, Diverse Selection, Dynamic Branching, Varying Granularity를 구분한다. Single-device의 추측 확장, 메모리 배분, Prefix-aware Scheduling을 다룬다. | 이번 Search는 Native API 기반의 고정된 실험 정책이다. 원본 FastTTS를 재현했다고 주장하지 않는다. |
| [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong) · [코드](https://github.com/shuzhangzhong/SPEX) | Reward 의존성으로 멈추는 Tree Search를 분석한다. 추측 경로 선택, 요청 간 추측 예산, 조기 종료를 사용한다. | Feedback Barrier 자체는 기존 현상이다. 공개 SGLang Reward Fork를 연결한 upstream 검색과 Native HTTP 연결 대조를 분리한다. 다른 런타임을 직접 비교해 PDV 우위를 주장하지 않는다. |
| [HeteroReason](https://research-information.bris.ac.uk/ws/portalfiles/portal/498302702/MICRO_26_HeteroReason_CR.pdf#page=6) · [공개 아티팩트](https://github.com/zehuanzhang/HeteroReason) | FPGA의 Draft Decode와 GPU의 초기 Draft Prefill, PRM 및 Target Refinement를 분리한다. §5는 검증을 기다리는 동안 다음 단계를 실행한다. §6의 주 성능 비교는 Batch 1이고, 이기종 E2E는 Trace 기반 Simulator를 쓴다. | 검증 피드백으로 인한 유휴와 검증·생성의 중첩을 이미 다룬다. 이번 비교는 같은 H100 예산과 동일 Search Policy의 Native Online 배치다. FPGA, 작은 Drafter 및 Target Refinement를 재현하지 않았다. |
| [SpecScale](https://arxiv.org/pdf/2609.39334#page=7) | 조기 Pruning, 동일 후보 계산 제거, 지연 검증을 사용한다. 토큰 한도, Sibling 완료, 지연 횟수로 검증 배치를 Flush한다. §5는 80GB A100 1대의 자체 런타임을 사용한다. | 기존 최적화가 Feedback 대기와 V 수요를 바꿀 수 있다. Native 토큰·시간 한도 배치는 일부만 대조한다. 논문 전체 또는 동일 Native 구현과 같지 않다. |
| [ThinkPRM](https://arxiv.org/abs/2504.16828) · [코드](https://github.com/mukhal/thinkprm) | 생성형 PRM은 설명과 판정을 생성한다. 공개 코드의 전체 후보 점수는 마지막 Yes/No Logprob 쌍을 사용한다. | 판정 누락과 출력 제한을 별도로 센다. V 내부 Prefill과 Decode를 구분한다. |
| [GenPRM](https://arxiv.org/abs/2504.00891) | 생성형 과정 검증과 추가 Test-time Compute를 다룬다. | 생성형 V의 동기다. 별도 체크포인트는 계측하지 않았다. |
| [KV-PRM](https://arxiv.org/abs/2607.09153) | 학습한 검증기가 생성기 KV를 읽어 텍스트 재계산을 줄인다. | 이번 일반 텍스트 PRM은 생성기 KV를 읽지 않는다. 해당 Adapter를 학습하거나 구현하지 않았다. |

## 배치와 Resource Allocation

| 연구 | 관련 Mechanism | 이번 연구에서 분리한 질문 |
|---|---|---|
| [DistServe](https://arxiv.org/abs/2401.09670) | P/D 분리와 단계별 SLO 용량 및 네트워크 배치. | 외부 V의 수요와 검색 간선이 추가된 경우를 비교한다. |
| [TaiChi](https://arxiv.org/abs/2508.01989) | P/D 집계와 분리를 연결하는 유연한 처리 경로. | Hybrid Placement 자체가 신규성은 아니다. |
| [TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7) · [HydraInfer](https://arxiv.org/abs/2505.12658) | 토큰·이미지 수요를 계산한다. SLO를 만족하는 배치 크기와 KV 메모리 한도를 구한다. 계측 처리량으로 단계 시간을 추정한다. 비례 Worker 배분 뒤 E+P+D, EP+D, ED+P를 실제 Trace로 재실행한다. | 공개 [코드 저장소](https://github.com/dongxianzhe/triinfer/tree/7c4e61c6658b1655bda7d7df64063adb0a07f991)에는 구현이 없었다. 제한된 템플릿, Native 초기화 통과 후보, 단계 비용, 보정 실행으로 일부를 재현한다. 완전한 포화 용량 탐색은 재현하지 못했다. |
| [EAServe](https://arxiv.org/abs/2609.31551) | Encode를 유입 조절 단계로 사용한다. 부분 오프로딩과 단계 용량 기반 구성 탐색을 결합한다. | 단계 간 Burst 제어는 기존 주제다. 검색의 이전 V 결과가 다음 G 작업을 정하는 경우만 차별 후보로 남는다. |
| [AMPD](https://arxiv.org/abs/2602.14516) · [PPD](https://arxiv.org/abs/2603.13358) | 반복 Append Prefill을 P 또는 D로 라우팅한다. 기존 KV가 있는 D에서 다시 전송할 비용을 줄인다. | D-local Append는 제한된 Native 대조다. 원본 Runtime 및 전체 정책을 재현하지 않았다. |
| [Mistral llm-d Prefix-based PD](https://github.com/mistralai/llm-d-router-public/blob/mistral-main/docs/disaggregation.md#conditional-decode-412-gate) | D의 캐시에서 빠진 Suffix 길이에 따라 로컬 처리를 선택한다. 조건부 조기 Decode에 같은 Gate를 적용한다. | 기존 D의 Prefix를 이용한 경로 선택은 신규성이 아니다. 이번 실험은 해당 라우터를 재현하지 않았다. |

이 조사에서 동일 P/D/V 예산과 동일 후보 집합으로 피드백 간선만 바꾼 배치 결과는 찾지 못했다. 이 문장은 확인 범위에 한정된다. 최초 연구라는 뜻은 아니다.

기존 자료는 [고정 GitHub 원문](https://github.com/jyssys/MLLM-EP/blob/a0d35e4a3978d5f627b73f4e915426b2c9aefd5e/poc_flashvep/reports/pdv_disaggregation_final_summary.md)과 [Notion 기록](https://app.notion.com/p/42c0ee8277e4810b9706dd7173bfcbf5)을 대조했다. 이전 Bon4 결과와 현재 Beam 결과를 합치지 않는다.

## 공개 SPEX의 실제 대조

공개 SPEX `6333f10f1ef9b637bd7e5accb7dcc6447a334ee4`의 검색을 사용했다. Llemma 7B 생성기와 34B Reward를 각각 H100에 상주시켰다. 공개 Reward Fork의 SGLang API를 사용했다. 실험기는 도착 Trace와 최종 시각을 기록했다. 원본 Search의 RPC는 비스트리밍이다.

| 설정 | Offered req/s | 완료 | 정답 | 최종 p95 (초) | 정답/s |
|---|---:|---:|---:|---:|---:|
| 동기 | 0.55 | 64/64 | 30/64 | 15.472 | 0.226 |
| 추측 | 0.55 | 64/64 | 35/64 | 13.642 | 0.263 |

같은 문제와 도착 Seed 90145를 사용했다. 시작 하나에서 두 조건을 실행했다. 이 비교의 정답/s는 절대 Decode SLO를 포함하지 않는다. 후보와 실제 생성 작업량도 같지 않다. 이를 같은 계산량의 PDV 배치 효과로 해석하지 않는다.

원자료: `evidence/raw/spex_followup/`. 런타임과 Cohort가 다른 Native 결과와 비율을 계산하지 않는다.

## 같은 검색의 Native HTTP 연결

공개 Search Coroutine은 유지했다. 생성 및 검증의 실제 호출은 Native vLLM에 연결했다. Generator는 Llemma-7B, V는 Llemma Reward 34B다. 3GPU의 두 배치에서 같은 MATH-500 Follow-up 32문제 및 0.65 req/s를 사용했다. 이 비교는 Llemma Native HTTP Port다. 원래 SGLang 구현의 수치와 직접 비교하지 않는다.

| 배치 | 추측 | 완료 | 정답 | 최종 p95 (초) | Verified Goodput (답변/s) | Decode 통과 | 기록한 생성 tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| (PD)(PD)(V) | OFF | 32/32 | 9/32 | 23.025 | 0.105 | 24/32 | 58,629 |
| (PD)(PD)(V) | ON | 32/32 | 11/32 | 22.324 | 0.117 | 27/32 | 86,667 |
| (P)(D)(V) | OFF | 32/32 | 11/32 | 22.410 | 0.127 | 29/32 | 56,766 |
| (P)(D)(V) | ON | 32/32 | 11/32 | 30.232 | 0.102 | 23/32 | 84,037 |

각 배치는 첫 독립 시작의 값이다. `(PD)(PD)(V)`는 OFF를 먼저 실행했다. `(P)(D)(V)`는 ON을 먼저 실행했다. 첫 선별에서는 Native RPC 오류가 없었다. Verified Goodput은 모든 기록된 V RPC의 유효 점수를 요구하는 보수적인 경계다. 모든 Arm이 Decode 95%를 놓쳤다. 두 배치에서 달라 보인 최종 지연 효과는 독립 교차 실행에서 확인한다.

첫 완전 PDV에서 추측을 켜면 완료한 P RPC 기록이 1,039→1,654건으로 늘었다. P RPC p95는 112.28→117.72 ms였다. Hybrid는 Generator가 집계돼 별도 P RPC가 없다. 이 차이는 추측 분기가 PD의 추가 Prefill 호출을 늘릴 수 있다는 후속 가설의 근거다. 물리적인 NIXL 비용, 중첩, 배치 효율을 이 RPC 수로 대체하지 않는다.

### 독립 시작과 물리 GPU 교환

32개 MATH-500 문제와 Offered 0.65 req/s를 고정했다. 독립 시작을 배치마다 두 개 추가했다. 두 번째 시작은 Arm 순서를 바꿨다. 세 번째 시작은 두 배치가 사용한 GPU 집합을 바꿨다. 이 표의 모든 시작은 측정 전 별도 문제 하나를 사용했다.

| 배치 | 시작 | 동기→추측 최종 p95 (초) | 동기→추측 Verified Goodput (답변/s) | 동기→추측 Decode 통과 | 동기→추측 정답 |
|---|---:|---:|---:|---|---|
| `(PD)(PD)(V)` | 1 | 23.025→22.324 | 0.105→0.117 | 24/32→27/32 | 9/32→11/32 |
| `(PD)(PD)(V)` | 2 | 14.993→31.758 | 0.157→0.102 | 28/32→17/32 | 12/32→12/32 |
| `(PD)(PD)(V)` | 3 | 21.952→22.496 | 0.144→0.094 | 26/32→23/32 | 11/32→12/32 |
| `(P)(D)(V)` | 1 | 22.410→30.232 | 0.127→0.102 | 29/32→23/32 | 11/32→11/32 |
| `(P)(D)(V)` | 2 | 22.626→18.691 | 0.140→0.107 | 31/32→24/32 | 11/32→11/32 |
| `(P)(D)(V)` | 3 | 17.382→18.893 | 0.114→0.040 | 31/32→28/32 | 9/32→8/32 |

완전 PDV의 추측은 세 시작 모두 Verified Goodput이 낮았다. 최종 p95의 방향은 같지 않았다. 두 Native 배치에서 모든 추측 Arm은 생성 토큰과 V 호출을 늘렸다. 같은 문제를 반복했으므로 정확도의 독립 표본 수는 32다. 모형이나 Search Policy가 다른 결과를 동일 계산량의 아키텍처 이득으로 보지 않는다.

완전 PDV의 두 번째 시작에서 NIXL Counter의 전송량은 68,048,388,096→110,259,863,552 bytes였다. 세 번째 시작에서는 69,122,129,920→112,273,129,472 bytes였다. P RPC는 두 번째 시작 1,012→1,639건, 세 번째 시작 1,026→1,669건이었다. 이 측정은 Native HTTP 연결 대조의 결과다. 공식 SPEX가 일반적으로 느리다는 결론은 아니다.

### 충분한 준비를 한 SPEX와 D-local Append

완전 PDV에서 세 Arm을 다시 실행했다. 두 GPU 집합에서 반대 순서로 실행했다. 이전 한 문제 대신 별도 문제 8개로 준비했다. 32개의 측정 문제, Offered 0.65 req/s 및 검색 예산은 같았다.

| GPU 집합 | Arm | 최종 p95 (초) | Decode | Verified Goodput (답변/s) | P RPC | NIXL Counter (bytes) |
|---|---|---:|---|---:|---:|---:|
| 0–2 | Sync | 19.805 | 32/32 | 0.11435 | 1,108 | 74,625,056,768 |
| 0–2 | Spec | 24.642 | 21/32 | 0.09225 | 1,720 | 115,695,681,536 |
| 0–2 | Spec + Append | 24.230 | 29/32 | 0.10687 | 741 | 49,794,777,088 |
| 3–5 | Sync | 20.708 | 31/32 | 0.10167 | 1,053 | 70,934,069,248 |
| 3–5 | Spec | 37.433 | 24/32 | 0.10502 | 1,598 | 107,508,400,128 |
| 3–5 | Spec + Append | 26.876 | 22/32 | 0.08032 | 742 | 49,996,103,680 |

추측 Arm에 기존 D-local 경로를 더하면 P를 거치지 않은 호출은 962회와 855회였다. 이 호출 수는 Cache 적중 수가 아니다. 추측 Arm 대비 NIXL Counter는 각각 약 57.0%와 53.5% 줄었다. 최종 p95는 줄었지만 두 GPU 집합에서 Sync보다 높았다. 동기 대조는 두 시작에서 Decode 기준을 통과했다. Append는 두 시작 모두 기준을 놓쳤다.

Append의 TBT p99는 18.277 ms와 18.784 ms였다. Spec에서는 11.491 ms와 11.819 ms였다. 같은 측정의 TPOT p95는 Append 7.298 ms 및 7.392 ms, Spec 6.942 ms 및 7.119 ms였다. D 경로로 이동한 계산과 추측 후보의 총연산량을 서로 바꿔 해석하지 않는다. 실제 생성 토큰은 Sync가 약 56–57천 개였고 두 추측 Arm이 약 85–90천 개였다.

이 결과는 Native 연결 및 해당 고정 Cohort에 한정한다. 기존 D-local 경로를 활용한 대조다. 독립적인 신규 PDV 방법이 강한 Sync보다 좋다는 근거는 얻지 못했다. 원자료는 `spex_native_append_{left,right}/` 및 `spex_results.json`이다.
