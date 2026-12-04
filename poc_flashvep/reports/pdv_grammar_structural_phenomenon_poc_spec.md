# PDV와 Grammar-aware PD 실행 특성 검증

Track A는 별도 Verification Worker가 필요한 조건을 찾는다. Track C는 결정적인 Grammar 구간이 새 GPU 배치를 정당화하는지 검증한다. 두 Track의 판정을 분리한다. 두 Track 모두 실제 Native 실행이 없는 수치를 성능 결과로 사용하지 않는다.

## 공통 계약

- 기존 Checkout과 Git Index를 보존한다. 별도 Worktree와 브랜치에서 실험한다.
- 실행 모델, 체크포인트, 정밀도, Arrival Trace 및 GPU 수를 비교 내에서 맞춘다. 동시 실행 GPU와 메모리 사용량을 기록한다.
- Native HTTP 요청의 예정 도착부터 시간을 잰다. 실패와 Timeout은 제공 요청 분모에 남긴다.
- 독립 서버 시작을 통계 단위로 사용한다. Screening과 독립 시작 3회 이상의 결과를 구분한다.
- 이전 기준을 유지한다. TTFT는 5초 이하, 요청별 TPOT는 33ms/token 이하, 모든 양의 TBT는 34ms 이하다. 최종 답변 기준은 60초 이하다. 상대 Decode 비열등성 상한은 1.05다.
- 충분한 Decode 보호로 판정하려면 제공 요청 기준 Decode SLO 통과율이 95% 이상이어야 한다.
- 속도 방향이 맞고 품질을 유지할 때만 최소 15% 개선을 신규 방법 후보로 평가한다. Profiler 간섭이 5%를 넘으면 진단으로 남긴다.

## Track A

Qwen3-8B BF16과 Qwen2.5-Math-PRM-7B BF16부터 검사한다. 원본 PRM Template과 `<extra_0>` 구분자를 사용한다. 각 Step에서 양성·음성 점수를 반환하는지 확인한다. 단독과 배치의 점수 차이를 기록한다. 모델 간 KV를 공유하지 않는다.

GSM8K, MATH-500, AIME 2024의 실제 문제를 사용한다. 기본 Best-of-N에서는 실제 생성된 문단을 Step으로 간주한다. Sampling과 후보 수를 고정한다. PRM의 최소 Step 점수로 후보를 선택한다. Greedy 정합성 대조와 실제 Sampling 비교를 구분한다. Answer Grader의 지원 범위도 기록한다.

비교는 두 GPU에서 `(PDV)(PDV)`, `(P)(DV)`, `(PD)(V)`, `(PV)(D)`를 포함한다. 세 GPU에서는 `(PDV)(PDV)(PDV)`, `(PD)(PD)(V)`, `(P)(DV)(DV)`, `(PV)(PV)(D)`, `(P)(D)(V)`를 검사한다. Gen-only는 품질 우위 대조가 아니다.

Step-wise Search와 Revision은 별도 Workload다. Search Policy와 생성 예산이 다르면 직접 Architecture 이득으로 해석하지 않는다. Best-of-N의 분기 완료 즉시 Verification은 같은 후보를 사용한다. 각 후보의 점수 계산을 생략하지 않는다.

주요 지표는 최종 답변 지연, 정답률, SLO와 정답을 모두 만족한 검증 답변 수, GPU-second/정답이다. GPU 예약 시간과 Kernel Busy를 구분한다. 점수 전달을 Host에서 측정하면 GPU 실행으로 해석하지 않는다.

## Track C

BFCL의 Python 도구 호출과 JSONSchemaBench 원본 스키마를 사용한다. 도구 호출은 로컬에서 파싱한다. 실제 외부 도구는 실행하지 않는다. 기존 BFCL의 전체 점수와 동일하다고 주장하지 않는다.

같은 Tokenizer에서 실제 출력 Token ID를 XGrammar Matcher로 재생한다. 유효 토큰이 하나인 상태와 결정적인 Byte 문자열을 구분한다. Byte 문자열 길이를 생략한 GPU Forward 수로 해석하지 않는다. 토큰 순서와 JSON 또는 인수 정합성을 별도로 확인한다.

강한 대조는 Native vLLM의 Agg 및 PD Structured Output이다. 공식 SGLang Jump-forward 경로를 확인하고, 가능한 빌드에서 동일 모델의 활성·비활성 대조를 실행한다. Runtime이 다른 비교는 구현의 인과 효과를 입증하지 않는다.
