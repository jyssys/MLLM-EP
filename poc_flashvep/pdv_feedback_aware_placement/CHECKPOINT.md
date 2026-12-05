# 실행 기록

2026-12-05 KST에 시작했다. 새 Worktree는 `/home/esjung/MLLM-EP-pdv-feedback`이다. 기준 Commit은 `a0d35e4a3978d5f627b73f4e915426b2c9aefd5e`이다. 이전 보고서와 원본 Checkout을 수정하지 않는다.

서버 원자료는 `/home/esjung/external/pdv-feedback-20261205/`에 있다. `environment.json`은 초기 환경을 기록한다. 각 Native 서버는 `server/ready.json` 및 `server/closed.json`을 기록한다. 여러 케이스를 실행하면 `case.json` 및 원자적으로 교체하는 `progress.json`을 남긴다.

## 초기 관찰

- `m1_3g_*/beam_q*.json.gz`: MATH-500의 실제 Beam Search다. 0.65 req/s에서 두 배치의 최종 p95가 약 10.21초였다. 2.5 req/s에서 완전 분리의 Decode 통과는 32/32였다. 생성기 복제 2개와 전용 V는 25/32였다. 각 조건은 아직 서버 시작 1회다.
- `m1_3g_*/replay_*.json.gz`: 두 3GPU 배치의 24건 고정 작업량 대조다. Feedback 간선을 제거하면 최종 p95가 약 3% 줄었다. 이 조건에서는 순위가 바뀌지 않았다. 실제 검색 또는 품질 비교가 아니다.
- `v_isolate/`: 12개 배치 조건 중 긴 입력과 배치 8, 16, 32만 5% 오버헤드 기준을 통과했다. 다른 Kernel 수치는 진단 범위다.
- `orm_overlay/`와 `think_overlay/`: 기존 생성 Worker와 다른 V의 Native API 실행이다. 대기 중인 다른 V의 예약 GPU도 따로 센다. ThinkPRM은 판정 누락 때문에 초기 성능을 적격 결과에 넣지 않는다.
- `llama_isolate/`: 공개 34B Llemma Head를 Native vLLM에서 실행했다. GPU 7의 상주 메모리는 68,047 MiB였다. 4,096-token 한도와 원본 구분자를 보존해야 한다.

## 독립 실험과 재개

- 3GPU 선별은 `screen3_left`, `screen3_right`이다. 첫 실행기의 진행 파일 갱신 오류는 원자료와 별도로 보존한다. `--resume`은 완료된 케이스의 실제 명령을 대조하고 남은 케이스만 실행한다.
- 4GPU 선별은 `screen4_left`, `screen4_right`이다. 두 조는 GPU 0,1,2,6 및 3,4,5,7을 사용한다.
- Held-out 3GPU는 `held3_left`, `held3_right`이다. 새 문제 128개에서 같은 관측 도착 간격을 사용한다. Seed 902180–902182를 각 배치에서 반복한다. Markdown 구분선은 새 추론 단계로 채점하지 않는다.
- 3GPU 오른쪽 Held-out 뒤에는 `pin_3g_345`와 `prof_live_{p,d,v}`를 실행한다. 첫 대조는 모델 상주를 고정한다.
- GPU 6–7에는 `cross2_llama`, `cross2_think`, `cross2_primary`, `screen2_native`를 순차 예약했다. 각 실행은 다른 그룹의 완료 영수증을 확인한다.
- `scale6`과 `scale8`은 앞 그룹 완료 후 시작한다. GPU 예산이 같은 군을 먼저 비교한다. GPU당 Goodput은 별도로 계산한다.

GPU를 종료하기 전에 승인된 Burner 또는 이번 캠페인의 실행기 소유인지 확인한다. 기존 Burner의 세션과 초기 PID는 시작 로그에 있다. 최종 보고 직전에 GPU 0–7의 승인된 Burner를 복구하고 실제 Token 생성을 확인한다.

## 01:45 KST 갱신

- `paired_held3.json`: 각 3GPU 본 비교를 128개 문제와 독립 서버 3회로 완료했다. 완전 PDV의 Verified Goodput은 생성기 복제 2개와 전용 V 대비 0.804배였다. 95% CI는 [0.688, 0.919]였다. 두 구성 모두 절대 Decode 기준을 충족하지 못했다.
- `pin_3g_345/resident_v_all`: 동일 상주 상태에서 V를 D에 배치하면 최종 p95가 13.47–13.59초였다. 전용 V는 10.33–10.80초였다. 고정 작업량 Replay의 전용 V는 차단 시 15/24, 비차단 시 24/24의 Decode 통과였다. 최종 지연 순위는 바뀌지 않았다.
- `cross2_primary/gen_v`: 2GPU에서 CoT, BoN, Diverse, Varying, Dynamic Branching, AIME, GPQA, 공개 테스트 코딩 실행을 완료했다. `cross2_llama`: 구분자 수정 뒤 34B Scoring V의 Native Beam과 BoN을 완료했다. `cross2_think`: V의 자체 생성이 수학 Best-of-2 경로를 지배했다. GPQA는 정확도와 판정 누락이 제한했다.
- `native_tune3`: 배치 제한 및 64-token Block을 Native 기본값과 대조한다. 완료 후 남는 GPU는 승인된 Burner로 돌리고, 6GPU 실험 직전에 확인 후 중단한다.
- `prof_live_{p,d,v}`: Live Search의 CPC 계측이다. `prof_live_p`는 캡처 종료 후 별도의 D-local Append 대조도 실행한다.
- `followup3_left`, `followup3_right`: 8GPU Scale이 끝난 뒤 256개의 새 문제와 0.65 req/s에서 3회씩 시작한다. 동시에 GPU 6–7에서 공개 SPEX의 원래 SGLang 환경을 재실행한다. 이후 30B MoE와 ThinkPRM 동시 배치를 GPU 6–7에서 검사한다.
- `spex_native_left/right`: 후속 256문제 완료 및 Burner 확인 뒤 공개 SPEX 검색에 Native 모델 호출을 연결한다. 두 3GPU 배치에서 원래 추측 옵션을 끄고 켠다.
- `pin_repeat_normal/swapped`: Native SPEX가 끝난 뒤 같은 NUMA의 GPU에서 P/D 위치를 교환한다. 이전 고정 작업량과 V 상주 대조를 반복한다.
- `prof_think_v`, `cross4_think_left/right`: ThinkPRM의 V 비용을 독립 계측한다. 마지막에는 생성기 3+V 1과 생성기 2+V 2를 두 개의 4GPU 그룹에서 실제 비교한다.

큐는 독립 프로세스다. `case.json`에서 실패와 완료를 확인한다. 끝난 별도 작업을 중복 실행하지 않는다. Profiler가 실패해도 해당 서버 종료 영수증과 Native Counter를 사용한다. 측정되지 않은 수치는 채우지 않는다.

## 02:10 KST 갱신

- `scale6`: 6개 선별 Arm을 완료했다. 어느 배치도 95% Decode 기준을 충족하지 못했다. 첫 2.5 req/s의 집계 생성기 4개 중 2개는 측정 전 Prompt Counter가 0이었다. TTFT가 가장 긴 10건이 두 Worker에 배정됐다.
- `scale8`: 첫 배치가 진행 중이다. 5 req/s의 Decode 통과는 120/128이었다. 처음 2개 준비 요청으로 모든 생성기를 예열했다고 가정하지 않는다.
- `prof_live_p`, `prof_live_d`, `prof_live_v` 모두 오버헤드 기준을 통과하지 못했다. 각 첫 Clean의 지연이 두 번째 Clean보다 컸다. 별도 사전 실행을 추가한 `prof_warm_{p,d,v}`를 ThinkPRM 4GPU 뒤에 예약했다.
- `scale_warm6`, `scale_warm8`: 별도 준비 문제 16개를 사용한다. 6GPU 첫 측정을 대조한다. 8GPU는 두 배치와 두 부하를 256문제, 서버 시작 3회로 검증한다. 이 작업은 새 Profile이 서버를 종료한 뒤 진행한다.
- `scale_warm4_left/right`: 확대 준비를 한 4GPU에서 완전 집계와 세 부분 배치를 비교한다. 두 실제 GPU 집합에서 도착과 문제를 맞춘다. 마지막 Warm8 그룹의 종료 뒤 진행한다.
- `checkpoint8`: 분석 테스트 9개가 통과했다. 새 Figure는 Transformer 없이 생성했다. 셀은 도착 Trace 해시와 Search 설정을 맞춰 비교한다. 억지로 배치를 택한 순위와 모델의 SLO 거부 결정을 별도로 기록한다.

## 02:28 KST 갱신

- `scale8`: 6개 초기 Arm을 모두 완료했다. 전용 V 2개의 집계 생성기 구성은 5 req/s에서 120/128이었다. 같은 예산의 완전 분리는 117/128이었다. 둘 다 절대 기준을 충족하지 못했다.
- `spex_followup`: 공개 SPEX의 SGLang 동기 및 추측 Arm을 각각 64건으로 완료했다. 최종 p95는 15.472→13.642초였다. 추측 Arm은 실제 측정의 확장을 1,565→2,667회로 늘렸다. 비스트리밍이므로 Decode SLO와 Native의 인과적 효과는 판정하지 않는다.
- `followup3_*`: 0.65 req/s의 첫 256문제에서 Hybrid 235/256, Full 240/256이었다. 두 번째 서버가 시작됐다.
- `moe2`: Qwen3-30B-A3B BF16과 7B PRM을 전용 H100에 상주시켜 두 Beam 부하를 완료했다. Decode는 1/32, 0/32였다. `cross2_think_placement`가 이어진다.
- `pin_repeat_*`는 같은 상주의 V를 D에 보낼 때 Native 생성 스트림이 열려 있으면 20ms를 목표 상한으로 제출을 미루는 대조를 추가한다. 실제 제출 지연을 기록한다. 즉시 실행 Arm 및 전용 V Arm을 유지한다.
- `verifier_prefix`: STEP Pooling 입력의 블록 정렬 Prefix와 기존 STEP 점수 대입을 검증했다. 이 결과는 구조적 계산과 오프라인 정합성 대조다. 실제 KV 재사용은 구현하지 않았다.
- Published Split 영수증에서 MATH-500의 256문제 Manifest를 정확히 복원했다. `cmp`와 SHA-256이 일치했다. 새 Figure를 렌더링했다.

## 02:55 KST 갱신

- `followup3_*`: 0.65 req/s의 256문제 3회 반복을 완료했다. Hybrid의 Decode는 235/256, 243/256, 248/256이었다. Full PDV는 240/256, 237/256, 234/256이었다. 세 시작을 통과한 적격 배치는 없었다.
- `spex_native_{left,right}`: 3GPU에서 OFF/ON 네 Arm을 완료했다. Hybrid의 최종 p95는 23.025→22.324초였다. Full PDV는 22.410→30.232초였다. 첫 비교는 순서가 달라 독립 반복이 필요하다.
- `spex_native_repeat_*`, `spex_native_swap_*`: 마지막 JIT 진단 뒤 두 시작을 추가한다. 첫 시작은 실행 순서를 바꾼다. 두 번째는 물리 GPU 집합을 교환한다. 기존 Arm과 같은 `math500_followup_held`의 처음 32문제를 사용한다.
- `pin_repeat_normal`: 같은 NUMA 노드에서 V를 D에 보냈을 때 최종 p95가 10.777→13.485초였다. 20ms 제출 지연은 대부분 활성 스트림을 피하지 못했다. 고정 작업량의 전용 V는 차단 24/24, 비차단 16/24였다. 첫 관측의 방향과 다르다.
- `prof_jit_hybrid/full`: Native와 Client의 1초 초과 Gap 63개를 각각 관측했다. 기본 JIT 경고는 준비 구간에 모여 있다. 모든 JIT를 기록하는 별도 진단을 Warm4 뒤에 예약했다. 기본 성능 비교와 섞지 않는다.
- `cross2_think_placement`: `(PD)(V)`와 `(P)(DV)`를 완료했다. `(PV)(D)`가 실행 중이다. Multi-round의 2,048-token V에서는 유효 판정이 적었다. 후속 4GPU의 대응 Arm은 검증 출력 한도 4,096 tokens를 사용한다.

## 03:04 KST 갱신

- `pin_repeat_swapped`를 완료했다. 전용 V의 최종 p95는 12.008초였다. D 공유 V는 13.690초였다. P 공유 V는 10.988초였다. 고정 작업 Replay의 전용 V는 차단 24/24, 비차단 15/24였다.
- `scale_warm6`를 앞당겼다. GPU 0–5의 승인 Burner를 확인한 뒤에만 해제했다. GPU 6–7에서 진행 중인 ThinkPRM 실행은 그대로 유지했다. 6GPU 준비 대조의 두 서버가 끝나고 ThinkPRM Profile이 닫히면 4GPU ThinkPRM 두 그룹을 시작한다.
- 이후 순서는 4GPU ThinkPRM, 준비한 P/D/V Profile, Warm8, Warm4, JIT 상세 진단, Native SPEX의 순서 및 물리 GPU 교차 검증이다. 각 대기 프로세스가 앞 단계의 종료 영수증과 승인 Burner의 소유를 확인한다.
- 남은 큰 성능 셀의 실제 결과를 받으면 `export_evidence.sh`를 새 디렉터리로 실행한다. 확정할 때 `gpu_restore_audit.py`에서 GPU 0–7의 실제 생성 로그와 세션 소유를 확인한다.

## 03:16 KST 갱신

- `scale_warm6`: 두 배치에서 동일 128문제와 2.5 req/s를 완료했다. 준비 16개의 TTFT p95는 Hybrid 55.59 ms, Full 123.15 ms였다. Decode는 117/128과 116/128이었다.
- `prof_think_v`: 비계측 16건을 완료했다. Nsight Graph-node 계측 시 진행이 멈춰 소유한 Driver만 중단했다. `failure.json`, `commands.json`, `server/closed.json`을 보존했다. GPU 6–7의 모델 메모리가 해제됐다. 물리 V Busy는 미측정이다.
- `cross4_think_*`의 Beam에는 같은 두 번의 Native Verifier 호출을 적용한다. 공개 ThinkPRM에 있는 방식처럼 설명과 1-token Yes/No 판정을 분리한다. 처음 호출은 최대 4,086 tokens다. 두 번째 호출에 정확한 첫 호출의 Token IDs를 사용한다. 보낸 RPC와 출력의 비용을 모두 센다. 단일 호출의 기존 2GPU Beam과 동일 알고리즘이라고 표기하지 않는다.
- `test_contract`: Token ID 연결, 오버플로 차단, V의 국소 제출 대기 등 CPU 검증 11개가 통과했다.

## 03:35 KST 갱신

- 4GPU ThinkPRM의 두 Math Best-of-2 부하를 완료했다. V 2개의 배치는 최종 p95가 낮았으나 Decode 통과 건수와 대화형 Goodput도 낮았다. 첫 저부하 전 V 1개 구성의 생성기 중 하나는 Prompt Counter가 0이었다.
- 2라운드 Beam에서는 V 1개가 16/20, V 2개가 20/20건을 완료했다. 완료 요청의 최종 p95는 177.984초 및 144.447초였다. 정답은 양쪽 12/20건이었다. V 1개는 4회 Timeout이 발생했다. V 2개의 누적 Feedback p95는 109.890초였다.
- 4GPU ThinkPRM 오른쪽 서버는 종료했다. GPU 4–7의 승인된 Burner를 복원했다. 왼쪽 GPQA까지 끝나면 준비를 확대한 Nsight 대조를 시작한다.
- Native SPEX 반복 뒤 `feedback_replay4_{left,right}`를 실행한다. 동일한 96개 고정 검색 입력을 2.5 및 4 req/s에서 비교한다. GPU 집합별로 3개 G/1개 V와 2개 G/2개 V를 교차한다. 측정과 겹치지 않는 고정 Trace 16개로 준비한다. 검증 간선의 효과만 보고한다. 검색 품질은 측정하지 않는다.
- `think_priority4_{left,right}`는 4GPU Replay와 Burner 복구를 확인한 뒤 시작한다. Beam과 Best-of-2를 같은 요청 순서로 섞는다. Native V Priority 스케줄러를 두 Arm에 유지한다. 항시 0인 Arm과, 조건을 충족한 차단 V만 −1을 쓰는 Arm을 비교한다. 두 Arm은 Request별 V Cache Salt를 사용한다. 기본 작업이 오래 대기하면 새 고우선순위 작업의 제출을 제한한다. GPU 선점을 보장하지 않는다.

## 03:53 KST 갱신

- `prof_warm_p`와 `prof_warm_v`의 계측이 완료됐다. TTFT p95의 두 Clean 대비 변화는 각각 −10.21%와 −13.55%였다. 둘 다 `DIAGNOSTIC`이다.
- Graph ON의 `prof_warm_d`는 2분 이상 진행이 없어 소유한 계측 Client만 중단했다. Graph OFF의 `prof_eager_d`는 첫 Clean 32/32, 계측 0/32였다. `stop_profile`도 Timeout이었다. 다음 D Capture를 반복하지 않는다. 원자료의 실패 영수증과 Native Engine Counter를 보존했다.
- `scale_warm8`가 03:49 KST에 시작했다. 첫 8GPU 서버는 03:51 KST에 준비됐다. 이후 순서는 Warm4, JIT 상세 계측, Native SPEX 반복, 4GPU 고정 작업량 Replay, 4GPU Priority 대조다.
- JIT 상세 대조가 진행되는 동안 GPU 6–7의 `orm_cross_domain`을 시작한다. Skywork ORM을 사용해 GPQA 48건과 LiveCodeBench 공개 테스트 24건을 평가한다. 다른 검증기와 동일한 채점 계약으로 해석하지 않는다.
- `invariant_{left,right}`는 4GPU Priority 뒤에 실행한다. 최종 성능과 분리한 정합성 대조다. vLLM Batch Invariance 설정의 영향을 같은 첫 Prompt와 Seed에서 확인한다.
- 기본 Native Held128과 Held256의 첫 Branch 일치는 각각 237–244/256과 475–477/512였다. 첫 V 호출 전에 차이가 생겼다. 동일 입력 V 점수의 최대 관측 차이는 각각 0.010664와 0.016183이었다.
- `think_priority4_smoke_retry`에서 네 요청이 완료됐다. 실제 −1 우선순위를 제출했다. 이전 메모리 충돌은 사용이 끝난 범위의 Burner 복구가 다른 기동과 겹친 운영 오류였다.

## 04:04 KST 갱신

- `scale_warm8`의 첫 두 서버가 완료됐다. 256문제에 대한 첫 2.5 req/s의 집계/완전 분리 Decode는 206/256과 181/256이었다. 첫 5 req/s에서는 173/256과 191/256이었다. 두 부하에서 Raw Verified Goodput의 선두가 달랐다. 적격 배치는 없었다. 나머지 네 서버를 계속 실행한다.
- `floor3_{left,right}`를 Batch Invariance 정합성 대조 뒤에 시작한다. 0.35 req/s에서 같은 MATH-500 128문제를 사용한다. 서버 시작 세 짝에서 물리 GPU 집합을 교차한다. 대화형 SLO나 품질 기준을 바꾸지 않는다.
- `spex_native_append_{left,right}`를 저부하 성능 대조 뒤에 실행한다. 같은 Full PDV의 Native SPEX에서 Sync, Spec, Spec + D-local Append를 비교한다. 두 GPU 집합에서 순서를 뒤집는다. 이미 완료한 D Prefix가 있을 가능성과 실행 중 요청 수를 사용한다. 실제 KV 적중을 가정하지 않는다.
- `checkpoint10`의 Python Figure와 비용 모델을 검증했다. Ridge를 보정에서 한 번만 학습하도록 바꿨다. 같은 입력의 예측과 배치 순위는 이전 계산과 일치했다. 재확정은 모든 새 측정을 반영한 뒤 한다.
- 최신 선행연구 대조에 HeteroReason과 Mistral llm-d를 추가했다. 이기종 피드백 분리와 기존 D-local Prefix 최적화 자체는 신규성이 아니다.

## 04:30 KST 갱신

- `scale_warm8`의 6개 서버와 12개 Cohort를 완료했다. 같은 256개 문제를 부하마다 썼다. 완전 분리 대 집계 생성기의 최종 p95 비율은 2.5 req/s에서 1.117 [1.096, 1.139], 5 req/s에서 0.983 [0.960, 0.996]이었다. 각 부하에서 세 쌍 모두 같은 순위였다. 5 req/s의 Verified Goodput 비율은 1.115 [0.874, 1.417]였다. 절대 Decode 적격 배치는 없었다.
- 5 req/s의 완전 분리에서 TPOT p95 비율은 1.065 [1.057, 1.069]였다. 상대 5% 한계를 넘었다. TBT p99 비율은 0.873 [0.855, 0.888]이었다. 전체 요청별 Decode 통과율이 높다는 뜻은 아니다.
- `scale_warm4_left/right`의 두 첫 서버가 준비됐다. 네 배치를 각 GPU 집합에서 반대 순서로 검사한다. JIT 상세 대조, ORM 교차 도메인, SPEX 반복 등이 이 단계 뒤에 대기한다.
- `scale8_cap`은 SPEX D-local Append 뒤에 두 8GPU 배치를 실행한다. 앞선 시작 2의 요청과 도착 Trace를 고정한다. 생성 Decode Worker에서 `--max-num-seqs`만 16으로 바꾼다. 기존 설정에 대한 탐색이며 순수 배치 비교에 섞지 않는다.
- `feedback_think_replay4_{left,right}`는 그 뒤에 조건부로 실행한다. Priority 대조의 지정된 원본에서 유효한 고정 검색 기록을 16개 이상 얻어야 한다. 처음 4개는 준비에 사용한다. 나머지 12개는 같은 검증 입력과 정확한 모델 출력 길이를 사용한다. 조회한 판정을 미리 알고 있어도 모든 검증 작업은 실제 Native로 수행한다. Live Search 품질의 근거로 쓰지 않는다.
- 비용 모델 M6은 Feedback과 Worker 준비 Coverage를 사용한다. M7은 같은 Coverage를 유지하고 Feedback을 제외한다. 15개 셀의 중간 p95 오차 중앙값은 M4 29.96%, M6 8.06%, M7 7.72%였다. 어떤 대조도 적격 배치 결정에 성공하지 못했다.

## 04:49 KST 갱신

- 4GPU의 저부하에서 `(PD)×3 + V`는 서로 다른 GPU 집합의 두 시작에서 각각 122/128건을 통과했다. `(PD)×2 + V×2`는 115/128, 127/128이었다. 2.5 req/s에서 V 2개 구성은 98/128, 126/128이었다. 이는 단독 시작의 순위를 안정적인 배치로 일반화할 수 없다는 근거다.
- 두 집합에서 마지막으로 Agg와 `(P)(D)(D)(V)`를 교환해 실행한다. 앞선 2.5 req/s 완전 분리의 123/128이 재현되는지 확인한다.
- `configs/scale_confirm4_left.json`을 준비했으며 아직 예약하지 않았다. 저부하에서 2회 통과한 `(PD)×3 + V`와 V 복제 대조를 새 도착 Seed로 다시 확인한다. 두 물리 집합에 순서를 뒤집으면 각각 추가 독립 시작을 확보한다. 다른 GPU 실험이 끝난 뒤만 이 확인을 시작한다.
- 추가 후속 작업의 예약 순서는 `spex_native_append` → `scale8_cap` → 조건부 `feedback_think_replay4`다. 생성형 Replay의 지정된 원본에서 16건의 유효 Shape Receipt가 부족하면 GPU를 해제하지 않는다. 이 경우 차단 이유를 기록하고 4GPU 확인은 계속한다.

## 05:08 KST 갱신

- `prof_jit_hybrid`와 `prof_jit_full`의 순서 교차 진단을 완료했다. 준비 2개에서 1초 초과 Gap은 43개 및 45개였다. 모두 같은 Worker의 측정 중 JIT 경고와 겹쳤다. 준비 16개에서는 두 배치 모두 0개였다. 로그 해상도는 1초다. Decode 통과는 준비 16개에서 108/128과 116/128이었다.
- `orm_cross_domain`의 GPQA 48건을 완료했다. 첫 후보 21건과 최종 선택 22건이 정답이었다. 48건의 V 판정을 받았다. 엄격한 Decode 통과는 0/48이었다. 다음 코딩 대조의 CPU Judge와 V RPC는 별도로 센다.
- `spex_native_repeat_{left,right}`는 GPU 0–5에서 실행 중이다. 다음 시작에서는 두 배치의 물리 GPU 집합을 교환한다.
- `scale_confirm4`를 예약했다. GPU 집합별 독립 시작 두 개를 추가한다. `llama_deploy4`는 그 뒤에 시작한다. 같은 7B Llemma 생성기와 34B Scoring V에서 0.65, 2.5 req/s 및 넓은 Beam 대조를 수행한다. 동일 4GPU 안에서 V의 Replica 수만 비교하는 것은 아니다. 생성기 Replica 수도 함께 기록한다.
- 보정 SLO를 직접 통과한 부하만 허용하는 제한적 TriInfer-style 대조를 추가했다. 현재 19개 셀 중 18개에서 실행을 보류했다. 적격 배치가 있던 두 셀에서도 실행에 성공하지 못했다. 새 CPU 검증을 포함해 16개 테스트가 통과했다.

## 05:23 KST 갱신

- Skywork ORM의 공개 코딩 대조는 선택 10/24, 첫 후보 9/24였다. Decode 24/24건이 통과했다. GPQA의 정답 차이는 +2.08%p [95% CI −4.17, +8.33]%p였다. 새 `selection_quality` 표는 정답이 달라진 문제를 분리한다.
- Native SPEX의 두 독립 반복을 완료했다. 완전 PDV의 추측은 세 시작 모두 Verified Goodput을 낮췄다. 지연의 방향은 같지 않았다. `spex_native_append`의 세 Arm은 각각 같은 별도 문제 8개로 준비한다. 기존 시작은 한 개였다.
- 첫 4GPU 고정 Replay 두 배치는 다른 GPU 집합으로 교차했다. 왼쪽의 첫 G3/V1은 2.5 req/s에서 차단 76/96, 비차단 96/96을 통과했다. 네 개 배치·GPU 집합의 결과를 다 받기 전 Crossover를 판정하지 않는다.
- 고정 Replay의 DAG 모델은 보정된 가상 Slot에서도 p95를 과대평가했다. 초기 닫힌 8개 셀의 절대 오차 중앙값은 DAG 312.15%, 간선 없는 모델 311.77%였다. 이후 GPU 집합까지 같은 계약으로 검사한다. Slot 2배와 4배는 예측 개선이 아닌 민감도 분석이다.
- `prof_gen_isolate_p/d`는 Priority가 끝나고 GPU 0–5의 Batch Invariance가 시작된 뒤 GPU 6–7에서 실행한다. 실제 생성 입력으로 Cold Prefill 및 Hot-prefix Decode의 Clean/Profile/Clean을 시행한다. 물리 값은 Nsight 오버헤드, Clean Drift 및 Cache 조건을 모두 통과해야 한다.
- 완료 영수증의 Native 예약 합은 34.03 GPU-hours였다. 실행 중인 Replay와 Burner는 포함하지 않았다. 원본 Checkout과 Git Index 해시는 첫 확인과 일치했다.

## 05:28 KST 갱신

- `feedback_replay4`를 완료했다. 16개 Arm에서 96문제 전부가 완료됐다. 각 Arm은 생성 호출 2,602회와 V 672회였다. 입력·길이·그룹 해시가 모두 같았다.
- 2.5 req/s에서는 두 GPU 집합의 지연 선두가 G3/V1으로 유지됐다. 4 req/s에서는 간선 제거가 지연 선두를 바꿨다. GPU 0–3은 G3/V1→G2/V2였다. GPU 4–7은 반대였다. 차단 G2/V2는 96/96건이 두 시작에서 모두 Decode를 통과했다. 비차단에서는 61/96과 96/96이었다. 실제 검색의 품질을 뜻하지 않는다.
- 같은 4GPU 고정 Replay 16개에서 보정 DAG 모델의 최종 p95 절대 오차 중앙값은 321.32%였다. Phase-only 모델은 321.24%였다. Native Batching을 설명하지 못한 비용 모델이다.
- `think_priority4_{left,right}`는 GPU 0–7 전체에 Native Worker를 띄웠다. 한쪽은 기본 우선순위, 다른 쪽은 요청별 차단 우선순위를 먼저 시행한다. 두 설정은 같은 Priority Scheduler를 사용한다.
- `feedback_density4`는 `llama_deploy4` 뒤에 예약했다. 동일한 96문제와 별도 도착 Seed에서 4 req/s를 사용한다. 정상, 짝수 라운드 간선 제거, 전체 제거를 검사한다. GPU 집합마다 실행 순서를 교차한다. 이번 작업의 가장 뒤에 있다는 사실을 최종 Burner 복구 전에 확인한다.

## 05:35 KST 갱신

- Native ThinkPRM Priority의 첫 V 2대 Arm에서 32/32건이 완료됐다. V의 논리 호출은 64회였다. 그중 2회에 실제 −1 우선순위를 보냈다. 첫 V 1대의 대조는 31/32건을 완료했다. 양쪽 모두 정확한 2회 호출 Shape를 갖는 Beam 기록을 16건 얻었다.
- V 1대 대조의 V 선점 Counter는 274회였다. V 2대의 Priority Arm은 3회였다. V당 KV 예산은 8 GiB, Sequence 설정은 64였다. 이 비교는 동일 Priority와 동일 Replica 수의 대조가 아니다. 원인 분리용 `think_memory4`에서 같은 G3/V1의 KV만 8→16 GiB로 바꾼다.
- `think_memory4`는 `feedback_density4`가 양쪽 종료한 뒤 시작하도록 예약했다. 현재 큐의 마지막이다. 모든 시험이 끝나기 전에 최종 복구 영수증을 만들지 않는다.

## 05:38 KST 갱신

- `think_priority4_right/gen2_v2`의 같은 시작에서 우선순위 OFF→ON 최종 p95는 171.870→167.792초였다. 정답은 19/32건으로 같았다. Decode는 32/32→28/32였고 Verified Goodput은 0.06585→0.04994 답변/s였다. 우선순위를 켠 Arm에서 64회 논리 호출 중 2회에 −1을 보냈다. 이 비교는 시작 1회다.
- V 2대의 지정된 기본 Arm에서 고정 ThinkPRM Replay에 필요한 Beam 16건의 길이와 입력을 확인했다. 준비 4건을 제외한 12건을 재실행할 수 있다.
- Native 카운터 표에 선점 횟수와 Worker별 실행 설정을 추가했다. 전건 실패한 실제 실행이 배치의 Decode 적격 판정에서 빠지지 않게 했다. 19개 CPU 테스트를 통과했다.

## 05:55 KST 갱신

- Native ThinkPRM Priority 네 쌍을 모두 완료했다. V 한 대에서는 두 시작 모두 Beam 최종 p95가 줄었고 Best-of-2의 p95는 늘었다. V 한 대와 두 대 모두 Verified Goodput의 변화 방향이 반복에서 뒤집혔다. 실제 −1 제출은 Arm당 64회 중 1–2회였다.
- `invariant_{left,right}`는 GPU 0–5에서 실행 중이다. `prof_gen_isolate_p/d`는 05:54:43 KST에 승인된 GPU 6–7을 해제한 뒤 시작했다.
- 최근에 예약한 네 작업의 GPU 소유 확인 경로를 수정했다. 수정 전에는 새 Worktree에서 운영 모듈을 읽지 못했다. 수정한 Session은 독립 P/D 53513, Llemma 26663, Feedback Density 80175, ThinkPRM KV 20390이다. 마지막 작업은 ThinkPRM KV다.
- 이전의 Floor3, SPEX Append, 8GPU Cap, ThinkPRM 고정 Replay 및 4GPU 확인의 기존 소유 확인 경로도 확인했다. 해당 작업의 대기는 그대로 유지했다. CPU 단위 테스트는 20개를 통과했다.

## 06:05 KST 갱신

- `invariant_{left,right}`의 64개 문제를 완료했다. 기본→Batch Invariance에서 같은 Prompt/Seed의 첫 Branch가 122/128→128/128개 일치했다. 최종 텍스트는 5/64→64/64건이 일치했다. 같은 입력의 V 점수 비교 1,076개가 모두 일치했다. 정합성을 넘어서 성능을 주장하지 않는다.
- `prof_gen_isolate_d`: 129-token 입력과 배치 16에서 Prefix 적중률 99.22%, Kernel 구간 합집합 중앙값 231.748 ms를 확보했다. 배치 4는 HTTP p95 오버헤드 6.55%로 제외했다.
- `prof_gen_isolate_p`의 첫 APC 대조는 52.92%가 적중해 Cold 기준을 놓쳤다. APC를 끈 GPU 6의 재시작 `prof_gen_isolate_p_noapc`에서 긴 입력 배치 16의 Kernel 구간 중앙값 257.834 ms가 적격이었다. P/D 독립 물리 구간을 Live Search의 물리 수요 비율로 해석하지 않는다.
- `floor3_left/r1`은 Loopback Port 충돌로 기동하지 못했다. 실패를 보존했다. `floor3_retry_left`를 같은 GPU, 설정, Seed와 Port 21480에 예약했다(Session 90405). SPEX Append는 이 재실행과 전체 승인 Burner를 확인한 뒤 시작하도록 대기를 바꿨다(Session 82899).
- GPU 6–7에서는 `orm_placement2`(Session 67316)를 실행한다. 기존 GPQA 48건과 공개 LiveCodeBench 24건을 같은 Qwen과 Skywork ORM으로 실행한다. 전용 V, D 공유 V, P 공유 V를 한 번씩 직접 비교한다. 8GPU 다음 단계는 이 그룹이 끝나고 Burner가 복원된 뒤 시작한다.
- 마지막 예약은 `invariant_perf_{left,right}`(Session 34459)이다. Native Batch Invariance를 켠 상태에서 G2/V1, Full PDV, Agg PDV×3을 각각 독립 시작 세 번으로 비교한다. 128문제, 0.65와 2.5 req/s, 같은 Seed를 사용한다. ThinkPRM KV 실험 뒤 GPU 0–5에서 시작한다.

## 06:18 KST 갱신

- 0.35 req/s의 완전 PDV 첫 두 시작은 Decode 114/128, 117/128이었다. 1초 초과 Gap은 없었다. 34 ms를 넘은 양의 Gap은 26/134,960 및 15/133,250이었다. 두 번째 시작은 별도로 HTTP 연결 종료 2건을 포함했다.
- 0.35 req/s Hybrid의 완료 두 시작은 Decode 117/128, 123/128이었다. Retry 전에 이미 같은 방향의 적격 반복을 입증하지 못했다. 남은 같은 Seed의 성능과 원인을 확인한다.
- `floor3_left`의 세 시작 영수증과 마지막 서버 종료를 확인했다. GPU 0–2의 승인 Burner는 06:17:59 KST에 복원했다. GPU 3–5의 마지막 Floor 시작과 GPU 6–7의 ORM은 계속 실행한다.
- `orm_placement2/gen_v`: GPQA는 23/48건이 정답이었다. 같은 후보의 첫 답은 18/48건이었다. 48건 모두 완료했으나 Decode 적격은 없었다. 코딩은 공개 테스트 11/24건, Decode 19/24건이었다. `p_dv`가 실행 중이다.

## 06:36 KST 갱신

- `orm_placement2` 세 배치 모두 완료했다. GPQA의 전용/D 공유/P 공유 V HTTP p95는 578.54/1,078.32/909.99 ms였다. Decode는 모두 0/48이었다. 공개 코딩의 같은 수치는 125.60/279.31/223.92 ms였다. Decode는 19/24, 21/24, 24/24였다. 각 배치의 시작은 한 번이다. 원자료와 Paired 표를 보존했다.
- `floor3_retry_left` 완료로 0.35 req/s의 128문제 세 쌍을 맞췄다. Full 대 Hybrid의 최종 p95 비율은 1.058 [1.033, 1.072], Verified Goodput은 0.913 [0.901, 0.927]였다. Decode는 Hybrid 125/128, 123/128, 117/128 및 Full 117/128, 114/128, 101/128이었다.
- `spex_native_append_{left,right}`는 GPU 0–5에서 기동 중이다. GPU 6–7은 ORM 종료 뒤 승인 Burner로 복원했다. 이어서 8GPU Sequence Cap, ThinkPRM 고정 Replay, 4GPU 확인, Llemma, Feedback Density, ThinkPRM KV, 마지막 Invariant Online을 수행한다.

## 06:43 KST 갱신

- Warm8의 Native SPEX D-local 대조를 모두 완료했다. GPU 0–2와 3–5에서 Spec의 NIXL Counter 대비 Append의 감소는 57.0%, 53.5%였다. D-local 라우팅은 962회와 855회였다. 최종 p95는 Sync 19.805/20.708초와 Append 24.230/26.876초였다. Decode 통과는 Sync 32/32·31/32, Append 29/32·22/32였다. 두 GPU 집합의 실행 순서는 반대였다.
- `scale8_cap`이 GPU 0–7에서 기동 중이다. 이 실험은 앞선 Warm8의 한 독립 시작에서 사용한 문제와 두 도착 Trace를 재사용한다. 생성 Decode Worker의 Sequence 상한만 64에서 16으로 바꾼다. 최종 적격 배치 판정은 반복을 요구한다.

## 06:55 KST 갱신

- `scale8_cap`의 두 배치와 두 부하를 완료했다. 완전 PDV의 5 req/s는 Decode 214/256→159/256 및 D Native Queue 평균 12.984→25.227 ms였다. G6/V2는 같은 부하에서 Decode 145/256→178/256, 최종 p95 11.527→10.919초였다. 2.5 req/s의 두 배치도 상한 16에서 Decode가 줄었다. 어느 조합도 95%를 넘지 못했다.
- `checkpoint12`는 현재 Native 집계, Interventions, 비용 모델 및 Figure를 재생성했다. 검증 셀은 20개였고 18개에는 Decode 및 양의 Goodput을 함께 충족한 후보가 없었다. 24개의 Figure 렌더를 확인했다. 최종 Export는 별도 경로에서 전체 결과로 실행한다.
- `feedback_think_replay4_{left,right}`가 GPU 0–7에서 기동했다. 선택한 원본에 유효한 16건이 있다. 각 Arm은 4건으로 준비하고 12건을 측정한다. 이어지는 4GPU 확인과 Llemma, Density, KV, Invariant Online 예약은 그대로 유지한다.

## 07:10 KST 갱신

- 생성형 V 고정 Replay의 첫 두 배치를 완료했다. 12건, 102회 G 호출, G 출력 9,344 tokens, V 출력 131,829 tokens, V HTTP 168회를 동일하게 유지했다. 해시가 모두 일치했다.
- G3/V1과 G2/V2의 차단→비차단 최종 p95는 각각 136.048→69.075초와 128.365→58.135초였다. G/V RPC 및 V RPC끼리의 중첩도 함께 증가했다. GPU Kernel 중첩은 아니다.
- 반례로 V 호출 순서를 유지하고 생성만 앞당기는 고정 Replay를 추가했다. `feedback_think_mechanism4_{left,right}`는 Invariant Online 뒤에 두 GPU 집합에서 실행한다(Session 2439). 차단, 생성 중첩만, 모두 비차단을 같은 G2/V2에서 비교한다. 현재 큐의 마지막이다.

## 07:31 KST 갱신

- 생성형 V 고정 Replay의 8개 Arm을 모두 완료했다. 두 GPU 집합과 두 배치에서 비차단의 최종 p95는 모두 49–55% 낮았다. 각 Arm에서 12/12건이 Decode 기준을 충족했다. G2/V2의 지연 순위는 어느 집합에서도 바뀌지 않았다.
- 첫 `scale_confirm4`에서 각 집합의 첫 Arm이 Loopback Port 충돌로 Client 제출 전에 실패했다. 같은 Seed, GPU 집합, 설정을 `scale_confirm4_retry`에 적용했다(Session 60490). Port는 20000/20600이다. 원래 대조의 두 성공 시작은 보존했다. 저부하 Decode는 G2/V2 124/128, G3/V1 125/128이었다.
- 다음 실제 실행은 Llemma-34B 배치(Session 78806), Feedback Density(Session 80175), ThinkPRM KV(Session 20390), Batch Invariance(Session 32130), ThinkPRM Feedback 분리(Session 2439) 순서다. 앞선 작업의 종료와 GPU 소유권을 확인한 뒤 시작한다.

## 07:38 KST 갱신

- 4GPU 확인 및 같은 GPU의 Retry를 완료했다. 새 0.65 req/s에서 Decode는 G3/V1 120/128 및 125/128, G2/V2 124/128 및 126/128이었다. 2.5 req/s의 두 배치와 두 시작은 모두 실패했다. `checkpoint13`에 두 부하의 Paired 표가 있다.
- 34B Scoring V의 두 4GPU 집합에서 첫 Native `ready.json`을 확인했다. 같은 7B 생성기의 요청을 실행 중이다.
- 이전 ThinkPRM 대조에서 V 1대의 한 토큰 Verdict HTTP p95가 약 30–33초였다. V 2대의 같은 지표는 1초 미만이었다. Critique 전체의 우선순위 대조와 별도로 Verdict만 제한해서 우선 제출하는 구현을 추가했다. 같은 V Native Priority 스케줄러, GPU 예산, KV 및 동일 도착 Trace에서 OFF/ON을 실행한다. 8/16 GiB 대조의 물리 집합 순서를 반대로 한다. Feedback 분리 뒤에 예약했다(Session 71785). CPU 테스트는 21개를 통과했다.

## 07:45 KST 갱신

- 34B 첫 배치 4개는 모두 기동했다. 빈 예열 Split로 Client 12개가 제출 전에 실패했다. `llama_deploy_retry_left`는 동일한 본 문제, Seed, Native 설정에서 겹치지 않는 예열 16문제만 바꾼다. Preflight를 통과했다. Verdict 대조 뒤 두 GPU 집합에서 교차 실행한다(Session 88590).
- Feedback Density는 양쪽 첫 서버에서 3개 Arm을 완료했다. 두 번째 배치를 반대쪽 물리 집합에서 실행 중이다. `think_memory4`는 Density의 종료를 기다린다.
- Invariant와 같은 시간에 GPU 6–7에서 ThinkPRM 단독 Streaming Probe를 예약했다(Session 12036). 8개의 같은 실제 입력에서 Critique는 1,024 tokens로 제한하고 Verdict는 1 token을 실행한다. 제출 폭은 1과 4다. Native Sequence Counter와 Client 첫 토큰·후속 토큰 경로를 분리한다. Live Search 품질이나 물리 GPU 수요로 사용하지 않는다.
- `suite preflight`는 새 34B 대조, ThinkPRM KV, Verdict Priority 및 두 배치 정합성 설정의 본 문제 수와 예열 분리를 확인했다.

## 07:55 KST 갱신

- Density의 GPU 0–3에서는 두 배치 모두 세 Arm을 완료했다. 차단 G3/V1·G2/V2의 최종 p95는 11.894·10.902초였다. 부분 해제는 10.588·10.778초, 전체 해제는 10.168·10.682초였다. 이 집합에 Decode 95% 통과 Arm은 없었다.
- GPU 4–7의 G3/V1 차단 Arm은 예열 문제 한 건에서 실패해 본 측정을 시작하지 않았다. G3/V1의 세 Arm을 같은 GPU, 문제, Seed로 다시 시작한다(Session 30525). `replay.py`가 다음 예열 실패의 상세 오류도 기록한다. 이 재실행은 34B의 복구 실행 뒤다.
- ThinkPRM KV 대조가 양쪽에서 실행 중이다. GPU 4–7의 첫 16 GiB는 32/32건을 완료했다. 최종 p95는 173.757초, Decode는 30/32, 정답은 19/32였다. 반대 순서의 짝을 완료하기 전에는 KV 효과를 판정하지 않는다.
- 4GPU의 최종 독립 대조를 예약했다(Session 84911). `scale_invariant4_{left,right}`는 G3/V1과 G2/V2를 같은 Batch Invariance 설정에서 비교한다. 다른 128문제(Offset 128), 0.65/1.25 req/s, 배치별 네 시작, 같은 물리 집합 내 Paired Seed를 사용한다. 이 작업은 Density 재실행 뒤 시작한다. 최종 Burner 복구와 Export는 이 단계 이후다.
- 4GPU 대조의 준비 계열을 서로 섞지 않는다. `paired.py`는 Prompt Cluster가 시작 간에 달라지면 하나의 품질 CI를 생성하지 않는다. 최신 CPU 테스트 21개를 통과했다. `checkpoint13`의 비용 모델은 22개 Held-out 셀 중 19개에 적격 후보가 없음을 확인했다. 확인 단계의 두 Prompt Cohort는 별도 계열이다.

## 08:04 KST 갱신

- ThinkPRM 8/16 GiB의 네 Arm을 완료했다. 같은 16 GiB에서 선점은 322/254→0/0이었다. 최종 p95 비율은 0.825 [0.798, 0.854], Verified Goodput 비율은 2.753 [2.667, 2.831]였다. 16 GiB의 품질 차이는 −3.13%p [−7.81, 0.00]%p였다. 두 구성 모두 절대 Decode와 품질의 최종 Gate를 충족하지 않았다.
- 동일 총 V KV 비교의 G3/V1 대 G2/V2는 최종 p95 비율 0.996 [0.982, 1.011], Verified Goodput 비율 0.946 [0.764, 1.186]이었다. 같은 문제와 도착 Trace지만 측정 시각과 생성기 복제 수는 다르다.
- `checkpoint14`의 완료 Native 예약은 54.061 GPU-hours였다. SGLang SPEX의 별도 측정 경계는 0.182 GPU-hours였다. 3GPU Batch Invariance, 병행 단독 V Probe, ThinkPRM Feedback 분리 및 Verdict Priority, 34B 복구, Density 복구, 4GPU Batch Invariance가 남았다.

## 08:08 KST 갱신

- 두 GPU의 ThinkPRM 단독 Probe를 완료했다. 8개 대응 입력, 제출 폭 1/4, APC OFF였다. Critique의 Client 후속 생성 중앙값은 12.000–12.306초였다. Verdict Native Prefill 평균은 162.824–368.918 ms였다. 단독 Native Sequence 시간이다. Live GPU 수요로 바꾸지 않는다.
- GPU 6–7의 승인 Burner는 Probe 종료 뒤 복원했다. GPU 0–5의 3GPU Batch Invariance는 계속 실행한다. 마지막 전체 복구 영수증은 모든 예약 후에 생성한다.

## 08:13 KST 갱신

- 3GPU Batch Invariance 첫 짝은 0.65와 2.5 req/s에서 각각 128/128건 완료, 첫 Branch 256/256 일치, 최종 텍스트 128/128 일치, 같은 V 입력 점수 2,242/2,242 일치였다. 양쪽 모두 두 부하에서 Decode 0/128이었다. 나머지 시작은 계속 실행한다.
- 별도의 단일 GPU ON/OFF 대조를 GPU 6–7에 시작했다(Session 99191). 동일한 Native 생성기와 실제 Prompt, 출력 64 tokens, APC OFF, 제출 폭 1/4/16이다. NIXL과 V는 사용하지 않는다. GPU 집합에서 ON/OFF 순서를 교환했다. 종료 뒤 승인 Burner를 복원한다.
- `search_equivalence.py`의 분석 인자 이름 충돌을 수정했다. 오래된 원자료나 실행은 바꾸지 않았다. 재실행 결과는 `checkpoint14/search_equivalence.json`이다. 빈 입력의 CLI 테스트를 추가했다.

## 08:15 KST 갱신

- 단일 GPU Invariance 대조의 네 시작을 완료했다. 기본→Invariance TPOT p50은 6.913–7.321→20.300–21.408 ms였다. 물리 GPU별 비율은 2.80–3.09배다. APC OFF, 64 tokens, NIXL 및 V 없음이다. 이 모드가 만드는 실행 비용을 Live Tail의 물리 원인으로 과장하지 않는다.
- 3GPU Invariance의 두 번째 짝은 실행 중이다. 이후 Mechanism, Verdict, 34B 및 Density 재실행, 4GPU Invariance 순서는 그대로다.

## 08:30 KST 갱신

- 3GPU Hybrid/Full의 세 시작과 두 부하를 모두 완료했다. 각 짝마다 256/256 첫 Branch, 128/128 최종 텍스트, 2,242/2,242 V 점수가 일치했다. 같은 128문제로 모두 정확도 89/128이었다. 품질 반복 독립 단위는 문제이며, 서버 시작은 같은 문제를 재사용했다.
- Batch Invariance ON에서 Full 대 Hybrid의 p95 비율은 0.65 req/s에 1.028 [1.018, 1.044], 2.5 req/s에 1.011 [0.997, 1.023]이었다. 여섯 짝의 Offered Decode는 128건당 0–2건만 통과했다. `checkpoint15`에 Paired 표가 있다.
- Agg Native Invariance의 왼쪽 두 시작 및 오른쪽 한 시작이 남았거나 실행 중이다. 그 뒤 Mechanism 2439 → Verdict 71785 → 34B 복구 88590 → Density 복구 30525 → 4GPU Invariance 84911이다. 원본 Checkout Index는 07:57에 처음과 동일한 해시로 확인했다.

## 08:55 KST 갱신

- 3GPU Batch Invariance 아홉 시작을 모두 마쳤다. 비교 가능한 18쌍 각각에서 최종 텍스트 128/128건 및 V 점수 2,242/2,242개가 일치했다. 2.5 req/s Hybrid 대 Agg 최종 p95는 0.790 [0.788, 0.791]였다. 모든 배치의 고부하 Decode는 0/128씩이었다. 완료 Native 예약은 57.967 GPU-hours다.
- ThinkPRM Mechanism은 양쪽에서 실행 중이다. GPU 4–7의 첫 비차단은 12/12 완료, Decode 11/12, 최종 p95 58.129초였다. GPU 0–3의 첫 차단은 11/12 완료로 같은 작업량 비교에 넣을 수 없다. 하위 오류를 원자료에 기록하도록 수정했다.
- GPU 0–3의 Mechanism 세 조건 재실행을 34B 복구 뒤에 예약했다(Session 19760). GPU 4–7의 Density 재실행과 병행할 수 있다. 이전 4GPU Invariance 감독 프로세스는 GPU 사용 전 대기 상태였고 종료를 확인했다. 새 감독은 두 재실행을 모두 확인한 뒤 시작한다(Session 23981).
- 기본 모드의 22개 검증 조건 가운데 19개에 적격 배치가 없었다. Invariance는 별도 OOD 셀로 집계한다. 현재 3GPU Invariance 두 셀의 M4 최종 p95 오차 중앙값은 55.69%였다. 계약 테스트 23개를 통과했다.

## 09:03 KST 갱신

- ThinkPRM Mechanism의 원래 두 집합은 종료했다. GPU 4–7의 완전한 세 조건은 차단 128.136초, 생성만 119.259초, 전체 58.129초였다. GPU 0–3은 차단 11/12라 제외하며, 완료 두 조건은 생성만 119.593초와 전체 57.813초였다. 두 물리 집합 모두 완료 Arms의 해시와 168 HTTP 호출을 대조했다. 다음 G/V 중첩은 약 4.5초로 변하지 않았고 V끼리 중첩이 약 36초로 늘었다. 이는 RPC 시간이므로 GPU 동시 실행과 다르다.
- 실제 검색의 Native Verdict Priority 대조(Session 71785)가 기동했다. 8/16 GiB에서 동일 배치·동일 Native 스케줄러로 OFF/ON을 각각 실행한다. 이후 34B 복구, 두 GPU 집합의 병행 재실행, 4GPU Invariance로 이어진다.

## 09:18 KST 갱신

- Verdict Priority의 첫 두 짝을 완료했다. GPU 0–3의 8 GiB는 Verdict p95 35.074→30.066초, 최종 p95 208.909→224.100초, Decode 27/32→31/32였다. GPU 4–7의 16 GiB는 Verdict p95 325.968→215.198 ms, 최종 p95 198.349→186.824초, Decode 32/32→27/32였다. 16 GiB ON에 연결 실패 1건이 있었다. 두 번째 교차 반복이 남았다.
- 3GPU Invariance의 최종 Paired 표는 `checkpoint17`에 있다. 기본 Native 모델 비교와 별도의 OOD 확인을 구분했다. 네 번째 열의 수치는 데이터 누출을 막은 같은 보정 집합으로 계산했다.
- RAW Export는 `archive_verification.json`에 원본 SHA-256과 바이트 확인 수를 남긴다. 작은 환경 JSON 및 압축 로그로 검사를 테스트했다. 마지막 전체 Burner 검증으로 Watcher를 정지한 뒤 Export한다.

## 09:50 KST 갱신

- `llama_deploy4_retry_{left,right}`의 12개 Cohort를 모두 완료했다. 34B Scoring V의 폭 2, 2.5 req/s에서 G2/V2 대 G3/V1의 p95 비율은 0.755 [0.588, 0.973]이었다. Verified Goodput 비율은 1.179 [1.125, 1.239]였다. TPOT p95와 TBT p99의 상대 기준을 넘었으므로 적격 개선은 아니다. 첫 실행은 빈 준비 Manifest 때문에 중단됐다. 재실행은 겹치지 않는 준비 Manifest만 교체했다.
- `feedback_density4_retry_right`는 세 조건을 모두 완료했다. 두 GPU 집합과 두 배치에서 같은 96건과 작업량을 확인했다. 4 req/s에서 차단일 때 G2/V2가 더 빨랐다. 일부 및 전체 해제 시 G3/V1이 더 빨랐다. 차단과 일부 해제에서는 적격 배치가 없었다.
- GPU 0–3에서 ThinkPRM Mechanism 재실행(Session 19760)이 계속된다. 4GPU Batch Invariance(Session 23981)는 두 재실행 결과와 승인 Burner의 확인 뒤 시작한다. 같은 새 MATH-500 128문제를 부하 2개, 배치 2개, 교차 Seed 4개로 측정한다.
- `llama_matchedkv4_{left,right}`(Session 58270)는 4GPU Invariance 뒤에 실행한다. 단일 V는 KV 4 GiB, 두 V는 각각 2 GiB를 사용한다. 새 128개 문제에서 폭 2의 부하 2개와 폭 4의 낮은 부하를 비교한다. 두 물리 집합에 교차 Seed 4개를 둔다. 마지막 GPU 실험이다. 모든 작업이 닫힌 뒤 전체 Burner를 확인하고 Evidence를 반출한다.
- `resource_watch_followup.jsonl`이 닫히면 대기 중인 감시기(Session 93793)가 `resource_watch_final.jsonl`을 기록한다. 마지막 `restore_ready.json`에서 전체 Burner의 새 Token을 확인하면 이 감시기를 닫는다.

## 10:06 KST 갱신: 후반 검토

- `feedback_think_mechanism4_retry_left`를 완료했다. 세 조건의 작업 및 도착 해시가 일치했다. 차단, 생성만, 전체의 최종 p95는 126.941, 117.592, 56.991초였다. Decode는 각각 10/12, 11/12, 12/12였다. 같은 요청의 G/V 중첩은 생성만 및 전체에서 4.489초와 4.525초였다. 전체에서 V끼리의 RPC 중복 중앙값이 35.539초였다. 고정 작업량의 결과다. 실제 Search의 성과가 아니다.
- 34B 선별의 상대 TBT Tail 차이는 같은 수의 Client 전달 Branch가 열려 있는 구간에도 나타났다. 이 구간의 비중을 기준선에 맞춰도 차이는 남았다. 실제 Native Batch나 물리 원인에 대한 증거는 아니다. `scoring_decode_concurrency.json`에 분모가 있다. 계약 테스트는 24개가 통과했다.
- 배치의 유력한 설명은 검증기 복제 수와 KV 용량을 분리해야 한다는 점이다. 가장 강한 반례는 같은 전체 KV에서 ThinkPRM의 복제 이득이 작았던 조건이다. 같은 전체 KV의 34B 새 문제 대조로 이 조건을 검사한다. 스캔의 이득이 사라지거나 Decode 보호가 실패하면 그 결과를 보존한다. 이 판단에는 아직 새 Cohort의 결과를 사용하지 않았다.
- 4GPU Invariance 양쪽의 서버가 10:02 KST에 준비됐다. 다음 GPU 단계는 예정대로 이 결과를 기다린다. `export_dry_run21`은 분석과 Figure만 선검증한다. 실행 중인 Raw 로그는 복사하지 않는다.

## 10:20 KST 갱신: 정합성 가설 수정

- 3GPU Invariance의 검색 비교 18쌍 각각에서 3,525개 Branch 전체와 V 입력·점수 2,242개 전체가 일치했다. 4GPU의 첫 GPU 0–3 짝은 0.65 req/s에서 첫 Branch 243/256, 전체 Branch 경로 70/128, 최종 텍스트 76/128이었다. 1.25 req/s에서도 첫 Branch 249/256, 최종 텍스트 80/128이었다. GPU 4–7의 첫 0.65 req/s 짝은 전체 경로가 128/128이었다. 아직 모든 시작을 합치지 않는다.
- GPU 0–3의 0.65 req/s에서 불일치한 첫 Branch 13개는 후보 배치 G2/V2의 GPU 1에 배정됐다. 그중 5개는 기준선 G3/V1에서도 GPU 1에 배정됐다. 새 Worker 실행의 영향과 물리 GPU의 영향을 분리할 필요가 있다. 어느 Kernel이나 장치가 원인인지 확정하지 않는다.
- Native 첫 단계 진단을 Session 96113에 예약했다. 34B의 양쪽 4개 케이스가 모두 닫히고 모든 GPU에서 승인 Burner를 확인해야 시작한다. 두 물리 NUMA 집합의 GPU 1과 5만 사용한다. 기본 실행과 Eager 순서를 뒤집고, 같은 n=2 입력을 제출 폭 1과 8에서 비교한다. 각 원본의 처음 32문제를 사용한다. 원인 분리용 `CORRECTNESS_ONLY`다. 11:39 KST에 시작하지 못했으면 이 진단은 미실행으로 남긴다.
- 첫 단계 진단의 `server/closed.json`까지 확인한 뒤 최종 Burner 감사를 실행한다. `restore_ready.json`을 먼저 쓰지 않는다. 표 44개와 그림 32개의 Dry Run 및 작성한 표·그림 링크 검증은 완료했다.

## 10:39 KST 갱신

- 4GPU Batch Invariance의 16개 Cohort를 모두 완료했다. G2/V2 대 G3/V1의 p95 비율은 0.65 req/s에 0.983 [0.978, 0.989], 1.25 req/s에 0.982 [0.974, 0.987]이었다. 각각 가장 높은 Decode는 7/128과 1/128이었다. 적격 배치는 없었다. 네 번의 물리 짝과 두 부하가 있다. 서로 다른 부하를 독립 서버 시작으로 세지 않는다.
- GPU 0–3의 첫 0.65 req/s 짝에서는 한 G2/V2 시작에서만 V 전의 차이가 나타났다. 순서를 뒤집은 두 번째 짝에서는 G3/V1에서 다른 첫 Branch가 나타났다. GPU 4–7에서는 두 시작 및 두 부하에서 전체 검색 경로가 일치했다. 어느 짝에서도 동일 V 입력의 점수가 달라지지 않았다. `checkpoint22/search_equivalence.json`은 동일 배치 재시작 및 서로 다른 도착 Trace의 정합성만 별도로 기록한다.
- OOD Invariance의 적격 배치는 4개 셀 모두 없었다. M3와 M4의 p95 오차 중앙값은 62.26%, 62.23%였다. 기본 모드 22개 셀의 결과를 바꾸지 않았다.
- 총 V KV를 맞춘 34B 비교(Session 58270)를 10:37 KST에 시작했다. 첫 Native 두 서버가 준비됐다. G3/V1의 V는 21,760 KV tokens다. G2/V2는 두 V가 각각 10,880 tokens다. 기동 영수증의 전체 GPU Compute Process 메모리는 두 첫 배치에서 각각 167,328 및 200,904 MiB였다. 같은 총 KV가 전체 HBM 사용량까지 같음을 뜻하지 않는다.

## 11:12 KST 갱신: 실험 종료

- `llama_matchedkv4_{left,right}`의 24개 Native Cohort를 모두 완료했다. 각 부하에서 배치별 네 시작과 128/128 완료를 확인했다. 2.5 req/s의 p95 비율은 G2/V2 대 G3/V1에서 0.789 [0.657, 0.965]였다. Verified Goodput은 0.979배였고 TBT p99는 11.54% 늘었다. 어느 부하에도 네 시작 모두 적격인 배치는 없었다. `checkpoint24`에 세 부하의 Paired 표와 단계 Counter가 있다.
- `prof_bi_path_{left,right}`의 기본 및 Eager 진단 네 시작을 완료했다. 각 원본과 각 조건에서 폭 1과 8의 64/64 Branch가 일치했다. 같은 모드의 서로 다른 GPU는 두 원본 모두 32/32 요청이 일치했다. 같은 GPU의 기본 및 Eager는 각각 27/32와 29/32였다. 원래 4GPU의 불일치는 이 조건에서 재현하지 못했다.
- Native 예약 188개를 닫았다. 시작–종료의 벽시계 시간은 약 10시간 37분이다. 총 예약은 75.597 GPU-hours다. `checkpoint25/reservations.json`을 확인했다. 별도 공개 SPEX의 SGLang 경계는 0.182 GPU-hours다.
- 승인 Burner는 각 GPU에 복원했다. 전체 GPU의 새 Token 로그 확인(Session 6722) 후 `restore_ready.json`을 남긴다. 감시기의 종료를 확인한 뒤 표, 그림, 원자료를 모두 반출한다.

11:12:14 KST에 GPU 0–7 전체의 승인 Session과 새 생성 Token을 확인했다. 마지막 자원 감시기는 종료했다. `export_evidence.sh`를 새 `evidence` 디렉터리에 시작했다(Session 52627). 11:13 KST의 원본 Checkout HEAD와 Index 해시는 최초와 일치했다.

11:22 KST에 반출을 완료했다. 44개 표와 34개 그림의 보고서 링크를 확인했다. 원본과 SHA-256 및 바이트 수를 대조한 게시 파일은 3,168개다. 10개는 서버 원본 경로와 해시를 원장에 남겼다. 원자료를 수정하지 않았다.
