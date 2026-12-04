# 실행 실패 및 차단

| Scope | 관측 결과 | 조치 및 한계 |
|---|---|---|
| 최초 FIFO 파일럿, Qwen3-8B, N32 | 첫 Exact quantum 18.01ms. 첫 Asym quantum 18.67ms. 상한 12ms. 두 Arm 모두 32/32 Fallback. | 중단을 해제하지 않았다. GPU에서 fresh-thread/steady/동시 P 비교를 추가했다. |
| P/D 동시 quantum 진단 | Fresh thread에서 20.99ms. 첫 공통 실행 뒤의 동시 실행은 상한 이내. CUDA Event envelope는 GPU-exclusive 시간이 아니다. | D worker에서 실제 CUDA warm-up을 했다. 남은 지연을 확인하기 위해 Graph launch를 따로 비교했다. |
| Causal Chain Natural EOS, 이전 Graph Decode | CUDA illegal memory access, exit 134. 완주한 Arm이 없다. | 고정 길이 결과와 합치지 않았다. 별도 GPU 재현에서 batch 3의 세 번째 step에 동일 오류를 재현했다. |
| Graph Decode, FA3 num_splits=1 | 같은 요청 및 Slot, batch 3에서 같은 주소 오류. | Split 수만 변경하면 해결되지 않았다. |
| Graph offset lifetime | Graph가 사용하는 GPU 쿼리 오프셋을 Graph 객체에 보존하자 동일 16개 step, 40행을 완주했다. | 로그잇은 eager와 비트 동일하지 않다. 테스트한 40개 Top-1이 같았다. Raw JSON을 보존했다. |
| Native PD Nsight clean/profile/clean | TTFT p95 −0.24%. TPOT p95 +9.69%. TBT p99 +50.19%. | 5% Gate 실패. GPU Timeline을 DIAGNOSTIC으로 유지했다. |
| RULER 초기 준비 | 공식 준비 스크립트가 하위 스크립트의 `ModuleNotFoundError: tenacity` 이후에도 exit 0을 반환했다. | 별도 경로에 의존성을 설치했다. 각 공식 JSONL의 실제 존재와 N16 행을 검사했다. 원본 체크아웃의 패키지는 바꾸지 않았다. |
| RULER 첫 Wrapper 실행 | 공식 생성기는 입력 문자열과 answer prefix를 분리했다. 기존 Wrapper가 존재하지 않는 문장 경계를 찾았다. | 공식 평가 코드처럼 입력과 answer prefix를 연결했다. 실제 Context 경계를 고정해 4종 길이를 생성했다. |
| 64K, 초과 Context | 고정 Qwen3-8B 구성 최대 40,960 Tokens. | RoPE나 Context 계약을 바꾸지 않았다. 64K는 NOT_MEASURED. |
