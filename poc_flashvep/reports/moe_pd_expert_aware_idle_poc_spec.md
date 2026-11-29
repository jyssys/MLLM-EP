# MoE-aware Idle Window Scheduling 실험 계약

기존 Qwen3-30B-A3B의 FIFO protected deflection을 기준으로, 실제 Router의 Expert 정보가 **같은 배치 크기에서** D의 Decode 비용을 줄이고 Prefill에 쓸 연속 유휴 시간을 늘리는지 조사한다. 출발점은 `974bd3d07be0007a8dd68d5585e11288f0854e0f`이다. 이전 Expert split 결과와 FIFO 스케줄러를 대조군으로 사용한다. [이전 Expert split](https://github.com/jyssys/MLLM-EP/blob/c3f354e25e553d4872bd5124765967e9c376908e/poc_flashvep/reports/moe_pd_idle_compute_final_summary.md) · [보호된 FIFO 결과](https://github.com/jyssys/MLLM-EP/blob/974bd3d07be0007a8dd68d5585e11288f0854e0f/poc_flashvep/reports/moe_pd_decode_protected_idle_followup.md)

| 실험 | 비교 | 승격에 필요한 증거 |
|---|---|---|
| A. Expert 비용 기반 FIFO | 동일 길이·형상·캐시의 Native 반복과 원래 Top-8 히스토그램 | 길이 기준과 반복 잡음을 넘어서는 비용 분산, 결정 시점에 얻을 수 있는 신호, FIFO 및 동일 선택 폭의 Generic 비용 모델을 이길 여지 |
| B. Expert 기반 Decode admission | 고·저 overlap, 무작위 regrouping. 팔마다 동일한 요청 집합과 KV 형상 | 실제 CUDA Graph forward 절감이 동일 그룹 반복 잡음보다 크고 재현됨, 비교 가능한 causal Expert 정보, Native D의 복수-ready 기회 |
| C. 연속 유휴 시간 활용 | Native, FIFO, 고정 cap 대조와 실측 커널/HTTP/ready 관측 | B의 물리 절감이 동일 Decode 제약에서 준비된 P 작업을 완료할 실행 창으로 전환, Generic 및 ELDR식 대조 대비 추가 이득 |

Primary는 H200 GPU5/6, Native vLLM 1P/1D, FA3, TritonExperts, NIXL READ, BF16, B16384/S128, P/D 각각 48 GiB KV, APC off, Qwen3-30B-A3B `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, greedy 및 non-thinking이다. P/D/게이트웨이/D SSE 프로세스는 서로 다른 동일 CPU 집합에 고정한다. 16K/N128 Fixed16의 두 기존 Poisson load를 복원하고, 16K 동일 요청의 16/32/64/128/256 출력 길이와 verbatim Natural EOS를 N64로 확인한다. N512는 별도의 유한 코호트 지속성 확인이다. P/D의 Query 형상이 어긋나는 것을 막기 위해 오프라인 물리 비교에서는 한 요청씩 원래 KV와 첫 토큰을 만든 후, 정해진 크기에서 순수 Decode 구간을 측정한다. Native 스케줄러의 실제 온라인 경로는 별도로 실행한다.

기준은 TTFT 5,000ms, TPOT 33ms, 모든 관측 TBT 34ms다. strict 통과에는 Native 대비 TPOT p95 및 TBT p99 각각 5% 이내, 관측 가능한 절대 Decode 성공률 ≥95% 및 Native 비열등이 필요하다. TTFT p95 Native 대비 15% 이상 개선과 보호를 통과한 강한 Generic 대비 10–15%의 추가 이득이 연구 목표다. 품질 비열등 여부와 동일 GPU 예산도 별도로 확인한다. P와 D의 커널 trace는 clean/profile/clean의 동일 코호트와 5% 관측 기준을 적용한다. Expert routing을 내보내는 비용을 측정해 clean GPU latency에서 분리한다.

Native 요청이 D에 제출되어 반환되기 전인 HTTP 구간은 전송과 실행을 포함한다. 해당 구간의 여집합을 구하더라도 다음 요청에 대한 안전한 실행 시간은 미래를 사용한 계산과 물리 개입으로 확인해야 한다. 코호트 배열, 요청 ID, 길이/출력, 실제 시작 및 종료, trace digest와 원시 자료의 위치를 결과에 남긴다.
