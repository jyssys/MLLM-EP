# H100 Native PD의 Prefill-heavy 구간

H100에서 **P 병목과 긴 D 대기 구간**을 관측했다. 그러나 **P:D Kernel Busy 90:10**은 적격 프로파일로 확인하지 못했다. 원본 vLLM의 Decode는 초기 8개 조건에서 모두 64/64건의 절대 SLO를 통과했다.

## Online Screening

원본 BF16, Native vLLM 0.32.0+cu129, NIXL 1.4.1이다. 두 모델은 각각 H100 1P/1D를 사용했다. 원본 GPU Pair에서 실제 16,384-token 입력과 16-token 출력을 처리했다. 입력은 중복 없는 합성 Token이다. APC는 껐다. 이 부하는 품질 평가 자료가 아니다.

| Offered req/s | 8B TTFT p95 (ms) | 8B TBT p99 (ms) | 30B-A3B TTFT p95 (ms) | 30B-A3B TBT p99 (ms) |
|---:|---:|---:|---:|---:|
| 1.5524 | 2,153.625 | 8.030 | 1,542.238 | 6.949 |
| 2.3286 | 5,093.374 | 7.963 | 2,535.583 | 6.809 |
| 4.6572 | 17,588.497 | 7.945 | 12,031.911 | 5.646 |
| 7.0564 | 21,971.666 | 8.220 | 16,433.181 | 6.909 |

각 셀은 독립 서버 1회, 64건이다. 높은 부하에서 TTFT가 증가했다. Decode 지표는 같은 방향으로 증가하지 않았다. 이 표는 유한 요청군의 응답이다. 지속 처리 용량을 확정하지 않는다.

## 물리 활동과 관측의 한계

| 모델 / 계측 | P Kernel Busy | D 활동 | D no-inflight p50 | 적격 여부 |
|---|---:|---:|---:|---|
| 8B, Graph 범위 | 97.63% | 1.58%–23.45% | 307.87ms | 진단 |
| 30B-A3B, Graph 범위 | 97.48% | 1.11%–19.87% | 244.25ms | 진단 |
| 30B-A3B, Graph 노드 | 97.47% | 19.87% | 원시 구간 표 참조 | 진단 |
| 30B-A3B, 32,768/16 Graph 노드 | 98.36% | 7.94% | 908.48ms | 진단 |

Graph 범위에서 하한은 별도로 기록된 Kernel의 합집합이다. 상한은 CUDA Graph 실행 구간을 포함한다. 그래프 내부에 GPU가 계산하지 않는 시간이 있을 수 있다. 8B의 1.58%를 전체 D Busy로 해석하면 안 된다. Graph 노드 방식은 30B-A3B의 D 실행을 직접 기록했다.

Clean/Profile/Clean에서 허용 편차는 5%다. 8B Graph 계측의 TPOT p95 편차는 −10.21%였다. 30B-A3B Graph 계측의 TBT p99 편차는 +47.89%였다. Graph 노드 계측의 TBT p99 편차는 +29.54%였다. 따라서 모두 진단 자료다. 96건 계측은 요청 처리가 멈춰 안전하게 중단했다. 불완전한 Trace를 적격 자료로 사용하지 않았다.

30B-A3B의 별도 32,768/16 조건은 32건이고 GPU 4–5에 배치했다. P Kernel 시간의 79.69%는 D에 제출된 요청과 관측된 GPU 활동이 모두 없는 구간과 겹쳤다. D no-inflight 구간은 32개였다. 길이 p05/p50/p95/max는 858.60/908.48/949.96/1,266.93ms였다. TTFT p95의 관측 편차는 +1.31%였지만, TPOT p95는 +37.62%, TBT p99는 −17.52%였다. 이 실행은 90:10에 가까운 진단 사례다. 적격 90:10을 재현한 사례는 아니다.

[32K Profiler 원시 집계](../pd_native_salience_ffn_idle_parallelism/evidence/profile_moe32k_graph_nodes32/timeline_summary.json)

D no-inflight 구간은 실제로 관측한 과거 구간이다. 미래 Decode 시작 시각은 이 구간으로 알 수 없다. 선행 Prefill 실측은 [D 병렬 실행 보고서](pd_native_d_idle_parallelism_summary.md)에서 별도로 다룬다.

요청에 제시된 H200의 P 94.71%, D 8.07%는 이번에 확인한 Git 및 Notion 자료에서 원시 수치까지 대조하지 못했다. 따라서 H100과의 차이를 GPU 세대의 효과로 계산하지 않는다. 두 Qwen3 체크포인트의 원래 최대 문맥은 40,960 Token이다. 64K를 위해 위치 설정을 변경하지 않았다.

[8B 요청 기록](../pd_native_salience_ffn_idle_parallelism/evidence/native_dense16k_screen) · [30B 요청 기록](../pd_native_salience_ffn_idle_parallelism/evidence/native_moe16k_screen) · [8B Graph 활동](../pd_native_salience_ffn_idle_parallelism/evidence/diag_profile_dense16k/graph_inclusive_bounds.json) · [30B Graph 노드 활동](../pd_native_salience_ffn_idle_parallelism/evidence/profile_moe16k_graph_nodes32/graph_inclusive_bounds.json) · [Figure](../pd_native_salience_ffn_idle_parallelism/figures/native_pd_capacity.png)
