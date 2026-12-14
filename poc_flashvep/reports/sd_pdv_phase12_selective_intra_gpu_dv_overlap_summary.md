# SD-PDV Phase XII — Selective Intra-GPU Draft–Verify Overlap

**판정: `CONDITIONAL_OVERLAP_BENEFIT`.** 같은 H100에서 독립 요청의 Draft와 Verify 커널이 실제로 겹쳤다. 배치 불변 모드에서는 순차 실행 대비 10% 이상 단축한 조건을 재현했다. 그러나 기본 Native 경로에서는 10%를 넘지 못했다. 배치 불변 동시 실행의 절대 시간도 기본 순차 실행보다 길었다. 따라서 SISP를 온라인 런타임으로 승격하지 않았다.

| Gate | 결과 | 근거 |
|---|---|---|
| G0: 실제 커널 동시 실행 | 통과 | 하나의 H100에서 태그가 다른 두 역할의 커널을 CUPTI로 관측했다. 적격 제출 순서 236개 모두에서 교집합이 있었다. |
| G1: 실제 서빙에 적용할 여지 | 조건부 물리 이득. 승격 안 함 | 적격 기본 모드 188개 제출 순서에서 10% 도달 0개. 배치 불변 모드에서는 48개 중 23개가 두 순차 기준에서 10%를 넘었다. 23개는 12개 실행 조건의 결과다. |
| G2: 온라인 정합성 | 미실행 | 오프라인 후보 토큰, 확정 토큰, 확정·거절 수, 표본 KV의 일치를 확인했다. 취소와 블록 재사용까지 포함하는 SISP 정합성은 평가하지 않았다. |
| G3: 2GPU 온라인 개선 | 미실행 | Native 1P/1DV만 실제 서빙했다. SISP의 SLO-goodput, TPOT 또는 최대 지속 QPS 개선 수치는 없다. |
| G4: 3–8GPU 확장 | 미실행 | 2GPU 개선 관문을 통과하지 않았다. |
| G5: 논문 기여 | 미입증 | 같은 GPU에서 겹침 자체는 선행 연구와 겹친다. 현재 결과는 연산 경합과 배치 손실을 분리한 실증이다. |

[판정 원자료](../sd_pdv_phase12/results/gate_decision.json) · [그림과 캡션](../sd_pdv_phase12/results/figures/index.html) · [실험 계약](../sd_pdv_phase12/EVALUATION.md)

## 1. 물리 실험

H100 SXM 80GB, Qwen3-8B, DFlash K15와 EAGLE3 K5를 사용했다. Phase XI 모델 revision을 고정했다. vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1, BF16, CUDA Graph, Chunked Prefill, APC off를 유지했다. Native worker의 token budget은 8192다. 리플레이는 두 작업의 scheduled query 수 합에 같은 상한을 적용했다.

오프라인 계측에서 두 Native 실행기가 요청 상태와 resident KV를 준비했다. 실행기는 같은 프로세스와 같은 H100에 있었다. 실행기마다 KV 저장소, 그래프 메모리 풀, 작업 공간을 분리했다. 모델 메모리를 중복 사용하므로 이 계측의 메모리 용량은 운영 SISP의 추정치가 아니다. Verify 모델 그래프와 rejection sampler, Draft의 Native proposal 루틴을 그대로 실행했다. CPU admission, KV handoff와 토큰 전송은 비교 구간에 넣지 않았다.

총 128개 리플레이 조건에서 두 제출 순서를 기록했다. 118개 조건의 236개 제출 순서가 적격이었다. 기본 모드는 94개 조건이다. 배치 불변 모드는 24개 조건이다. 각 조건의 두 제출 순서는 독립 서버 시작 두 번으로 세지 않았다. 아래 신뢰구간은 같은 오프라인 조건의 반복 블록을 재표집한 결과다. 온라인 문서 단위 변동이나 서버 간 변동을 나타내지 않는다.

| 모드와 조건 | 빠른 직접 순차 대조 → 동시 | 직접 순차 대비 | Standalone 합 대비 감소 [95% CI] | 실제 커널 교집합 중앙값 |
|---|---:|---:|---:|---:|
| 기본 DFlash, LongBench 1+1, Verify 먼저 | 8.658 → 8.346 ms | 3.60% | 3.56% [3.50%, 3.60%] | 2.019 ms |
| 기본 EAGLE3, 1K 1+1, Verify 우선 스트림 | 8.699 → 8.169 ms | 6.08% | 6.03% [6.00%, 6.13%] | 2.742 ms |
| 배치 불변 DFlash, 8K 4+4, 독립 재실행 | 22.402 → 20.093 ms | 10.30% | 11.24% [10.39%, 11.60%] | 3.450 ms |
| 배치 불변 EAGLE3, 1K 8+8, 독립 재실행 | 22.785 → 19.709 ms | 13.50% | 13.56% [13.31%, 13.87%] | 5.352 ms |

기본 모드에서는 배치와 문맥 길이에 따라 단축 폭이 달랐다. 1K–32K와 LongBench 요청을 시험했다. 표의 최고 기본 결과는 배치 1+1이었다. 기본 모드에서 스케줄러가 실제 서빙에 적용할 10% 후보는 없었다. 배치 불변 DFlash 8K 4+4는 첫 실행에서 10.33%, 재실행에서 10.30%를 기록했다. 배치 불변 EAGLE3 1K 8+8는 첫 실행에서 13.46%, 재실행에서 13.50%를 기록했다. 모두 직접 순차 실행 대비다.

배치 불변 EAGLE3 1K 8+8의 재실행에서 Draft는 1.212×, Verify는 1.085× 느려졌다. 두 작업이 느려졌지만, 커널이 겹친 구간이 생겨 전체 시간은 줄었다. **겹침 시간과 절약 시간은 같은 수치가 아니다.** Phase VI의 개별 작업 경합은 남아 있었다.

[전체 리플레이](../sd_pdv_phase12/results/overlap_headroom.csv) · [커널 타임라인](../sd_pdv_phase12/results/figures/01_kernel_timeline.pdf) · [배치별 여지](../sd_pdv_phase12/results/figures/04_batch_headroom.pdf)

## 2. 자원 경합과 대안

기본 모드의 1K, 배치 4에서 NVML GPM으로 단일 역할의 GPU 자원을 계측했다. 다음 값은 격리된 역할별 관측 창의 중앙값이다. 단일 커널의 사용률이 아니다.

| 역할 | SM active | SM occupancy | Tensor Core active | HBM bandwidth |
|---|---:|---:|---:|---:|
| DFlash Draft | 79.72% | 12.55% | 13.58% | 66.17% |
| DFlash Verify | 80.03% | 12.29% | 13.53% | 65.47% |
| EAGLE3 Draft | 67.09% | 9.48% | 2.33% | 61.70% |
| EAGLE3 Verify | 72.39% | 10.27% | 4.96% | 65.78% |

두 역할이 모두 HBM 대역폭을 사용했다. 낮은 Tensor Core 활성도만으로 보완적인 실행이라고 판단할 수 없다. 두 역할의 동시 실행 시간이 각각 늘어난 결과는 공유 자원 경합과 일치한다. HBM, L2, SM 중 하나만 원인이라고 분리하지는 못했다.

별도 Nsight Systems 진단은 DFlash의 Draft 246개, Verify 1,326개 커널 인스턴스를 식별했다. EAGLE3는 각각 390개와 1,326개였다. 양 역할의 레지스터 범위는 스레드당 16–255개였다. L2 트래픽과 커널별 HBM 바이트는 확보하지 않았다. 드라이버의 성능 카운터 접근 설정을 변경하지 않았다.

- **Verify 우선 스트림:** 기본 모드에서 EAGLE3 1K 1+1의 직접 순차 대비 최고치는 6.08%였다. 우선순위가 실행 중인 작업을 선점한다고 가정하지 않았다.
- **Green Contexts:** 32/100 SM 자원 기술자를 구성했다. 두 역할의 출력은 일치했다. 8개 진단 중 직접 순차 대비 최고치는 6.06%였다. 실제 각 그래프 노드가 사용한 SM을 검증한 결과는 아니다.
- **단일 CUDA Graph:** 처음 시도한 중첩 `replay()`는 `cudaErrorStreamCaptureUnsupported`로 실패했다. 명시적 child graph 노드로 바꾼 후 두 알고리즘의 출력을 보존했다. 비교 가능한 직렬 child graph 대비 최고치는 EAGLE3 1K 1+1의 6.21%였다. 이 수치는 CUDA event 진단이다. 각 child 내부의 물리 커널 교집합을 이 결과로 확정하지 않는다.

기본 모드의 우선순위 실험은 두 스트림의 실제 커널을 계측했다. 위 두 대안은 별도 진단이다. 어느 대안도 온라인 selective controller와 비교한 결과가 아니다.

[GPM 관측](../sd_pdv_phase12/results/dv_resource_profile.csv) · [커널 자원 메타데이터](../sd_pdv_phase12/results/kernel_launch_metadata.csv) · [대안과 실패 로그 요약](../sd_pdv_phase12/results/method_ablation.csv)

## 3. 실제 배치와 승격 판단

2GPU Native 1P/1DV에서 1K/512, 4K/256, 8K/512, 16K/128·512, 32K/128, Natural LongBench와 혼합 부하의 배치를 관측했다. 20개 관측 코호트의 적격 여부를 개별 기록했다. 1K와 8K의 Native CUPTI 캡처 4개 중 3개가 관문을 통과했다. EAGLE3 1K의 TTFT p95 계측 변화는 13.26%였다. 해당 캡처는 진단이다.

8K/512, 0.85 req/s의 적격 캡처에서 4+4로 나눌 수 있는 full Verify 배치는 DFlash **0/544**, EAGLE3 **0/479**였다. 최대 배치는 각각 4와 5였다. 기본 모드 EAGLE3 1K/512, 5 req/s의 진단에서 8건 이상은 436/922였다. 16건 이상은 0/922였다. 이 수치는 한 Native 배치의 크기다. 두 역할의 독립 ready queue가 동시에 찬 빈도가 아니다.

동일 prompt fixture에서 수치 모드를 나눠 독립 재실행했다. EAGLE3 1K 8+8의 기본 순차는 9.312 ms였다. 기본 동시는 8.883 ms였다. 배치 불변 동시는 19.709 ms로 기본 순차보다 2.12× 길었다. 8K 4+4에서도 배치 불변 동시는 기본 순차보다 DFlash 1.91×, EAGLE3 2.31× 길었다. 서로 다른 수치 모드는 다른 커널을 실행할 수 있다. 이 차이를 한 커널이나 단일 기능의 인과 효과로 해석하지 않는다.

배치 분할 비용도 별도로 확인했다. 기본 EAGLE3 1K에서 동일 8개 prompt를 사용했다. 온전한 배치 순차 대조는 9.312 ms였다. 두 번의 4+4 동시 구간은 합계 16.761 ms였다. 이 대조에서 Verify 확정 토큰 수는 양쪽 14개였다. 분할 실행의 시간은 1.80×였다. 배치 불변 모드의 같은 대조는 1.89×였다. 다른 shape에서는 확정 토큰 수가 다를 수 있다. 그 차이는 표에 남겼다. 오프라인 대조가 Phase V의 배치 손실을 해결한 것은 아니다.

같은 1K/512 도착 trace, 4.8 req/s, N96에서 **Native만** 대조했다. 기본 모드 EAGLE3의 TPOT p95는 5.974 ms/token이었다. 배치 불변 Native는 14.970 ms/token이었다. 엄격 SLO 충족은 각각 96/96과 49/96이었다. DFlash는 각각 4.126과 9.942 ms/token, 96/96과 92/96이었다. 도착 창은 20.278초였다. 이 결과는 단기 비교다. 지속 용량 또는 SISP 이득으로 해석하지 않는다.

[Native 배치 빈도](../sd_pdv_phase12/results/serving_shape_distribution.csv) · [수치 모드 대조 그림](../sd_pdv_phase12/results/figures/10_numerical_mode.pdf) · [분할 비용](../sd_pdv_phase12/results/batch_fragmentation.csv) · [Native 단기 서빙](../sd_pdv_phase12/results/online_qps_sweep.csv)

## 4. 정합성, 선행 연구, 적용 범위

적격 리플레이는 CUDA Graph를 유지했다. Draft 후보열, Verify의 확정 토큰열, 확정·거절 수를 순차 대조와 비교했다. 첫 스모크는 Verify 출력의 미사용 버퍼까지 비교해 정합성 판정에서 제외했다. 그 실행은 진단으로 남겼다. 이후 Native가 소비하는 확정 토큰 prefix만 비교했다.

1K, 4+4에서 요청마다 첫 retained KV 페이지와 마지막 두 페이지를 확인했다. 각 알고리즘에서 순차·동시 5회 대조의 표본 KV 해시가 일치했다. 실행기별 표본 크기는 DFlash 32,243,712 bytes, EAGLE3 29,097,984 bytes였다. 이 결과는 온라인 same-TP Target AR, EOS, 취소, 공유 블록 재사용 및 확률적 샘플링 정합성을 대신하지 않는다.

MineDraft는 독립 요청 배치를 겹친다는 점이 같다. 차이는 MineDraft가 Draft와 Verify를 다른 GPU에 배치한다는 점이다. SpecStream은 같은 GPU를 공유하지만, offloaded KV의 전송 공백을 활용한다. SpecStream은 MPS와 IPC를 사용하며 같은 요청의 다음 round를 앞서 계산할 수 있다. 이번 리플레이는 resident KV를 사용하고 다른 요청의 상태만 겹친다. DPara-single은 이미 같은 GPU의 두 CUDA stream과 한 그래프를 사용한다. 단순히 stream 두 개를 만들었다는 설명으로 신규성을 주장할 수 없다. [MineDraft 원문](https://arxiv.org/html/2603.18016v2) · [SpecStream v2](https://arxiv.org/pdf/2609.33184v2) · [DPara-single](https://arxiv.org/html/2609.27396v1#S4.SS3.SSS2)

Phase XI의 Agg+TP와 PV/D+TP는 참조값으로만 유지했다. MineDraft, StarSD, SwiftSpec, SPECTRE는 Phase XII에서 새로 서빙하지 않았다. 기존 공식 실행의 제약과 정합성 실패를 성능 승패로 바꾸지 않았다. SpecStream의 공식 공개 코드와 Runtime pin은 확인하지 못했다. [외부 기준선 감사](../sd_pdv_phase12/UPSTREAM.md)

## 5. 요청한 질문에 대한 답

1. **실제로 겹쳤는가?** 예. 적격 236개 제출 순서에서 같은 GPU의 서로 다른 stream에서 커널 교집합을 관측했다.
2. **어떤 자원이 중요한가?** 역할별 GPM에서 HBM 사용이 모두 높았다. 공유 자원 경합과 일치하지만, HBM·L2·SM의 인과 기여율은 분리하지 못했다.
3. **유리한 shape는 무엇인가?** 기본 모드의 최대치는 작은 요청 그룹의 약 6%였다. 배치 불변 EAGLE3 1K 8+8과 DFlash 8K 4+4는 같은 모드의 직접 순차보다 10% 이상 빨랐다.
4. **실제 빈도는 얼마인가?** 적격 8K 캡처에서 4+4를 만들 수 있는 Native 배치가 두 알고리즘 모두 없었다. 진단 배치 빈도를 ready queue 빈도로 해석하지 않았다.
5. **두 작업이 느려져도 합은 줄 수 있는가?** 예. EAGLE3 1K 8+8 배치 불변 재실행에서 각각 1.212×와 1.085× 느려졌다. 전체 makespan은 13.50% 감소했다.
6. **Phase VI의 경합은 해결됐는가?** 아니다. 개별 단계는 계속 느려졌다. 일부 조건에서만 겹침이 경합 비용보다 컸다.
7. **Phase V의 배치 분할은 해결됐는가?** 아니다. EAGLE3 기본 모드의 matched 8건에서 분할 동시는 온전한 배치 순차의 1.80×였다.
8. **CUDA Graph 및 Greedy 정합성은 유지됐는가?** 오프라인 Graph와 확정 토큰, 표본 KV에 한해 확인했다. 온라인 SISP 정합성은 검증하지 않았다.
9. **2GPU SLO-goodput과 TPOT의 개선폭은?** 미측정이다. Native 대조만 실제 서빙했다.
10. **Selective가 always-overlap보다 좋은가?** 온라인 미실행이다. 오프라인에서 이득이 작거나 모드에 의존했다.
11. **일반 resource-aware 제어보다 추가 이득이 있는가?** 미측정이다. 스트림 우선순위, SM 분할, child graph는 제어기 성능 비교가 아니다.
12. **2–8GPU에서 동일 메커니즘이 동작하는가?** 미검증이다. 같은 H100의 물리 리플레이와 2GPU Native만 실행했다.
13. **GPU 수가 늘면 기회는 어떻게 변하는가?** 미측정이다. Native 배치 크기만으로 DV worker별 ready queue를 추정할 수 없다.
14. **MineDraft 및 SpecStream과 무엇이 다른가?** 전자는 다른 GPU의 독립 batch를 겹친다. 후자는 같은 GPU의 offloaded KV 경로를 이용한다. 이번 리플레이는 resident KV와 독립 요청을 사용했다.
15. **논문의 핵심 방법인가?** 현재는 아니다. 물리 겹침이 가능하다는 것과 빠른 Native 서빙을 개선한다는 것은 별개다. 다음 단계는 배치와 빠른 Native 커널을 보존하는 실행 구조에서 이득을 확보하는 것이다.

## 6. 재현과 보존

34개 GPU 예약을 실행했다. 두 scope는 GPU 예약 전에 guard import 실패로 종료했다. 모든 실패와 수정 후 재실행을 보존했다. 총 예약은 **2.471 GPU-hours**였다. 실제 실험 구간 합은 2.428 GPU-hours였다. 첫 실험 시작부터 마지막 실험 종료까지 32.21분이었다. Track A에서 승격 여부를 판단한 후 Track B–D의 예산은 사용하지 않았다.

원자료는 `/home/esjung/external/sd-pdv-phase12-20261214`에 있다. 전체 커널 이벤트와 Native 요청 자료를 공개 브랜치에 복제하지 않았다. 공개 CSV의 커널 타임스탬프는 그림에 사용한 원본 발췌다. 실행 명령, 입력 bank와 모델 revision, 체크섬은 [원자료 manifest](../sd_pdv_phase12/results/artifact_manifest.json)에서 찾을 수 있다.

원본 checkout과 보호 대상 worktree의 HEAD와 index가 일치했다. TTS-PDV `a80c1bba119`, `resume_batch.json`의 SHA-256, 보류된 세 프로세스를 보존했다. 승인된 `run_utilize.sh`를 복원했다. GPU 0–7에서 같은 승인 세션의 새 토큰 증가를 확인했다.

[GPU 예약](../sd_pdv_phase12/results/gpu_reservations.csv) · [보존 확인](../sd_pdv_phase12/results/preservation.json) · [burner 토큰 확인](../sd_pdv_phase12/results/burner_final.json)
