# P/D/V 장치 실행 및 배치 특성

## 비교 방법

[EPD v3](https://arxiv.org/html/2501.05460v3)는 Encoding의 실행 특성과 Decode 경합을 측정했다. [TriInfer Section 3, Fig. 2–5](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=3)는 Arithmetic Intensity, 단계별 Batch 효율, Token Stall, SLO별 최적 Worker 비율을 각각 비교했다. 아래 실험도 이 네 질문을 분리한다.

H100 한 대에서 Native vLLM을 실행했다. 이전 실제 MATH 추론 추적에서 관측한 토큰 입력을 사용했다. Padding을 추가하지 않았다. 테스트한 제출 폭은 1/2/4/8/16/32/64다. 각 셀은 한 번 준비한 뒤 여섯 번 측정했다. 제출 폭은 API에 낸 시퀀스 수다. Native Scheduler의 실제 배치 폭은 아니다.

P는 Cold Cache의 입력과 첫 출력 토큰까지 포함한다. D는 Prefix Cache를 준비한 후 요청당 32개 출력 토큰을 처리한다. D 전체 Wave에는 남은 Prefill과 RPC가 포함될 수 있다. V Scoring은 Native STEP Pooling을 사용한다. Generative V의 고정 길이 비용 검사는 최종 추론 품질을 평가하지 않는다.

## 장치 비율과 임계 경로

Qwen3-8B + Qwen2.5-Math-PRM-7B의 2GPU `(PD)(V)`를 Native Online에서 측정했다. Semantic Beam 8, 간격 1, 최대 6라운드, 1.65 req/s, 128건이다. 계측 실행의 128건이 모두 유효한 검증을 완료했다. 최종 정답은 85/128건이다. Clean/Profile/Clean의 완료 건수는 모두 같았다. Final p50/p95와 실행 시간에 대한 최대 계측 변화는 2.70%였다. Clean의 최대 변화는 2.58%였다. 기록 누락은 없었다.

| 지표 | PD | V | 기타 |
|---|---:|---:|---:|
| 요청당 평균 노출 Host 시간 | 7.254 s | 0.950 s | 0.702 s |
| 노출 Host 비중 | 81.45% | 10.67% | 7.89% |
| 물리 GPU 총 커널 활성 시간 | 81.002 GPU-s | 40.294 GPU-s | 해당 없음 |
| 물리 GPU 활성 수요 비중 | 66.78% | 33.22% | 해당 없음 |

두 GPU의 커널 실행은 86.95초 중 37.49초(43.11%) 동안 동시에 관측됐다. CPU RPC 중첩을 사용한 추정이 아니다. 다른 GPU에서 실행이 겹친다는 결과다. 같은 GPU에서 Compute 또는 HBM 대역폭을 보완해 준다는 증거는 아니다. PD 내부의 물리 P와 D는 이 배치에서 분리하지 않았다. 커널이 없는 DMA 구간도 분모에 없다.

원본은 외부 실행 루트의 `pdvi_m1_device_s1/result.json` 및 `capture/`에 있다. 동일 기록을 재분석한 `review/device_series_m1_s1.json`에는 GPU별 시간 창과 동시 실행 구간이 있다. 장치 비중은 검증 완료시간의 비중 또는 SM 사용률과 다르다.

같은 요청을 3GPU Full PDV에서도 실행했다. 세 실행 모두 128/128건의 검증을 완료했다. 측정 시간 차이는 5% 이하였다. 그러나 D의 CUPTI 버퍼에서 487,632개 레코드가 누락됐다. Clean/Profile/Clean에서 정답은 80/128, 87/128, 85/128건이었다. 사전 보존 한계인 3%p를 넘었다. 따라서 `DIAGNOSTIC_DEVICE_KERNEL_INTERVALS`로 분류한다. P와 V 레코드만으로 새로운 물리 V 비중을 계산하지 않는다. 원본은 `pdvi_m1_full_device_s1/result.json`에 있다. 같은 부하 안의 사전 고정 25초 구간만 수집하는 별도 대조로 수집 한계를 검사한다.

3GPU Clean-first의 Native NIXL 카운터는 D 수신 109,112,721,408 bytes와 5,747회 전송을 기록했다. 전송당 평균 Wall은 6.855 ms였다. 실패한 전송은 0회였다. 같은 추적의 요청당 평균 노출 P, D, V는 0.712 s, 6.871 s, 1.049 s였다. NIXL Wall을 해당 Host 값에 다시 더하지 않는다. Native V Sequence Queue는 평균 35.313 ms였다. 이 값도 물리 커널 시간이나 사용자 전체 검증 대기 시간이 아니다.

같은 부하의 2GPU Agg DP2에서도 CUPTI Clean/Profile/Clean을 실행했다. 모든 GPU와 역할에 레코드가 있었고 기록 누락은 없었다. 측정 시간 및 지연의 최대 계측 변화는 3.85%였다. Clean의 최대 변화는 4.93%였다. 그러나 정답은 84/128, 86/128, 81/128건으로 3%p 보존 한계를 넘었다. 이 Arm도 `DIAGNOSTIC`이다. 이 커널 기록만으로 같은 GPU에서 G와 V가 연산을 보완한다고 판정하지 않는다. 자격 있는 배치간 공유 자원 측정과 동일 모델 상주 실행 대조를 분리한다.

## 배치 특성: 측정한 대표 구간

| 단계 | 입력 구간 | 제출 폭 1 처리량 | 제출 폭 4 처리량 | 제출 폭 64 처리량 | 폭 64 Wave p95 |
|---|---|---:|---:|---:|---:|
| G Prefill | Typical | 5,790 입력 토큰/s | 14,934 입력 토큰/s | 36,441 입력 토큰/s | 342.3 ms |
| G Decode | Typical | 137 출력 토큰/s | 465 출력 토큰/s | 4,391 출력 토큰/s | 468.2 ms |
| V Scoring | Typical | 31.4 후보/s | 95.8 후보/s | 172.3 후보/s | 382.9 ms |
| V Scoring | Long | 18.1 후보/s | 21.0 후보/s | 20.7 후보/s | 3,103.4 ms |

처리량은 여섯 Wave의 중앙값이다. V Scoring의 배치 입력은 Typical 폭 1에서 Median 212토큰, Long 폭 1에서 Median 1,826.5토큰이었다. Long 구간은 폭 4부터 64까지 20.4–21.0 후보/s에서 평탄했다. 폭을 4에서 64로 높였을 때 Wave p95는 197.5 ms에서 3,103.4 ms로 늘었다. Typical 구간은 폭 64까지 더 높은 처리량을 보였다. 더 큰 폭의 포화점은 미측정이다.

7B Scoring PRM은 Prompt Batch가 길어지면 단순한 후보 건수 기준으로 처리 용량을 예측하기 어렵다. Candidate/s가 같아도 문맥 길이 분포가 다를 수 있다. 독립 V Batching의 가치는 실제 Native Online 지연과 Goodput으로 검증해야 한다. 위 행만으로 새로운 Batcher의 승리를 주장하지 않는다.

Typical P의 폭 2에는 Wave 하나가 3.304초 걸린 사례가 있다. 관측 시간과 겹치는 Native JIT 경고가 있다. 여섯 Wave의 p95 2.492초를 정상 포화로 해석하지 않는다. 원본을 보존했다. 폭별 준비 Wave를 늘린 대조를 별도로 등록했다.

Qwen3-14B의 다른 측정에는 실제 Omni-MATH 문맥을 사용했다. Long P는 제출 폭 1에서 13,072 입력 토큰/s, 폭 64에서 46,964 입력 토큰/s였다. Long D는 같은 폭에서 82 및 2,585 출력 토큰/s였다. 14B Typical P의 폭 1과 4에는 JIT 경고가 있었다. 정상 처리량 비교에는 쓰지 않는다. 이 14B 원본과 8B 표의 입력 분포는 다르다. 두 모델 크기의 인과 비교가 아니다. 원본은 `pdvi_g14_omni_phase_curve_s1/closed_wave_curves.json`이다.

V의 문맥 길이 분포만 바꾸는 고정 작업 대조도 수행했다. 각 그룹에 자연 발생한 입력 8개를 넣었다. 그룹별 총 입력 토큰 차이는 1% 이내였다. 한 Native 시작에서 18쌍을 측정했다. 균일 그룹과 혼합 그룹의 Wall 중앙값은 79.895 ms와 75.707 ms였다. 혼합/균일 Paired 중앙 비율은 0.917 [95% CI 0.873, 1.015]이었다. 이 표본에서 같은 토큰 합계의 문맥 분산이 독립적인 성능 차이를 만든다고 확정하지 않는다. 단계별 Closed-wave 용량 차이와 같은 결론이 아니다.

## Compute와 메모리 해석

Dense BF16 모델 구조로 계산한 Arithmetic Intensity는 구조적 추정이다. 실제 FLOP과 HBM 트래픽의 비율이 아니다. [H100 자료](https://resources.nvidia.com/en-us-gpu/h100-datasheet-24306)의 Dense BF16 Peak 989.5 TFLOP/s와 SXM HBM 3.35 TB/s를 사용하면 명목상 교차점은 약 295 FLOP/byte다. 실행 중 해당 교차점에 도달했는지는 확인하지 못했다.

| 구조적 계산: Context 512 | 시퀀스 1 (FLOP/byte) | 시퀀스 32 (FLOP/byte) |
|---|---:|---:|
| Qwen3-8B G Prefill | 463.54 | 8,455.29 |
| Qwen3-8B G Decode | 1.02 | 28.01 |
| 7B PRM Scoring | 506.92 | 10,478.44 |
| ThinkPRM-1.5B V Prefill | 427.82 | 6,849.75 |
| ThinkPRM-1.5B V Decode | 1.02 | 28.43 |

선형 투영, Attention, KV 읽기와 쓰기 및 가정한 Activation 트래픽을 사용했다. Kernel Fusion이나 L2 재사용을 실제 계측하지 않았다. Scoring Forward는 구조적으로 Prefill과 비슷하다. Generative V는 그 안에 Prefill과 AR Decode를 모두 가진다. 따라서 하나의 V 실행 상수를 두 Verifier에 그대로 적용할 근거가 없다.

자격을 통과한 표본에서 P 폭 32의 SM Busy는 59.21%, DRAM BW Activity는 23.66%였다. D 폭 32에서는 각각 50.97%, 43.82%였다. Long V Scoring 폭 4에서는 각각 27.63%, 14.82%였다. 모두 해당 구간의 NVML GPM 비율이다. 서로 다른 제출 조건이다. 원시 HBM byte 또는 명령 수로 해석하지 않는다. P 폭 4와 Long V 폭 32의 GPM 샘플은 5% 자격 기준을 통과하지 못했다.

ThinkPRM-1.5B의 생성 비용 Probe는 512토큰 상한을 사용했다. Typical 폭 1에서 중앙 처리량은 390 출력 토큰/s였다. 폭 64에서는 12,450 출력 토큰/s였다. 폭 1에서 관측한 여섯 Critique는 모두 상한에 도달했고 유효 판정은 없었다. 따라서 이 Probe는 생성 커널 비용에 관한 대조다. 실제 TTS 품질을 유지하는 V 정책이 아니다. 폭 32의 GPM 자격 표본에서는 SM Busy 44.96%, Tensor Activity 8.12%, DRAM BW Activity 34.99%였다. 폭 4의 GPM 표본은 Clean Drift가 5%를 넘었다.

`ERR_NVGPUCTRPERM`으로 Nsight Compute 하드웨어 이벤트를 수집할 수 없었다. 설정을 변경하지 않았다. 공개 GPU 지표와 CUPTI 실행 구간은 그 제한과 별개로 사용했다.

## 신규성 경계

- 단계별 Batch 곡선과 V 분리 자체는 EPD 및 TriInfer의 아이디어를 확장한 대조다. 이것만으로 신규 Method가 되지는 않는다.
- [TriInfer Algorithm 2](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=7)는 단계 수요에 더해 SLO가 허용하는 배치, 용량, 메모리 및 실제 Trace Replay를 사용한다. 단순 비례 배치와 같지 않다. 종속성이 측정에 들어간 강한 Replay라면 일부 PDV 현상을 이미 반영할 수 있다.
- [FastTTS](https://arxiv.org/abs/2509.00195v2)는 단일 GPU의 생성·검증 메모리와 Search 실행을 다룬다. [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong)는 Reward Barrier를 명시하고 Speculative Exploration으로 다룬다. [SpecScale](https://arxiv.org/abs/2609.39334v1)은 Speculative Search의 후보 수와 검증 실행을 최적화한다. Feedback 발견이나 조기 검증 자체를 새로운 개념으로 주장하지 않는다.
- 이번 계측은 짧은 Host V 경로가 적은 물리 V 수요를 뜻하지 않음을 보인다. 검증 문맥이 다음 Search Round에서 길어질 때는 같은 후보 수의 용량 예측도 달라질 수 있다.
- 실제 병목의 차이는 같은 Search에서 V Routing, V Batching, 물리 배치를 나눠 비교한다. 이후 고정된 G/V 작업량으로 Feedback Edge만 바꾼 Replay를 별도로 해석한다.

Native 설정, 원시 입력 및 커널 타임스탬프는 외부 루트에 보존한다. Stage 원본은 `pdvi_g8_phase_curve_s1/closed_wave_curves.json`, `pdvi_prm_phase_curve_s1/closed_wave_curves.json`이다.
