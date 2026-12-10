# SD-PDV Phase III — 단일 Target 비동기 파이프라인

## 1. Executive summary

**Runtime은 PASS다. 성능 판정은 `NO_GO_STRONG_BASELINE`이다.** Target을 한 번만 로드하는 PV/D를 구현했다. Target Prefill과 Target Verify는 같은 Native vLLM 엔진과 KV 할당기를 사용한다. 서로 다른 요청의 Draft와 Verify가 두 GPU에서 겹쳤다. 링 구현의 겹침은 적격 관찰 창의 0.615%였다.

Independent Draft K8의 적격 프로파일에서 Draft는 전체 GPU 커널 활성 시간의 58.16%였다. K12의 69.24%는 진단값이다. K12의 관찰자 오버헤드는 5.035%였고, 사전 관문은 5%였다.

| N512 동일 2GPU 비교 | 새 비동기 PV/D SLO | 가장 높은 SLO goodput의 기준선 |
|---|---:|---|
| K5, 4K/256, 4.50 req/s | 0/512 | Native PD AR: 464/512 |
| K8, 1K/512, 5.50 req/s | 6/512 | Agg SD DP2: 512/512 |

별도 DFlash 자연 종료 대조에서 기존 Native SD+PD는 Agg SD보다 SLO가 좋았다. 새 PV/D의 이득은 아니다. 이 캠페인의 동일 GPU 예산 비교에서는 SD-PDV로 연구를 전환할 근거가 부족하다.

## 2. Phase II의 한계와 이번 대조

Phase II의 Independent Draft K5, 4,096/256 토큰, 1.35 req/s, N64에서 단일 엔진 PV/D의 D/V 겹침은 0%였다. 두 엔진 PV/D는 17.918초 중 6.062초에 겹침을 관측했다. 두 엔진은 Target 가중치를 복제했다. 같은 비교의 SLO 충족은 단일 엔진 PV/D 25/64건, 두 엔진 PV/D 43/64건, Native P/DV 64/64건이었다. [Phase II 원보고서](https://github.com/jyssys/MLLM-EP/blob/7d5c804ac68cb0eb124e9cb2aa6456f0f6da1667/poc_flashvep/reports/sd_pdv_phase2_runtime_and_motivation_summary.md)

동일 요청에서는 Draft의 후보를 Target이 검증한 뒤에 다음 Draft를 실행할 수 있다. GPU를 분리해도 이 의존성은 사라지지 않는다. 다른 요청의 Draft만 현재 요청의 Verification과 겹칠 수 있다. TTS의 외부 PRM과 달리 SD Verification은 Target의 KV와 토큰 확정을 직접 갱신한다.

## 3. 실행 계약

고정 코호트 정책은 요청을 두 그룹에 배정한다. 요청은 종료까지 같은 그룹에 속한다. 동적 정책은 Draft 이벤트가 끝난 요청에서 다음 Verify 배치를 만든다. 두 정책은 동일한 Target 엔진을 사용한다. 요청당 미확정 Draft 라운드는 한 개로 제한했다.

Native V2의 paged KV, chunked prefill, Target CUDA Graph, Greedy rejection sampler를 사용했다. Draft 상태는 두 번째 GPU에서 유지했다. Target에서 복사한 입력을 별도 전송 스트림으로 넘겼다. 이벤트가 완료된 후보만 Target 토큰 테이블에 게시했다. 취소 시 아직 사용 중인 KV 블록을 즉시 재사용하지 않았다. Split 경로에서 자동 Prefix Cache와 구조화 출력은 범위에서 제외했다.

Independent Draft의 PV/D에서 Target 가중치 스토리지는 16,381,470,720 bytes였다. Draft 스토리지는 1,192,099,840 bytes였다. Target KV 14,495,514,624 bytes와 Draft KV 11,274,289,152 bytes를 서로 다른 GPU에 할당했다. EAGLE3와 DFlash는 Phase II의 정확한 임베딩 또는 LM head 복사를 허용한다. 이 복사는 전체 Target 가중치의 복제와 구분한다.

고정 코호트와 동적 배치 외에 두 가지 전송 경로를 비교했다. 첫 경로는 필요한 입력을 복사한다. 링 경로는 Target 스트림에서 입력을 묶어 재사용 버퍼에 복사한다. 별도 CPU 스레드도 시험했다. CPU 스레드는 장치 이벤트를 대체하지 않는다. Independent Draft의 Decode CUDA Graph는 별도의 최적화 대조다. 이 대조에서 Native 기준선에도 같은 Graph 최적화를 적용했다.

환경: H100 SXM 80 GB, 두 GPU, BF16, TP1. Target은 Qwen3-8B다. Independent Draft는 Qwen3-0.6B다. EAGLE3와 DFlash는 Phase II의 호환 체크포인트를 사용했다. 서버는 vLLM 0.32.0+cu129 V2, PyTorch 2.13.0+cu129, NIXL 1.4.1을 사용했다. Native P/DV의 P→V KV 전송에는 NIXL을 사용했다. PV/D는 Target KV를 옮기지 않는다. 모델 리비전과 물리 GPU는 각 실행의 `plan.json`에 남겼다.

| 역할 | 체크포인트 | 리비전 |
|---|---|---|
| Target | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| Independent Draft | Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| EAGLE3 | AngelSlim/Qwen3-8B_eagle3 | `9629dfce7a4a10564dd48d3e5485c3976095653c` |
| DFlash | z-lab/Qwen3-8B-DFlash-b16 | `9b41424b7109f9c5413454f481b09a82b85333f4` |

W1과 W2는 엔진당 KV 메모리 설정을 24 GiB로 고정했다. PV/D에서는 Target과 Draft가 이 예산을 나눠 쓴다. Agg DP2와 Native PD 계열은 각 엔진에 같은 설정을 적용한다. 따라서 전체 배치가 사용한 KV 메모리는 같지 않다. 이는 배포 구성 차이다. 엔진별 최대 시퀀스는 W1에서 32개, W2에서 48개였다.

## 4. 정합성

Batch-invariant Greedy에서 비동기 Independent Draft, EAGLE3, DFlash는 각각 16/16건에서 Target AR과 출력 토큰이 일치했다. EAGLE3는 16,384 토큰 입력, DFlash는 1,024 토큰 입력에서 확인했다. 이 대조의 출력 상한은 64토큰이었다. 확률적 샘플링 분포 보존은 검증하지 않았다.

Independent Draft의 취소 대조에서 12건 중 1건의 스트림을 의도적으로 닫았다. 나머지 11/11건이 완료됐다. 같은 입력을 다시 제출했을 때 취소 전 받은 7개 토큰이 모두 일치했다. 이 결과는 정합성 대조다. 성능 평가에는 넣지 않았다.

새 W1 평가의 첫 시작에서 링 경로는 Target AR 및 Native SD와 각각 128/128건에서 일치했다. 이 실행에는 첫 후보 거절 2,043라운드, 중간 거절 3,415라운드, 전체 수락 3,377라운드가 있었다. Native SD와 확정 토큰은 같았지만 라운드 전체의 일치까지 확인하지 못했다.

DFlash 자연 종료 대조의 여섯 SD 배치는 각각 Target AR과 64/64건에서 일치했다. Verification 우선 경로는 44건이 자연 종료했고 20건이 출력 상한에서 끝났다. 이 집계는 최종 출력 일치를 검증한다. EOS가 후보 블록의 어느 위치에 있었는지는 별도 검증하지 않았다.

EAGLE3 K5의 별도 16,384/128 토큰, 0.70 req/s, N64 대조에서도 링 PV/D는 Target AR 출력과 64/64건에서 일치했다. SLO 통과는 PV/D 9/64건, Native P/DV 64/64건, Agg SD 52/64건, Agg AR 43/64건이었다. EAGLE3의 링 실행과 Native P/DV의 라운드 수락 순서까지 동일하다고 판정하지 않았다.

## 5. 적격 물리 계측

한 GPU의 중첩 커널 구간은 한 번만 계산했다. 서로 다른 GPU의 D/V 겹침은 시계가 겹치고 요청 집합이 겹치지 않는 경우에만 계산했다. Pure D와 Pure V를 사용했다. P/V 혼합 배치와 전송 준비 커널은 별도다. Host 호출 시간은 물리 GPU 시간과 합산하지 않았다.

| 실행 | 캡처 | 서로 다른 요청의 D/V 겹침 | 최대 관찰자 변화 | 최대 Clean 변화 |
|---|---:|---:|---:|---:|
| K5 동적 PV/D, 4K/256, 1.35 req/s | 13.976초 | 0.240초, 1.72% | 1.460% | 4.885% |
| K5 고정 코호트 PV/D, 4K/256, 1.35 req/s | 13.967초 | 0.099초, 0.71% | 3.115% | 4.653% |
| K5 링 전송 동적 PV/D, 4K/256, 1.35 req/s | 11.975초 | 0.07370초, 0.615% | 1.246% | 3.856% |

K8 Native Agg SD의 적격 트레이스는 1,024/512 토큰, 1.10 req/s, N112에서 확보했다. 비중은 Pure P 0.00%, Pure D 58.16%, Pure V 33.83%였다. 나머지는 혼합 배치, 초기화, 샘플링, 또는 기타 커널이다. 관찰 창에서 Pure P가 0%였다는 것은 요청이 Prefill을 수행하지 않았다는 뜻이 아니다. 같은 대조에 포함한 3개 실행에서 각각 112/112건이 SLO를 충족했다.

K8 PV/D, 2.75 req/s의 링 전송 트레이스는 진단값이다. 두 Clean 실행 사이의 최대 변화가 6.013%였다. 이 트레이스에서 12.977초 중 40.55 ms가 GPU 간 복사 구간이었다. 창 내 확정 토큰당 66.60 bytes를 관측했다. 이 값을 적격 통신 비용으로 승격하지 않았다. 별도 CPU 스레드의 같은 조건은 관찰자 변화 9.506%로 실패했다. 진단 트레이스에서 겹침을 관측했으나, 해당 스레드 경로의 세 실행 모두 SLO 통과는 0/112건이었다.

이전과 같은 조건으로 Native P/DV도 새로 계측했다. 4K/256, K5, 1.35 req/s, N64에서 최대 관찰자 변화는 3.643%였다. 두 Clean 실행 사이의 최대 변화는 1.635%였다. Clean/Profile/Clean 모두 64/64건이 SLO를 통과했다. 세 PV/D 트레이스는 고정 코호트, 동적 스냅샷, 동적 링을 각각 계측했다. 같은 구현을 세 번 반복 계측한 결과는 아니다.

링의 적격 창에서 Pure Target Prefill은 896.35 ms였다. 그중 896.25 ms에는 Draft GPU의 커널이 기록되지 않았다. Prefill 때문에 Draft가 멈췄다고 인과적으로 판단하지 않는다. 별도의 장치 준비 큐 타임스탬프 없이 준비 요청의 유무를 알 수 없다.

## 6. 고정 작업량의 상한과 관측 병목

동일 작업량에서 Target 서비스가 (A), Draft 서비스가 (B)라면 직렬 장치 서비스 시간은 (A+B)다. 이상적으로 완전히 겹쳐도 (max(A,B))보다 짧을 수 없다. 두 복제본이 완벽하게 균형 잡힌 같은 작업을 처리하는 이상적 2GPU 환경에서는 (2/(A+B))보다 높은 처리 용량을 이 모델이 보장하지 않는다. 초기화, 통신, KV 상태, 큐, 배치 효율 변화는 이 계산에 포함하지 않았다.

Phase II의 적격 순차 PV/D 트레이스에서 동일 작업량 기준의 최대 서비스율 비율은 약 1.91배였다. Phase III 적격 K8 Agg SD의 GPU 작업으로 같은 계산을 적용하면 약 1.62배다. Phase II의 EAGLE3 K5 16K/128 및 DFlash K15 1K/512 프로파일에서는 각각 1.15배와 1.20배였다. 모두 같은 작업의 순차 장치 서비스 대비 이상적 상한이다. Native P/DV나 Agg DP2 대비 실측 개선이 아니다.

현재 캡처는 개별 큐 대기, 피드백 전송, KV 관리, CPU 진입 비용을 전부 분리하지 못한다. 해당 비용을 0으로 놓은 처리량을 측정 결과로 표기하지 않았다. 실제 비교에는 온라인 도착, 완료, 큐, SLO 데이터를 사용했다.

Phase III의 Nsight 진단에서 Pure D 호출 범위의 중앙값은 49.74 ms였다. 측정한 CUDA API 시간 중 71.7%는 `cuLaunchKernel`에 있었다. 명시적인 `cudaEventSynchronize`는 CUDA API 시간에서 큰 비중을 차지하지 않았다. 가벼운 CUPTI 계측과 Nsight 진단을 같은 관찰자 오버헤드 근거로 사용하지 않았다. 두 스레드로 제출을 분리한 실험은 별도로 비교했다.

같은 K5, 4K/256, 1.35 req/s, N64의 Pure V 배치에서 평균 요청 수는 Native P/DV 4.60건, 비동기 스냅샷 PV/D 4.90건이었다. 각각 261개 및 237개 배치의 스케줄링 기록이다. 이 대조의 성능 차이를 단순히 작은 PV/D 배치 탓으로 돌릴 수 없다. 더 많은 요청의 동시 체류 역시 배치 크기를 늘릴 수 있다.

같은 대조에서 GPU 4와 5의 샘플 최대 VRAM은 스냅샷 PV/D에서 각각 31.64와 13.20 GiB였다. Native P/DV에서는 각각 43.29와 42.71 GiB였다. 값은 GPU별 샘플 최대치다. PV/D의 메모리 및 Target KV 지역성 이점은 확인했다. 이 이점이 최대 동시성이나 goodput을 높인다고 입증하지 않았다.

## 7. 온라인 비교 계약

같은 비교군은 두 GPU, 같은 Prompt, 같은 speculative 설정, 같은 Offered QPS와 도착 시각을 사용했다. SLO는 이전 캠페인과 같다. TTFT는 5초 이하다. TPOT는 33 ms/token 이하다. 요청 내 양의 방출 간격 p95는 150 ms 이하다. E2E 마감은 5초와 최대 출력 토큰 수 × 33 ms의 합이다. 정상 완료가 필요하다. 미완료 요청은 분모에 남겼다.

TPOT는 확정되어 반환된 토큰을 기준으로 계산했다. 한 번에 방출한 여러 토큰과 서로 다른 방출 사이의 대기 시간을 구분했다. 지속 실행에서 제출 구간과 Drain을 별도로 집계했다.

DFlash 자연 종료, 3.60 req/s, N64에서 Native P/DV는 64/64건을 충족했다. Agg SD는 47/64건이었다. 기본 비동기 PV/D는 6/64건이었다. Verification 우선은 9/64건이었다. Prefill 우선과 균형 정책은 각각 3/64건이었다. Verification 우선의 단일 시작 개선만으로 고정 코호트나 강한 Native 기준선 대비 새 스케줄링의 이득을 인정하지 않는다. 기본 정책은 Native 혼합 배치를 재사용했다. 새 혼합 커널은 구현하지 않았다.

첫 Prefill 우선 구현은 Native KV 할당이 선호 단계를 수용하지 못하는 경우 같은 단계를 계속 재시도했다. 실행을 보류하고 큐와 토큰 카운터를 보존했다. 재시험에서는 실행 가능한 다른 단계로 돌아가는 경로를 추가했다. 균형 정책의 대기 시간도 서버 내부의 단조 시계로 계산하도록 수정했다. 이전 정책 실행은 수정한 정책의 결과로 합산하지 않았다.

DFlash 자연 종료의 Agg SD에서 관측 수락률 35% 미만은 56건이었다. 이 그룹의 확정 토큰당 Verify 라운드 중앙값은 0.362였다. 수락률 35% 이상 65% 미만은 8건이었고 중앙값은 0.119였다. 두 그룹은 입력 및 출력 길이도 달랐다. 이는 관측된 작업량 증폭이다. 미래 수락률을 배치 결정에 사용하지 않았고, 수락률이 배치 순위를 바꾼다는 인과 근거로 사용하지 않았다.

## 8. 선행 연구와 신규성

[MineDraft](https://proceedings.mlr.press/v306/tang26w.html)는 서로 다른 배치의 Draft와 Verify를 겹친다. 이 원리나 고정 두 코호트 자체를 신규성으로 주장하지 않는다. 이 실험의 추가 질문은 실제 Prefill이 같은 Target GPU를 사용할 때 제어 정책과 KV 지역성이 온라인 성능을 더 개선하는가이다. 이전 버전의 공식 MineDraft를 이 캠페인의 적격 온라인 기준선으로 사용하지 않았다.

[TriInfer](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf)는 이질적인 단계의 배치와 자원 할당을 다룬다. 단계 이름을 바꾸는 것만으로 새로운 기여를 주장하지 않는다. [vLLM Disaggregated Speculative Decoding RFC](https://github.com/vllm-project/vllm/issues/42109)도 독립 Draft 서버와 자원 분리를 제안한다. 이번 구현은 해당 RFC의 추가 추측 알고리즘을 사용하지 않았다.

## 9. 실패 경로와 범위

| 관측 | 처리 |
|---|---|
| Native 시작 코드가 이름 있는 인자로 Draft를 호출했다. 첫 래퍼의 인자명이 달라 시작에 실패했다. | Native 호출 계약을 보존했다. 최초 오류 로그를 남겼다. |
| Native 시작 워밍업은 실제 스케줄러를 거치지 않는다. 이 구간에 비동기 후보 자리표시자를 사용해 토큰 인덱스 오류가 발생했다. | 첫 실제 스케줄링까지 Native 동기 제안을 유지했다. |
| 초기 Prefill 우선 정책은 선호 단계를 Native가 실행할 수 없을 때 같은 단계를 계속 재시도했다. KV 사용률은 98.94%였다. 25건이 실행 중이고 35건이 대기하는 동안 생성 카운터가 1,343에서 멈췄다. | 해당 실행만 정상 종료 절차로 중단했다. 다음 단계에서 일반 스케줄링으로 되돌리는 경로를 추가했다. 수정 후 같은 부하에서 64/64건이 완료됐다. |
| K8 첫 계측의 Clean 변화는 7.612%였다. K12의 관찰자 변화는 5.035%였다. | 두 캡처를 진단으로 남겼다. K8은 독립 계측에서만 적격 판정을 받았다. |
| 별도 Draft CPU 스레드의 K8 실행은 처리 지연이 커졌다. | 실제 엔진 및 출력 검증 경로는 보존했다. 계측과 성능이 우수하다고 판정하지 않았다. |

상대적으로 긴 대기와 큰 KV 사용량이 동시에 나타나는 상태를 측정했다. 이를 각 커널 경쟁, 장치 유휴 원인, 또는 통신의 개별 인과 효과로 분리하지는 않았다. 측정하지 않은 GPU 구간을 Idle로 추정하지 않았다. 이 캠페인은 2GPU에 한정한다. 3GPU 및 4GPU Worker Allocation은 승격 조건을 충족한 뒤 수행하기로 등록했다.

## 10. 독립 평가의 범위

W1의 4K/256과 W2의 1K/512 평가 후보에는 각각 528개의 고유 원문이 있다. 이전 개발 및 평가 자료와 원문 교집합은 각각 0개다. 시작마다 첫 16건은 Warm-up에만 사용했다. N128 독립 시작 세 번은 같은 평가 문제를 사용했다. 요청 도착 Seed와 서버 시작을 분리했다. 따라서 384건을 서로 다른 문제로 세지 않는다.

W1과 W2 사이에는 공통 원문 365개가 있다. 두 길이 조건의 결과를 서로 완전히 독립인 데이터로 세지 않는다. DFlash 자연 종료 평가 후보는 수학과 대화 원문 288개다. 고정 길이 평가와 이전 자료에 공통 원문이 없다. 실제 실행은 그중 N64 코호트를 사용했다.

W1은 4.50 req/s로 고정했다. W2는 3.75, 4.75, 5.50 req/s의 개발 대조를 거쳐 5.50 req/s로 고정했다. 적어도 하나의 강한 기준선이 개발에서 SLO 90% 이상을 만족한 가장 높은 시험 부하다. 유한 N64 부하 적격성은 장기 용량과 구분한다.

기본 N512 계획에 빠진 Native PD AR을 같은 GPU, Manifest, QPS, Seed로 추가했다. 두 N512 결과를 보기 전에 설정을 별도 파일에 고정했다. 원래 선택 규칙과 새 PV/D 설정은 변경하지 않았다.

W1의 첫 시작 s1은 다른 스케줄러 소스 해시를 사용했다. 이 실행은 보존했다. 동일 소스 반복에서는 s1 대신 새 시작 s4를 사용한다. s4는 GPU, 문제, 부하, 모델, 설정을 유지하고 도착 Seed만 새로 등록했다. 정확한 해시와 원래 결과는 별도로 제공한다.

보존한 s1을 포함해 최종 비교 45개 Arm의 Warm-up은 720/720건이 완료됐다. W1의 일부 Native SD 기준선에서 제출 시작 후 Triton JIT 경고가 8회 기록됐다. 같은 코드의 세 반복과 N512에서 링 PV/D에는 이런 경고가 없었다. W2 최종 대조에서도 없었다. 경고가 있었던 기준선을 누락하지 않았다. 이 경고는 비교의 변동 요인이다.

## 11. 독립 반복 및 구현 대조

W1의 원래 시작 s1에서 링 PV/D는 128/128건을 완료했다. 모든 출력은 AR과 일치했다. SLO 충족은 링 PV/D 1/128건, Native PD AR 128/128건이었다. 이 시작은 다른 소스 해시를 사용했으므로 최종 반복 중앙값에서 제외했다.

W1의 동일 소스 시작 s2, s3, s4에서 링 PV/D는 각각 128/128건을 완료했다. 모두 AR과 일치했다. SLO 통과는 링 PV/D 0/384건, Native PD AR 384/384건, Native P/DV 358/384건이었다. 링 PV/D와 Native PD AR의 TTFT p95 중앙값은 각각 14.80초와 2.13초였다. TPOT p95 중앙값은 각각 41.11과 28.45 ms/token이었다. Native PD AR의 SLO goodput 중앙값은 3.67 req/s였다. 링 PV/D는 0 req/s였다.

W2, 5.50 req/s의 3회 독립 시작에서 링 PV/D는 40/384건의 SLO를 충족했다. Agg SD와 Native P/DV는 각각 384/384건이었다. 링 PV/D의 TTFT p95 중앙값은 2.48초, TPOT p95 중앙값은 28.06 ms/token이었다. Agg SD는 각각 0.254초와 19.13 ms/token이었다. 개별 p95 지표가 기준 안에 있는 것만으로 결합 SLO 충족을 보장하지 않는다.

W2 N128 세 시작에서 링 PV/D의 요청 내 방출 간격 조건을 위반한 요청은 343/384건이었다. TTFT 조건 위반은 1/384건, TPOT 조건 위반은 0/384건이었다. 여기서 긴 방출 간격은 낮은 TPOT와 함께 나타났다. 위반 항목은 서로 겹칠 수 있다.

저부하 W1에서는 지표별 순위가 달랐다. 1.35 req/s, N256의 스냅샷 PV/D는 Native P/DV보다 TTFT p95가 짧았다. 220.39 ms와 504.97 ms였다. 반면 TPOT p95는 각각 35.87과 17.46 ms/token이었다. SLO 통과는 스냅샷 PV/D 3/256건, Native P/DV와 Agg SD DP2 각각 256/256건이었다. TTFT 한 지표의 이득은 종합 서비스 우위가 아니다.

같은 K5와 1.35 req/s에서 GPU 4–5의 N64 대조를 수행했다. 고정 두 코호트는 SLO 4/64건, 동적 스냅샷은 5/64건, Native P/DV는 64/64건이었다. 모두 64/64건을 완료했다. 이 대조에서 동적 방식은 더 큰 물리적 겹침을 보였지만, SLO 차이는 한 건이었다.

다른 개발용 N64 대조는 GPU 0–1에서 실행했다. 1.35 req/s에서 직렬 대조는 23/64건, 동적 스냅샷은 8/64건, 복제 가중치 PV/D는 42/64건, PD/V는 64/64건을 통과했다. 2.60 req/s에서는 각각 4/64건, 4/64건, 9/64건, 36/64건이었다. 이 값은 개발 대조다. 서로 다른 GPU 쌍이나 최종 코호트의 결과를 한 순위로 합치지 않았다.

Independent Draft의 Decode Graph 실험에서 동적 PV/D의 TPOT p95는 K5 4.50 req/s, N64에서 40.81에서 35.90 ms/token으로 줄었다. SLO는 두 실행 모두 0/64건이었다. 같은 Graph 대조의 Native P/DV는 64/64건을 통과했다. 이 최적화는 최종 성능 확인의 조건을 교체하지 않았다.

K8 2.75 req/s, N64에서는 링 PV/D, 두 대의 Agg SD 및 Native P/DV가 모두 64/64건을 통과했다. 링 PV/D는 Native P/DV보다 TTFT p95가 짧았지만, 가장 짧은 TTFT는 Agg SD였다. 세 배치의 TPOT p95는 각각 23.38, 20.33, 20.67 ms/token이었다. 이 부하에서 SLO의 천장 효과가 있었다. 장기 또는 고부하 용량이 같다고 판단하지 않았다.

## 12. 지속 부하

같은 Offered QPS와 도착 시각에서 N512를 실측했다. W1의 도착 구간은 113.15초였다. 전부 정상 완료했다. 링 PV/D는 AR과 512/512건에서 출력이 일치했지만 SLO를 충족한 요청은 0건이었다. Native PD AR은 464/512건과 3.78 req/s였다. Native P/DV는 256/512건이었다. Agg AR은 296/512건, Agg SD는 15/512건이었다.

W1 링 PV/D의 TTFT p95는 59.50초였다. Native PD AR은 5.59초였다. TPOT p95는 각각 41.37과 28.61 ms/token이었다. Drain을 포함한 확정 토큰 처리량은 각각 735.79와 1,068.13 tokens/s였다. 도착 구간의 30–95%에서 미완료 요청은 각각 초당 1.77건과 0.34건씩 증가했다. 고부하에서 Native PD AR도 큐가 늘었다. 이 결과를 장기 안정 용량의 보장으로 사용하지 않는다.

W2의 도착 구간은 90.87초였다. 링 PV/D는 6/512건을 충족했다. Agg SD와 Native P/DV는 각각 512/512건이었다. 링 PV/D와 Agg SD의 TTFT p95는 각각 19.14초, 0.257초였다. TPOT p95는 각각 30.19와 20.08 ms/token이었다. 확정 토큰 처리량은 각각 2,199.41과 2,656.66 tokens/s였다. 미완료 요청 증가율은 각각 초당 1.45건과 0.25건이었다.

W2의 가장 높은 SLO goodput은 Agg SD의 5.19 req/s였다. 링 PV/D는 0.05 req/s였다. Agg AR은 512/512건과 5.03 req/s였다. Native PD AR은 153/512건과 1.21 req/s였다. 모든 배치는 512/512건을 완료했다. 모든 배치의 Greedy 출력도 AR 기준과 일치했다.

W2 N512의 링 PV/D에서 467/512건이 요청 내 방출 간격 조건을 위반했다. TTFT 조건은 270/512건, TPOT 조건은 7/512건이 위반했다. 따라서 평균 토큰 진행만으로 SLO 손실을 설명할 수 없다.

같은 작업에서 발생한 TTFT와 TPOT의 순위 차이만으로 최적 배치 교차라고 판단하지 않았다. 상대적으로 높은 Draft 수요에서도 새로운 PV/D의 SLO 및 처리량 이득이 나타나지 않았다.

## 13. 연구 판정

- **Runtime — PASS.** 단일 Target과 지속 KV로 연속 온라인 추론을 구현했다. Independent Draft에서 서로 다른 요청의 D/V가 실제 장치에서 겹쳤다. EAGLE3와 DFlash도 온라인 Greedy 출력 정합성을 확인했다. 이 두 방식의 물리적 D/V 겹침은 적격 프로파일로 확인하지 않았다.
- **Pipeline 성능 — `NO_GO_STRONG_BASELINE`.** 검증한 두 GPU, 모델, 부하에서는 겹침이 기준선 대비 더 높은 확정 토큰 처리량이나 SLO goodput으로 이어지지 않았다. 호스트 제출, 사전 상태 준비, P/V 스케줄링의 비용도 남는다. 이들 비용의 개별 기여율까지 확정하지는 않았다.
- **Native SD+PD — 워크로드 한정 이득.** DFlash K15의 자연 종료 대조에서 Native P/DV의 SLO goodput은 3.37 req/s였다. Agg SD는 2.49 req/s였다. Native P/DV는 TPOT p95가 더 짧았지만 TTFT p95는 더 길었다. 이는 새 비동기 PV/D의 이득이 아니다.
- **연구 전환 — 권고하지 않음.** 이번 단일 가중치 구현에서 Prefill-aware 정책의 독립적 이득을 입증하지 못했다. 일반적인 MineDraft 원리 이상의 성능 근거를 확보하지 못했다. 새로운 구현 전체에 대한 불가능성 증명은 아니다. 신규 32K 대조와 3–4GPU로 확대하지 않았다. 확률적 샘플링과 자동 Prefix Cache는 검증 범위 밖이다.

큰 추가 개발보다 현재 검증된 범위와 원자료를 보존한다. 후속 연구는 새 워크로드에서 SLO 부하를 맞춘 강한 Native 기준선과 비교할 근거가 먼저 있을 때만 검토한다. TTS-PDV Method IV는 보류 상태를 유지한다.

## 14. 산출물과 보류 상태

- [Advisor용 영문 요약](../sd_pdv_phase3/ADVISOR.md)과 [그림·인터랙티브 타임라인](../sd_pdv_phase3/FIGURES.md).
- [독립 반복·지속 부하 표](../sd_pdv_phase3/artifacts/online_tables.md), [온라인 CSV](../sd_pdv_phase3/artifacts/online.csv), [물리 계측 JSON](../sd_pdv_phase3/artifacts/physical.json), [구현 소스 일치 검사](../sd_pdv_phase3/artifacts/confirmatory_sources.json).
- [실패 및 미완료 기록](../sd_pdv_phase3/artifacts/failed_or_missing.json), [GPU 예약 원장](../sd_pdv_phase3/artifacts/reservations.csv), [원자료 경로와 SHA-256](../sd_pdv_phase3/artifacts/raw_index.json), [재현 절차](../sd_pdv_phase3/REPRODUCTION.md).

전체 원자료는 `/home/esjung/external/sd-pdv-phase3-20261210`에 보존했다. Git에는 런타임 코드, 실행 계약, 결과 표, 수치 집계, 그림과 실제 트레이스 일부를 올렸다. 전체 요청 원문과 전체 프로파일은 Git에 올리지 않았다.

GPU 예약 34건에 총 9.656 GPU-hours를 사용했다. 버너 시간은 제외했다. 시도한 Arm은 118개였다. 예약 단위와 실행 Arm, 요청 코호트의 수는 서로 다르다. 기본 결과 162개 코호트는 17,228건 중 17,227건을 완료했다. 미완료 1건은 의도적으로 취소한 정합성 시험이다. 물리 트레이스 9개 중 5개는 적격, 4개는 진단이다. [집계 정의와 분모](../sd_pdv_phase3/artifacts/campaign_counts.json)를 보존했다.

실험 예약을 모두 닫았다. 14:14:48 KST에 [버너 복원 검사](../sd_pdv_phase3/artifacts/burner_restoration.json)가 GPU 0–7의 승인된 프로세스와 새 토큰 진행을 확인했다. 버너는 실행 상태로 남겨 두었다.

TTS-PDV는 `/home/esjung/MLLM-EP-pdv-trace-guided`의 `a80c1bba119d32e4f0ae3b7da25a3c263fcb89bf`와 기존 변경사항을 보존했다. 재개 기록은 `/home/esjung/external/pdv-trace-guided-20261209/user_pause_20261210_summary.md`에 있다. 사용자가 재개를 지시하면 기존 예약의 만료 상태부터 확인한다. 중단한 세 그룹은 봉인한 설정과 같은 물리 GPU에서 새 시도 ID로 재실행한다. 기존 디스패처를 바로 재개하지 않는다.
