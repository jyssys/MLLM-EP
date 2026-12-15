# SD-PDV — Actor vs. Packed PV/D Measurement Audit

**판정: `CONFIRMED_RUNTIME_BOUNDARY_DIFFERENCE`.** 두 원본 Expanded 정의는 완전히 같지 않다. 그러나 같은 규칙을 적용해도 Actor의 반복 경계는 Packed Graph보다 길었다. 공통 Expanded는 **23.23배**, 동일 배치 서명의 1,113라운드에서는 공통 연산을 빼기 전의 커널 간 공백도 **5.37배**였다. 23.23배를 순수 통신 지연이나 Online Serving 속도 차이로 해석하지 않는다.

## 비교 조건과 결과

Qwen3-8B, DFlash K15, 1,024 입력·1,024 고정 출력 token, 1.25 req/s다. 세 실행의 prompt bank checksum이 일치했다. 기존 관문을 통과한 요청 집합을 그대로 사용했다. Native P/DV의 발표값은 Phase VIII **69.631 ms**, Unified **69.087 ms**였다. 아래 공통 규칙의 재계산은 PV/D 세 경로에 적용했다.

| Metric | Naive Actor PV/D | Actor PV/D + Peer Copy | Optimized Packed Graph PV/D |
|---|---:|---:|---:|
| Original Expanded (ms/request) | 502.839 | 543.337 | 22.999 |
| Common-rule recurrent (ms/request) | 491.894 | 532.002 | 20.915 |
| Common-rule Expanded, 공유 계측 범위 (ms/request) | 494.322 | 534.536 | 21.283 |
| V→D, common-rule (ms/request) | 294.156 | 319.095 | 14.776 |
| D→V, common-rule (ms/request) | 197.738 | 212.907 | 6.139 |
| Boundary per observed round (ms) | 3.837 | 4.064 | 0.159 |
| Pure Verify cycles in each cohort | 5,769 | 4,320 | 4,993 |
| Strictly matched rounds across all three arms | 1,113 | 1,113 | 1,113 |
| Coverage: observed / eligible scheduler pairs | 5,769/6,117 (94.31%) | 4,320/4,583 (94.26%) | 4,993/5,228 (95.50%) |
| Complete requests used / offered | 45/128 | 33/96 | 38/40 |

각 요청의 경계를 합한 후 평균을 냈다. 원본 세 Expanded 값도 각각의 원래 계산기로 원자료부터 재현했다. 라운드당 비용은 관측한 총 경계 시간을 관측 라운드 수로 나눈 값이다. 서로 다른 Phase를 합쳐 같은 도착 순번의 paired run으로 해석하지 않는다.

Actor와 Actor + Peer Copy는 GPU 0–1이었다. Packed의 표는 GPU 4–5다. Packed를 GPU 0–1에서 실행한 별도 적격 캡처도 27건에서 21.791 ms였다. Actor + Peer Copy의 context cap은 34,816이었다. 나머지 두 경로는 18,432였다. Peer Copy의 arrival seed도 달랐다. 따라서 543.337 ms는 같은 workload의 근거지만, 복사 방식만 바꾼 대조군은 아니다.

## 계측 정의와 누락 확인

- **경계의 시작과 끝:** Phase VIII의 position-chain은 실제 Verify 커널의 마지막 종료, Draft 커널의 첫 시작과 마지막 종료, 다음 Verify 커널의 첫 시작을 연결한다. 양쪽 Verify가 순수 Verify여야 한다. Scheduler 위치의 진행은 1–16 token이어야 한다. 중간 Draft가 정확히 하나여야 한다. Unified의 원래 계산은 mixed batch도 연결한다. Packed replay는 Target과 Draft의 CUDA 기록을 장치 소유자에 맞게 구분했다.
- **공통 연산과 Expanded:** 같은 Phase VIII `COMMON` GPU 구간을 세 경로의 반복 경계에서 뺐다. 공유 범위의 Expanded에는 계측 가능한 초기 prefill→Draft 물리 구간만 추가했다. 세 경로 모두에서 초기 구간을 연결했다. 원래 Phase VIII는 초기 actor 호출과 외부 원격 작업의 관측 구간도 더한다. 원래 Unified는 추가로 표시한 pack·lookup·peer-copy 구간을 포함한다. 이처럼 공통으로 기록하지 않은 외부 구간은 공유 범위에서 제외했다. 원본 Expanded 두 값을 동일한 범위로 부르지 않는다.
- **중복과 단위:** 각 요청에서 구간 합집합으로 계산했다. V→D와 D→V의 합이 반복 경계와 같은지 모든 재계산 요청에서 검사했다. Phase VIII 두 경로의 반복 값과 Packed의 저장된 pure-repeat 값이 재계산과 일치했다. 정수 ns를 ms로 한 번만 변환했다. 기존 502.839 ms가 중복 집계나 단위 오류로 커졌다는 증거는 없었다.
- **시계:** 두 수집기 모두 host monotonic 기준에 장치 timestamps를 맞췄다. Actor는 프로세스별 두 기준점을 사용했다. 기존 두 Actor의 기울기는 0.999999881–1.000000025였다. Packed의 Nsight 기준점 최대 잔차는 약 62 µs였다. Actor와 Packed 모두 검사한 capture의 손실 상태는 0이었다. 한 장치 시계의 일정한 오프셋은 V→D와 D→V의 합에서 상쇄된다. 두 기준점 사이의 Actor 시계 오차는 별도로 한정할 수 없다.
- **누락:** Packed 38건에서 관측한 proposal frame은 5,304개였다. 요청의 마지막 frame을 각각 제외하면 5,266개다. 원래의 GPU-edge 연결은 이 5,266개를 모두 찾았다. 엄격한 공통 규칙은 혼합 batch나 위치 연결이 성립하지 않은 경우를 포함하지 않는다. Packed에서 이 규칙으로 인정한 수는 4,993/5,228이다. 경계가 통째로 빠져 22.999 ms가 작아졌다는 증거는 없다. 기록하지 않은 작업이나 끝점은 0으로 간주하지 않는다.

## 같은 라운드의 GPU 검증

프롬프트 hash, 전체 출력 토큰열, K, 입력·출력 길이, Verify 위치와 진행, 그리고 Verify–Draft–Verify의 관측 batch 크기와 token 수 서명을 일치시켰다. 25개 prompt hash에서 세 경로 공통 1,113라운드를 찾았다. 같은 키에 반복 요청이 있으면 발생 순서로 한 번씩 연결했다. 이 조건은 CUDA Graph 내부의 padding·메모리 배치까지 같음을 보장하지 않는다. 아래는 이 부분집합에만 해당한다.

| 평균 ms/round | Naive Actor PV/D | Actor PV/D + Peer Copy | Optimized Packed Graph PV/D |
|---|---:|---:|---:|
| Raw V→D kernel gap | 2.965 | 3.117 | 0.789 |
| Raw D→V kernel gap | 1.513 | 1.643 | 0.046 |
| Raw kernel gap 합계 | **4.478** | **4.760** | **0.834** |
| 공통 GPU 연산 제거 후 | **3.816** | **4.113** | **0.159** |

제거한 공통 GPU 시간은 각각 0.662, 0.646, 0.675 ms다. 공통 연산을 빼기 전에도 Actor와 Packed의 절대 차이는 약 3.64 ms/round였다. 비슷한 양의 공통 연산을 빼면 Packed의 분모가 작아진다. 그래서 raw gap의 5.37배가 non-compute gap의 24.00배가 된다. 두 비율 모두 실제 커널 이벤트에서 계산했다. 어느 비율도 순수 DMA 속도 차이는 아니다.

[실측 타임라인 PDF](../sd_pdv_actor_vs_packed_audit/matched_gpu_timeline.pdf) · [PNG](../sd_pdv_actor_vs_packed_audit/matched_gpu_timeline.png). 그림은 latency로 선별하지 않은 공통 라운드를 사용했다. 세 경로의 Verify 종료를 0에 맞췄다. Actor의 미확인 device copy는 표시하지 않았다.

## 런타임 차이와 명명

**`Naive Actor PV/D`를 기준선 이름으로 사용해도 된다.** 여기서 `Naive`는 매 라운드 별도 Draft 프로세스에 RPC를 쓰는 구현을 가리킨다. 기존 Actor에도 packed 제어 데이터, mapped-host 경로와 Draft CUDA Graph가 있었다. 이를 eager 또는 무최적화 PV/D라고 부르면 부정확하다.

기본 Actor는 feature를 준비하고 호스트 소켓으로 요청과 응답을 전달한다. Peer Copy 변형은 feature와 제어 데이터를 CUDA IPC 버퍼로 전달한다. 그러나 Target의 staging 완료를 기다리는 CUDA event 호출과 Actor 소켓 요청·응답을 유지한다. Packed Graph는 한 runner가 두 GPU를 제어한다. 재사용하는 GPU 버퍼로 feature와 제어 데이터를 묶어 직접 복사하고, proposal도 GPU 간에 직접 반환한다. 별도 Actor RPC는 없다. [Actor 요청 경로](../sd_pdv_phase4/shared_draft.py#L188) · [Actor peer 경로](../sd_pdv_phase5/peer_control.py#L117) · [Packed peer buffer](../sd_pdv_phase2/placement.py#L42)

Peer Copy에서도 커널 간 공백이 크게 남았다. 복사 경로를 바꿔도 유지된 Actor 실행 경계와 일치하는 관측이다. 그러나 context cap, 실행 시점, GPU 계측 방식도 달랐다. 관측한 차이를 전부 소켓, 동기화 또는 Actor 큐의 인과 효과로 배정할 수 없다. 이를 분리하려면 같은 GPU·context cap·도착 trace·수집기로 구현만 바꾼 교차 실험이 필요하다.

**Motivation 결론:** 반복 D/V 경계는 낮은 payload에서도 일회성 KV handoff보다 훨씬 커질 수 있다. 이 주장은 유지한다. `PV/D는 구조상 항상 더 길다`, `반복 전송 횟수만으로 차이가 정해진다`, `502.839 ms는 순수 통신이다`는 주장은 유지하지 않는다. Optimized Packed PV/D를 가장 강한 비교군으로 남긴다.

## 재현

[Phase VIII 정의](../sd_pdv_phase8/cost_definition.md) (`d6052a519e`) · [Unified 정의](../sd_pdv_unified_motivation/cost_definition.md) (`a2fdf6b7fa`) · [CPU 재계산 코드](../sd_pdv_actor_vs_packed_audit/replay.py) · [수치 및 관문 receipt](../sd_pdv_actor_vs_packed_audit/replay.json)

`python -B -m poc_flashvep.sd_pdv_actor_vs_packed_audit.replay`에 `--phase8`, `--unified`, `--selection`, `--out` 경로를 전달한다. Unified 원자료는 `sd-pdv-unified-motivation-20261215-raw.tar.zst`의 풀린 복사본을 사용했다. Packed `gpu4.csv`의 SHA-256은 압축본 내부의 같은 파일과 일치했다: `674e7841c8c0a7d98e7fae6b51f8cf7032661f9154e3dc3c1af4eeb6ffaab984`. 기존 GPU 작업, burner, TTS-PDV 및 기존 checkout을 변경하지 않았다.
