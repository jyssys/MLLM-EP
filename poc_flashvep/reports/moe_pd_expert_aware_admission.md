# Direction B. Causal Expert Admission

B1에서 각 요청의 실제 48개 층 Top-8을 관측했다. 16K 요청의 첫 Decode 입력에서 평균 Top-8 recall은 P의 마지막 prompt 행에서 42.16%, 전체 P 히스토그램에서 15.47%, P의 마지막 128개 행에서 15.44%였다. 이미 D에서 토큰을 낸 요청은 직전 step에 선택된 Expert 중 평균 39.09%를 다음 step에서도 선택했다. 2/4/8/16-step 간격의 값은 33.34/29.85/25.39/23.76%였다.

32개 source request를 16개씩 두 fold로 나눴다. 같은 source의 다른 occurrence를 opposite fold에 넣지 않았다. 평가에서 Prefill의 원래 Top-K count·IDF와 calibration의 순차 layer 선택을 사용하는 ELDR식 단일 D 대조를 구성했다. 원본 ELDR은 여러 Decode worker 간 배치를 관리한다. 실험의 단일 D 대조는 온라인 재현이 아닌 추정한 batch 구성에 해당한다. 각 fold의 마지막 prompt 행을 사용한 held-out pair rank 상관은 0.296·0.394였으며, calibration을 거친 전체 히스토그램 IDF 대조는 0.106·0.190이었다. 원래 ELDR의 논문 결과는 실제 배포에서 여러 worker 간 load balancing까지 포함한다. [ELDR §4](https://arxiv.org/html/2607.00466v3#S4)

현재 active 요청과 함께 새 요청 하나를 고르는 오프라인 대조도 수행했다. active 요청은 각자 직전 Decode 행을 사용한다. incoming 요청의 P signature로 8개 ready 후보의 예상 Expert union을 비교했다. 실제 다음 route는 채점에만 사용했다. 마지막 P 행의 효과는 FIFO 대비 평균 활성 Expert union 1.22–1.42% 감소(B2), 0.75–1.10% 감소(B4)였다. 정확한 미래 route를 사용한 비교의 감소는 각각 4.43–5.07%와 3.35–3.67%였다. 이는 실제로 8개가 동시에 ready인 것을 가정한 조건부 계산이다.

마지막 행의 Top-8 ID는 128개 Expert 기준 8비트로 압축할 때 요청당 384바이트다. 이는 표현 크기 계산이다. 현재 vLLM의 진단용 기본 exporter는 GPU에서 int32 라우팅 배열을 복사하고 KV slot용 CPU 배열을 유지한다. 16K×48×8 int32의 최대 배치 geometry는 약 25.2MB다. Production D admission을 위해 384바이트만 비동기로 꺼내는 별도 hot path와 실제 end-to-end metadata 비용은 NOT_RUN이다.

## 결정 시점 정보로만 미리 만든 배치의 실제 GPU 시간

held-out 각 절반에 동일한 8개 후보 상한과 오래된 요청 우선 규칙을 적용했다. 마지막 P 행, ELDR식 calibrated full signature, FIFO로 그룹을 정해 별도 재시작에서 동일한 32개 요청을 각 방법으로 세 번 실행했다. Native GPU forward는 실제 코드이며 모든 요청이 준비된 입력을 고정한 물리 비교다.

| 16K | 마지막 P 행 / ELDR식 / FIFO 전체 step p50 | 같은 세 방법의 첫 15 step p50 | 마지막 P 행 vs FIFO 반복별 차이 |
|---|---:|---:|---:|
| B2 | 6.1545 / 6.1609 / 6.1634ms | 6.2457 / 6.2684 / 6.2875ms | −0.155% ~ +0.052% |
| B4 | 8.0579 / 8.0558 / 8.0648ms | 8.0759 / 8.1325 / 8.1335ms | −0.402% ~ −0.149% |

반복별 B4 group 중앙값 평균은 ELDR식 대조보다 0.35–0.55% 빨랐다. 모든 group의 pooled p50에서는 거의 같았다. 실제 미래 routing으로 고른 그룹의 1.7–3.6% 전체 forward 개선에 비해, 비예지적 정보로 만든 그룹은 이 물리 대조에서도 차이가 1%에 미치지 않았다. 이를 기반으로 온라인 admission은 승격하지 않았다.

[Held-out replay, ELDR식 기준 및 미래 oracle](../moe_pd_expert_aware_idle_consolidation/results/causal_replay.json) · [Expert 정보 ablation](../moe_pd_expert_aware_idle_consolidation/results/figures/03-causal-expert-feature-ablation.png) · [Causal 정책 GPU 실측](../moe_pd_expert_aware_idle_consolidation/results/figures/12-causal-grouping-physical-gain.png)
