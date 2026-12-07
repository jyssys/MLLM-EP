# 현실적인 Verification 부하와 PDV 배치 검증

## Advisor 질문에 대한 답

1. **기존 다섯 수치는 재현됐다.** 같은 원본에서 9.568%, 5.667%, 97.205%, 92.700%, 16.005%를 확인했다. 앞의 두 수치는 8B 및 14B Scoring PRM이다. 다음 두 수치는 같은 Generator 순서의 ThinkPRM이다. 마지막 수치는 14B + Llemma Reward 34B다. 모두 평균 시간으로 계산한 노출 Host 비중이다. 물리 GPU 비중이 아니다.
2. **ThinkPRM의 높은 비용은 긴 생성 Critique가 주원인이었다.** 후보당 출력 중앙값은 1,607/1,545토큰이었다. 8B Pilot에서는 별도 Verdict 호출 27.174초와 Native V Sequence Queue 9.712초도 관측했다. 14B Pilot의 Native Queue는 1.816ms였지만 Critique만 84.762초였다. 같은 후보 24개를 재생했을 때 모델 카드 프롬프트가 출력 중앙값을 1,179에서 691토큰으로 줄였다. 별도 호출을 없앤 자연 판정은 23/24건만 유효했다. 기존 구현이 공식 계약과 달랐지만 높은 비용 전체를 구현 오류로 설명할 수 없다.
3. **Scoring PRM의 5–10%는 저부하 Host 관측에 한정된다.** 같은 모델 계열의 Beam 8에서 Host V는 10.67%였고, 물리 V는 33.22%였다. Scoring V의 후보당 입력이 길면 단독 Native 처리량은 폭 4에서 이미 평탄해졌다. 다른 배치에서는 Decode 대기가 커질수록 오히려 V의 노출 비중이 작아졌다.
4. **Host 기준으로 40–60%인 실험을 Motivation 사례로 관측했다.** 두 사례를 Fig. 3에 표시한다. 사전 품질 기준과 강한 대조를 모두 통과한 Balanced 후보는 확보하지 못했다.
5. **대표 후보는 Qwen3-8B + ThinkPRM-1.5B, MATH, BoN2, 0.38 req/s다.** 공개 API 종료와 강제 점수화를 구현한 Native 2GPU PD/V에서 Host V는 8,192토큰 상한에 56.87%, 2,048토큰 상한에 43.79%였다. 자연 종료의 별도 패널에서는 49.33%였다.
6. **8,192토큰 후보는 CoT와 Self-Consistency에 비열등했다.** 7B Scoring PRM 대비 정답은 한 개 적었다. Paired 정확도 차이는 −0.39%p [95% CI −3.13, +2.34]%p였다. 하한이 사전 기준 −3%p보다 낮았다. 이는 정확도 저하를 입증하지 않는다. Scoring PRM은 반대 방향 비열등성을 충족했다. 30초 검증은 각각 Scoring PRM 256/256건, ThinkPRM 231/256건이었다. 두 Final p95는 각각 10.914초와 30.921초였다. 이 조건에서는 ThinkPRM의 비용을 정당화할 품질 이득을 확인하지 못했다.
7. **Scoring PRM에서 물리 기준 Intermediate-low가 관측됐다.** 2GPU PD/V에서 Host V는 10.67%, 물리 V는 33.22%였다. 독립된 3GPU Full PDV의 25초 관측에서는 P 11.72%, D 56.05%, V 32.23%였다. 같은 구간에 도착한 41건의 Host V는 11.14%였다. 서로 다른 D 및 V GPU의 커널은 12.474/25.000초 동안 겹쳤다. 공개 API ThinkPRM Profile은 29/64건이 Timeout이었다. 그 생성형 후보의 물리 비중은 미측정이다.
8. **검증을 줄인 다음의 잔여 배치 이득은 조건에 따라 작았다.** 독립 4GPU Scoring N512에서 원래 간격의 Hybrid는 Agg보다 p95가 38.56% 짧았다. 간격 4에서는 2.85%였다. 정답 Goodput은 0.58% 높았다. 같은 간격 4의 두 배치는 품질 기준을 통과했다. 알고리즘 변경 자체는 Hybrid에서 품질을 보존했지만 Agg에서는 비열등성이 미입증이다. 생성형의 짧은 상한도 독립 256개에서 비열등성을 입증하지 못했다.
9. **배치를 연구할 근거와 새 선택기를 연구할 근거가 다르다.** 동일 상주 및 활성 엔진 대조의 p95와 TBT 차이, 장기 부하의 D–V Queue 차이는 배치에 영향을 주는 실제 근거다. 기존 TriInfer-style 적응 기준선도 조사한 Scoring Beam의 유력 배치를 선택했다. 같은 비용에서 이 기준선을 더 자주 이길 수 있다는 근거는 이번 Motivation의 결론이 아니다.
10. **기존 Method의 소스와 최종 문제 분할을 보존한 상태에서 재개했다.** 이미 예약한 실행은 완료했다. 미예약 Guard 17개만 취소했다. 보존한 12개 실행은 6.090 GPU-hours를 예약했다. 이 연구의 자료를 GitHub 원격에서 확인한 후 2026-12-07 20:56 KST에 원래 Method를 재개했다. 기존 계획 17개를 새 예약 ID로 등록했다. 최초 4개 작업이 예약을 얻었다. 두 Study의 기존 Forecast와 분할을 유지했다.

## 검증 경계

노출 Host 비율은 요청마다 의존 경로를 복원한 뒤 RPC 구간을 합집합으로 계산한다. 완료된 요청의 평균 시간에서 V가 차지하는 비율이다. 실패와 미검증 요청은 정확도 및 마감 분모에 남긴다. Native Sequence Queue는 별도 분모를 쓴다.

물리 비율은 같은 관측 구간에서 각 GPU의 커널 활성 구간을 합집합으로 계산한다. GPU별 활성 시간을 합해 분모를 만든다. 한 GPU에서 역할이 모호하면 물리 역할 비중을 공개하지 않는다. 측정 구간의 실제 GPU 실행 이외에 DMA-only 시간, CPU 대기 또는 미래 요청을 넣지 않는다.

Native vLLM 0.32.0+cu129 및 NIXL 1.4.1을 사용했다. 모든 Online 배치는 Native 모델을 사용했다. 같은 배치 비교에서 Prompt, Search, 샘플링, 작업 예산, 도착 추적 및 물리 GPU 집합을 유지했다. 다른 Search 정책의 비교는 계산량과 최종 품질 변화도 함께 보고한다.

기본 품질 기준은 고유 문제 단위의 Paired 95% CI 하한 −3%p다. 2GPU의 장기 배치 비교는 192개 고유 문제를 반복해 시작당 512건을 제출한다. 반복 요청이나 서버 재시작을 별개 품질 문제로 세지 않는다. 성능 CI에서는 독립 서버 시작을 비교 단위로 쓴다.

M1 Reasoning 계약의 검증 마감은 30초다. Interactive 계약은 TTFT 5초, TPOT 33ms, 양의 TBT 각각 34ms, Final 60초다. 내부 Decode 통과율 95%를 별도로 확인한다. 내부 Candidate Token을 사용자에게 송신한 Token으로 취급하지 않는다.

## 대표 실측

| Generator | Verifier | TTS Policy | Dataset | QPS | Accuracy | V Exposed Share | V Physical Demand Share | Best Placement | Online Gain | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| Qwen3-8B | Scoring PRM 7B | BoN2 | MATH, API 품질 대조 | 0.38 | 197/256 | 1.36% | NOT_MEASURED | 배치 최선 미측정 | 같은 품질 패널에서 ThinkPRM보다 p95 20.007초 짧음. 알고리즘과 모델 대조 | 적격 품질 기준선 |
| Qwen3-8B | ThinkPRM-1.5B | BoN2, 자연 4,096 | MATH, 독립 256 | 0.38 | 193/256 | 49.33% | NOT_MEASURED | 배치 최선 미측정 | 해당 없음. 222/256건이 30초 기준 통과 | HOLD_QUALITY_UNRESOLVED |
| Qwen3-8B | ThinkPRM-1.5B | BoN2, API 8,192 | MATH, 독립 256 | 0.38 | 196/256 | 56.87% | NOT_MEASURED | 배치 최선 미측정 | 231/256건이 30초 기준 통과 | HOLD_QUALITY_UNRESOLVED |
| Qwen3-8B | ThinkPRM-1.5B | BoN2, API 2,048 | MATH, 같은 API 256 | 0.38 | 191/256 | 43.79% | NOT_MEASURED | 배치 최선 미측정 | Native PD/V p95 −49.15%. 상한 변경 대조. 동일 품질 아님 | HOLD_QUALITY_UNRESOLVED |
| Qwen3-14B | Scoring PRM 7B | Beam8, 간격 1 | Omni-MATH 개발 | 0.65 | 16/64 | 4.74% | NOT_MEASURED | 배치 최선 미측정 | 해당 없음 | V-light, HOLD_QUALITY_UNRESOLVED |
| Qwen3-8B | Scoring PRM 7B | Beam8, 간격 1 | MATH 개발 | 1.65 | 85/128 | 10.67% | 33.22% | 2GPU PD/V에서 직접 계측 | 장치 계측. 자체 배치 Gain 아님 | Host V-light, 물리 Intermediate-low |
| Qwen3-8B | Scoring PRM 7B | Beam8, 간격 1 | MATH 개발 | 1.65 | 83/128 | 10.95% | 32.23%, 25초 창 | 3GPU Full PDV에서 직접 계측 | 물리 P/D/V 분리. 자체 배치 Gain 아님 | Host V-light, 물리 Intermediate-low |
| Qwen3-8B | Scoring PRM 7B | Beam8, 간격 1 | MATH, 독립 256 | 1.65 | 164/256 | 9.96% | NOT_MEASURED, 동일 정책은 위 두 행 | 2GPU PD/V의 품질 대조 | CoT보다 +5.86%p [+1.56, +10.16]. 256/256건 30초 검증 | CoT 대비 이득. 강한 Search 대비 HOLD_QUALITY_UNRESOLVED |
| Qwen3-8B | Scoring PRM 7B | Beam8, 간격 1 | MATH 개발 | 1.95 | 344/512 | 29.12% | NOT_MEASURED | 2GPU PD/V가 더 낮은 p95. PV/D가 더 많은 Decode 통과 | PV/D p95 −24.58% vs Agg. 정답 Goodput 소폭 감소 | 같은 조건의 배치 대조 |
| Qwen3-8B | Scoring PRM 7B | Beam8, 간격 1 | MATH 개발 | 2.65 | 85/128 | 20.50% | NOT_MEASURED | 3GPU 2PD/1V | p95 −30.01%, 30초 정답 Goodput +4.63% vs Agg. 한 시작 | HOLD_MORE_EVIDENCE |
| Qwen3-8B | Scoring PRM 7B | BoN4 | MATH, 192 고유 / 512 요청 | 2.50 | 403/512 | 2.55% | NOT_MEASURED | 2GPU Agg V Pool | PD/V의 p95 +5.86%, 정답 Goodput −1.28%. 한 시작 | 전용 V의 기회비용 반례 |
| Qwen3-8B | Scoring PRM 7B | Beam4, 간격 1 | MATH, 192 고유 / 시작당 512 요청 | 2.50 | PD/V 391/512, 403/512, 401/512 | PD/V 13.28–14.04% | NOT_MEASURED | 2GPU PD/V | p95 −42.68%, 30초 정답 Goodput +5.01% 중앙값 vs Pool. 세 시작 | GO_INTERFERENCE_MOTIVATION_ONLY |
| Qwen3-8B | Scoring PRM 7B | Beam4, 간격 4 | MATH, 독립 512 | 4.65 | 2PD/2V 382/512, Agg 380/512 | 2PD/2V 1.95%, Agg 2.93% | NOT_MEASURED | 4GPU 2PD/2V가 소폭 우세 | p95 −2.85%, 30초 정답 Goodput +0.58% vs Agg. 한 시작 | 15% 지연·10% Goodput 목표 미달 |

표의 상단은 알고리즘 및 품질 비교다. 하단은 같은 Search의 배치 또는 장치 대조다. “Best”는 측정한 배치 및 제시한 지표에 한정된다. Latency와 Decode SLO의 순위가 다른 경우 둘을 따로 기록했다.

세 시작의 Beam4는 같은 고유 문제 및 요청 일정을 사용했다. PD/V는 세 시작 모두 512/512건을 30초 내 검증했다. Agg V Pool은 460/512, 469/512, 463/512건이었다. 품질 차이는 −0.38%p [95% CI −1.56, +0.84]%p다. 사전 −3%p 비열등성을 충족했다. p95와 정답 Goodput의 평균 비율 CI는 각각 [0.568, 0.608] 및 [1.040, 1.059]다. 성능 CI의 단위는 세 독립 시작이다. 품질 CI의 단위는 192개 고유 문제다. 95% Interactive Decode는 넘지 못했다.

Agg Affinity 대비 p95 개선 중앙값은 40.73%, 30초 정답 Goodput은 +7.05%였다. Affinity 대비 정확도 차이는 +0.17%p [−1.19, +1.56]%p였다. 두 Aggregated 라우팅의 성능을 모두 기록했다. 이 대조의 Beam4 성능을 별도 Beam8의 물리 V 비중과 같은 Arm에서 측정한 것처럼 합치지 않는다.

## EPD 및 TriInfer와 같은 질문, 다른 관찰

| 비교 | 직접 측정한 것 | 한계 |
|---|---|---|
| Compute 및 메모리 | 자격 있는 Native 단독 Sample에서 G Prefill 폭 32의 SM/DRAM 활동은 59.21/23.66%, G Decode 폭 32는 50.97/43.82%다. Long Scoring V 폭 4는 27.63/14.82%다. | 실제 FLOP/byte 카운터가 아니다. 구조적 BF16 추정과 구분한다. 동일 GPU의 보완 실행은 입증하지 않았다. |
| 단계별 Batch | Typical Scoring V는 폭 1에서 31.4 후보/s, 폭 64에서 172.3 후보/s다. Long Scoring V는 폭 4–64에서 20.4–21.0 후보/s였다. Long V의 Wave p95는 197.5→3,103.4ms였다. | Closed-wave 측정이다. 제출 폭은 Native Scheduler의 실제 Batch 폭이 아니다. 지속 가능 Online 용량으로 쓰지 않는다. |
| 논리 및 물리 분리 | 같은 GPU에 독립 Native 엔진을 유지한 Affinity와 V Pool을 비교했다. 같은 모델 상주에서 활성 V만 옮기는 대조도 했다. | 서로 다른 두 모델을 하나의 Native Scheduler로 처리하는 Arm은 `NOT_RUN`이다. |
| 반복 의존성 | 고정 Replay의 Agg에서 일부 V 의존성을 풀었을 때 V 그룹 p95는 6.104→9.810초가 됐다. PD/V는 약 3.92초였다. | 생성 및 검증 작업을 일치시켰다. 두 의존 구조에서 배치 순위는 바뀌지 않았다. Live Search 개선이 아니다. |
| 검색에 의해 결정되는 부하 | 2GPU 장기 Beam에서 P/DV의 V 노출 비중은 3.72%였다. 같은 부하의 PV/D에서는 29.12%였다. P/DV의 Native D Queue는 5,046.037ms, PV/D는 18.975ms였다. | P/DV에서 D 대기가 다음 V 요청의 도착을 제한했다. 이 대조로 동일한 D Queue 규칙이 일반 Adaptive Profiling보다 낫다고 주장하지 않는다. |

[EPD v3](https://arxiv.org/html/2501.05460v3)는 Encoding을 분리해 실행 경합과 모델 상주 제약을 줄인다. [TriInfer §3, Fig. 2–5](https://proceedings.mlsys.org/paper_files/paper/2026/file/f068c65585985c25c17f221390774ec7-Paper-Conference.pdf#page=3)는 연산 비용, 배치 곡선, 단계 경합 및 최적 GPU 비율을 구분한다. TriInfer의 SLO-aware 용량과 Trace Replay는 이 문제의 강한 기존 기준선이다. 역할 이름만 E에서 V로 바꾸는 것은 새로운 Method가 아니다.

PDV에서 추가로 검증할 가설은 두 가지다. 반복 검증에서 후보 수가 같아도 문맥이 커질 수 있다. 앞 단계의 Queue 때문에 V 유입이 줄면 짧은 관측에서 V가 여유로운 것처럼 보일 수 있다. Argmax 배치와 비용을 개선하는지는 별도 Method 평가에서 판정한다. SPEX의 Reward Barrier 및 SpecScale의 검증 작업 감소와도 구분한다.

## Advisor에게 보여줄 순서

1. Fig. 3에서 56.87%와 43.79%를 보여준다. 이 값이 실제 Host 실행의 중간 부하임을 말한다. 같은 256개 문제의 최종 정답 수와 유효 검증 완료 건수를 옆에 놓는다.
2. Fig. 5에서 작은 Host 비중과 물리 GPU 수요를 나란히 보여준다. 한 G GPU와 한 V GPU의 합집합과, 세 분리 GPU의 25초 측정을 구분한다.
3. Fig. 6에서 V Queue만 보면 D 병목을 놓칠 수 있다는 대조를 보여준다. Fig. 11의 Batch 곡선을 사용해 같은 V 모델의 문맥별 실행 용량 차이를 설명한다.
4. Fig. 7 및 Fig. 13에서 같은 GPU 예산의 배치 효과와 동일 모델 상주 대조를 분리한다. 두 실험은 서로 다른 질문에 답한다.
5. Fig. 8에서 검증 정책을 바꾼 뒤 남는 이득을 확인한다. 품질 및 기한을 충족하지 못한 Arm은 지연이 짧아도 적격 결과가 아니다.

## 미측정 및 한계

- 실제 HBM byte와 하드웨어 FLOP 이벤트는 권한 문제로 미측정이다. 구조적 Arithmetic Intensity를 실측으로 제시하지 않는다.
- 서로 다른 모델을 한 Native Scheduler에 둔 Arm은 `NOT_RUN`이다. 독립 엔진을 같은 GPU에서 실행한 대조만 해석한다.
- 생성형 검증의 물리 수요와 near-saturation에서의 Scoring 물리 비중은 Observer Gate를 통과하지 못했다. 통합 Host 지연이나 서빙 처리량으로 그 수치를 대체하지 않는다.
- 과학 및 코딩으로의 확장은 이 Motivation 비교의 결론에 포함하지 않았다. 다른 도메인에서 수학 Verifier의 품질을 가정하지 않는다.
- 실제 검증한 배치 중의 순위만 보고한다. 이 결과는 전역 최적 또는 무한 시간의 지속 가능 처리 용량을 증명하지 않는다.

## 다음 연구에 연결하는 결정

PDV 배치를 연구할 근거는 남는다. 단일 저비용 V를 항상 전용 GPU에 둘 근거는 없다. 동일 정책의 Beam4에서는 GPU 분리가 유리했다. 같은 GPU 예산과 QPS의 BoN4에서는 Agg V Pool이 더 짧은 p95를 보였다. 이 두 결과를 하나의 공통 배치 규칙으로 합치지 않는다.

[이전 4GPU 연구](https://github.com/jyssys/MLLM-EP/blob/15bfdae3107d0dd90833f524647cf8cf77402bf7/poc_flashvep/reports/pdv_capacity_aware_placement_final_summary.md)의 2PD/2V는 Agg보다 p95를 37.9% 줄였다. 30초 정답 Verified Goodput은 2.7% 늘었다. 사전에 선택한 Hybrid 기준선도 같은 배치를 골랐다. 이번 고정 작업 Replay에서도 Feedback 변경은 Tail을 바꿨지만 배치 순위를 바꾸지 않았다. 두 결과는 Optimizer 신규성과 구분한다.

Method의 주 평가에는 기존 Scoring PRM 작업을 유지한다. Beam8 물리 측정은 중간 수요에 관한 대조로 사용한다. 40–60% Host ThinkPRM은 Advisor 사례 또는 별도 Stress Control이다. 강한 품질 기준을 통과한 주 배포 조건으로 표시하지 않는다.

같은 수요를 정확히 예측하는 것과 더 나은 GPU 배치를 선택하는 것은 다른 목표다. 다음에는 같은 GPU-seconds에서 일반 Adaptive Profiling 및 강한 TriInfer-style 대조를 평가한다. D, V 및 사용자 Queue를 따로 관측한다. V-only가 D 병목을 놓칠 수 있다는 반례를 개발 자료로 사용한다. 완성한 Motivation의 미래 실측은 Method의 독립 Final 선택 입력에 넣지 않는다.

## 독립 판정

| 관찰 또는 Gate | 판정 | 근거 |
|---|---|---|
| Host 재현 및 실제 물리 수요 | 측정 자격 확인 | 기존 다섯 Host 비중 재현. 다른 두 Native 계측에서 Scoring V 33.22% 및 32.23%. |
| 40–60% Host Verification | HOLD_QUALITY_UNRESOLVED | 실제 56.87%, 43.79%, 49.33% 관측. Advisor 사례에 포함. 강한 Scoring 대조와의 공동 품질 기준은 미달. |
| Scoring의 물리 Intermediate-low | GO_INTERMEDIATE_WORKLOAD_ONLY | 실제 정책에서 물리 32–33%. 같은 정책의 새 문제는 CoT보다 정확했다. 강한 Search 대비 비열등성 및 새 문제의 물리 비중은 미입증. |
| 동일 예산의 배치 영향 | GO_INTERFERENCE_MOTIVATION_ONLY | Beam4 세 시작의 p95와 품질 기준 통과. BoN4의 전용 V 기회비용은 한 시작 반례. 신규 Optimizer의 추가 이득은 아님. |
| 같은 GPU의 보완 실행 | HOLD_PHYSICAL_MEASUREMENT | 두 Agg 장치 비교는 전체 Observer Gate에 미달했다. 상주를 고정한 실행 위치 개입과 구분한다. |
| Feedback의 독립적인 배치 선택 이득 | HOLD_MORE_EVIDENCE | 고정 작업 대조에서 지연은 달랐다. 최선 배치 순위는 바뀌지 않았다. |
| 검증 간격 변경 뒤 추가 Reasoning 이득 | NO_GO_ONLINE_PLACEMENT_BENEFIT | 간격 4, 4GPU, 4.65 req/s, N512 한 시작에서 사전 p95 및 Goodput 목표에 미달했다. 내부 Decode에는 잔여 이득이 있었다. |
| 생성형 검증 최적화 뒤 배치 이득 | HOLD_QUALITY_UNRESOLVED | 짧은 상한의 품질을 보존하지 못했다. 생성형의 장치 부하도 자격을 얻지 못했다. |

Motivation Scope 57개가 모두 종료됐다. 실패한 실행과 GPU 예약 전에 취소한 실행을 포함한다. GPU 예약 비용은 27.356 GPU-hours다. 커널 활성 시간과 Burner 시간은 이 비용과 별개다. 장부에는 Native Online 추적 142개, 고정 품질 대조 41개 및 장치 계측 Receipt 8개가 있다. 서로 다른 추적이 모두 독립 통계 표본이라는 뜻은 아니다.

Method 복귀 원본은 외부 실행 루트의 `review/method_handoff_actual.json`이다. SHA-256은 `2acb0a620f2a90a59cd7dd04ecc6381b6d48dcd59add920dced583139bc556dc`다. 기존 Method Worktree는 `flashvep/pdv-uncertainty-aware-placement`다. Motivation의 첫 원격 자료 SHA는 `9ead16a34d6ebd20db9c16b8f2493da74aef8c1f`다.

## 원본과 분석

- [측정 재현 및 ThinkPRM 계약](pdv_verification_measurement_revalidation.md)
- [Verifier 및 Search 탐색](pdv_intermediate_workload_discovery.md)
- [Verifier 정확도 및 비용](pdv_verifier_quality_cost_analysis.md)
- [장치 실행과 Batch 특성](pdv_stage_computational_batching_characterization.md)
- [실제 Online 배치](pdv_intermediate_workload_online_placement.md)
- [알고리즘 × 배치 대조](pdv_algorithm_system_optimization_comparison.md)
- [Advisor용 Figure](pdv_intermediate_workload_advisor_figures.md)와 [영문 요약](pdv_intermediate_workload_advisor_summary_en.md)
- [영문 1페이지 PDF](../pdv_intermediate_workload_discovery/figures/pdv_intermediate_workload_advisor_1page.pdf)와 [실측 Interactive Viewer](../pdv_intermediate_workload_discovery/figures/pdv_intermediate_workload_interactive.html)
- [40–60% Host 사례 Figure](../pdv_intermediate_workload_discovery/figures/03_verification_continuum.pdf), [물리 수요 대조](../pdv_intermediate_workload_discovery/figures/05_physical_vs_exposed.pdf), [동일 예산의 Beam4와 BoN4](../pdv_intermediate_workload_discovery/figures/14_same_gpu_search_crossover.pdf)
- [실측 장부와 지문](../pdv_intermediate_workload_discovery/evidence_index.json), [Figure 및 Viewer 재현 명령](../pdv_intermediate_workload_discovery/figure_reproduction.json)
- [재현 명령](../pdv_intermediate_workload_discovery/README.md)과 [실패 장부](../pdv_intermediate_workload_discovery/failure_ledger.md)
