# 검증 간격과 실행 수요

## 2GPU 저부하 대조

다음 수치는 2GPU `(PD)(V)`의 Native Online Screening이다.
모든 행의 Offered QPS는 0.75다.
각 Arm은 같은 MATH-500 문제 32개를 사용했다.
세 모델 조합을 서로 같은 Search라고 해석하지 않는다.

| Pair | Beam Width | 검증 간격 | 검증 그룹 p50 / 답변 | 점수화 후보 p50 / 답변 | V 입력 Token p50 / 답변 | Final p95 (s) | 정답 / Offered |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 4 | 1 | 9 | 55 | 10,706 | 17.141 | 25/32 |
| M1 | 4 | 4 | 3 | 7 | 1,931.5 | 14.845 | 22/32 |
| M3 | 4 | 1 | 9 | 55 | 10,965.5 | 27.079 | 22/32 |
| M3 | 4 | 2 | 5 | 23 | 5,236 | 26.734 | 23/32 |
| M3 | 4 | 4 | 3 | 7 | 1,883.5 | 23.767 | 23/32 |
| M5 | 2 | 1 | 9 | 31 | 6,390.5 | 25.050 | 23/32 |
| M5 | 2 | 2 | 5 | 15 | 3,628 | 26.195 | 23/32 |
| M5 | 2 | 4 | 3 | 7 | 2,253 | 26.517 | 22/32 |

검증 간격은 HTTP 호출 수뿐 아니라 Candidate Scoring과 V 입력량을 바꿨다.
검증량이 감소해도 최종 p95가 항상 감소하지 않았다.
M5에서 간격 1을 4로 바꾸자 V 입력량 중앙값은 6,390.5에서 2,253 Token으로 감소했다.
최종 p95는 25.050초에서 26.517초로 늘었다.

간격이 달라지면 검증 전 후보의 연장 횟수와 다음 Branch 선택이 달라진다.
따라서 이 표는 서로 다른 Search Policy에 대한 관측이다.
품질 또는 총계산량을 고정한 Architecture 개선으로 해석하지 않는다.
M1의 정확도 차이는 특히 간격을 늘려 얻은 지연 감소를 품질 보존 가속으로 해석할 수 없음을 보여준다.

## 계측 구분

Verifier Group은 Controller가 하나의 검증으로 다루는 단위다.
Candidate Scoring은 그 그룹에 포함된 후보 수다.
ThinkPRM은 Critique와 후속 Yes/No 판정을 요청한다.
따라서 Group, HTTP 요청, 점수화 후보 및 Critique Token을 별도로 센다.
Token 수와 RPC 시간은 물리 GPU Service Demand가 아니다.

원자료는 `m1_dense_calibration/pd_v`, `m3_screen_pair/pd_v`, `m5_characterization/pd_v`에 있다.
## 동일 부하의 Width 변화

M1, 2GPU PD/V, QPS 0.75에서 같은 MATH-500 문제 32개를 사용했다.
각 행이 32/32건을 완료했다.
표의 그룹 수, Candidate Scorings 및 Token 수는 답변당 중앙값이다.
검증 간격은 Beam에서 1이다.
Best-of-N은 마지막에 검증한다.

| Search | V 그룹 | V Candidate Scorings | V 입력 Token | G 생성 Token | Final p95 (s) | 정답 |
|---|---:|---:|---:|---:|---:|---:|
| CoT | 0 | 0 | 0 | 694.5 | 10.915 | 20/32 |
| Best-of-2 | 1 | 2 | 1,529.0 | 1,318.5 | 11.670 | 22/32 |
| Best-of-4 | 1 | 4 | 2,942.5 | 2,579.5 | 12.450 | 20/32 |
| Best-of-8 | 1 | 8 | 5,545.0 | 4,833.0 | 14.987 | 23/32 |
| Beam 2 | 9 | 31 | 6,094.0 | 1,241.0 | 15.391 | 19/32 |
| Beam 4 | 9 | 55 | 11,193.0 | 1,827.0 | 17.310 | 17/32 |
| Beam 8 | 9 | 95 | 19,844.5 | 2,929.0 | 18.990 | 17/32 |

Beam 2에서 Beam 8로 바뀔 때 V 그룹 중앙값은 9로 같았다.
후보 점수화와 V 입력 Token은 세 배 이상 늘었다.
HTTP 또는 V 그룹 수만으로 실제 검증 작업량을 분류할 수 없다.
이 Token 수를 물리 GPU Service Demand로 사용하지 않는다.
이 표는 검색 정책의 차이를 보여준다.
같은 Search의 GPU 배치 효과나 정확도 개선은 입증하지 않는다.
원자료는 `m1_secondary/pd_v/*_width.json.gz`와 `cot_width_control.json.gz`다.
## M3의 같은 QPS Beam Width 대조

Qwen3-14B와 7B PRM의 2GPU 배치를 비교했다.
QPS 2.5와 매 Step 검증을 고정했다.
같은 64문제와 도착 Seed를 사용했다.
모든 Arm이 64/64건을 완료했다.
측정 중 JIT 경고는 없었다.

| 배치 | Width 2 Final p95 (s) | Width 4 Final p95 (s) | Width 2 검증 완료 ≤30 s | Width 4 검증 완료 ≤30 s |
|---|---:|---:|---:|---:|
| Agg DP2 | 33.063 | 43.668 | 55/64 | 48/64 |
| PD/V | 29.843 | 38.212 | 61/64 | 51/64 |
| P/DV | 42.047 | 61.470 | 50/64 | 10/64 |
| PV/D | 30.116 | 40.570 | 60/64 | 50/64 |

Agg의 후보 점수화는 Width 2에서 1,984회다.
Width 4에서는 3,520회다.
Width 변경은 생성 작업도 바꾼다.
이 대조에서 Width를 줄여도 최저 Final p95의 배치는 PD/V였다.
모든 Verification Intensity 변경이 순위를 바꾸지는 않는다.
30초는 고정 Deadline 민감도다.
N64의 Screening을 지속 가능한 용량이나 128건 비교에 합치지 않는다.
원자료는 `m3_beam_width_two_gpu_control`이다.
