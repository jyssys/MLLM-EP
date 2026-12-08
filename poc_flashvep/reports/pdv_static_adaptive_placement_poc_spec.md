# PDV Method III: 사전 배치 선택과 Worker 수 조정

## 범위

서비스 시작 전에 Native vLLM의 배치와 Worker 수를 정한다.
최종 서비스 중에는 두 값을 바꾸지 않는다.
새 Predictor, Scouting, Scheduler, KV 알고리즘 및 동적 전환을 구현하지 않는다.
등록한 2GPU 및 3GPU 배치만 평가한다.
다른 배치까지 최적이라고 주장하지 않는다.

## 비교 대상

| GPU 예산 | 배치 |
|---:|---|
| 2 | Agg DP2, PD/V, PV/D |
| 3 | Agg DP3, 2PD/1V, 1PD/2V, 2PV/1D, 1PV/2D, P/D/V |

Family의 기본 비율 대조는 2PD/1V와 1PV/2D다.
배치 선택과 비율 선택의 상호작용을 막기 위해 같은 Family의 두 비율을 모두 시험한다.
Agg와 Full은 비율 선택을 하지 않는다.
Agg의 Affinity와 기존 Native V Pool을 개발에서 비교한다.
Final 전에 선택한 합리적인 Routing을 기록한다.
비율 비교에서는 같은 설정의 Native Worker를 쓴다. GPU 수는 같고 복제 수는 다를 수 있다.

주 모델은 Qwen3-8B 또는 14B와 PRM-7B다.
Qwen3-8B와 ThinkPRM-14B 또는 1.5B를 별도 일반화 조건으로 시험한다.
새 M5는 `m5think15`다. 이전 Method의 Llemma M5와 다르다.
BF16 및 Non-thinking을 쓴다.
Beam 2/4/8 및 검증 간격 1/2/4를 비교한다.
같은 셀은 Fanout 2, Round 상한 8, 생성 상한 1,536 및 Step 상한 512를 유지한다.
Generative V의 Critique 상한과 정상 종료 조건은 비교 안에서 바꾸지 않는다.

## 데이터와 도착선

Warm, Profile, 개발, Final, 별도 확인의 문제 지문을 분리한다.
기존 여섯 자료 경로와 새 원본의 지문을 대조한다.
MATH-lighteval 공식 Test에는 제외 뒤 새 문제 21개만 남았다.
MATH 셀은 같은 Revision의 공개 Train에서 새 문제를 뽑는다.
이 분할은 배치 선택기에는 Held-out이다. 모델 훈련 데이터의 독립성을 뜻하지 않는다.
Omni-MATH는 난도 4 이상 정수 정답으로 범위를 고정한다.
AIME는 2024년 이전의 정수 정답을 사용한다.
[MATH 원본](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval/tree/0530c78699ea5e8eb5530600900e1f328b48acad/data) · [Omni-MATH 원본](https://huggingface.co/datasets/KbsdJames/Omni-MATH/tree/40ba231d8f16e29ecd40e6407e2c8640145a8f62) · [AIME 원본](https://huggingface.co/datasets/gneubig/aime-1983-2024/blob/8d5c803ed4bc31a551565a90d235d7e214bae43e/AIME_Dataset_1983_2024.csv).

Core의 첫 QPS는 개발 화면을 위한 값이다.
M1 2GPU는 1.00, 2.50, 3.05 req/s다. M1 3GPU는 1.45, 2.50, 3.75 req/s다.
M3 2GPU는 0.60, 1.00, 1.25 req/s다. M3 3GPU는 0.65, 1.10, 1.65 req/s다.
높은 Beam과 다른 검증 간격을 같은 QPS에서도 비교한다.
같은 실험은 동일한 Open-loop 상수 도착선, 문제, Sampling 및 물리 GPU 집합을 사용한다.
새 Final의 QPS, Search 및 선택기는 첫 Final 시작 전에 고정한다.
반복 요청과 서버 시작을 새 고유 문제로 세지 않는다.

## 선택기

1. 모든 후보를 Native로 시작한다. 공통 Sampler 시작 호출과 별도 대표 Warm을 실행한다.
2. 같은 서버에서 N32/64/128/256/512 경계의 미완료 요청과 RPC를 읽는다.
3. 아직 마감이 지나지 않은 요청을 성공으로 세지 않는다.
4. 적격 및 실패를 구분하기 어려우면 관측을 연장한다. 중지 때 제출한 요청은 Drain한다.
5. 정상 후보는 같은 첫 128건으로 비교한다. 실행을 이어간 후보는 뒤에 도착한 요청과 자원을 공유할 수 있다.
6. 적격 후보 안에서 R 또는 I 목적을 적용한다. 둘 다 부적격이면 해당 목적의 선택을 보류한다.
7. 선택과 Calibration 영수증을 고정한다. 독립 Final은 등록한 모든 기준선을 다시 실행한다.

적응형 규칙은 일반 사용자 대기와 P/D/V RPC 증가를 함께 본다.
한 시점의 작은 V Queue로 충분한 수용량을 추정하지 않는다.
새 Hidden Demand 또는 Burst 모델을 사용하지 않는다.
동작을 결정하는 Wilson 구간은 유한 관측의 휴리스틱이다.
통계적 Coverage로 해석하지 않는다.
길게 관측한 비용을 별도로 측정하면 같은 모델, 분할, Search, QPS 및 물리 집합을 유지한다.
실제 결정에 사용한 추가 관측 비용도 청구한다.

## 지표와 적격 판정

R은 마감 내 유효 검증과 Final p95를 사용한다.
기존 사전 마감은 M1 30초, M3 60초다.
느린 Generative V의 개발 마감은 ThinkPRM-14B 180초, 1.5B 120초다.
새 Final의 주 마감은 그 시작 전에 고정한다.
R은 90% 마감 검증을 요구한다.
마감 Goodput의 공통 분모는 마지막 제출까지의 시간과 마감 시간의 합이다.
Drain을 포함한 Goodput도 별도로 낸다.
R에서 같은 Goodput은 Final p95로 비교한다.

I는 Offered 분모의 유효 검증 요청에서 TTFT ≤5초, TPOT ≤33ms, 모든 양의 TBT ≤34ms 및 Final ≤60초다.
공동 통과율 95%를 적격 기준으로 쓴다.
같은 공동 통과율의 후보는 TBT p99, TPOT p95, TTFT p95 순으로 비교한다.
내부 Decode만의 통과율과 공동 I 통과율을 나눈다.
내부 Candidate의 TTFT, TPOT 및 TBT를 사용자 Streaming으로 표시하지 않는다.
선택에서 I 적격이 없더라도 실측 지표별 최선을 적는다.

TTFT는 완료 요청에서 최초 내부 Candidate의 첫 Token까지의 시간이다.
TPOT는 완료 요청의 두 Token 이상인 Candidate별 평균이다.
TBT는 같은 Candidate의 양의 전달 간격을 모은 값이다.
Generator 처리량에는 폐기 후보가 포함된다.
Native D/PD의 생성 Counter가 있으면 별도로 보고한다.
P의 전송 준비 Token 및 Generative V의 Critique는 Generator 출력에 더하지 않는다.
최초 Chat Template 입력 길이와 최종 선택 경로의 Token 수를 나눈다.
검증 입력 길이는 V의 별도 Tokenizer를 사용한다.

Calibration은 Agg와 같은 문제 접두부의 원시 정확도 차이 −3%p를 보류선으로 쓴다.
이는 품질 비열등성의 증거가 아니다.
Final에서 동일 문제로 paired −3%p 비열등성을 평가한다.
고유 문제 단위 품질 CI와 독립 서버 시작 단위의 성능 CI를 나눈다.
Warm, JIT, 검증 및 통신 실패와 실제 Search 작업량을 보존한다.
단순 유한 코호트 통과와 관측 지속 부하 통과를 구분한다.

## 경계와 산출물

최대 20시간이며 H100 0–7만 사용한다.
독립 GPU 그룹은 병렬로 실행할 수 있다.
최종 비교에서 한 실험은 H100 두 대 또는 세 대만 사용한다.
각 후보에서 같은 물리 집합 및 CPU 제한을 유지한다.
대용량 로그와 Trace는 외부 실험 루트에 보존한다.
보고서, 원본 CSV, Source 지문, 선정 및 예약 영수증은 별도 브랜치에 푸시한다.
그림, PDF 및 Viewer를 새로 만들지 않는다.

이전 [Motivation](https://app.notion.com/p/42f0ee8277e481188d31c77142e8e37a), [Method I](https://app.notion.com/p/42f0ee8277e4815ba8ceee7959648e37) 및 [Method II](https://app.notion.com/p/4300ee8277e481959b13cf45e82e101e)는 개발 자료다.
이전 [2GPU](https://github.com/jyssys/MLLM-EP/blob/9e2a0c8edb7564452d462821ed8b8fa9620dcf36/poc_flashvep/reports/pdv_two_gpu_asis_tobe_summary.md) 및 [3GPU](https://github.com/jyssys/MLLM-EP/blob/9e2a0c8edb7564452d462821ed8b8fa9620dcf36/poc_flashvep/reports/pdv_three_gpu_asis_tobe_summary.md)의 우선을 새 배치의 사전 결론으로 사용하지 않는다.
같은 선정의 이득과 측정한 고정 배치 자체의 이득을 분리한다.
이번 비교는 기존 Placement Optimizer보다 우수하다는 주장에 쓰지 않는다.
