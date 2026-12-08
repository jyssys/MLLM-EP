# Method II 그림과 Viewer

같은 이름의 CSV, PNG 및 벡터 PDF는 같은 표본을 사용한다.
CSV의 근거 유형 또는 Source SHA-256으로 결과를 추적할 수 있다.
공통 분모를 사용한 마감 Goodput과 Drain을 포함한 Goodput을 구분한다.
물리 GPU 예약 시간은 Kernel Active Time이 아니다.

| 번호 | 근거 |
|---|---|
| 01–05 | 이전 Archive와 새 수요 개발·보정 실험 |
| 06 | 실제 Native Profile과 유료 Scout의 GPU 예약 |
| 07–08 | 잠근 최종 실행을 사용한 Regret 및 첫 배치 비교 |
| 09 | 같은 Native 개발 실행의 제출 연장과 Queue |
| 10 | 이전 Archive에서 미래 정보를 사용한 Oracle |
| 11–12 | 잠근 Native 배치 및 실제 Profile 예약 비용 |
| 13 | 이전 Archive를 시점별로 투영한 Hidden Demand 분류 |
| 14 | 개념도. 수치 및 실측 결과가 아니다 |
| 15 | Native Sequence 한도만 바꾼 개발 대조 |
| 16 | 같은 상한의 Hidden Profile과 새 배치 확인 |
| 17 | Beam 및 혼합 부하의 잠근 Native 시작에서 기록한 제출 시점. GPU 사용량이 아니다 |
| 18–19 | 2/3/4/6/8GPU의 잠근 비교와 등록한 수요 예측 오차 |

[Viewer](pdv_adaptive_placement_interactive.html)는 외부 서비스 없이 로컬 브라우저에서 연다.
Viewer에서 모델, Search, 도착 부하 및 GPU 예산을 등록 Study로 선택한다.
후보, 유료 Scout, 실제 Profile 비용과 결정 이유를 함께 볼 수 있다.
모델의 예상값, Native 배치 결과 및 Offline 반례의 근거를 구분한다.
예상값을 실측하지 않은 후보의 성능으로 보간하지 않는다.
Hidden Demand의 확인 문제는 다른 Final의 Regret 집계와 분리한다.

`base_figure_reproduction.json`의 Viewer 지문은 Hidden Demand를 추가하기 전 중간 파일의 지문이다.
최종 Viewer의 지문은 `pdv_adaptive_placement_interactive.sources.json`에 있다.
원본 Trace와 예약 영수증은 [증거 묶음](../artifacts/README.md)에 정리했다.
