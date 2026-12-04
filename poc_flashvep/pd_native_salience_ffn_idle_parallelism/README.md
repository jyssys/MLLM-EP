# Native vLLM salience FFN and decode-idle parallelism

이 실험은 Native vLLM 0.32.0+cu129의 Python 소스에만 패치를 적용한다. Native 스케줄러, Paged KV, NIXL, CUDA Graph, HTTP 서버를 유지한다. Python Client는 도착 시각과 요청 경로만 제어한다.

## 환경

| 구성 요소 | 고정값 |
|---|---|
| Native vLLM | `0.32.0+cu129`, wheel commit `g5df63a720` |
| PyTorch, Transformers, NIXL | `2.13.0+cu129`, `5.19.0`, `1.4.1` |
| GPU | H100-SXM 80GB × 8, 모든 Pair에 NVSwitch 연결 |
| Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| Qwen3-30B-A3B | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |
| 정밀도 | 원본 BF16 |
| 8B 주요 구성 | KV 24GiB/GPU, 블록 128, B8192/S64, FA3 |
| 30B-A3B Screening | KV 6GiB/GPU, 블록 128, S16 |

GPU 사용 전에 `nvidia-smi`로 다른 작업을 확인한다. 이 실행기는 지정한 GPU가 이미 사용 중이면 원인을 구분하여 실패한다. 임의 프로세스를 종료하지 않는다. H100 서버의 승인된 Burner 작업만 별도 절차로 관리했다.

## 격리 설치

원본 Python 환경을 덮어쓰지 않는다. `runtime_graph_lifetime_manifest.json`의 Native 파일 해시와 일치하는 wheel을 사용한다. 이전 `native_vllm_0320.patch`는 CUDA Graph 주소 오류의 진단 재현용이다. 성능 후보에는 버퍼 수명 수정본을 적용한다.

```bash
PY=/path/to/vllm-0320-cu129/bin/python
PKG="$("$PY" -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent)')"
PATCH="$PWD/poc_flashvep/pd_native_salience_ffn_idle_parallelism/native_vllm_0320_graph_lifetime.patch"
OVERLAY="$(mktemp -d)"
cp -a --reflink=auto "$PKG" "$OVERLAY/vllm"
git -C "$OVERLAY" apply --check "$PATCH"
git -C "$OVERLAY" apply "$PATCH"
M=poc_flashvep.pd_native_salience_ffn_idle_parallelism
"$PY" -B -m unittest "$M.test_contract"
```

모델 Snapshot은 위의 Revision으로 직접 다운로드한다. 모델 가중치나 HF 캐시는 Git에 넣지 않았다. LongBench v1 Dataset의 원본 `data.zip`과 선택 규칙은 `evidence/workloads/held_new192_receipt.json`에 있다. Held192는 기존 Held80, 보정, 검증 및 압축 자료의 요청과 원본 문서 해시를 제외한다. 기존 코드를 그대로 쓰는 명령은 각 영수증에 있다.

## Fixed16: 원본과 패치 OFF/ON

```bash
L=/path/to/Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
RUN="$(mktemp -d)"
"$PY" -B -m "$M.fixed_workloads" --length 16384 --n 128 --rate 4 \
  --seed 221307 --arrival-seed 862793 --out "$RUN/eval.json"
"$PY" -B -m "$M.fixed_workloads" --length 16384 --n 16 --rate 4 \
  --seed 227901 --arrival-seed 806321 --out "$RUN/cal.json"
"$PY" -B -m "$M.run_native" --out "$RUN/stock" --manifest "$RUN/eval.json" \
  --calibration "$RUN/cal.json" --count 128 --fixed 16 --scale 1 --model "$L" \
  -- --groups 0,1 --port 32970 --kv-gib 24 --context 32768 --seqs 64
"$PY" -B -m "$M.run_native" --out "$RUN/patch-off" --manifest "$RUN/eval.json" \
  --calibration "$RUN/cal.json" --count 128 --fixed 16 --scale 1 --model "$L" \
  -- --groups 0,1 --port 32970 --kv-gib 24 --context 32768 --seqs 64 --overlay "$OVERLAY"
"$PY" -B -m "$M.run_native" --out "$RUN/patch-on" --manifest "$RUN/eval.json" \
  --calibration "$RUN/cal.json" --count 128 --fixed 16 --scale 1 --mask uniform --model "$L" \
  -- --groups 0,1 --port 32970 --kv-gib 24 --context 32768 --seqs 64 --overlay "$OVERLAY" --ffn-layers 9
```

정확한 실험 Seed와 Manifest SHA는 `evidence/workloads/`에서 확인한다. `scale`은 도착 간격의 배율이다. `scale 0.5`는 같은 순서에서 제공 속도를 2배로 만든다. `count`가 달라지면 같은 Seed라도 실현 도착률이 달라진다.

## 양방향 Prefix와 Decode Fence

Native D가 처리할 실행 단위와 장치별 지연을 먼저 보정한다. 보정 Trace는 시험 요청과 분리한다. `controller`에 `--bidi --background-apc --d-quantum 128 --d-async-fence --trace --cuda-step-trace`를 주어 별도 서버를 시작한다. 그 서버의 `ready.json`과 보정 Manifest로 `http_bench --calibrate`를 실행한다.

보정에서 같은 요청의 APC 재사용과 Native CUDA Step 상한을 확인한다. `engine_quiet`는 P Queue가 있고 D에 진행 중인 요청이 없는 경우에만 보조 작업을 시도한다. D Native 스케줄러가 Foreground 작업과 미완료 보조 단계를 별도로 확인한다. 보조 작업의 완료만 기다리도록 Native 비동기 Decode 자체를 끄지 않는다.

256건 실행에서 `--prefix-step 128 --prefix-max 1024`와 `--prefix-step 1024 --prefix-max 1024`를 비교했다. 두 설정의 Native 보호 단위는 모두 `--d-quantum 128`이다. 후자는 중간 체크포인트를 게시하지 않는다. 최종 체크포인트가 준비되지 않으면 P는 기다리지 않는다. 두 실행은 `evidence/graph_fixed_sustain256_publish128`과 `evidence/graph_fixed_sustain256_publish1024`에 있다.

성능 실행은 별도 시작에서 계측 옵션을 제거한다. 같은 GPU와 동일 정책에서 `--case common native off`, `--case prefix ahead off`, `--case ml native uniform`, `--case both ahead uniform`을 비교한다. `--router-calibration-in`, `--prefix-step 128`, `--prefix-max 1024`, `--p-cap 4`, `--resident --guard engine_quiet`가 실측 실행의 주요 플래그다. 순서를 바꿔 독립 시작 3회에 반복한다.

모든 주요 실행 폴더의 `receipt.json`에 전체 명령이 있다. 하위 `server/ready.json`에는 GPU UUID, 실제 실행 명령, 모델, GPU 사용량이 있다. 새 실행에는 Native 소스 해시도 저장한다.

## 분석

```bash
P=poc_flashvep/pd_native_salience_ffn_idle_parallelism
"$PY" -B -m "$M.campaign_tables" "$P/matrix_groups.json" --out "$RUN/online_matrix.json"
"$PY" -B -m "$M.audit_receipts" --evidence "$P/evidence" --out "$RUN/recomputed_receipts.json"
```

요청과 Token을 Server Start로 세지 않는다. p95 등은 Start별로 계산한 다음 평균한다. 상대 성능 CI는 짝지은 Start 비율의 Bootstrap이다. TTFT와 TPOT에 실패한 요청을 제외하지 않는다. 이 SLO의 완료 판정은 TTFT ≤5,000ms, 모든 양의 TBT ≤34ms, TPOT ≤33ms/token이다. 기존 집계기의 60초 완료 제한은 16/32 및 검사한 96-token Cap에서 이 조건을 통과한 요청을 추가로 제외하지 않는다.

CSV와 Figure는 측정값을 사용한다. Nsight Graph 범위는 Graph 내부 Idle을 포함할 수 있다. Profiler가 주요 지표를 5%보다 많이 바꾼 수치는 진단 자료다. FFN FLOP은 계측한 실행 행으로 계산한 구조적 수치다. D의 HTTP 상태는 GPU-exclusive 시간으로 표현하지 않는다.
