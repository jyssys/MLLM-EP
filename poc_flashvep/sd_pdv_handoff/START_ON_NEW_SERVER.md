# SD-PDV P/DV — 새 서버에서 재개하기

이 문서는 SD-PDV Phase XIII의 **Native 1P/1DV와 EAGLE3 Prefill 최적화**를 새 서버에서 실행하는 절차다. 기존 서버의 계정 경로, burner, 예약 원장, 중지 프로세스는 필요하지 않다.

- 재개 브랜치: `flashvep/sd-pdv-server-handoff-20261215`
- 실험 코드와 측정 결과의 기준 커밋: [`879983736e`](https://github.com/jyssys/MLLM-EP/commit/879983736e320f02c7910d8abedb3f5c6715ec10)
- [Phase XIII 결과](../reports/sd_pdv_phase13_structural_alpha_discovery_summary.md) · [방법](../sd_pdv_phase13/METHOD.md) · [QPS 곡선](../sd_pdv_phase13/results/figures/03_heldout_qps.pdf)

Phase XIII는 `CONDITIONAL_ONLINE_BENEFIT`로 종료했다. EAGLE3 K5의 16K/128·1.925 req/s에서 후보는 두 시작 모두 384/384건의 주 SLO를 충족했다. 최대 적격 실측 부하는 1.850에서 1.925 req/s로 늘었다. 두 번째 시작의 TPOT p95는 K=0 대비 8.34% 증가했다. 이는 5% 회귀 관문을 넘는다. 다음 실험은 이 관문과 기본 수치 모드의 재현성을 확인한다.

## 1. 필요한 코드만 받기

Linux x86-64와 CPython 3.14를 사용한다. 기존 실험의 Python은 3.14.6이었다. 1P/1DV와 동일한 메모리 조건을 재현하려면 사용 권한이 있는 H100 80GB 두 장과 CUDA 12.9 호환 드라이버가 필요하다. 다른 GPU나 드라이버에서 결과가 같다고 가정하지 않는다. 모델, 환경, 그래프 캐시에 사용할 저장 공간을 확보한다.

아래 명령은 Bash에서 실행한다. `pvd_root`는 새 서버의 쓰기 가능한 데이터 경로로 바꿔도 된다. 코드, 모델 캐시, 결과 디렉터리는 분리한다.

```bash
export pvd_root="$HOME/sd-pdv-restart"
export pvd_hub="$pvd_root/hf/hub"
mkdir -p "$pvd_root"
git clone --depth 1 --single-branch --filter=blob:none --sparse \
  --branch flashvep/sd-pdv-server-handoff-20261215 \
  https://github.com/jyssys/MLLM-EP.git "$pvd_root/MLLM-EP"
cd "$pvd_root/MLLM-EP"
git sparse-checkout set --no-cone \
  '/poc_flashvep/__init__.py' \
  '/poc_flashvep/sd_pdv_*/' \
  '/poc_flashvep/pd_prefill_acceleration_composability/' \
  '/poc_flashvep/pdv_dense_motivation/' \
  '/poc_flashvep/reports/sd_pdv*.md'
git rev-parse HEAD
```

이 브랜치는 Phase XIII를 바탕으로 한다. 이전 SD-PDV의 핵심 코드와 결과도 포함한다. 이식 파일은 원래 실험 코드와 분리했다. Raw 요청, 모델 가중치, 기존 가상환경, 캐시, 계정 토큰은 Git에 포함하지 않았다.

이전 서버에서 입력 파일 7개를 복원했다. 7개 모두 원본 SHA-256과 일치했다. 다른 캐시 경로를 지정한 P/DV 실행 계획도 CPU에서 검사했다. 새 서버에서의 GPU 기동과 정합성은 아래 절차로 확인한다.

## 2. 런타임 설치

`python3.14`, `curl`, `sha256sum`, `nvidia-smi`를 확인한다. `python3.14`가 없으면 CPython 3.14를 먼저 설치한다. 아래 명령은 작업 경로에 가상환경을 만든다. 시스템 Python은 바꾸지 않는다.

정확한 소스와 버전은 [런타임 잠금 파일](runtime_assets.json)에 있다. [공식 vLLM 0.32.0 릴리스](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)의 CUDA 12.9 휠을 사용한다. `torchcodec`은 [PyTorch의 CUDA 12.9 인덱스](https://download.pytorch.org/whl/cu129/torchcodec/)에서 받는다. 일반 PyPI 빌드로 대체하지 않는다.

```bash
python3.14 -m venv "$pvd_root/venv"
export pvd_python="$pvd_root/venv/bin/python"
export pvd_files="poc_flashvep/sd_pdv_handoff"
mkdir -p "$pvd_root/wheels"
pvd_wheel="$pvd_root/wheels/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
curl --fail --location --retry 3 --output "$pvd_wheel" \
  'https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl'
printf '%s  %s\n' '9918be806fb2808c406547ff4f9f43870ac6ff28dc4b179291fcf532145bb50b' "$pvd_wheel" | sha256sum --check
```

SHA-256 검사가 실패하면 설치하지 않는다. 인터넷 연결이 제한된 새 서버에는 검증된 휠 파일을 사용자 권한의 별도 전송 경로로 복사한다.

```bash
"$pvd_python" -m pip install --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --constraint "$pvd_files/constraints.txt" \
  "$pvd_wheel" 'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129' 'torchcodec==0.15.0+cu129' \
  'nixl==1.4.1' 'nixl-cu12==1.4.1' 'nixl-cu13==1.4.1' 'nvidia-ml-py==13.615.71'
"$pvd_python" -m pip check
CUDA_VISIBLE_DEVICES='' VLLM_NO_USAGE_STATS=1 "$pvd_python" -B -m vllm.entrypoints.cli.main serve --help=all
CUDA_VISIBLE_DEVICES='' "$pvd_python" -B -m unittest poc_flashvep.sd_pdv_phase13.test_phase13
```

기존 조합은 vLLM V2, PyTorch 2.13.0+cu129, NIXL 1.4.1이다. NIXL facade와 CUDA backend를 모두 설치한다. 지표를 비교할 때 BF16, CUDA Graph, Chunked Prefill, APC OFF, batch budget 8192를 유지한다.

## 3. 모델 받기와 입력 복원

기본 실행은 Qwen3-8B와 EAGLE3 K5를 사용한다. DFlash K15가 필요하면 `--models target eagle3 dflash`를 추가한다. 이 스크립트는 Hugging Face에서 고정 revision을 받는다. 다운로드한 config와 LongBench archive의 SHA-256을 확인한다. 이미 받은 모델의 경우 `fetch` 대신 `check`를 사용한다.

```bash
"$pvd_python" -B -m poc_flashvep.sd_pdv_handoff.assets fetch --hub-cache "$pvd_hub"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$pvd_python" -B -m poc_flashvep.sd_pdv_handoff.inputs restore \
  --hub-cache "$pvd_hub" --out "$pvd_root/inputs" \
  --banks mixed.exact.json i16k128.phase13hold.json
```

입력 복원은 [고정 LongBench revision](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)과 고정 Qwen 토크나이저를 사용한다. [입력 레시피](input_recipe.json)는 원문과 토큰 배열을 담지 않는다. 레시피는 문서 ID, 순서, 출력 길이, prompt hash를 담는다. 각 prompt와 완성된 입력 파일의 SHA-256이 기존 값과 일치해야 복원을 완료한다.

대조 및 물리 계측에는 필요에 따라 `longbench.phase13hold.json`, `i1k512.phase13hold.json`, `i8k512.phase13hold.json`, `i8k512.development.json`, `i32k128.development.json`도 복원한다.

## 4. 2GPU 기동 확인

`nvidia-smi`에서 할당받은 두 GPU의 인덱스를 확인한다. `pvd_gpus`의 첫 GPU는 P다. 두 번째 GPU는 DV다. 기존 harness는 0–7 인덱스를 지원한다. 두 GPU가 이미 사용 중이면 실행하지 않는다. 이 래퍼는 원래 harness를 사용하며 다른 프로세스를 종료하지 않는다.

같은 실험을 다시 실행할 때는 새 출력 경로를 사용한다. 새 서버에서는 기존 `campaign`과 `scope` 명령을 쓰지 않는다. 그 명령은 이전 서버의 프로세스 보존 계약과 burner 경로를 검사한다.

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.used,driver_version --format=csv
nvidia-smi topo -m
export pvd_gpus=0,1
export pvd_port=28100
export pvd_runs="$pvd_root/runs"
mkdir -p "$pvd_runs"

pvd_run() {
  "$pvd_python" -B -m poc_flashvep.sd_pdv_handoff.serve --hub-cache "$pvd_hub" -- \
    --gpus "$pvd_gpus" --port "$pvd_port" --context 34816 --batch 8192 --kv 24 \
    --pools "$pvd_root/inputs" --arrival constant "$@"
}

pvd_run --layouts pd --method eagle3 --k 5 --alpha eagle_native_prefix \
  --split phase13hold --workloads i16k128:1.6 --n 8 --warm 2 --seed 133579 \
  --observer off --state --cache "$pvd_root/cache/eagle3" --out "$pvd_runs/smoke"
rg -F 'SD13 reused the native Draft KV write' "$pvd_runs/smoke/pd"
```

`00_i16k128_0.json`에서 8건의 정상 완료를 확인한다. P 로그의 종료 경로 표시도 확인한다. 이 짧은 기동 검사는 성능 재현이나 최대 지속 부하 검증이 아니다.

## 5. 정합성 확인 후 본 비교 재개

먼저 독립 Target AR 시작 두 번과 후보를 비교한다. Batch-invariant 모드는 정합성에만 사용한다. 기본 수치 모드의 성능과 섞지 않는다.

```bash
for pvd_repeat in 1 2; do
  pvd_run --layouts agg --method ar --k 0 --split exact --workloads mixed:1.2 \
    --n 32 --warm 16 --seed 134384 --observer off --batch-invariant --correctness-only \
    --cache "$pvd_root/cache/ar" --out "$pvd_runs/exact-ar-$pvd_repeat" || break
done
pvd_run --layouts pd --method eagle3 --k 5 --alpha eagle_native_prefix \
  --split exact --workloads mixed:1.2 --n 32 --warm 16 --seed 134384 \
  --observer off --batch-invariant --correctness-only \
  --cache "$pvd_root/cache/eagle3" --out "$pvd_runs/exact-prefix"

"$pvd_python" -B - <<'PY'
import os
from pathlib import Path
from poc_flashvep.sd_pdv_phase13.analysis import compare, read

root = Path(os.environ["pvd_runs"])
ar1 = read(root / "exact-ar-1/agg/00_mixed_0.json")
ar2 = read(root / "exact-ar-2/agg/00_mixed_0.json")
candidate = read(root / "exact-prefix/pd/00_mixed_0.json")
for control in (ar2, candidate):
    result = compare(ar1, control)
    print(result)
    if not result["passed"] or result["matched"] != 32:
        raise SystemExit("HOLD_CORRECTNESS. Do not use this run for a speed claim.")
PY
```

정합성을 통과하면 동일 GPU 쌍에서 `native`, `eagle_sync`, `eagle_native_prefix`를 각각 실행한다. 원래 주 비교는 16K/128, 384건, warmup 8건, 부하 1.6·1.85·1.925·1.975·2.0 req/s, 독립 시작 두 번이다. 한계점만 먼저 확인할 때는 `i16k128:1.925`를 사용한다. 최대 적격 부하를 주장하려면 전체 스윕을 실행한다.

```bash
for pvd_repeat in 1 2; do
  for pvd_arm in native eagle_sync eagle_native_prefix; do
    pvd_run --layouts pd --method eagle3 --k 5 --alpha "$pvd_arm" \
      --split phase13hold --workloads i16k128:1.6,i16k128:1.85,i16k128:1.925,i16k128:1.975,i16k128:2 \
      --n 384 --warm 8 --seed 133579 --observer off --state --monitor-memory \
      --cache "$pvd_root/cache/eagle3" --out "$pvd_runs/hold-$pvd_repeat-$pvd_arm" || break 2
  done
done

"$pvd_python" -B - <<'PY'
import os
from pathlib import Path
from poc_flashvep.sd_pdv_phase13.analysis import performance, read

for path in sorted(Path(os.environ["pvd_runs"]).glob("hold-*/pd/0*_0.json")):
    run = read(path)
    if not run.get("summary"):
        print(path.parent.parent.name, run.get("status"), "HOLD")
        continue
    m = performance(run)
    print(path.parent.parent.name, run["qps"], f"{m['strict_pass']}/{m['offered']}",
          f"goodput={m['strict_goodput']:.3f}", f"TTFTp95={m['ttft_ms_p95']:.2f}ms",
          f"TPOTp95={m['tpot_ms_p95']:.3f}ms/token", f"feasible={m['strict_feasible']}")
PY
```

보존된 [선택 고정 기록](../sd_pdv_phase13/results/selection_lock.json)은 이전 서버의 입력과 배치를 설명한다. 그 안의 과거 절대 경로나 GPU 배치를 복사하지 않는다. 새 실행의 `plan.json`, `cleanup.json`, JSON 응답 및 로그를 새 결과 경로에 보존한다.

정합성을 반복한 뒤 먼저 1.925 req/s에서 두 기준선과 비교한다. TPOT p95의 5% 기준을 시작별로 확인한다. P queue와 DV queue도 보존한다. 개선이 유지되면 [방법 문서](../sd_pdv_phase13/METHOD.md)의 Python 예외 종료를 명시적 P 전용 KV 쓰기 경로로 교체하는 실험을 진행한다. K, DV 경로, NIXL 페이지 형식은 고정한다.

## 6. 원자료를 별도로 옮길 경우

위 절차는 이전 서버의 원자료 없이 실행할 수 있다. 기존 수치는 Git의 [결과 디렉터리](../sd_pdv_phase13/results/)에 있다. Raw CUDA trace나 요청 배열이 필요하면 18:00 KST 전에 별도로 옮긴다.

이전 서버의 `/home/esjung/external/sd-pdv-phase13-20261214/`에서 `runs/`, `jobs/`, `plans/`, `leases/`, `inputs/`, `raw_sha256.tsv`, 루트의 JSON 기록을 승인된 비공개 저장소나 새 서버로 복사한다. `caches/`, `burner/`, `gpu_locks/`는 옮길 필요가 없다. 원자료를 공개 GitHub로 보내지 않는다.

실험 후 새 서버의 승인된 자원 정책을 따른다. 기존 서버의 GPU 0–7 burner 스크립트나 프로세스 상태를 복구 대상으로 가져가지 않는다.
