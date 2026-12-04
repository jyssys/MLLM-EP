"""Export the experimental delta from the pinned native vLLM package."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path


FILES=(
    "vllm/config/compilation.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py",
    "vllm/model_executor/models/qwen3.py",
    "vllm/nsfi_ffn.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/worker/gpu/model_runner.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def emit(base,experiment,patch,receipt):
    blocks=[]
    versions={}
    for name in FILES:
        a,b=base/name,experiment/name
        if not b.is_file():
            raise ValueError(f"Missing experimental source: {name}")
        source=a.read_text().splitlines(keepends=True) if a.is_file() else []
        dest=b.read_text().splitlines(keepends=True)
        if source==dest:
            raise ValueError(f"Missing planned native change: {name}")
        prefix=f"diff --git a/{name} b/{name}\n"
        if not source:
            prefix+="new file mode 100644\n"
        blocks.append(prefix+"".join(difflib.unified_diff(
            source,dest,f"a/{name}" if source else "/dev/null",f"b/{name}"
        )))
        versions[name]={"native_sha256":digest(a),"patched_sha256":digest(b)}
    patch.write_text("".join(blocks),encoding="utf8")
    receipt.write_text(json.dumps(dict(native_version="0.32.0+cu129",native_wheel_commit="g5df63a720",
                                      patch_sha256=digest(patch),files=versions),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--overlay",type=Path,required=True)
    p.add_argument("--patch",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    emit(a.native,a.overlay,a.patch,a.receipt)


if __name__=="__main__":
    main()
