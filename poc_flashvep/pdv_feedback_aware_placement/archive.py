"""Publish raw, auditable evidence without copying model weights or dataset originals."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from ..pd_tts_salience_workload_reduction.serve import sha


RECEIPTS={"ready.json","closed.json","case.json","progress.json","environment.json",
          "processbench.json","batches.json","physical.json","profiler_summary.json",
          "gpu_intervals.csv","commands.json","frozen_bon.json","resource_watch.jsonl","runtime_identity.json",
          "launch.json","receipt.json","failure.json","reward_smoke.json","openloop_trace.json",
          "restore_ready.json","resource_watch_followup.jsonl"}
ROOTS=("m1_3g_", "v_isolate", "think_", "orm_", "llama_", "screen",
       "held", "prof_", "pin_", "cross", "scale", "spex_", "followup","moe2","native_tune",
       "feedback_replay4_", "feedback_think_replay4_", "feedback_think_mechanism4_", "feedback_density4_", "think_priority4_",
       "invariant_", "floor3_")


def verify(out, ledger):
    verified=0
    total=0
    for item in ledger:
        if item["published"] is None:
            continue
        path=out/item["published"]
        opener=gzip.open if Path(item["path"]).suffix==".log" else open
        digest=hashlib.sha256()
        size=0
        with opener(path,"rb") as f:
            for part in iter(lambda:f.read(2**20),b""):
                digest.update(part)
                size+=len(part)
        if size!=item["bytes"] or digest.hexdigest()!=item["sha256"]:
            raise ValueError(f"Published bytes do not match the original receipt: {path}")
        verified+=1
        total+=size
    return dict(verified_receipts=verified,verified_original_bytes=total,
                ledger_only_receipts=len(ledger)-verified,
                limitation="Hashes use original byte sequences. Published server logs are decompressed before verification.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("root","out"):
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    configs={}
    ledger=[]
    for src in sorted(a.root.iterdir()):
        if src.is_file() and not src.is_symlink() and (src.name in RECEIPTS or
                (src.name.startswith("resource_watch_") and src.suffix==".jsonl") or
                src.name in {"feedback_replay4_right.json","think_priority4_right.json",
                                             "feedback_think_replay4_right.json","scale_confirm4_right.json",
                                             "think_memory4_right.json","scale_confirm4_retry_left.json",
                                             "scale_confirm4_retry_right.json","think_verdict4_right.json",
                                             "llama_deploy_retry_right.json"}):
            shutil.copy2(src,a.out/src.name)
            ledger.append(dict(path=src.name,bytes=src.stat().st_size,sha256=sha(src),published=src.name))
    for src in sorted(a.root.glob("workloads/*.json")):
        manifest=json.loads(src.read_text())
        configs[src.name]={**{k:v for k,v in manifest.items() if k!="rows"},
                           "manifest_sha256":sha(src),
                           "rows":[{k:v for k,v in r.items() if k in
                                    ("id","question_sha256","source_row","seed","task","difficulty")}
                                   for r in manifest["rows"]]}
    for first in a.root.iterdir():
        if not first.is_dir() or not first.name.startswith(ROOTS):
            continue
        for src in sorted(first.rglob("*")):
            if not src.is_file() or src.is_symlink():
                continue
            rel=src.relative_to(a.root)
            remote=None
            if (src.name.endswith(".json.gz") or src.name in RECEIPTS or src.suffix==".nsys-rep"
                    or (src.suffix==".json" and "trace" in rel.parts and first.name.startswith("spex_"))):
                if src.stat().st_size <= 30*2**20:
                    dst=a.out/rel
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(src,dst)
                    remote=str(rel)
            elif src.suffix==".log":
                dst=a.out/(str(rel)+".gz")
                dst.parent.mkdir(parents=True,exist_ok=True)
                with src.open("rb") as fi,gzip.open(dst,"xb") as fo:
                    shutil.copyfileobj(fi,fo)
                remote=str(dst.relative_to(a.out))
            elif src.suffix!=".sqlite":
                continue
            ledger.append(dict(path=str(rel),bytes=src.stat().st_size,sha256=sha(src),published=remote))
    (a.out/"dataset_manifests.json").write_text(json.dumps(configs,indent=1))
    (a.out/"raw_receipts.json").write_text(json.dumps(ledger,indent=1))
    (a.out/"archive_verification.json").write_text(json.dumps(verify(a.out,ledger),indent=1))


if __name__=="__main__":
    main()
