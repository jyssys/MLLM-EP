"""Record hardware and immutable inputs without touching the source checkout/index."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import time

from vllm._version import __commit_id__, __version__

from ..pd_tts_salience_workload_reduction.serve import sha


def system(args):
    r=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    return dict(command=args,code=r.returncode,output=r.stdout)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--model",type=Path,action="append",required=True)
    p.add_argument("--manifest-dir",type=Path,action="append",required=True)
    p.add_argument("--wheel",type=Path)
    a=p.parse_args()
    packages={}
    for name in ("vllm","torch","nixl","transformers","xgrammar","aiohttp"):
        packages[name]=version(name)
    models={}
    for m in a.model:
        cfg=m/"config.json"
        files=[x for x in sorted(m.iterdir()) if x.suffix==".safetensors"]
        models[m.parent.parent.name]=dict(
            selected_snapshot=m.name,config_sha256=sha(cfg),weights_bytes=sum(x.stat().st_size for x in files),
            shard_names=[x.name for x in files],tokenizer_sha256=sha(m/"tokenizer.json"),
            architectures=json.loads(cfg.read_text()).get("architectures"))
    datasets={}
    for directory in a.manifest_dir:
        for path in sorted(directory.glob("*.json")):
            m=json.loads(path.read_text())
            if "rows" not in m:
                continue
            datasets[path.name]=dict(source_name=m.get("source_name",m.get("filename")),
                                     dataset_revision=m.get("revision",m.get("dataset_revision")),
                                     source_sha256=m.get("source_sha256"),
                                     manifest_sha256=sha(path),rows=len(m["rows"]),
                                     unique_questions=len({r["question_sha256"] for r in m["rows"]}))
    cpus=system(["lscpu"])
    topology=system(["nvidia-smi","topo","-m"])
    command=["nvidia-smi","--query-gpu=index,uuid,name,memory.total,driver_version,pci.bus_id","--format=csv"]
    value=dict(recorded_epoch=time(),platform=platform.platform(),packages=packages,
               native_runtime=dict(reported_version=__version__,reported_commit=__commit_id__),
               git_original=system(["git","-C",str(a.base),"rev-parse","HEAD"]),
               original_index_sha256=sha(a.base/".git/index"),gpu=system(command),cpu=cpus,
               topology=topology,host_memory=system(["free","-b"]),nsys=system(["nsys","--version"]),
               available_nvlink=system(["nvidia-smi","nvlink","-s"]),
               burner_script_sha256=sha("/home/esjung/vllm-ep/run_utilize.sh"),
               wheel_sha256=sha(a.wheel) if a.wheel else None,models=models,datasets=datasets)
    with a.out.open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
