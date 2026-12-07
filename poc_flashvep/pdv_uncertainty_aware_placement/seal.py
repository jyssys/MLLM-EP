"""Hash a final experiment family and agree on choices before execution."""

import argparse
import json
from pathlib import Path
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha


def validate_case(root, name, c):
    path=root/"design"/(name+".registration.json")
    x=json.loads(path.read_text())
    a=x["command"]
    if a["split"] not in ("final","confirm") or not set(c["choices"].values())-{None}<=set(a["layout"]):
        raise ValueError(f"{name}: final choices must be present in the measured candidate set.")
    if c["quality_reference"] not in a["layout"]:
        raise ValueError(f"{name}: required accuracy reference is missing.")
    for k,expected in x["related_decisions_sha256"].items():
        if sha(Path(k))!=expected:
            raise ValueError(f"{name}: native or modeled choice receipt changed.")
    if (root/name).exists() or (root/"leases"/(name+".json")).exists():
        raise ValueError(f"{name}: this experiment has already launched.")
    return dict(c,registration=str(path),registration_sha256=sha(path),suite_sha256=x["plan_sha256"],
                manifest_sha256=x["source_sha256"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","cases","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    declared=json.loads(a.cases.read_text())
    cases={name:validate_case(a.root,name,x) for name,x in declared.items()}
    module=Path(__file__).parent
    source={q.name:sha(q) for q in module.glob("*.py")}
    split_sha=sha(a.root/"workloads/pdvu_split_receipt.json")
    audit=a.root/"review/post_motivation_split_audit.json"
    audited={}
    frames=module/"final_frames.json"
    if frames.is_file():
        audited["final_frames_sha256"]=sha(frames)
    if audit.is_file():
        evidence=json.loads(audit.read_text())
        if evidence["split_sha256"]!=split_sha or evidence["method_overlap"]:
            raise ValueError("The resumed protocol must use the audited, disjoint cohort.")
        audited.update(post_motivation_audit=str(audit),post_motivation_audit_sha256=sha(audit))
    save(a.out,dict(epoch=time(),cases=cases,source_sha256=source,design_sha256=sha(a.cases),
                    split_sha256=split_sha,**audited))


if __name__=="__main__":
    main()
