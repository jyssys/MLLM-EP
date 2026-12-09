"""Register unpadded document-reasoning cohorts for four Native placements."""

import argparse
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
from random import Random
import re

from transformers import AutoTokenizer

from ..pd_verification_disaggregation.verify import encode
from ..pdv_capacity_aware_placement.plans import PAIRS, arm, suite
from ..pdv_feedback_aware_placement.run import chat, messages
from ..pdv_static_adaptive_placement.launch import MODEL


LAYOUTS = {"agg2":"pdv,pdv","p_dv":"p,dv","pv_d":"pv,d","gen_v":"pd,v"}
REVISION = "f18473da528dede3d9ce2274366d9ee8102ea0fd"
MAX_NEW = 640
MAX_V = 4096


def save(path, value):
    with path.open("x") as fp:
        json.dump(value,fp,ensure_ascii=False,indent=1)


def table_text(s):
    s = re.sub(r"</t[dh]\s*>", " | ", s, flags=re.I)
    s = re.sub(r"</tr\s*>", "\n", s, flags=re.I)
    return unescape(re.sub(r"<[^>]+>", "", s)).strip()


def documents(source, tok, vt):
    rows = []
    questions = set()
    for i, raw in enumerate(json.loads(source.read_text())):
        if not raw.get("qa") or "answer" not in raw["qa"]:
            continue
        sections = [*raw["paragraphs"], *(table_text(s) for s in raw["tables"])]
        doc = "\n\n".join(sections)
        question = ("Use this financial report for the numerical reasoning problem. "
                    "Give the requested numeric result.\n\n"+doc+
                    "\n\nQuestion: "+raw["qa"]["question"])
        fp = sha256(question.encode()).hexdigest()
        if fp in questions:
            continue
        questions.add(fp)
        row = dict(task="multihiertt",id=raw["uid"],source_row=i,question=question,
                   answer=str(raw["qa"]["answer"]),question_sha256=fp,seed=18792200+i,
                   document_sha256=sha256(doc.encode()).hexdigest())
        g = len(chat(tok,messages(row)))
        try:
            v = len(encode(vt,question,["Arithmetic."]))
        except ValueError:
            continue
        if v+MAX_NEW+96<=MAX_V:
            row.update(generator_input_tokens=g,verifier_prompt_receipt_tokens=v)
            rows.append(row)
    return rows


def cohorts(rows):
    # Choose only from natural complete reports. The threshold and tie-breaks
    # depend on input lengths, not on generated answers or timing.
    band = None
    for floor in (2400,2000,1600,1200):
        eligible = [r for r in rows if r["generator_input_tokens"]>=floor]
        if len(eligible)>=104:
            band=floor
            break
    if band is None:
        raise ValueError("Fewer than 104 long source questions fit the unchanged verifier context.")
    Random(646213).shuffle(eligible)
    one, more, seen = [], [], set()
    for r in eligible:
        d=r["document_sha256"]
        (more if d in seen else one).append(r)
        seen.add(d)
    return band,one+more,len(one)


def register(root, *, scope, settings, port, reverse=False, manifest="long_documents", warm_manifest="long_warm"):
    cases = []
    for key, mode, width, interval, qps, n, budget, seed in settings:
        spec = root/"design"/(scope+"_"+key+".prefix.json")
        save(spec,dict(mode="record",deadline_s=60,min_rung=n,max_rung=n))
        row=arm(key,"m1",algorithm=mode,width=width,verify_every=interval,qps=qps,
                count=n,manifest=manifest,warm=24,warm_manifest=warm_manifest,
                arrival_seed=seed,extra=["--warm-open-loop","--arrival-kind","constant",
                "--counter-period","5","--prefix-config",str(spec)])
        a=row["args"]
        for k,v in [("--rounds",6),("--max-tokens",budget),("--step-tokens",192),
                    ("--warm-wave",12)]:
            a[a.index(k)+1]=str(v)
        cases.append(row)
    layouts = dict(reversed(list(LAYOUTS.items()))) if reverse else LAYOUTS
    worker=PAIRS["m1"].worker_args()+["--jit-monitor-verbose"]
    wire=suite("m1",layouts,cases,port=port,settings={k:worker for k in layouts})
    for entry in wire:
        entry["arms"]=[dict(x,args=[*x["args"],"--verifier-routing",
                       "pool" if entry["name"]=="agg2" else "affinity"]) for x in cases]
    save(root/"design"/(scope+".json"), wire)


def register_think(root, source):
    # Use the later forced-verdict contract, not the incomplete archived
    # 1,536-token experiment. Reuse only its registered input manifest.
    cfg=root/"design/think_v_screen.prefix.json"
    save(cfg,dict(mode="record",deadline_s=120,min_rung=32,max_rung=32))
    for name in ("math_final","math_warm"):
        old=source/"workloads"/(name+".json")
        value=json.loads(old.read_text())
        value["source_sha256"]=sha256(old.read_bytes()).hexdigest()
        save(root/"workloads"/("think_"+name+".json"),value)
    test=arm("think15_beam2_k4","m2",width=2,verify_every=4,qps=.32,count=32,
             manifest="think_math_final",warm=32,warm_manifest="think_math_warm",
             arrival_seed=551451,extra=["--warm-open-loop","--arrival-kind","constant",
             "--counter-period","5","--prefix-config",str(cfg)])
    worker=MODEL["m5think15"].worker_args()+["--jit-monitor-verbose"]
    wire=suite("m2",LAYOUTS,[test],port=14900,settings={k:worker for k in LAYOUTS})
    for entry in wire:
        entry["arms"]=[dict(test,args=[*test["args"],"--verifier-routing",
              "pool" if entry["name"]=="agg2" else "affinity"])]
    save(root/"design/think_v_screen.json",wire)


def register_concise(root):
    # Natural early completion, not a runtime delay or a tighter cap.
    instruction="Show only the calculations needed for the numeric answer. Do not restate the report."
    for name in ("long_documents","long_warm"):
        value=json.loads((root/"workloads"/(name+".json")).read_text())
        value["concise_instruction"]=instruction
        for r in value["rows"]:
            r["question"]+="\n\n"+instruction
            r["question_sha256"]=sha256(r["question"].encode()).hexdigest()
            # These stored lengths described the original chat format.
            r.pop("generator_input_tokens",None)
            r.pop("verifier_prompt_receipt_tokens",None)
        save(root/"workloads"/(name+"_concise.json"),value)
    register(root,scope="long_p_concise",port=31000,manifest="long_documents_concise",
             warm_manifest="long_warm_concise",settings=[("long_bon2_concise","bon",2,1,4.,32,384,551423)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--prm",type=Path)
    p.add_argument("--think-from",type=Path)
    p.add_argument("--p-sensitivity",action="store_true")
    p.add_argument("--p-concise",action="store_true")
    a=p.parse_args()
    source=a.root/"sources/multihiertt_dev.json"
    for k in ("design","workloads"):
        (a.root/k).mkdir(exist_ok=True)
    if a.think_from:
        register_think(a.root,a.think_from)
        return
    if a.p_sensitivity:
        if not (a.root/"workloads/long_documents.json").is_file():
            p.error("The original full-document cohort is missing.")
        register(a.root,scope="long_p_high",port=31000,reverse=True,
                 settings=[("long_bon2_q4","bon",2,1,4.0,64,384,551422)])
        return
    if a.p_concise:
        register_concise(a.root)
        return
    if not a.model or not a.prm:
        p.error("Use the actual model and verifier tokenizer paths.")
    rows=documents(source,AutoTokenizer.from_pretrained(a.model,local_files_only=True),
                   AutoTokenizer.from_pretrained(a.prm,local_files_only=True))
    floor,selected,docs=cohorts(rows)
    meta=dict(source="yilunzhao/MultiHiertt",source_revision=REVISION,
              file="multihiertt_data/dev.json",sha256=sha256(source.read_bytes()).hexdigest(),
              original_complete_reports=True,min_generator_prompt_tokens=floor,
              tokenizer_path=str(a.model),verifier_tokenizer_path=str(a.prm),
              max_v_context=MAX_V,max_generation_budget=MAX_NEW,n_eligible=len(selected),
              n_eligible_documents=docs)
    for name, rs in (("long_warm",selected[:24]),("long_documents",selected[24:])):
        save(a.root/"workloads"/(name+".json"),dict(meta,rows=rs))
        print(name,len(rs),len({r["document_sha256"] for r in rs}),
              min(r["generator_input_tokens"] for r in rs),max(r["generator_input_tokens"] for r in rs),flush=True)
    # Same workload and open-loop trace within each four-layout comparison.
    # The longer confirm uses the registered same source, not future outputs.
    register(a.root,scope="long_p_screen",port=31000,
             settings=[("long_bon2","bon",2,1,2.50,64,384,551421)])
    register(a.root,scope="long_pv_screen",port=11700,reverse=True,
             settings=[("long_beam4_k1","beam",4,1,1.20,32,512,551431)])
    register(a.root,scope="long_pd_screen",port=13000,
             settings=[("long_bon4","bon",4,1,2.0,32,640,551441)])


if __name__=="__main__":
    main()
