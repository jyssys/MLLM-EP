"""Freeze a random, reproducible subset of BFCL and JSONSchemaBench."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import random

from jsonschema.validators import validator_for

from ..pd_tts_salience_workload_reduction.serve import sha,write


BFCL_REV="6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
JSONSCHEMA_REV="9a94995b9279ae3af3aed4b2629172790b968d14"
BFCL_PARTS=("simple_python","multiple","parallel","parallel_multiple")
JSON_PARTS=("Github_easy","Github_medium","Glaiveai2K","JsonSchemaStore")


def normalize_schema(node):
    if isinstance(node,list):
        return [normalize_schema(x) for x in node]
    if not isinstance(node,dict):
        return node
    result={k:normalize_schema(v) for k,v in node.items()}
    if isinstance(result.get("type"),str):
        kind=result["type"]
        result["type"]={"dict":"object","float":"number","int":"integer","tuple":"array",
                        "bool":"boolean","str":"string","list":"array"}.get(kind,kind)
    return result


def tool_schema(tools,parallel=False):
    items=[]
    for tool in tools:
        params=normalize_schema(tool["parameters"])
        params.setdefault("additionalProperties",False)
        items.append(dict(type="object",properties={
            "name":{"const":tool["name"]},"arguments":params},
            required=["name","arguments"],additionalProperties=False))
    calls=dict(type="array",minItems=1,maxItems=4 if parallel else 1,
               items=items[0] if len(items)==1 else {"anyOf":items})
    return dict(type="object",properties={"calls":calls},required=["calls"],additionalProperties=False)


def contains_external_ref(node):
    if isinstance(node,dict):
        return any((k in ("$ref","$dynamicRef") and isinstance(v,str) and not v.startswith("#"))
                   or contains_external_ref(v) for k,v in node.items())
    if isinstance(node,list):
        return any(contains_external_ref(v) for v in node)
    return False


def request_body(row):
    if row["dataset"]=="bfcl":
        system=("Select the appropriate provided tools. Output one JSON object with a calls array. "
                "Each call has name and arguments. Return JSON only. Tools: "
                +json.dumps(row["tools"],ensure_ascii=False,separators=(",",":")))
        return [{"role":"system","content":system},*row["messages"]]
    if row["dataset"]=="jsonschemabench":
        return [{"role":"user","content":"Generate one representative JSON value that satisfies this schema. "
                 "Return only the JSON value. Schema:\n"+json.dumps(
                     row["schema"],ensure_ascii=False,separators=(",",":"))}]
    return row["messages"]


def bfcl_candidates(assets,part):
    file=assets/f"BFCL_v4_{part}.json"
    ans=assets/f"BFCL_v4_{part}_answer.json"
    input_sha,answer_sha=sha(file),sha(ans)
    with ans.open() as stream:
        gold={r["id"]:r["ground_truth"] for line in stream if (r:=json.loads(line))}
    with file.open() as stream:
        for line in stream:
            value=json.loads(line)
            if len(value["question"])!=1 or value["id"] not in gold or not value["function"]:
                continue
            yield dict(id=value["id"],dataset="bfcl",split=part,source_sha256=input_sha,
                       ground_truth_sha256=answer_sha,tools=value["function"],messages=value["question"][0],
                       expected=gold[value["id"]],
                       schema=tool_schema(value["function"],"parallel" in part))


def json_candidates(folder,part):
    for file in sorted((folder/"data"/part).glob("*.json")):
        if not 120<=file.stat().st_size<=50000:
            continue
        with file.open() as stream:
            schema=json.load(stream)
        if not isinstance(schema,dict):
            continue
        yield dict(id=f"{part}/{file.name}",dataset="jsonschemabench",split=part,
                   source_sha256=sha(file),schema=schema,expected=None)


def frozen_rows(assets,folder,per_split,seed):
    rng=random.Random(seed)
    selected=[]
    for parts,source in ((BFCL_PARTS,lambda k:bfcl_candidates(assets,k)),
                         (JSON_PARTS,lambda k:json_candidates(folder,k))):
        for part in parts:
            pool=list(source(part))
            rng.shuffle(pool)
            kept=0
            for row in pool:
                if kept==per_split:
                    break
                schema=row["schema"]
                if contains_external_ref(schema):
                    continue
                try:
                    validator_for(schema).check_schema(schema)
                except Exception:
                    continue
                row["messages"]=request_body(row)
                row["schema_sha256"]=hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()
                selected.append(row)
                kept+=1
            if kept<per_split:
                raise ValueError(f"Insufficient eligible schemas in {part}: {kept}")
    rng.shuffle(selected)
    return selected


def grade_tools(actual,expected):
    """Match names and admissible argument values. Do not execute any tool."""
    if not isinstance(actual,dict) or not isinstance(actual.get("calls"),list):
        return False,False
    calls=actual["calls"]
    if len(calls)!=len(expected) or not all(isinstance(c,dict) for c in calls):
        return False,False
    predicted=[c.get("name") for c in calls]
    if not all(isinstance(x,str) for x in predicted):
        return False,False
    gold=[next(iter(x)) for x in expected]
    names=sorted(predicted)==sorted(gold)
    if not names:
        return False,False
    def args_match(pred, options):
        if not isinstance(pred,dict) or pred.keys()-options.keys():
            return False
        return all(
            ((p in pred and any(type(pred[p]) is type(v) and pred[p]==v
                                for v in (values if isinstance(values,list) else [values])))
             or (p not in pred and isinstance(values,list) and "" in values))
            for p,values in options.items()
        )
    def match(i,used):
        if i==len(calls):
            return True
        return any(
            j not in used and predicted[i]==name
            and args_match(calls[i].get("arguments"),expected[j][name])
            and match(i+1,used|{j})
            for j,name in enumerate(gold)
        )
    return True,match(0,set())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--schema-repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--per-split",type=int,default=8)
    p.add_argument("--seed",type=int,default=671121)
    a=p.parse_args()
    rows=frozen_rows(a.assets,a.schema_repo,a.per_split,a.seed)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    write(a.out,dict(seed=a.seed,per_split=a.per_split,bfcl_rev=BFCL_REV,
                     jsonschema_rev=JSONSCHEMA_REV,rows=rows))


if __name__=="__main__":
    main()
