"""Check matched live search paths before feedback and on identical V inputs."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ..pd_verification_disaggregation.run import qstats
from .probe import load, write


def first_branches(row):
    roots={x["id"]:x for x in row["generations"] if x["round"]==0 and x["parent_branch"]=="root"}
    return {(b["seed"],tuple(roots[b["group"]]["prompt"])):b["token_ids"]
            for b in row["branches"] if b["group"] in roots}


def step_scores(row):
    return {(x["id"],tuple(tokens)):score
            for x in row["verifications"] if "scores" in x
            for tokens,score in zip(x["inputs"],x["scores"],strict=True)}


def path_branches(row):
    return {b["id"]:(b["parent_id"], b["seed"], b["token_ids"], b["finish_reason"], b["stop_reason"])
            for b in row["branches"]}


def shared_prefix(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))


def compare(a,b,require_same_arrivals=True):
    if require_same_arrivals and a["offsets_s"]!=b["offsets_s"]:
        raise ValueError("Expected exactly paired scheduled arrivals.")
    stats=Counter()
    first_mismatch=[]
    v_diff=[]
    errors=Counter()
    for x,y in zip(a["rows"],b["rows"],strict=True):
        if x["id"]!=y["id"]:
            raise ValueError("Expected the same problem sequence.")
        stats["offered"]+=1
        if x["status"]!="OK" or y["status"]!="OK":
            errors[(x["status"],y["status"])]+=1
            continue
        stats["both_completed"]+=1
        ar,br=first_branches(x),first_branches(y)
        pairs=ar.keys() & br.keys()
        stats["root_branches_matched_prompt_seed"]+=len(pairs)
        stats["unmatched_root_branches"]+=len(ar.keys() ^ br.keys())
        stats["all_root_branches_exact_in_request"]+=bool(pairs) and ar==br
        for key in pairs:
            if ar[key]==br[key]:
                stats["root_token_exact"]+=1
            else:
                first_mismatch.append(shared_prefix(ar[key],br[key]))
        va,vb=step_scores(x),step_scores(y)
        stats["v_score_entries_left"]+=len(va)
        stats["v_score_entries_right"]+=len(vb)
        stats["unmatched_v_score_inputs"]+=len(va.keys() ^ vb.keys())
        stats["all_v_inputs_and_scores_exact_in_request"]+=bool(va) and va==vb
        v_diff.extend(abs(va[k]-vb[k]) for k in va.keys() & vb.keys())
        pa,pb=path_branches(x),path_branches(y)
        stats["path_branch_entries_left"]+=len(pa)
        stats["path_branch_entries_right"]+=len(pb)
        stats["all_path_branches_exact_in_request"]+=pa==pb
        stats["selected_text_exact"]+=x.get("selected_text")==y.get("selected_text")
        stats["answer_exact"]+=x.get("answer")==y.get("answer")
        stats["quality_agreement"]+=x["correct"]==y["correct"]
    return dict(counts=dict(stats),first_different_token_after_common=qstats(first_mismatch),
                equal_input_v_scores=len(v_diff),equal_input_v_score_changes=sum(x!=0 for x in v_diff),
                equal_input_v_score_abs=qstats(v_diff),max_v_score_abs=max(v_diff,default=None),
                failed_status_pairs={",".join(pair):n for pair,n in errors.items()})


def compare_arrival_perturbations(root):
    reports=[]
    for q in ("q065","q125"):
        groups=defaultdict(list)
        for path in sorted(root.glob(f"scale_invariant4_*/r?_gen*v*/beam_{q}.json.gz")):
            groups[path.parent.parent.name].append(path)
        for physical_set,paths in sorted(groups.items()):
            loaded=[(path,load(path)) for path in paths]
            for (left,a),(right,b) in combinations(loaded,2):
                seeds=[d["settings"]["arrival_seed"] for d in (a,b)]
                if seeds[0]==seeds[1]:
                    continue
                layouts=[path.parent.name.split("_",1)[1] for path in (left,right)]
                reports.append(dict(qps=q,physical_set=physical_set,layouts=layouts,
                                    same_layout=layouts[0]==layouts[1],seeds=seeds,
                                    files=[str(path.relative_to(root)) for path in (left,right)],
                                    **compare(a,b,require_same_arrivals=False)))
    return reports


def isolated_first_steps(root):
    cohorts=defaultdict(list)
    within=[]
    for f in sorted(root.glob("prof_bi_path_*/*/first_steps.json.gz")):
        data=load(f)
        identity=dict(file=str(f.relative_to(root)),gpus=data["device"],mode=data["kernel_mode"],
                      batch_invariant_process_env=data["batch_invariant_process_env"])
        for case in data["cases"]:
            label=case["cohort"]
            within.append(dict(**identity,cohort=label,requests=case["planned"],
                               completed_pairs=case["complete_pairs"],exact_branches=case["exact_branches"],
                               matched_branches=case["matched_branch_denominator"]))
            cohorts[label].append((identity,case))
    across=[]
    for label,records in sorted(cohorts.items()):
        for (x,a),(y,b) in combinations(records,2):
            if a["cases"]!=b["cases"]:
                raise ValueError("Native first-step probes do not have the same prompts and seeds.")
            pairs=list(zip(a["native_submissions"]["1"],b["native_submissions"]["1"],strict=True))
            valid=[(m,n) for m,n in pairs if "branches" in m and "branches" in n]
            across.append(dict(cohort=label,left=x,right=y,offered=len(pairs),compared=len(valid),
                               exact_requests=sum(m["branches"]==n["branches"] for m,n in valid)))
    return dict(within_start_width_1_vs_8=within,across_starts_width_1=across)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    pairs=[]
    groups=[("held_2.5","held3_left/pd_pd_v_*/beam_semantic_q25.json.gz",
             "held3_right/p_d_v_*/beam_semantic_q25.json.gz"),
            ("held_0.65","followup3_left/*/beam_low.json.gz","followup3_right/*/beam_low.json.gz"),
            ("invariant_off","invariant_left/native_default/beam.json.gz",
             "invariant_right/native_default/beam.json.gz"),
            ("invariant_on","invariant_left/batch_invariant/beam.json.gz",
             "invariant_right/batch_invariant/beam.json.gz")]
    for q in ("q065","q25"):
        for left_case,right_case in (("agg","hybrid"),("agg","full"),("hybrid","full")):
            groups.append((f"invariant_perf_{q}_{left_case}_{right_case}",
                           f"invariant_perf_*/r?_{left_case}/beam_{q}.json.gz",
                           f"invariant_perf_*/r?_{right_case}/beam_{q}.json.gz"))
    for q in ("q065","q125"):
        groups.append((f"scale_invariant4_{q}",f"scale_invariant4_*/r?_gen3v1/beam_{q}.json.gz",
                       f"scale_invariant4_*/r?_gen2v2/beam_{q}.json.gz"))
    for contrast,left,right in groups:
        by_seed=defaultdict(list)
        for pattern in (left,right):
            for f in sorted(a.root.glob(pattern)):
                d=load(f)
                by_seed[d["settings"]["arrival_seed"]].append((f,d))
        for seed,both in sorted(by_seed.items()):
            if len(both)!=2:
                continue
            (f,x),(g,y)=both
            pairs.append(dict(contrast=contrast,seed=seed,
                              files=[str(path.relative_to(a.root)) for path in (f,g)],**compare(x,y)))
    write(a.out,dict(evidence="CORRECTNESS_ONLY",
                     pairs=pairs,
                    arrival_perturbations=compare_arrival_perturbations(a.root),
                    single_generator_first_steps=isolated_first_steps(a.root),
                     limitation="Different first-branch tokens precede all V feedback. The comparison does not "
                                "identify which numeric kernel or engine batch decisions caused a difference. "
                                "Arrival perturbations use different arrival seeds and server starts; "
                                "they are not paired latency comparisons."))


if __name__=="__main__":
    main()
