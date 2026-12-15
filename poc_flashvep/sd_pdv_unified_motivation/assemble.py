"""Build immutable, compact evidence tables from terminated reservations."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from ..sd_pdv_motivation_discovery.serve import bench
from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.accounting import same_logical_request
from ..sd_pdv_phase8.correctness import comparison, references
from .analysis import analyze, COSTS, DIRECTIONS, FIELDS, slo_met
from ..sd_pdv_phase6.account import json_lines
from .campaign import RAW
from .nvlink import window as nvlink_window


ARCH = {"a":"Optimized Native P/DV","b":"Graph PV/D Embedding ON","c":"Graph PV/D Embedding OFF"}
PRIMARY = {"a_profile":("primary","a"),"b_profile":("primary","b"),
           "off_trial_primary_c":("primary","c"),"primary_ar":("primary","ar")}
OLD = RAW.with_name("sd-pdv-phase8-20261212")
OLD_CHARTS = Path(__file__).parents[1]/"sd_pdv_phase8"/"artifacts"


def avg(values):
    v = list(values)
    return mean(v) if v and all(x is not None for x in v) else None


def quantile(values, p):
    v = [x for x in values if x is not None]
    return float(np.quantile(v,p)) if v else None


def ci(rows, getter, seed=1703):
    grouped = defaultdict(list)
    for row in rows:
        x = getter(row)
        if x is not None:
            grouped[row["document"]].append(float(x))
    if not grouped:
        return None, None
    vals = list(grouped.values())
    if len(vals)<2:
        return None, None
    values = np.asarray([sum(v) for v in vals])
    sizes = np.asarray([len(v) for v in vals])
    draws=np.random.default_rng(seed).integers(len(vals),size=(1500,len(vals)))
    trials=values[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return tuple(map(float,np.quantile(trials,[.025,.975])))


def identify(scope,cases):
    if scope in PRIMARY:
        return PRIMARY[scope]
    for name in cases:
        for arm in ("a","b","c","ar"):
            if scope.endswith(f"_{name}_{arm}"):
                return name,arm
    return None


def mapper(raw,cases):
    results = []
    for path in sorted((raw/"leases").glob("*.json"),key=lambda f:(f.stat().st_mtime_ns,f.name)):
        scope=path.stem
        experiment=identify(scope,cases)
        if not experiment:
            continue
        case,arm=experiment
        layout={"a":"pd","ar":"agg"}.get(arm,"pv_d")
        folder=raw/"runs"/scope/layout
        request_files=sorted(folder.glob("0*_0.json"))
        stage=read(path)
        if not request_files:
            phase="ATTEMPT_NO_REQUEST_RECEIPT" if stage.get("started_epoch") is not None else "NOT_RUN"
            results.append(dict(scope=scope,case=case,arm=arm,folder=folder,phase=phase,
                                pair=tuple(stage.get("gpus",())),lease=stage,cohort=None))
            continue
        result_path=request_files[0]
        profile=result_path.with_name(result_path.name.removesuffix("_0.json")+"_1.json")
        phase="profile" if profile.is_file() else "clean"
        invoke=folder.parent/"unified_invocation.json"
        if invoke.is_file() and read(invoke).get("live_embedding_diagnostic"):
            phase="diagnostic"
        source=read(profile if phase=="profile" else result_path)
        actual=read(folder/"plan.json")["servers"]
        pair=tuple(sorted({x["gpu"] for x in actual}|{x["draft_physical_gpu"] for x in actual
                                                     if x.get("draft_uuid")}))
        results.append(dict(scope=scope,case=case,arm=arm,folder=folder,phase=phase,
                            pair=pair,lease=stage,cohort=source,profile=profile,
                            clean_path=result_path))
    return results


def job(task):
    folder,arm,cache=task
    try:
        out=analyze(folder,arm)
    except (ValueError,KeyError,TypeError,IndexError,RuntimeError,OSError) as error:
        out=dict(arm=arm,error=f"{type(error).__name__}: {error}",samples={},
                 observer_gate=dict(passed=False,reason=str(error)))
    write(cache,out,compact=True)
    return out


def observations(raw,runs,workers):
    key=sha256((Path(__file__).with_name("analysis.py")).read_bytes()).hexdigest()[:12]
    cache=raw/"analysis"/key
    cache.mkdir(parents=True,exist_ok=True)
    targets={}
    waiting=[]
    for r in runs:
        if r["phase"]!="profile" or r["arm"] not in ARCH:
            continue
        out=cache/(r["scope"]+".json")
        if out.is_file():
            targets[r["scope"]]=read(out)
        else:
            waiting.append((r["scope"],(r["folder"],r["arm"],out)))
    if waiting:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for (scope,_),value in zip(waiting,pool.map(job,[q for _,q in waiting]),strict=True):
                targets[scope]=value
    return targets


def request_key(r):
    return r["prompt_sha256"],r["input_tokens"],r["expected_output_tokens"],bool(r.get("natural"))


def token_hash(r):
    return sha256(",".join(map(str,r["output_ids"])).encode()).hexdigest()


def exact_reference(run, old_refs, fresh):
    cohort=run["cohort"]
    matches={}
    kinds=Counter()
    used=set()
    for ordinal,r in enumerate(cohort["rows"]):
        # Reference choice is fixed by case and physical pair, never an output match.
        same=[a for a in fresh if a["pair"][0]==run["pair"][0]
              and (a["case"]==run["case"] or (cohort.get("manifest_sha256") and
                   a["cohort"].get("manifest_sha256")==cohort["manifest_sha256"]))]
        if same:
            documents=defaultdict(set)
            for a in same:
                used.add(a["scope"])
                for x in a["cohort"]["rows"]:
                    if x["status"]=="OK" and request_key(x)==request_key(r):
                        documents[request_key(x)].add(token_hash(x))
            alternatives=documents[request_key(r)]
            key=("NO_REFERENCE" if not alternatives else "CONFLICTING_AR" if len(alternatives)>1 else
                 "EXACT_SAME_PAIR_AR" if r["status"]=="OK" and token_hash(r) in alternatives else "MISMATCH")
        else:
            key,src=comparison(r,old_refs)
            used.update(src)
        kinds[key]+=1
        matches[str(ordinal)]=key.startswith("EXACT")
    return dict(n=len(cohort["rows"]),exact=sum(matches.values()),labels=dict(kinds),
                sources=sorted(used),same_pair=bool(same) if cohort["rows"] else False,
                individually_exact=matches)


def paired_arm_check(group):
    values={}
    arm_pairs=[(group[0],x) for x in group[1:]]
    if len(group)==3:
        arm_pairs.append((group[1],group[2]))
    for reference,x in arm_pairs:
        sample=reference["cohort"]
        out=x["cohort"]
        same_seed=all(out[k]==sample[k] for k in ("arrival","arrival_seed","offset","qps"))
        paired=[(r,s) for i,(r,s) in enumerate(zip(sample["rows"],out["rows"]))
                if same_seed and same_logical_request(r,s,i)]
        eligible=[(r,s) for r,s in paired if r["status"]==s["status"]=="OK"]
        exact=sum(r["output_ids"]==s["output_ids"] and r["finish_reason"]==s["finish_reason"]
                  for r,s in eligible)
        def spec(r):
            d=r.get("speculative_decoding") or {}
            return tuple(d.get(k) for k in ("num_spec_steps","num_draft_tokens","num_accepted_draft_tokens"))
        spec_same=sum(spec(r)==spec(s) and None not in spec(r) for r,s in eligible)
        n=len(sample["rows"])
        values[reference["arm"]+"_to_"+x["arm"]]=dict(n=n,paired=len(paired),exact=exact,aggregate_spec_same=spec_same,
                              passed=exact==len(out["rows"])==n)
    return values


def affinity(r):
    cmd=r["lease"].get("command",())
    return cmd[2] if len(cmd)>2 and cmd[0]=="taskset" and cmd[1]=="-c" else None


def groups(cases,runs,physical,correct):
    by_case=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for m in runs:
        if m["scope"] in physical and physical[m["scope"]]["samples"]:
            by_case[m["case"]][m["pair"]][m["arm"]].append(m)
    output=[]
    for name in cases:
        for pair, options in by_case[name].items():
            if "a" not in options or "b" not in options:
                continue
            def run_qualified(x):
                return (physical[x["scope"]]["observer_gate"]["passed"]
                        and correct[x["scope"]]["exact"]==correct[x["scope"]]["n"])

            common_cpu=set.intersection(*(set(affinity(x) for x in candidates) for candidates in options.values()))
            matched_affinities=sorted(x for x in common_cpu if x)
            if matched_affinities:
                cpu=max(matched_affinities,key=lambda tag:sum(
                    any(affinity(x)==tag and run_qualified(x) for x in candidates)
                    for candidates in options.values()))
                options={arm:[x for x in candidates if affinity(x)==cpu]
                         for arm,candidates in options.items()}
            def adequate_copy_scope(x):
                samples=physical[x["scope"]]["samples"].values()
                return (run_qualified(x) and len(samples)>=16 and
                        sum(y.get("physical_complete",False) for y in samples)/len(samples)>=.95)

            prefer_copy=(name=="primary" and all(arm in options and
                any(adequate_copy_scope(x) for x in options[arm]) for arm in ("b","c")))
            # Preserve the first eligible common physical pair or disclose a diagnostic.
            # This preference does not use timings, byte counts, or effect signs.
            pools=[]
            for arm in ARCH:
                if arm not in options:
                    continue
                qualified=[x for x in options[arm] if run_qualified(x)]
                pool=qualified or options[arm]
                if arm=="c":
                    # Prefer an observed staging marker to a lookup-only
                    # pilot. Do not rank candidates by latency or effect sign.
                    with_staging=[x for x in pool if physical[x["scope"]]["activity_inventory"].get(
                        "linked_UM_EMBED_STAGE",0)>0]
                    pool=with_staging or pool
                if prefer_copy and arm in {"b","c"}:
                    pool=[x for x in pool if adequate_copy_scope(x)] or pool
                if prefer_copy and arm=="a" and qualified:
                    matching_observer=[x for x in qualified if adequate_copy_scope(x)]
                    pool=matching_observer or pool
                pools.append(pool)
            common_cpu=set.intersection(*(set(affinity(x) for x in candidates) for candidates in pools))
            if common_cpu and common_cpu!={None}:
                cpu=next(affinity(x) for x in pools[0] if affinity(x) in common_cpu and affinity(x))
                chosen=[next(x for x in pool if affinity(x)==cpu) for pool in pools]
            else:
                chosen=[pool[0] for pool in pools]
            common=set.intersection(*(set(physical[x["scope"]]["samples"]) for x in chosen))
            arm_checks=paired_arm_check(chosen)
            if not common or not all(v["paired"]==v["n"] for v in arm_checks.values()):
                continue
            prior_n=len(common)
            if prefer_copy:
                common={key for key in common if all(physical[x["scope"]]["samples"][key].get(
                    "physical_complete",False) for x in chosen if x["arm"] in {"b","c"} or
                        (x["arm"]=="a" and adequate_copy_scope(x)))}
                if not common:
                    continue
            selected=sorted(common,key=int)
            provenance={}
            cohort=chosen[0]["cohort"]
            for key in selected:
                i=int(key)
                r=cohort["rows"][i]
                provenance[key]=all(x["cohort"]["rows"][i]["output_ids"]==r["output_ids"] and
                                    correct[x["scope"]]["individually_exact"].get(key,False) for x in chosen)
            scopes={x["arm"]:x["scope"] for x in chosen}
            gate=all(physical[s]["observer_gate"]["passed"] for s in scopes.values())
            gold=all(correct[s]["exact"]==correct[s]["n"] for s in scopes.values())
            cpu_matched=len({affinity(x) for x in chosen})==1
            exact_subset=sum(provenance.values())
            status=("MEASURED_QUALIFIED" if gate and gold and all(v["passed"] for v in arm_checks.values())
                    and exact_subset==len(selected) and cpu_matched else
                    "DIAGNOSTIC_PROFILE" if not gate else
                    "DIAGNOSTIC_CORRECTNESS" if not gold or not all(v["passed"] for v in arm_checks.values()) else
                    "DIAGNOSTIC_AFFINITY")
            output.append(dict(case=name,pair=list(pair),scopes=scopes,full_three_arm=len(scopes)==3,
                               run_correctness=arm_checks,matched_exact_ar=exact_subset,
                               ordinals=selected,physical_gate=gate,status=status,
                               all_visible_n=prior_n,matched_peer_copy_events=prefer_copy,
                               cpu_affinity={x["arm"]:affinity(x) for x in chosen},
                               cpu_affinity_matched=cpu_matched))
    return output


def chosen_groups(all_groups):
    selected={}
    for g in all_groups:
        key=g["case"]
        rank=(g["status"]=="MEASURED_QUALIFIED",g["full_three_arm"])
        old=selected.get(key)
        if old is None or rank>(old["status"]=="MEASURED_QUALIFIED",old["full_three_arm"]):
            selected[key]=g
    return selected


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def legacy():
    rows=read_rows(OLD_CHARTS/"communication_requests.csv")
    cases={}
    names={"historic_1k1024":"confirm_bridge_1k1024_r2","historic_32k64":"dflash_k15_32k64_initial_only_bi"}
    for key,run in names.items():
        match=[r for r in rows if r["run"]==run and r["evidence"].startswith("QUALIFIED")]
        fields=("kv_extended_ms","kv_exposed_ms","dv_extended_remote_boundary_ms",
                "dv_unresolved_boundary_ms","dv_identified_net_separation_overhead_ms",
                "dv_remote_noncompute_boundary_ms","dv_v_to_d_noncompute_boundary_ms",
                "dv_d_to_v_noncompute_boundary_ms","kv_payload_bytes","remote_initial_feature_bytes",
                "remote_recurrent_feature_bytes","remote_proposal_bytes","remote_initial_actor_calls",
                "remote_observed_recurrent_calls","remote_recurrent_actor_calls","remote_rounds",
                "remote_recurrent_proposal_bytes","dv_narrow_messages_ms","dv_identified_coordination_ms",
                "dv_additional_external_coordination_ms")
        values={}
        for f in fields:
            vals=[float(r[f]) for r in match if r.get(f)]
            if len(vals)==len(match) and vals:
                values[f]=mean(vals)
        cases[key]=dict(run=run,n=len(match),qps=float(match[0]["qps"]) if match else None,
                        evidence="HISTORICAL_QUALIFIED_ACTOR",metrics=values)
    return cases


def get_model_row(s,arm,peer,nixl):
    total=sum(v for k,v in s["bytes"].items() if k in FIELDS and v is not None)
    if arm=="a":
        fit=nixl.get("fits",{}).get("64KiB_strided",{})
        variants=[("P_TO_DV",s["counts"]["nixl_read"],total,fit,"NIXL READ UCX; strided-page calibration","per_request")]
    else:
        fits=peer.get("fits",{})
        packed,proposal=s["bytes"]["packed_total"],s["bytes"]["proposals"]
        # Use measured unique submit shares, not request-level logical incidences.
        fw,bw=(fits.get("V_TO_D",{}).get("all_sizes",{}),
               fits.get("D_TO_V",{}).get("message_sizes",{}))
        v,d=s["counts"]["pv_to_d_submit_share"],s["counts"]["d_to_pv_submit_share"]
        variants=[("PV_TO_D",v,packed,fw,"Packed CUDA peer-copy","amortized"),
                  ("D_TO_PV",d,proposal,bw,"Proposal CUDA peer-copy","amortized"),
                  ("PV_TO_D",s["counts"]["p_to_d"]+s["counts"]["v_to_d"],
                   s["bytes"]["participating_full_packed_bytes"],fw,"Packed CUDA peer-copy","full_packet_incidence"),
                  ("D_TO_PV",s["counts"]["d_to_v"],s["bytes"]["participating_full_proposal_bytes"],
                   bw,"Proposal CUDA peer-copy","full_packet_incidence")]
    for lane,n,size,fit,path,view in variants:
        if fit.get("status")!="FITTED":
            yield dict(direction=lane,transport=path,bytes=size,transport_op_share=n,status="UNMEASURED",view=view)
            continue
        alpha,b=fit["startup_us"],fit["bandwidth_decimal_gb_s"]
        startup=n*alpha/1000
        data=size/(b*1e6)
        yield dict(direction=lane,transport=path,bytes=size,transport_op_share=n,status="CALCULATED",view=view,
                   alpha_us=alpha,bandwidth_GB_s=b,modeled_startup_ms=startup,
                   modeled_transmission_ms=data,modeled_comm_ms=startup+data)


def tables(raw,out,runs,physical,correct,selected, group_list):
    sweep,boundary,frequencies,volume,request,serving,embedding,inventory,models,link,deltas=(
        [],[],[],[],[],[],[],[],[],[],[])
    reverse={r["scope"]:r for r in runs}
    calibration={}
    micro=[]
    for k in ("peer","nixl"):
        candidates=sorted((raw/"runs").glob(f"{k}_micro*.json"))
        values=[read(path) for path in candidates]
        calibration[k]=values
        for x in values:
            micro.extend(dict(calibration_gpus=",".join(map(str,x["gpus"])))|r for r in x.get("rows",()))
    def transport(k,pair):
        values=calibration[k]
        same=[x for x in values if x["gpus"]==pair]
        return (same or values or [{}])[0]
    past=legacy()
    write(out/"legacy_reference.json",past)
    primary_details={}
    cases=read(raw/"sweep_lock.json")["cases"]
    for case,g in selected.items():
        peer,nixl=(transport(k,g["pair"]) for k in ("peer","nixl"))
        items={a:[physical[s]["samples"][k] for k in g["ordinals"]] for a,s in g["scopes"].items()}
        context=cases[case]
        cache={}
        for arm,samples in items.items():
            n=len(samples)
            v=dict(case=case,arm=arm,architecture=ARCH[arm],method=context["method"],k=context["k"],
                   qps=context["qps"],pair=",".join(map(str,g["pair"])),status=g["status"],
                   n=n,unique_documents=len({x["document"] for x in samples}),
                   scope=g["scopes"][arm],full_three_arm=g["full_three_arm"])
            expanded=avg(x["expanded_ns"]/1e6 for x in samples)
            l,h=ci(samples,lambda x:x["expanded_ns"]/1e6)
            bd=v|dict(expanded_ms=expanded,ci_low_ms=l,ci_high_ms=h,
                      previous_expanded_ms=avg(x.get("previous_expanded_ns") for x in samples),
                      previous_pure_recurrent_ns=avg(x.get("previous_recurrent_ns") for x in samples),
                      kv_exposed_ms=avg(x["exposed_kv_ns"]/1e6 if x["exposed_kv_ns"] is not None else None
                                       for x in samples),
                      kv_backend_service_ms=avg(x["kv_service_ns"]/1e6 if x["kv_service_ns"] is not None else None
                                                for x in samples),
                      physical_copy_service_ms=avg(x["physical_copy_service_ns"]/1e6
                            if x.get("physical_copy_service_ns") is not None else None for x in samples),
                      exposed_copy_attributed_ms=avg(x["physical_copy_ns"]/1e6
                            if x.get("physical_copy_ns") is not None else None for x in samples),
                      pure_cycles_mean=avg(x["pure_cycles"] for x in samples),
                      linked_cycles_mean=avg(x["linked_cycles"] for x in samples))
            if bd["previous_expanded_ms"] is not None:
                bd["previous_expanded_ms"]/=1e6
            boundary.append(bd)
            axis=context["axis"]
            sweep.append(bd|dict(axis=axis,input_tokens=samples[0]["input_tokens"],
                                output_tokens=samples[0]["output_tokens"],
                                streaming_attainment=avg(x["streaming_met"] for x in samples),
                                conventional_attainment=avg(x["conventional_met"] for x in samples)))
            volumes={k:avg(x["bytes"].get(k) for x in samples) for k in FIELDS}
            payload=sum(x for x in volumes.values() if x is not None)
            vl,vh=ci(samples,lambda r:sum(r["bytes"][k] for k in FIELDS if r["bytes"][k] is not None))
            vo=v|volumes|dict(payload_bytes=payload,
                payload_ci_low_bytes=vl,payload_ci_high_bytes=vh,
                transport_reported_bytes=payload if arm=="a" else None,
                physical_observed_bytes=avg(x.get("physical_copy_bytes") for x in samples),
                physical_copy_record_share_bytes=avg(x.get("physical_copy_share_bytes") for x in samples),
                coverage=("KV only; descriptors not measured" if arm=="a" else
                          "Packed fields plus alignment; shared fields attributed once"),
                physical_link_bytes=None)
            volume.append(vo)
            counts={k:avg(x["counts"].get(k) for x in samples) for k in
                    ("initial_handoff","p_to_d","v_to_d","d_to_v","embedding_requests",
                     "coalesced_embedding_fields","logical","nixl_read","peer_submits",
                     "transport_share","physical_experienced","physical_share","descriptors","blocking",
                     "cuda_stream_wait_submissions")}
            nl,nh=ci(samples,lambda r:r["counts"]["logical"])
            frequencies.append(v|counts|dict(logical_ci_low=nl,logical_ci_high=nh,physical_status=(
                "ENDPOINT_RESOLVED" if counts["physical_experienced"] is not None else "UNMEASURED"),
                blocking_status="UNMEASURED"))
            lease_run=reverse[g["scopes"][arm]]
            full=lease_run["cohort"]["summary"]
            complete_rows=lease_run["cohort"]["rows"]
            duration_s=max(x["done"] for x in complete_rows)-min(x["scheduled"] for x in complete_rows)
            window=max(complete_rows[int(k)]["done"] for k in g["ordinals"])-min(
                       complete_rows[int(k)]["scheduled"] for k in g["ordinals"])
            srv=v|dict(scope_kind="MATCHED_PROFILE",mode="batch-invariant",duration_s=window,
                ttft_p50_ms=quantile((x["ttft_ms"] for x in samples),.5),
                ttft_p95_ms=quantile((x["ttft_ms"] for x in samples),.95),
                tpot_p50_ms=quantile((x["tpot_ms"] for x in samples),.5),
                tpot_p95_ms=quantile((x["tpot_ms"] for x in samples),.95),
                e2e_p50_ms=quantile((x["e2e_ms"] for x in samples),.5),
                e2e_p95_ms=quantile((x["e2e_ms"] for x in samples),.95),
                burst_gap_p95_ms=quantile((x["burst_gap_p95_ms"] for x in samples),.95),
                streaming_met=sum(x["streaming_met"] for x in samples),
                conventional_met=sum(x["conventional_met"] for x in samples),
                streaming_goodput=sum(x["streaming_met"] for x in samples)/window,
                conventional_goodput=sum(x["conventional_met"] for x in samples)/window,
                output_tok_s=sum(x["output_tokens"] for x in samples)/window,
                full_run_n=full["offered"],full_run_duration_s=duration_s,full_run_output_tok_s=full["output_tok_s"])
            serving.append(srv)
            pieces={}
            for kind,labels in (("direction",DIRECTIONS),("cost",COSTS)):
                vals={}
                for component in labels:
                    score=avg(x[kind].get(component) for x in samples)
                    vals[component]=None if score is None else score/1e6
                if abs(sum(y for y in vals.values() if y is not None)-expanded)>1e-6:
                    raise ValueError(f"The {kind} partition does not close: {v}")
                pieces[kind]=vals
            audit_path=lease_run["folder"]/"embedding_runtime.json"
            audit=read(audit_path) if audit_path.is_file() else {}
            if audit:
                memory=lease_run["folder"]/"device_memory.json"
                mem_rows=read(memory)["rows"] if memory.is_file() else []
                draft_gpu=lease_run["pair"][1]
                profile_window=physical[g["scopes"][arm]]["clock_window_ns"]
                peak=max((x["memory_used_bytes"] for x in mem_rows if x["gpu"]==draft_gpu
                          and profile_window[0]<=round(x["monotonic"]*1e9)<=profile_window[1]),default=None)
                lookup_count=counts["peer_submits"]/2
                embedding.append(v|dict(draft_embedding_parameter_bytes=audit["resident_embedding_weight_bytes"],
                    draft_parameter_storage_bytes=audit["resident_after_bytes"],
                    verified_weight_bytes=audit["weight_bytes"],staging_bytes=audit.get("draft_staging_bytes",0),
                    peak_sampled_draft_vram_bytes=peak,
                    embedding_vectors_mean_bytes=volumes["embedding_vectors"],
                    # DFlash native query lookup is one model call per frame;
                    # EAGLE3 is autoregressive and this count is not inferred.
                    dflash_query_lookup_frames=lookup_count if context["method"]=="dflash" else None,
                    extra_transport_sends=0 if arm=="c" else None,
                    logical_vector_fields=counts["coalesced_embedding_fields"],
                    attributed_embedding_ms=pieces["direction"]["additional_embedding"],
                    sample_equal=audit["sample_embedding_exact"],sample_token_ids=audit["sample_ids"],
                    draft_head_unchanged=audit["draft_head_same_storage"]))
            for sample in samples:
                rkey=str(sample["ordinal"])
                ar_match=correct[g["scopes"][arm]]["individually_exact"].get(rkey)
                a_matched=physical[g["scopes"]["a"]]["samples"][rkey]["output_sha256"]==sample["output_sha256"]
                request.append(v|sample|dict(exact_target_ar=ar_match,exact_a_output=a_matched)
                    |{f"byte_{k}":sample["bytes"].get(k) for k in FIELDS}
                    |{f"count_{k}":z for k,z in sample["counts"].items()}
                    |{f"direction_{k}_ms":z/1e6 if z is not None else None for k,z in sample["direction"].items()}
                    |{f"cost_{k}_ms":z/1e6 if z is not None else None for k,z in sample["cost"].items()})
            cache[arm]=dict(scope=v,expanded=bd,volume=vo,counts=counts,serving=srv,parts=pieces,audit=audit)
            modeled=defaultdict(list)
            for sample in samples:
                for item in get_model_row(sample,arm,peer,nixl):
                    modeled[item["direction"],item["view"]].append(item)
            for (lane,view),values in modeled.items():
                first=values[0]
                models.append(v|dict(direction=lane,view=view,transport=first["transport"],model_status=first["status"],
                    calibration_gpus=",".join(map(str,(nixl if arm=="a" else peer).get("gpus",()))),
                    alpha_us=first.get("alpha_us"),bandwidth_GB_s=first.get("bandwidth_GB_s"),
                    bytes=avg(x["bytes"] for x in values),transport_op_share=avg(x["transport_op_share"] for x in values),
                    modeled_startup_ms=avg(x.get("modeled_startup_ms") for x in values),
                    modeled_transmission_ms=avg(x.get("modeled_transmission_ms") for x in values),
                    modeled_comm_ms=avg(x.get("modeled_comm_ms") for x in values),expanded_ms=expanded))
        if case=="primary":
            primary_details=cache
        if "b" in items and "c" in items:
            bb,cc=items["b"],items["c"]
            paired=[dict(document=b["document"],expanded_off_minus_on_ms=(c["expanded_ns"]-b["expanded_ns"])/1e6,
                         vector_load_bytes=c["bytes"]["embedding_vectors"],
                         logical_off_minus_on=c["counts"]["logical"]-b["counts"]["logical"],
                         coalesced_bonus_fields=c["counts"]["coalesced_embedding_fields"],
                         same_spec_count=b["round_count"]==c["round_count"],
                         ttft_off_minus_on_ms=c["ttft_ms"]-b["ttft_ms"],
                         tpot_off_minus_on_ms=(c["tpot_ms"]-b["tpot_ms"]
                                                if c["tpot_ms"] is not None and b["tpot_ms"] is not None else None),
                         e2e_off_minus_on_ms=c["e2e_ms"]-b["e2e_ms"])
                    for b,c in zip(bb,cc,strict=True)]
            row=dict(case=case,n=len(paired),status=g["status"],b=g["scopes"]["b"],c=g["scopes"]["c"],
                     same_spec_count=sum(x["same_spec_count"] for x in paired))
            for metric in ("expanded_off_minus_on_ms","vector_load_bytes","logical_off_minus_on",
                           "coalesced_bonus_fields","ttft_off_minus_on_ms","tpot_off_minus_on_ms",
                           "e2e_off_minus_on_ms"):
                l,h=ci(paired,lambda x:x[metric])
                row.update({metric:avg(x[metric] for x in paired),metric+"_ci_low":l,metric+"_ci_high":h})
            deltas.append(row)

    # Round count and acceptance are observational. Use the ON arm for a
    # common bin assignment, and never group by three different outcomes.
    chosen=selected.get("primary")
    if chosen and "b" in chosen["scopes"]:
        ref=physical[chosen["scopes"]["b"]]["samples"]
        for name,key,width,unit in (("acceptance","acceptance",.2,100),("round","round_count",40,1)):
            bins=defaultdict(list)
            for i in chosen["ordinals"]:
                val=ref[i].get(key)
                if val is not None:
                    index=min(int(val/width),4) if name=="acceptance" else int(val/width)
                    bins[index].append(i)
            for index,ids in bins.items():
                for arm,scope in chosen["scopes"].items():
                    rows=[physical[scope]["samples"][i] for i in ids]
                    l,h=ci(rows,lambda r:r["expanded_ns"]/1e6)
                    sweep.append(dict(axis=name,case="primary",arm=arm,method=rows[0]["method"],
                        k=rows[0]["k"],qps=rows[0]["qps"],status=chosen["status"],n=len(ids),
                        unique_documents=len({x["document"] for x in rows}),expanded_ms=avg(x["expanded_ns"]/1e6
                        for x in rows),ci_low_ms=l,ci_high_ms=h,bin_lo=index*width*unit,bin_hi=(index+1)*width*unit,
                        bin_center=avg(ref[i][key]*unit for i in ids),grouping_arm="b"))
    direction,cost=[],[]
    for item in boundary:
        case,arm=item["case"],item["arm"]
        g=selected[case]
        rows=[physical[g["scopes"][arm]]["samples"][i] for i in g["ordinals"]]
        for kind,fs,table in (("direction",DIRECTIONS,direction),("cost",COSTS,cost)):
            for f in fs:
                y=avg(r[kind].get(f) for r in rows)
                ms=None if y is None else y/1e6
                table.append(item|dict(component=f,mean_ms=ms,attributed_fraction=(
                    ms/item["expanded_ms"] if ms is not None and item["expanded_ms"] else None),
                    identification="UNMEASURED" if ms is None else "PARTITIONED"))
    for run in runs:
        if run["phase"]!="clean" or run["arm"] not in ARCH:
            continue
        s=run["cohort"]["summary"]
        if not s:
            continue
        strict,regular=0,0
        for r in run["cohort"]["rows"]:
            if r["status"]!="OK" or not r.get("sse_done") or r["finish_reason"] not in ("stop","length"):
                continue
            m=bench.request_metrics(r)
            args=(r,m["ttft_ms"],m["tpot_ms"],m["e2e_ms"],bench.percentile(m["positive_delivery_gaps_ms"],.95))
            strict+=slo_met(*args,streaming=True)
            regular+=slo_met(*args,streaming=False)
        serving.append(dict(case=run["case"],arm=run["arm"],architecture=ARCH[run["arm"]],scope=run["scope"],
            scope_kind="FULL_CLEAN",mode="general-serving",n=s["offered"],completed=s["completed"],
            ttft_p50_ms=s["ttft_ms"].get("p50"),ttft_p95_ms=s["ttft_ms"].get("p95"),
            tpot_p50_ms=s["tpot_ms"].get("p50"),tpot_p95_ms=s["tpot_ms"].get("p95"),
            e2e_p50_ms=s["e2e_ms"].get("p50"),e2e_p95_ms=s["e2e_ms"].get("p95"),
            output_tok_s=s["output_tok_s"],duration_s=s["first_arrival_to_drain_s"],
            streaming_met=strict,streaming_goodput=strict/s["first_arrival_to_drain_s"],
            conventional_met=regular,conventional_goodput=regular/s["first_arrival_to_drain_s"],
            status="MEASURED_CLEAN_SCREEN"))
    for arm,group in primary_details.items():
        for component in FIELDS:
            x=group["volume"][component]
            inventory.append(dict(arm=arm,architecture=ARCH[arm],component=component,
                source_role=("P" if arm=="a" else "D" if component=="proposals" else "PV"),
                dest_role=("DV" if arm=="a" else "PV" if component=="proposals" else "D"),
                payload_bytes_per_request=x,evidence=(group["scope"]["status"] if x is not None and x else
                    "UNMEASURED" if x is None else "NO_REQUEST_PAYLOAD_OBSERVED_OR_LOCAL"),
                fraction_measured_payload=x/group["volume"]["payload_bytes"]
                if x is not None and group["volume"]["payload_bytes"] else None))
    for run in runs:
        scope=run["scope"]
        snap=raw/"runs"/f"{scope}.nvlink.json"
        if run["phase"]=="clean" and run["arm"] in ARCH and snap.is_file():
            result=nvlink_window(read(snap),run["cohort"])
            if result:
                link.append(dict(case=run["case"],arm=run["arm"],scope=scope,pair=run["pair"])|result)
    for case in cases:
        group=selected.get(case,{})
        for arm in ARCH:
            if arm not in group.get("scopes",{}):
                explicitly_unsupported=arm=="c" and cases[case]["method"]=="eagle3"
                sweep.append(dict(case=case,axis=cases[case]["axis"],arm=arm,method=cases[case]["method"],
                                  k=cases[case]["k"],qps=cases[case]["qps"],n=0,
                                  status="HOLD_RUNTIME" if explicitly_unsupported else "NOT_RUN_OR_UNMATCHED"))
    for name,rows in (
        ("request_level_accounting",request),("architecture_data_inventory",inventory),
        ("expanded_boundary_breakdown",boundary),("direction_breakdown",direction),("cost_type_breakdown",cost),
        ("communication_volume",volume),("communication_count",frequencies),("embedding_on_off_comparison",embedding),
        ("six_factor_sweep",sweep),("communication_microbenchmark",micro),("communication_model_summary",models),
        ("online_serving_results",serving),("nvlink_window_bytes",link),("matched_embedding_deltas",deltas)):
        csv_write(out/(name+".csv"),rows or [dict(status="NOT_RUN")])
    live={}
    for run in runs:
        path=run["folder"]/"live_embedding_equality.jsonl"
        if path.is_file():
            measures=list(json_lines(path))
            live[run["scope"]]=dict(comparisons=len(measures),exact=sum(x["exact"] for x in measures),
                query_rows=sum(x["real_queries"] for x in measures),
                prefill_batches=sum(x["contains_prefill"] for x in measures),
                served_request_ids_verified=all(x.get("served_request_ids_verified") for x in measures),
                data_match_only=True,status="DIAGNOSTIC_NOT_TIMED")
    write(out/"correctness_receipts.json",dict(gold=correct,live_embedding=live,
        pairs=[{k:g[k] for k in ("case","pair","run_correctness","matched_exact_ar","scopes","status")}
               for g in group_list],
        semantics="Full token IDs and finish reasons. Aggregate acceptance counts, not per-round proposal equality."))
    write(out/"profiling_qualification.json",{k:{f:v.get(f) for f in
          ("observer_gate","activity_inventory","clock_window_ns","packet_count","kv_layout","pair","error",
           "kernel_active_fraction_by_uuid","nixl_copy_audit")}
          for k,v in physical.items()})
    actual_runs=[]
    for r in runs:
        sc=r["scope"]
        p=physical.get(sc,{})
        samples=list(p.get("samples",{}).values())
        summary=(r["cohort"] or {}).get("summary",{})
        actual_runs.append(dict(scope=sc,case=r["case"],arm=r["arm"],phase=r["phase"],pair=r["pair"],
            lease_status=r["lease"].get("status"),profile_passed=p.get("observer_gate",{}).get("passed"),
            capture_n=len(samples),correct_ar=correct.get(sc,{}).get("exact"),
            correct_ar_n=correct.get(sc,{}).get("n"),expanded_ms=avg(x["expanded_ns"]/1e6 for x in samples),
            logical=avg(x["counts"]["logical"] for x in samples),
            payload_bytes=avg(sum(x["bytes"][k] for k in FIELDS if x["bytes"][k] is not None) for x in samples),
            ttft_p95_ms=summary.get("ttft_ms",{}).get("p95"),
            tpot_p95_ms=summary.get("tpot_ms",{}).get("p95"),
            e2e_p95_ms=summary.get("e2e_ms",{}).get("p95"),
            diagnostic_error=p.get("error") or p.get("observer_gate",{}).get("reason")))
    csv_write(out/"all_run_observations.csv",actual_runs or [dict(status="NOT_RUN")])
    write(out/"selection.json",dict(selected=selected,groups=group_list,primary=primary_details,
        ordered_runs=[dict(scope=r["scope"],case=r["case"],arm=r["arm"],mode=r["phase"],pair=r["pair"],
                           lease_status=r["lease"].get("status")) for r in runs]))
    if chosen:
        clocks={a:physical[s].get("timelines",{}) for a,s in chosen["scopes"].items()}
        common=set(chosen["ordinals"]).intersection(*(set(x) for x in clocks.values()))
        if common:
            ord_id=min(common,key=int)
            excerpts={arm:vs[ord_id] for arm,vs in clocks.items()}
            sub=out/"raw_traces"
            sub.mkdir()
            write(sub/"measured_timeline.json",dict(case="primary",ordinal=ord_id,arms=excerpts,
                scopes=chosen["scopes"],pair=chosen["pair"],status=chosen["status"]),compact=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=RAW)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    cases=read(a.raw/"sweep_lock.json")["cases"]
    runs=mapper(a.raw,cases)
    obs=observations(a.raw,runs,a.workers)
    old_refs=a.raw/"legacy_ar"
    refs=references(old_refs if old_refs.exists() else OLD)
    check=[r for r in runs if r["arm"]=="ar" and r["cohort"] and r["cohort"]["rows"]]
    correct={r["scope"]:exact_reference(r,refs,check) for r in runs if r["cohort"] and r["arm"] in ARCH}
    group_list=groups(cases,runs,obs,correct)
    tables(a.raw,a.out,runs,obs,correct,chosen_groups(group_list),group_list)


if __name__=="__main__":
    main()
