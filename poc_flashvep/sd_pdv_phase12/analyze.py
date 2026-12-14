"""Join measured GPU work, Native batch observations, and qualification receipts."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from ..sd_pdv_phase2.activity import DTYPE, intersection_intervals, merge, span
from ..sd_pdv_phase6.account import qualified_cohort
from ..sd_pdv_phase7.common import digest, read, write


def csv_out(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)


def height(rows, q=.5):
    return float(np.quantile(rows,q))


def from_activity(path):
    activity = path.with_name(path.name.replace('.timing.json','.activity.csv'))
    markers = path.with_name(path.name.replace('.timing.json','.markers.json'))
    if not (activity.exists() and markers.exists()):
        return {}, [], {'evidence':'NOT_RUN'}
    labels = {int(k):v for k,v in read(markers)['labels'].items()}
    raw = np.loadtxt(activity,dtype=DTYPE,delimiter=',',skiprows=1,ndmin=1)
    faults = raw[raw['kind']==b'Z']
    statuses = dict(loss=int(faults['start'].sum()),invalid=int(faults['end'].sum()),
                    error=int(faults['extra'].sum()),source_sha256=digest(activity))
    if len(faults)!=1 or any(statuses[n] for n in ('loss','invalid','error')):
        return {}, [], statuses | {'evidence':'HOLD_CUPTI_RECORDS'}
    matches=defaultdict(set)
    for r in raw[raw['kind']==b'E']:
        matches[int(r['corr'])].add(int(r['extra']))
    grouped = defaultdict(list)
    untagged = invalid = 0
    for r in raw[raw['kind']==b'K']:
        if r['end'] <= r['start'] or r['start'] == 0:
            invalid += 1
            continue
        joined = matches[int(r['corr'])]
        if len(joined)!=1 or next(iter(joined)) not in labels:
            untagged += 1
            continue
        mark=labels[next(iter(joined))]
        grouped[mark['mode'],int(mark['rep']),mark['role']].append(r)
    totals=defaultdict(list)
    events=[]
    for mode,rep in sorted(set((m,r) for m,r,_ in grouped)):
        both={s:grouped.get((mode,rep,s),[]) for s in ('D','V')}
        roles=[s for s,rows in both.items() if rows]
        timed=[r for rows in both.values() for r in rows]
        first=min(int(r['start']) for r in timed)
        by_stream=defaultdict(list)
        for role,rows in both.items():
            for r in rows:
                l,h,dev,stream=map(int,(r['start'],r['end'],r['device'],r['stream']))
                by_stream[role,dev,stream].append((l,h))
                events.append(dict(mode=mode,repeat=rep,role=role,gpu_local_id=dev,
                    stream=stream,start_ns=l,end_ns=h,offset_ns=l-first,graph=int(r['graph']),
                    duration_ns=h-l,case=path.name.removesuffix('.timing.json'), run=path.parent.name))
        unions={k:merge([np.asarray(v,dtype='i8')]) for k,v in by_stream.items()}
        concurrent=[]
        distinct_stream_pairs=0
        for (x,d,s),aa in unions.items():
            if x!='D':
                continue
            for (y,e,t),bb in unions.items():
                if y=='V' and d==e and s!=t:
                    concurrent.append(intersection_intervals(aa,bb))
                    distinct_stream_pairs+=1
        width=max(int(r['end']) for r in timed)-first
        totals[mode].append(dict(rep=rep, distinct_stream_pairs=distinct_stream_pairs,roles=roles,
            valid=len({int(r['device']) for r in timed})==1 and bool(roles),
            d_count=len(both['D']),v_count=len(both['V']),
            draft_kernel_union_ms=span(merge([v for k,v in unions.items() if k[0]=='D']))/1e6,
            verify_kernel_union_ms=span(merge([v for k,v in unions.items() if k[0]=='V']))/1e6,
            observed_overlap_ms=span(merge(concurrent))/1e6,
            kernel_timeline_ms=width/1e6))
    return totals,events,statuses | dict(invalid_kernel=invalid,untagged_kernels=untagged,
                    tagged_kernels=len(events),expected_markers=len(labels),
                    assigned_markers=len(grouped),evidence='CUPTI_KERNEL_INTERVALS')


def by_mode(trials):
    k = defaultdict(dict)
    for r in trials:
        if r['prequeued'] and r['exact']:
            k[r['mode']][r['rep']] = r
    return k


def replay_stats(path):
    d=read(path)
    plan_path=path.parents[2]/'plans'/(path.parent.name+'.json')
    invocation=read(plan_path)['command'] if plan_path.is_file() else []
    bi='VLLM_BATCH_INVARIANT=1' in invocation
    clean, profiled, after=map(by_mode,(d['clean'],d['profiled'],d['after']))
    traces,events,receipt=from_activity(path)
    exact=all(r['exact'] for phase in ('clean','profiled','after') for r in d[phase])
    common=dict(case=path.name.removesuffix('.timing.json'),run=path.parent.name, algorithm=d['algorithm'],k=d['k'],
              batch_invariant=bi,
              priority=d['priority'],d_batch=d['meta']['D']['batch'],v_batch=d['meta']['V']['batch'],
              d_context=int(height(d['meta']['D']['input_lengths'])),
              v_context=int(height(d['meta']['V']['input_lengths'])),
              d_queries=d['meta']['D']['queries'],v_queries=d['meta']['V']['queries'],
              exact_stage_outputs=exact,source_sha256=digest(path), peak_allocated_bytes=d['peak_allocated_bytes'])
    results=[]
    for mode in ('C_DV','C_VD'):
        modes=('D','V','DV','VD',mode)
        complete=sorted(set.intersection(*(set(clean[key]) for key in modes)))
        if not complete:
            results.append(common | dict(mode=mode, evidence='HOLD_CUDA_TIMING',clean_pairs=0))
            continue
        get=lambda phase,key,metric: np.array([r[metric] for r in phase[key].values()])
        base={m:np.array([clean[m][i]['makespan_ms'] for i in complete]) for m in modes}
        direct = min(('DV','VD'), key=lambda m: height(base[m]))
        seqs=base['D']+base['V']
        rng=np.random.default_rng(120731)
        ids=rng.integers(len(complete),size=(3000,len(complete)))
        ratios=1-np.median(base[mode][ids],axis=1)/np.median(seqs[ids],axis=1)
        component={s:height([clean[mode][i]['offsets_ms'][s][1]-clean[mode][i]['offsets_ms'][s][0]
                             for i in complete]) for s in ('D','V')}
        observer = {m:height(get(profiled,m,'makespan_ms'))/height(base[m])-1 for m in (direct,mode) if profiled[m]}
        drift = {m:height(get(after,m,'makespan_ms'))/height(base[m])-1 for m in modes if after[m]}
        physical=[r for r in traces.get(mode,[]) if r['valid'] and set(r['roles'])=={'D','V'}]
        max_gaps=max((abs(x) for x in observer.values()),default=float('inf'))
        t_expected=sum(1 for r in d['profiled'] if r['mode']==mode)
        physical_valid=bool(t_expected and len(physical)==t_expected and not receipt.get('invalid_kernel')
            and receipt.get('tagged_kernels') and receipt.get('assigned_markers')==receipt.get('expected_markers'))
        observers_ok=len(observer)==2 and max_gaps<=.05
        drift_ok=len(drift)==5 and max(map(abs,drift.values()))<=.05
        overlap_samples=[r['observed_overlap_ms'] for r in physical]
        overlap=max(overlap_samples,default=0)>0
        evidence=('QUALIFIED_OFFLINE_PAIR' if exact and len(complete)>=8 and physical_valid and observers_ok and drift_ok
                  else 'MEASURED_TIMING_PHYSICAL_DIAGNOSTIC' if exact and len(complete)>=8 and drift_ok
                  else 'DIAGNOSTIC_OR_HOLD')
        seq=height(seqs)
        conc=height(base[mode])
        actual=height(base[direct])
        results.append(common | dict(mode=mode, clean_pairs=len(complete),d_ms=height(base['D']),v_ms=height(base['V']),
                    sequential_sum_ms=seq,measured_serial_mode=direct,measured_serial_ms=actual,concurrent_ms=conc,
                    reduction_pct=100*(1-conc/seq),serial_reduction_pct=100*(1-conc/actual),
                    reduction_ci_low_pct=100*height(ratios,.025),reduction_ci_high_pct=100*height(ratios,.975),
                    draft_slowdown=component['D']/height(base['D']),verify_slowdown=component['V']/height(base['V']),
                    ideal_no_interference_bound_pct=100*min(height(base['D']),height(base['V']))/seq,
                    observer_max_abs_pct=100*max_gaps if observer else None,
                    clean_drift_max_abs_pct=100*max(map(abs,drift.values()),default=0),
                    physical_pairs=len(physical),physical_no_loss=physical_valid,
                    physical_overlap_ms=height(overlap_samples) if overlap_samples else None,
                    physical_overlap_max_ms=max(overlap_samples,default=None),
                    physical_overlap_pairs=sum(v>0 for v in overlap_samples),
                    d_kernel_union_ms=height([r['draft_kernel_union_ms'] for r in physical]) if physical else None,
                    v_kernel_union_ms=height([r['verify_kernel_union_ms'] for r in physical]) if physical else None,
                    physical_makespan_ms=height([r['kernel_timeline_ms'] for r in physical]) if physical else None,
                    g0_concurrency=exact and physical_valid and overlap,
                    numeric_10pct_candidate=(evidence=='QUALIFIED_OFFLINE_PAIR' and overlap and
                                             min(1-conc/seq,1-conc/actual)>=.10 and height(ratios,.025)>0),
                    evidence=evidence))
    resources=[common|w|dict(resource_evidence=d['resource_status']) for w in d.get('resource_windows',[])]
    return results, events, resources, receipt


def native_shapes(run):
    plan=read(run/'plan.json')
    decode,=[s['gpu'] for s in plan['servers'] if s['role']=='d']
    log=run/f'events-{decode}.jsonl'
    if not log.exists():
        return [],[],[]
    batches=[]
    clocks=[]
    with log.open() as f:
        for line in f:
            row=json.loads(line)
            if row['e']=='batch':
                batches.append(row)
            if row['e']=='clock':
                clocks.append(row)
    shape_rows=[]
    configurations=[]
    receipts=[]
    for f in sorted(run.glob('0*_1.json')):
        triple=[f.with_name(f.name.removesuffix('_1.json')+f'_{i}.json') for i in (0,1,2)]
        if not all(p.exists() for p in triple):
            continue
        active, gate=qualified_cohort(run,f)
        if not active.get('summary'):
            continue
        rows=active['rows']
        indexes={r['emitter_id']:r for r in rows if r.get('emitter_id')}
        begin,end=active.get('window') or [active['zero'],max(r['done'] for r in rows)]
        selected=[r for r in batches if int(begin*1e9)<=r['t']<=int(end*1e9)]
        mapped={}
        for request in list(dict.fromkeys(req for b in selected for req in b['ids'])):
            aliases=[x for x in (request,*[request.rsplit('-',j)[0] for j in (1,2)]) if x in indexes]
            if len(aliases)>1:
                raise ValueError(f'Ambiguous request ID in {f.name}')
            if aliases:
                mapped[request]=indexes[aliases[0]]
        by=Counter()
        ctx=defaultdict(list)
        missed=0
        k=active['k']
        for r in selected:
            observed=[mapped.get(i) for i in r['ids']]
            matched=all(x is not None for x in observed)
            if not matched:
                missed+=1
                continue
            v=sum(1 for f,x in zip(r['prefill'],r['candidates']) if not f and x>0)
            stage=('FULL_VERIFY' if not any(r['prefill']) and v==len(observed) and all(x==k for x in r['candidates'])
                   else 'MIXED_OR_PARTIAL_DECODE' if v else 'PREFILL_OR_AR')
            b=len(observed)
            positions=[int(t)+int(q) for t,q in zip(r['position'],r['scheduled'])]
            # Allow generation to increase the observed context beyond the prompt length.
            key=(stage,b,sum(r['scheduled']))
            by[key]+=1
            ctx[key].extend(positions)
        exact_coverage=(len(selected)>0 and missed==0 and bool(clocks)
                        and all(x['clock']=='CLOCK_MONOTONIC' for x in clocks))
        obs=f'{run.parent.name}/{f.name}'
        evidence='QUALIFIED_NATIVE_SHAPE' if gate['passed'] and exact_coverage else 'NATIVE_SHAPE_DIAGNOSTIC'
        basic=dict(scope=obs,algorithm=active['method'],k=k,workload=active['workload'],qps=active['qps'],
                   batch_invariant=any(w['env'].get('VLLM_BATCH_INVARIANT')=='1' for w in plan['servers']),
                   offered=len(rows),capture_s=end-begin,native_batches=len(selected),unmatched_batches=missed,
                   source_sha256=digest(f),evidence=evidence)
        for key,count in sorted(by.items()):
            stage,b,q=key
            shape_rows.append(basic | dict(stage=stage,batch=b,query_tokens=q,count=count,
                               fraction=count/max(1,len(selected)),context_min=min(ctx[key]),
                               context_p50=height(ctx[key]),context_p95=height(ctx[key],.95),context_max=max(ctx[key])))
        configurations.append(basic | dict(full_verify_batches=sum(n for (s,_,_),n in by.items() if s=='FULL_VERIFY'),
                         observed_requests=len({r['emitter_id'] for r in mapped.values()}),
                         batch_mean=sum(b*x for (_,b,_),x in by.items())/max(1,sum(by.values())),
                         candidate_split_count=sum(x for (s,b,_),x in by.items() if s=='FULL_VERIFY' and b>=2)))
        receipts.append(basic | dict(observer_gate=gate,exact_stage_trace_coverage=exact_coverage))
    return shape_rows,configurations,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir()
    data=[]
    ev=[]
    gpm=[]
    gross=[]
    nat=[]
    ctr=[]
    nq=[]
    for f in sorted(a.raw.glob('runs/*/*.timing.json')):
        measured,events,resources,q=replay_stats(f)
        data.extend(measured)
        ev.extend(events)
        gpm.extend(resources)
        gross.append(dict(run=f.parent.name,case=f.name,receipt=q))
    for run in sorted(a.raw.glob('runs/native*/pd')):
        dist,counts,receipts=native_shapes(run)
        nat.extend(dist)
        ctr.extend(counts)
        nq.extend(receipts)
    csv_out(a.out/'overlap_headroom.csv',data)
    csv_out(a.out/'concurrent_kernel_events.csv',ev)
    csv_out(a.out/'dv_resource_profile.csv',gpm)
    csv_out(a.out/'serving_shape_distribution.csv',nat)
    csv_out(a.out/'native_capture_summary.csv',ctr)
    write(a.out/'qualification_receipts.json',dict(native=nq,replay=gross,
          shape_policy='Native split-count is a necessary bound, not observed independent D/V readiness.'))
    print(f'{len(data)} replay rows, {len(ev)} labeled kernel intervals, {len(nq)} native cohorts.',flush=True)


if __name__=='__main__':
    main()
