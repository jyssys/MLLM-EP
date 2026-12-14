"""Account for observed state, physical handoffs, and clean serving separately."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean, median

from ..pd_prefill_acceleration_composability.benchmark import percentile, request_metrics
from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase8.serving import worker_queues
from ..sd_pdv_phase11.evaluation import stability, speculate
from .campaign import RAW


def csv_write(path, rows):
    if not rows:
        rows = [dict(evidence='NOT_RUN')]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def compare(reference, treatment):
    def key(row):
        return row['id'], row['prompt_sha256'], row['expected_output_tokens']

    a = {key(r):r for r in reference.get('rows',[])}
    b = {key(r):r for r in treatment.get('rows',[])}
    if len(a)!=len(reference.get('rows',[])) or len(b)!=len(treatment.get('rows',[])):
        raise ValueError('The exact-output comparison has duplicate request keys.')
    common = a.keys() & b.keys()
    equality = [a[k]['status']==b[k]['status']=='OK' and a[k]['output_ids']==b[k]['output_ids']
                and a[k].get('finish_reason')==b[k].get('finish_reason')
                for k in common]
    return dict(matched=len(common), exact=sum(equality), reference_n=len(a), candidate_n=len(b),
                passed=bool(common and len(common)==len(a)==len(b) and all(equality)))


def satisfies(row, metrics, ttft, tpot, burst):
    gap=percentile(metrics['positive_delivery_gaps_ms'],.95)
    return bool(row['status']=='OK'
                and metrics['ttft_ms'] is not None and metrics['ttft_ms']<=ttft
                and metrics['tpot_ms'] is not None and metrics['tpot_ms']<=tpot
                and gap is not None and gap<=burst
                and metrics['e2e_ms']<=5000+33*row['expected_output_tokens'])


def performance(value):
    rows=value['rows']
    m = [(r,request_metrics(r)) for r in rows if r['status']=='OK']
    zero=value['zero']
    span=max(r['done'] for r in rows)-zero
    wall=max(r['scheduled'] for r in rows)-zero
    stable = stability(value)
    s=dict(offered=len(rows), completed=len(m),arrival_seconds=wall,span_seconds=span,
           achieved_req_s=len(m)/span, committed_tokens_s=sum(len(r['output_ids']) for r,_ in m)/span)
    s.update({k:stable[k] for k in ('stable','queue_growth_req_s','achieved_steady_req_s',
                                 'scheduled_steady_req_s','mean_outstanding')})
    s.update(speculate(rows))
    queues, skipped = worker_queues(value)
    s['queue_samples_unusable']=skipped
    for role, values in queues.items():
        s.update({f'{role}_queue_{name}':number for name,number in values.items()})
    fixed=('ttft_ms','tpot_ms','e2e_ms','p_http_ms','emitter_to_first_ms')
    def quant(name, series):
        series=[v for v in series if v is not None]
        for p in (50,95,99):
            s[f'{name}_p{p}']=percentile(series,p/100)
        s[f'{name}_mean']=mean(series) if series else None
    for name in fixed:
        quant(name,[x[name] for _,x in m])
    quant('positive_burst_gap_ms',[percentile(x['positive_delivery_gaps_ms'],.95) for _,x in m])
    quant('output_tokens',[len(r['output_ids']) for r,_ in m])
    s['natural_eos']=sum(r.get('natural',False) and r.get('finish_reason')=='stop' for r,_ in m)
    failures=dict(ttft=0,tpot=0,e2e=0,burst=0,completion=len(rows)-len(m))
    for r,x in m:
        for name,val,max_ in (('ttft',x['ttft_ms'],2000),('tpot',x['tpot_ms'],10),
                              ('e2e',x['e2e_ms'],5000+33*r['expected_output_tokens']),
                              ('burst',percentile(x['positive_delivery_gaps_ms'],.95),100)):
            failures[name]+=val is None or val>max_
    s.update({f'strict_{k}_violations':count for k,count in failures.items()})
    for label,t,p,g in (('strict',2000,10,100),('conventional',5000,33,150)):
        ok=sum(satisfies(r,x,t,p,g) for r,x in m)
        if not any(r.get('diagnostic') for r in rows):
            s.update({f'{label}_pass':ok, f'{label}_attainment':ok/len(rows),
                      f'{label}_goodput':ok/span,
                      f'{label}_feasible':stable['stable'] and ok/len(rows)>=.90})
    def outstanding(frac):
        at=zero+wall*frac
        return sum(r['scheduled']<=at<r['done'] for r in rows)
    s.update(backlog_at_25pct=outstanding(.25),backlog_at_75pct=outstanding(.75),
             backlog_at_last_arrival=outstanding(1), observed_arrival_rate=(len(rows)-1)/wall if wall else None)
    return s


def qualification(arms):
    if len(arms)!=3 or any(not a.get('summary') for a in arms):
        return dict(passed=False, reason='INCOMPLETE_MATCHED_WINDOW')
    a,p,b=arms
    same=compare(a,p)['passed'] and compare(a,b)['passed']
    metrics=[performance(c) for c in arms]
    ratios={}
    for key in ('ttft_ms_p95','tpot_ms_p95','e2e_ms_p95','committed_tokens_s'):
        x,y,z=[m[key] for m in metrics]
        if any(v is None or v<=0 for v in (x,y,z)):
            return dict(passed=False,reason='UNDEFINED_QUALIFICATION_METRIC',metric=key)
        ratios[key]=dict(profile_abs=abs(y/((x+z)/2)-1),clean_drift_abs=abs(z/x-1))
    passed=bool(same and all(max(pair.values())<=.05 for pair in ratios.values()))
    return dict(passed=passed, matched_complete_tokens=same, limits=.05, ratios=ratios,
                reason='CLEAN_PROFILE_CLEAN' if passed else 'DRIFT_OR_MISMATCH')


def stream_events(folder):
    result={}
    for path in sorted(folder.glob('events-*.jsonl')):
        events=[json.loads(line) for line in path.read_text().splitlines() if line]
        if events:
            result[events[0].get('role','unknown')]=events
    return result


def handoffs(value, events, scope, status):
    result=[]
    for role in ('p','d'):
        if role not in events:
            return result
    t0=value['zero']-0.12
    t1=max(r['done'] for r in value['rows'])+.25
    by_role={role:[x for x in events[role] if t0<=x.get('t',0)/1e9<=t1] for role in ('p','d')}
    index=defaultdict(list)
    batch_index=defaultdict(list)
    for role, rows in by_role.items():
        for event in rows:
            if 'req' in event:
                index[(role,event['req'])].append(event)
            if event['e']=='batch':
                for i,key in enumerate(event['ids']):
                    batch_index[(role,key)].append((event,i))
    for row in value['rows']:
        if row['status']!='OK' or not row.get('p_id') or not row.get('emitter_id'):
            continue
        ids={
            role: [rid for (r,rid) in index if r==role and (rid==row[field] or rid.startswith(row[field]+'-'))]
            for role,field in (('p','p_id'),('d','emitter_id'))}
        if any(len(ids[x])!=1 for x in ids):
            continue
        p=ids['p'][0]
        d=ids['d'][0]
        got=index['d',d]
        raw=[x for x in got if x['e']=='kv_raw']
        need=[x for x in got if x['e']=='kv_need']
        arrived=[x for x in got if x['e']=='kv_scheduler_ready']
        release=[x for x in index['p',p] if x['e']=='kv_sender_ack']
        db=batch_index['d',d]
        pb=batch_index['p',p]
        metrics=request_metrics(row)
        result.append(dict(scope=scope,case=value['workload'],sample=row['id'],qps=value['qps'],
            input_tokens=row['input_tokens'], output_tokens=len(row['output_ids']),
            advertised_blocks=row['handoff']['block_entries'], advertised_tokens=row['handoff']['remote_num_tokens'],
            requested_remote_tokens=sum(x['tokens'] for x in need) if need else None,
            raw_copy_bytes=sum(x['bytes'] for x in raw) if raw else None,
            copy_count=len(raw), descriptor_count=sum(x['descs'] for x in raw) if raw else None,
            raw_service_sum_ms=sum(x['duration_us'] for x in raw)/1000 if raw else None,
            first_dv_pos=(db[0][0]['position'][db[0][1]] if db else None),
            first_dv_scheduled=(db[0][0]['scheduled'][db[0][1]] if db else None),
            p_total_scheduled_rows=sum(e['scheduled'][i] for e,i in pb),
            p_draft_verification_queries=sum(e['candidates'][i] for e,i in pb),
            p_reply_to_kv_scheduler_ready_ms=( (arrived[0]['t']/1e9-row['p_ready'])*1000 if arrived else None),
            p_reply_to_source_ack_ms=((release[0]['t']/1e9-row['p_ready'])*1000 if release else None),
            p_http_ms=metrics['p_http_ms'],ttft_ms=metrics['ttft_ms'],evidence=status))
    return result


def discover(root,out):
    perf=[]
    copy=[]
    memory=[]
    components=[]
    gates={}
    for run in sorted((root/'runs').iterdir()):
        for folder in (run/'pd',run/'agg'):
            plan_path=folder/'plan.json'
            if not plan_path.is_file():
                continue
            plan=read(plan_path)
            inv=run/'phase13_invocation.json'
            settings=read(inv)['options'] if inv.exists() else {}
            arms=defaultdict(dict)
            for path in sorted(folder.glob('0*_*.json')):
                name=re.fullmatch(r'(\d+)_(.+)_(\d+)\.json',path.name)
                if name:
                    arms[name[1],name[2]][int(name[3])]=read(path)
            trace=stream_events(folder)
            for (number,case), group in sorted(arms.items()):
                ordinal=int(number)+1
                opts=[group.get(i,{}) for i in range(3)]
                qual=qualification(opts)
                gates[f'{run.name}/{folder.name}/{number}_{case}']=qual
                for index,value in sorted(group.items()):
                    if not value.get('summary'):
                        perf.append(dict(scope=run.name,case=case,status=value.get('status'),evidence='FAILED_ATTEMPT'))
                        continue
                    variant=settings.get('alpha','native')
                    if settings.get('boundary_tokens') is not None:
                        ev='DIAGNOSTIC_BUFFERED_FRONTIER'
                    elif (settings.get('shadow_kv') or value.get('correctness_only')
                          or value.get('expected_cancellation')):
                        ev='CORRECTNESS_ONLY'
                    elif value.get('profile'):
                        ev='QUALIFIED_HOST_WINDOW' if qual['passed'] else 'DIAGNOSTIC_HOST_WINDOW'
                    else:
                        ev='CLEAN_SUSTAINED_RUN' if performance(value)['arrival_seconds']>=180 else 'CLEAN_SCREEN'
                    perf.append(dict(scope=run.name,case=case,qps=value['qps'],pass_index=index,layout=folder.name,
                         algorithm=plan['method'],k=plan['k'],apc=plan['apc'],variant=variant,
                         split=value.get('split'),profile=value.get('profile',False),evidence=ev,**performance(value)))
                    if value.get('profile'):
                        copy.extend(handoffs(value,trace,run.name,ev))
                        # The profile snapshots accumulate real bounded intervals.
                        for state in sorted(folder.glob(f'sd13-role-*.profile{ordinal}.json')):
                            item=read(state)
                            groups=defaultdict(list)
                            for event in item['cuda_events']:
                                ids=event['requests']
                                if ids and not any(any(id_.startswith(r.get('p_id','<p>')+'-') or
                                                      id_.startswith(r.get('emitter_id','<d>')+'-') for id_ in ids)
                                                   for r in value['rows']):
                                    continue
                                if event['ms'] is not None and ids:
                                    groups[event['component']].append(event['ms'])
                            for name, ms in groups.items():
                                components.append(dict(scope=run.name,case=case,role=item['role'],component=name,
                                    count=len(ms),mean_ms=mean(ms),median_ms=median(ms),p95_ms=percentile(ms,.95),
                                    event_overflow=item['event_overflow'],evidence=ev))
            for path in sorted(folder.glob('sd13-role-*.json')):
                if not re.fullmatch(r'sd13-role-\d+.json',path.name):
                    continue
                item=read(path)
                for component,size in item['model_storages'].items():
                    memory.append(dict(scope=run.name,role=item['role'],variant=item['variant'],
                                      component=component,bytes=size,evidence='OBSERVED_DISTINCT_MODEL_STORAGE'))
                memory.append(dict(scope=run.name,role=item['role'],variant=item['variant'],
                         component='kv_allocation_config_sum',bytes=item['cache_config_bytes'],
                         evidence='RUNTIME_CONFIG_BYTES'))
                for when in ('after_init','after_graph'):
                    if item.get(when):
                        for name,size in item[when].items():
                            memory.append(dict(scope=run.name,role=item['role'],variant=item['variant'],
                               component=f'{when}_{name}',bytes=size,evidence='OBSERVED_ALLOCATOR_SNAPSHOT'))
    out.mkdir(parents=True,exist_ok=True)
    csv_write(out/'online_serving_results.csv',perf)
    csv_write(out/'handoff_accounting.csv',copy)
    csv_write(out/'memory_breakdown.csv',memory)
    csv_write(out/'cuda_components.csv',components)
    write(out/'observer_qualification.json',gates)
    print(f'{len(perf)} serving rows, {len(copy)} matched handoffs, {len(memory)} memory rows, {len(components)} component rows')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RAW)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    discover(a.root,a.out)


if __name__=='__main__':
    main()
