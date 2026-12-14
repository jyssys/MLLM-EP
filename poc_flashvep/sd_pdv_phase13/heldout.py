"""Freeze and score the sustained 1P/1DV EAGLE3 comparison."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from statistics import mean
from time import sleep, time

import numpy as np

from ..pd_prefill_acceleration_composability.benchmark import prompt_hash, request_metrics
from ..sd_pdv_phase7.common import digest, fingerprint, origin, read, write
from ..sd_pdv_phase8.serving import utilization
from ..sd_pdv_phase8.summary import document_ci
from .analysis import compare, csv_write, performance, satisfies
from .campaign import PYTHON, RAW


WORKLOAD = 'i16k128'
N = 384
WARM = 8
SEED = 133579
LAYOUTS = (('0,1','0-15','28100'), ('2,3','16-31','28200'), ('4,5','32-47','28300'))
RUNTIME_FILES = ('serve.py','worker.py','producer.py','boundary.py','resume.py')
PRIMARY = dict(ttft_ms=2000, tpot_ms_per_token=10, positive_gap_p95_ms=100,
               deadline_base_ms=5000, deadline_per_allowed_token_ms=33, attainment=.90)


def source_identity():
    return {name:digest(Path(__file__).with_name(name)) for name in RUNTIME_FILES}


def freeze(qps, candidate, state_gate):
    if qps != sorted(set(qps)) or min(qps)<=0 or (N-1)/max(qps)<180:
        raise ValueError('Use increasing positive QPS with at least 180 seconds at every point.')
    bank=RAW/'inputs'/f'{WORKLOAD}.phase13hold.json'
    known=read(RAW/'inputs/holdout_manifest.json')
    if not known['no_development_overlap'] or digest(bank)!=known['cohorts'][WORKLOAD]['sha256']:
        raise ValueError('The pre-existing document split did not check.')
    rows=read(bank)['rows'][WARM:WARM+N]
    if len(rows)!=N or any(len(r['prompt'])!=16384 or r['output_tokens']!=128 or r['natural'] for r in rows):
        raise ValueError('The frozen 16K/128 contract did not check.')
    order=fingerprint([prompt_hash(r['prompt']) for r in rows])
    preflight={}
    if state_gate=='PASSED':
        if candidate!='eagle_native_prefix':
            raise ValueError('Only the native prefix exit has a registered state gate.')
        samples={
            'shadow':RAW/'runs/resume_shadow_native_prefix/pd/sd13-role-6.profile1.json',
            'ar_1':RAW/'runs/exact_ar_a/agg/00_mixed_0.json',
            'ar_2':RAW/'runs/resume_exact_ar_repeat/agg/00_mixed_0.json',
            'candidate':RAW/'runs/resume_exact_native_prefix/pd/00_mixed_0.json',
        }
        p=read(samples['shadow'])['producer']
        if (len(p['shadow'])!=12 or not all(s['exact'] for s in p['shadow'])
                or p['native_prefix_exits']<12):
            raise ValueError('The native prefix exit did not pass the Draft KV gate.')
        ar1,ar2,test=(read(samples[name]) for name in ('ar_1','ar_2','candidate'))
        if (compare(ar1,ar2)['exact']!=32 or not compare(ar1,ar2)['passed']
                or not compare(ar1,test)['passed']):
            raise ValueError('The candidate did not pass the independent AR gate.')
        preflight={name:digest(path) for name,path in samples.items()}
    mix=','.join(f'{WORKLOAD}:{x:g}' for x in qps)
    arms={}
    for repeat in (1,2):
        for i,(label, variant) in enumerate((('native','native'), ('sync','eagle_sync'), ('sink',candidate))):
            gpu,cpus,port=LAYOUTS[(i+repeat-1)%len(LAYOUTS)]
            scope=f'hold{repeat}_{label}'
            argv=[str(PYTHON),'-B','-m',__package__+'.serve','--gpus',gpu,'--layouts','pd',
                  '--method','eagle3','--k','5','--alpha',variant,'--workloads',mix,
                  '--pools',str(bank.parent),'--split','phase13hold','--arrival','constant',
                  '--port',port,'--context','34816','--batch','8192','--kv','24','--seed',str(SEED),
                  '--n',str(N),'--warm',str(WARM),'--observer','off','--state','--monitor-memory',
                  '--cache',str(RAW/'caches/eagle3'),'--out',str(RAW/'runs'/scope)]
            arms[scope]=dict(arm=label,variant=variant,gpus=list(map(int,gpu.split(','))),cpus=cpus,
                             repeat=repeat,timeout_s=int(240+sum((N-1)/x+25 for x in qps)),command=argv)
    development=[p for p in sorted((RAW/'runs').glob('resume_knee_*/pd/0*_0.json')) if p.is_file()]
    if len(development)!=9:
        raise ValueError('Complete all nine registered near-knee development cohorts before freeze.')
    lock=dict(frozen_epoch=time(),protocol='constant arrivals, fixed deployment and K across QPS',
        workload=WORKLOAD,bank=str(bank),bank_sha256=digest(bank),prompt_order_sha256=order,
        offered_qps=qps,n=N,warm=WARM,arrival_seed=SEED,primary=PRIMARY,candidate_state_gate=state_gate,
        development_receipts={str(p.relative_to(RAW)):digest(p) for p in development},
        source_sha256=source_identity(),arms=arms,preflight_sha256=preflight,
        latency_throughput_safeguard_fraction=.05)
    write(RAW/'selection_lock.json',lock)


def launch(repeat, arm=None):
    lock=read(RAW/'selection_lock.json')
    if digest(lock['bank'])!=lock['bank_sha256'] or source_identity()!=lock['source_sha256']:
        raise ValueError('The held-out input or runtime changed after the selection lock.')
    arms=[(scope,a) for scope,a in lock['arms'].items()
          if a['repeat']==repeat and (arm is None or arm==a['arm'])]
    if len(arms)!=(3 if arm is None else 1) or any((RAW/'plans'/f'{scope}.json').exists() for scope,_ in arms):
        raise ValueError('Use a fresh registered confirmation repeat.')
    for scope,a in arms:
        subprocess.run([sys.executable,'-B','-m',__package__+'.campaign','run',
                        '--name',scope,'--track','online','--gpus',','.join(map(str,a['gpus'])),
                        '--cpus',a['cpus'],'--timeout',str(a['timeout_s']),'--',*a['command']],check=True)


def monitor():
    """Launch the remaining fixed arms when their pair returns to the guard."""
    lock=read(RAW/'selection_lock.json')
    cutoff=read(RAW/'campaign_start.json')['cutoff_epoch']
    waits={'hold1_native':'resume_exact_ar_repeat','hold1_sync':'resume_dev_native_prefix',
           'hold1_sink':'resume_prefix_physical','hold2_native':'hold1_sync',
           'hold2_sink':'hold1_native','hold2_sync':'hold1_sink'}
    with (RAW/'heldout_monitor.started').open('x') as f:
        f.write(digest(RAW/'selection_lock.json')+'\n')
    observed=set()
    while time()<cutoff:
        for scope,a in lock['arms'].items():
            end=RAW/'leases'/f'{scope}.json'
            if end.exists():
                if scope not in observed:
                    print(scope,read(end)['status'],flush=True)
                    observed.add(scope)
                continue
            if not (RAW/'plans'/f'{scope}.json').exists() and (RAW/'leases'/f'{waits[scope]}.json').exists():
                launch(a['repeat'],a['arm'])
        if len(observed)==len(lock['arms']):
            return
        sleep(3)
    raise TimeoutError('A confirmation reservation did not return before the campaign cutoff.')


def check_cohort(value, qps, lock):
    rows=value['rows']
    if (value['qps']!=qps or value['split']!='phase13hold' or value['arrival']!='constant'
            or value['arrival_seed']!=lock['arrival_seed'] or value.get('manifest_sha256')!=lock.get('bank_sha256')
            or len(rows)!=lock['n']
            or fingerprint([r['prompt_sha256'] for r in rows])!=lock['prompt_order_sha256']
            or any(abs(r['scheduled']-rows[0]['scheduled']-i/qps)>2e-6 for i,r in enumerate(rows))):
        raise ValueError('The executed cohort differs from the selection lock.')


def tail_ratio_ci(records, key):
    groups=defaultdict(list)
    for actual in records:
        a,b=actual['candidate'][key],actual['baseline'][key]
        if a is not None and b is not None:
            groups[actual['document']].append((a,b))
    if len(groups)<4:
        return None
    blocks=list(groups.values())
    rng=np.random.default_rng(133579)
    estimates=[]
    for selection in rng.integers(0,len(blocks),size=(1200,len(blocks))):
        values=np.concatenate([blocks[i] for i in selection],axis=0)
        a,b=np.quantile(values,.95,axis=0)
        if b>0:
            estimates.append(a/b-1)
    return np.quantile(estimates,[.025,.975]).tolist() if estimates else None


def interval_delta(records, key):
    values=[]
    for r in records:
        a,b=r['candidate'][key],r['baseline'][key]
        if a is not None and b is not None:
            values.append(dict(document=r['document'],diff=a-b))
    return dict(n=len(values),mean_ms=mean(p['diff'] for p in values) if values else None,
                ci95_ms=document_ci(values,lambda p:p['diff']))


def collect(out):
    lock=read(RAW/'selection_lock.json')
    bank=Path(lock['bank'])
    if digest(bank)!=lock['bank_sha256']:
        raise ValueError('The held-out bank changed.')
    docs={r['id']:r.get('document_group') or origin(r) for r in read(bank)['rows']}
    scores=[]
    cohorts={}
    for name,a in lock['arms'].items():
        folder=RAW/'runs'/name/'pd'
        plan=RAW/'plans'/f'{name}.json'
        lease=RAW/'leases'/f'{name}.json'
        for i,qps in enumerate(lock['offered_qps']):
            path=folder/f'{i:02d}_{WORKLOAD}_0.json'
            base=dict(scope=name,variant=a['variant'],arm=a['arm'],repeat=a['repeat'],qps=qps,
                      pair=','.join(map(str,a['gpus'])),state_gate=lock['candidate_state_gate'] if a['arm']=='sink' else 'NATIVE')
            if not (path.is_file() and plan.is_file() and lease.is_file()):
                scores.append(base | dict(evidence='NOT_RUN_OR_INCOMPLETE'))
                continue
            plan_data=read(plan)
            if (plan_data['command']!=a['command'] or plan_data['gpus']!=a['gpus']
                    or plan_data['registered_epoch']<lock['frozen_epoch']):
                raise ValueError(f'The executed plan differs from the selection lock: {name}.')
            run=read(path)
            deployment=read(folder/'plan.json')
            roles={s['role']:(s['gpu'],s['phase13_producer']) for s in deployment['servers']}
            if (roles!={'p':(a['gpus'][0],a['variant']),'d':(a['gpus'][1],'native')}
                    or deployment['batch_tokens']!=8192 or deployment['k']!=5 or deployment['apc']
                    or deployment['graph']!='FULL_AND_PIECEWISE' or deployment['runner']!='v2'):
                raise ValueError(f'The actual runtime configuration differs: {name}.')
            if a['variant']=='eagle_native_prefix':
                log=folder/f'p-{a["gpus"][0]}.log'
                base['observed_native_prefix_exit']=(log.is_file() and
                    'SD13 reused the native Draft KV write' in log.read_text(errors='replace'))
                if not base['observed_native_prefix_exit']:
                    scores.append(base | dict(evidence='HOLD_ACTION_NOT_OBSERVED'))
                    continue
            if not run.get('summary'):
                scores.append(base | dict(evidence='HOLD_SERVING',actual_status=run['status']))
                continue
            check_cohort(run,qps,lock)
            inv=read(folder.parent/'phase13_invocation.json')
            if any(inv['source_sha256'].get(key)!=sha for key,sha in lock['source_sha256'].items()):
                raise ValueError(f'Runtime sources changed for {name}.')
            m=performance(run)
            telemetry=folder/'device_memory.json'
            measured=utilization(read(telemetry),run['rows']) if telemetry.is_file() else {}
            for role,(gpu,_) in roles.items():
                if measured and gpu in measured:
                    m.update({f'{role}_nvml_{key}':v for key,v in measured[gpu].items()})
            if m['arrival_seconds']<180 or run.get('profile'):
                raise ValueError('The held-out scope must contain sustained clean requests.')
            evidence = ('SUSTAINED_DIAGNOSTIC_STATE_HOLD'
                        if a['arm']=='sink' and lock['candidate_state_gate']!='PASSED'
                        else 'SUSTAINED_HELDOUT')
            scores.append(base | m | dict(evidence=evidence, documents=len({docs[r['id']] for r in run['rows']}),
                                          cohort_sha256=digest(path), lease_status=read(lease)['status']))
            cohorts[a['repeat'],qps,a['arm']]=(run,m)

    pairs=[]
    for (repeat,qps,arm),(left,ma) in sorted(cohorts.items()):
        if arm!='sink':
            continue
        for baseline in ('native','sync'):
            if (repeat,qps,baseline) not in cohorts:
                continue
            right,mb=cohorts[repeat,qps,baseline]
            checks=compare(right,left)
            data=[]
            for a,b in zip(left['rows'],right['rows'],strict=True):
                if a['id']!=b['id']:
                    raise ValueError('Request IDs must pair in order.')
                mx,my=(request_metrics(r) for r in (a,b))
                pa,pb=(satisfies(r,m,2000,10,100) for r,m in ((a,mx),(b,my)))
                data.append(dict(document=docs[a['id']],diff=int(pa)-int(pb),
                    req_s=(int(pa)/ma['span_seconds']-int(pb)/mb['span_seconds'])*lock['n'],
                    candidate=mx if a['status']=='OK' else {k:None for k in mx},
                    baseline=my if b['status']=='OK' else {k:None for k in my},
                    same_output=(a['status']==b['status']=='OK' and a['output_ids']==b['output_ids']
                                 and a['finish_reason']==b['finish_reason'])))
            same=[r for r in data if r['same_output']]
            assert len(same)==checks['exact']
            same_ttft=None
            if same:
                ttft=np.array([(r['candidate']['ttft_ms'],r['baseline']['ttft_ms']) for r in same])
                t,u=np.quantile(ttft,.95,axis=0)
                same_ttft=float(t/u-1) if u>0 else None
            ttft_change=ma['ttft_ms_p95']/mb['ttft_ms_p95']-1
            tpot_change=ma['tpot_ms_p95']/mb['tpot_ms_p95']-1
            e2e_change=ma['e2e_ms_p95']/mb['e2e_ms_p95']-1
            throughput_change=ma['committed_tokens_s']/mb['committed_tokens_s']-1
            limit=lock['latency_throughput_safeguard_fraction']
            pairs.append(dict(repeat=repeat,qps=qps,baseline=baseline,state_gate=lock['candidate_state_gate'],
                requests=checks['matched'],identical_full_outputs=checks['exact'],
                strict_attainment_difference=ma['strict_attainment']-mb['strict_attainment'],
                strict_attainment_difference_ci95=document_ci(data,lambda d:d['diff']),
                strict_goodput_difference=ma['strict_goodput']-mb['strict_goodput'],
                strict_goodput_difference_ci95_req_s=document_ci(data,lambda d:d['req_s']),
                ttft_p95_change=ttft_change,
                ttft_p95_change_ci95=tail_ratio_ci(data,'ttft_ms'),
                same_output_ttft_p95_change=same_ttft,
                same_output_ttft_p95_change_ci95=tail_ratio_ci(same,'ttft_ms'),
                tpot_p95_change=tpot_change,e2e_p95_change=e2e_change,
                paired_prefill_http_delta=interval_delta(data,'p_http_ms'),
                paired_dv_http_to_first_token_delta=interval_delta(data,'emitter_to_first_ms'),
                token_throughput_change=throughput_change,safeguard_fraction=limit,
                meets_latency_throughput_safeguard=max(ttft_change,tpot_change,e2e_change,-throughput_change)<=limit))
    csv_write(out/'heldout_online_serving.csv',scores)
    csv_write(out/'independent_confirmation.csv',pairs)
    parity=[]
    for (repeat,qps,arm),(a,_) in sorted(cohorts.items()):
        if repeat==1 and (2,qps,arm) in cohorts:
            result=compare(a,cohorts[2,qps,arm][0])
            parity.append(dict(arm=arm,qps=qps,evidence='DEFAULT_NUMERICAL_MODE_ACROSS_STARTS',**result))
    csv_write(out/'fast_mode_output_parity.csv',parity)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='action',required=True)
    f=commands.add_parser('freeze')
    f.add_argument('--qps',nargs='+',type=float,required=True)
    f.add_argument('--candidate',choices=('eagle_sink','eagle_sink_aligned','eagle_native_prefix'),required=True)
    f.add_argument('--state-gate',choices=('PASSED','HOLD_CORRECTNESS'),required=True)
    s=commands.add_parser('launch')
    s.add_argument('--repeat',type=int,choices=(1,2),required=True)
    s.add_argument('--arm',choices=('native','sync','sink'))
    commands.add_parser('monitor')
    c=commands.add_parser('collect')
    c.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.action=='freeze':
        freeze(a.qps,a.candidate,a.state_gate)
    elif a.action=='launch':
        launch(a.repeat,a.arm)
    elif a.action=='monitor':
        monitor()
    else:
        collect(a.out)


if __name__=='__main__':
    main()
