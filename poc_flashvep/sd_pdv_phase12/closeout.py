"""Prepare the final gate and the reproducible, prompt-free result tables."""

import argparse
import csv
from collections import Counter
from pathlib import Path
import sqlite3
from statistics import median, mean

from ..sd_pdv_phase6.device import analyze as native_device
from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.latency_predictor import SLO
from ..sd_pdv_phase11.evaluation import quantify, stability
from .analyze import csv_out


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def native_online(raw):
    for path in sorted(raw.glob('runs/native*/pd/0*_*.json')):
        d=read(path)
        if not d.get('summary'):
            continue
        s=d['summary']
        workload=d['workload']
        strict=SLO(ttft_ms=5000 if workload=='mixed' else 2000,tpot_ms=10.,burst_ms=100.)
        sample=quantify(d['rows'],strict)
        offered=len(sample)
        att=sum(r['passed'] for r in sample)
        load=stability(d)
        run=path.parents[1].name
        plan=read(path.with_name('plan.json'))
        bi=any(w['env'].get('VLLM_BATCH_INVARIANT')=='1' for w in plan['servers'])
        result=dict(run=run,source=path.name,sha256=digest(path),algorithm=d['method'],k=d['k'],
                    gpus=2,system='B0_NATIVE_PD',workload=workload,qps=d['qps'],
                    batch_invariant=bi,cohort=d['part'],profiled=bool(d['profile']),
                    offered=offered,completed=s['completed'],emitted_tokens=s['committed_tokens'],
                    strict_eligible_requests=att,strict_attainment=att/offered,strict_ttft_limit_ms=strict.ttft_ms,
                    strict_goodput_req_s=att/s['first_arrival_to_drain_s'],
                    conventional_goodput_req_s=s['slo_req_s'],throughput_tok_s=s['output_tok_s'],
                    arrival_window_s=load['arrival_window_s'],queue_growth_req_s=load['queue_growth_req_s'],
                    observed_short_window_stability=load['stable'],
                    evidence='INSTRUMENTED_NATIVE_SCREEN' if d['profile'] else 'CLEAN_NATIVE_SCREEN')
        for axis in ('ttft_ms','tpot_ms','e2e_ms','request_burst_p95_ms'):
            for p in ('p50','p95','p99'):
                result[f'{axis}_{p}']=s[axis][p]
        yield result


def physical_native(raw):
    receipts=[]
    table=[]
    for arm in sorted(raw.glob('runs/native*/pd')):
        if not list(arm.glob('gpu*.csv')):
            continue
        try:
            v=native_device(arm)
        except (RuntimeError,ValueError,KeyError) as exc:
            receipts.append(dict(run=arm.parent.name,evidence='HOLD_NATIVE_PHYSICAL',error=repr(exc)))
            continue
        plan=read(arm/'plan.json')
        for w in plan['servers']:
            stats=v['devices'].get(w['uuid'])
            if stats is None:
                continue
            split=stats['stage_ns']
            table.append(dict(run=arm.parent.name,algorithm=v['method'],k=v['k'],workload=v['workload'],
                qps=v['qps'],gpu=w['gpu'],role='DV' if w['role']=='d' else 'P',window_s=v['window_ns']/1e9,
                active_pct=100*stats['active_fraction'],draft_s=split.get('D',0)/1e9,
                verify_s=split.get('V',0)/1e9,prefill_s=split.get('P',0)/1e9,
                unknown_s=split.get('UNCLASSIFIED',0)/1e9,
                draft_active_share_pct=100*split.get('D',0)/max(1,stats['kernel_active_ns']),
                evidence=v['evidence']))
        gate=v['full_gate']
        receipts.append(dict(run=arm.parent.name,algorithm=v['method'],workload=v['workload'],
                 evidence=v['evidence'],observer_delta=gate.get('observer_delta'),clean_delta=gate.get('clean_delta'),
                 cohort_window_s=v['window_ns']/1e9,coverage=v['planned_coverage'],
                 exact=gate.get('same_tokens'),physical_errors=v['errors'],unknown_stage_fraction=v['unknown_stage_fraction']))
    return table,receipts


def variant_summary(raw):
    out=[]
    for p in sorted(raw.glob('runs/variant*/*.variant.json')):
        item=read(p)
        row=dict(run=p.parent.name,case=p.name.removesuffix('.variant.json'),policy=item['variant'],
                 status=item['status'],sha256=digest(p),error=item.get('error'))
        tt=item.get('trials')
        if tt:
            if item['variant']=='green_partition':
                v=[r['makespan_ms'] for r in tt if r['policy']=='GREEN_PARTITIONS' and r['prequeued']]
                b=[r['makespan_ms'] for r in tt if r['policy']=='FULL_DEVICE_SERIAL' and r['prequeued']]
                row.update(sm_draft=item['actual_partition_sms'][0],sm_verify=item['actual_partition_sms'][1])
            else:
                v=[r['span_ms'] for r in tt if r['mode']=='FORK_JOIN']
                b=[r['span_ms'] for r in tt if r['mode']=='SERIAL']
            row.update(concurrent_median_ms=median(v) if v else None,serial_median_ms=median(b) if b else None,
                       exact=all(t['exact'] for t in tt),n_concurrent=len(v),n_serial=len(b),
                       reduction_pct=100*(1-median(v)/median(b)) if v and b else None)
        out.append(row)
    for plan in sorted(raw.glob('plans/variant*.json')):
        if any(r['run']==plan.stem for r in out):
            continue
        log=raw/'jobs'/plan.stem/'transcript.log'
        if log.exists():
            cause=next((line.strip() for line in reversed(log.read_text().splitlines())
                        if 'Error:' in line), 'No variant trial receipt.')
            out.append(dict(run=plan.stem,case='BEFORE_TRIAL',status='HOLD_VARIANT_RUNTIME',
                            error=cause,sha256=digest(log)))
    return out


def batch_shift(raw, replay):
    lookup={(r['run'],r['case']):r for r in replay if r['run'].startswith(('replay_fragment_','replay_confirmation_'))
            and r['mode']=='C_DV'}
    for run in sorted({k[0] for k in lookup}):
        for shape in ('short','medium'):
            names=[shape+'_'+s for s in ('ab','ba','whole')]
            if not all((run,n) in lookup for n in names):
                yield dict(run=run,shape=shape,evidence='HOLD_FIXTURE_SHAPE')
                continue
            a,b,full=(lookup[run,n] for n in names)
            if not all(r.get('measured_serial_ms') for r in (a,b,full)):
                yield dict(run=run,shape=shape,evidence='HOLD_TIMING')
                continue
            estimates=[read(raw/'runs'/run/(n+'.timing.json')) for n in names]
            outputs=[item['meta']['V']['committed_tokens'] for item in estimates]
            s=float(full['measured_serial_ms'])
            split_s=sum(float(r['measured_serial_ms']) for r in (a,b))
            split_c=sum(float(r['concurrent_ms']) for r in (a,b))
            yield dict(run=run,shape=shape,algorithm=a['algorithm'],intact_batch=full['v_batch'],
                       batch_invariant=a['batch_invariant'],
                       half_batch=a['v_batch'],intact_serial_ms=s,split_serial_ms=split_s,
                       split_concurrent_ms=split_c,split_concurrent_time_ratio=split_c/s,
                       split_committed=outputs[0]+outputs[1],intact_committed=outputs[2],
                       matched_committed_count=outputs[0]+outputs[1]==outputs[2],
                       fixtures_exact=all(r['exact_stage_outputs']=='True' for r in (a,b,full)),
                       evidence='OFFLINE_MATCHED_PROMPT_BATCH_CONTRAST')


def numerical_mode_pairs(replay):
    groups={}
    for r in replay:
        if r['run'].startswith('replay_confirmation_') and r['mode']=='C_DV' and r.get('concurrent_ms'):
            groups[r['algorithm'],r['case'],r['batch_invariant']]=r
    for alg,case in sorted({(a,c) for a,c,_ in groups}):
        if not all((alg,case,b) in groups for b in ('False','True')):
            continue
        std,bi=(groups[alg,case,b] for b in ('False','True'))
        yield dict(algorithm=alg,case=case,default_run=std['run'],invariant_run=bi['run'],
                   default_serial_ms=std['measured_serial_ms'],default_concurrent_ms=std['concurrent_ms'],
                   invariant_serial_ms=bi['measured_serial_ms'],invariant_concurrent_ms=bi['concurrent_ms'],
                   default_reduction_pct=std['serial_reduction_pct'],invariant_reduction_pct=bi['serial_reduction_pct'],
                   invariant_concurrent_vs_default_serial=float(bi['concurrent_ms'])/float(std['measured_serial_ms']),
                   default_evidence=std['evidence'],invariant_evidence=bi['evidence'],
                   scope='Same prompt fixture, independent starts. Numeric mode and native kernels can differ.')


def nsight_metadata(raw):
    query="""
      SELECT COALESCE(z.text,t.value), k.registersPerThread, k.start,k.end,
             k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.staticSharedMemory,k.dynamicSharedMemory
      FROM CUPTI_ACTIVITY_KIND_KERNEL k
      JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
      JOIN NVTX_EVENTS z ON z.globalTid=r.globalTid AND r.start BETWEEN z.start AND z.end
      LEFT JOIN StringIds t ON t.id=z.textId
      WHERE COALESCE(z.text,t.value) IN ('SD12_D','SD12_V')
    """
    for p in sorted(raw.glob('kernel_metadata*.sqlite')):
        with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
            data=db.execute(query).fetchall()
            count=db.execute('SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
        for role in ('D','V'):
            sample=[x for x in data if x[0]=='SD12_'+role]
            if not sample:
                continue
            regs=[int(x[1]) for x in sample]
            weights=[int(x[3])-int(x[2]) for x in sample]
            yield dict(algorithm=p.stem.rsplit('_',1)[1],role=role,source=p.name,source_sha256=digest(p),
              attributed_kernel_instances=len(sample),unattributed_kernel_instances=count-len(data),
              registers_per_thread_min=min(regs),registers_per_thread_median=median(regs),
              registers_per_thread_max=max(regs),time_weighted_registers_per_thread=mean(r*w for r,w in zip(regs,weights))/mean(weights),
              max_static_plus_dynamic_shared_bytes=max(int(x[-1])+int(x[-2]) for x in sample),
              evidence='NSIGHT_DIAGNOSTIC_LAUNCH_METADATA')


def correctness(raw, replay):
    checks=[]
    for path in sorted(raw.glob('runs/replay_kv_probe*/*.kv_check.json')):
        v=read(path)
        checks.append(dict(run=path.parent.name,case=path.name,evidence=v['evidence'],
          exact=all(r['exact'] and r['kv_exact_vs_serial'] for r in v['trials']),
          trials=len(v['trials']),bytes_per_worker={k:r['bytes'] for k,r in v['trials'][0]['kv'].items()},
          source_sha256=digest(path)))
    by=Counter((r['run'],r['exact_stage_outputs']) for r in replay if r['mode']=='C_DV')
    return dict(g2='NOT_RUN_PHYSICAL_GATE',offline_kv_page_checks=checks,
          offline_stage_output_checks=[dict(run=r,exact=(s=='True'),case_count=n) for (r,s),n in sorted(by.items())],
          qualification='Offline fixed-stage and sampled KV checks do not establish online correctness.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--tables',type=Path,required=True)
    a=p.parse_args()
    r=rows(a.tables/'overlap_headroom.csv')
    physical,receipt=physical_native(a.raw)
    csv_out(a.tables/'native_physical.csv',physical)
    write(a.tables/'native_physical_receipts.json',receipt)
    csv_out(a.tables/'online_qps_sweep.csv',native_online(a.raw))
    csv_out(a.tables/'kernel_launch_metadata.csv',nsight_metadata(a.raw))
    alternatives=variant_summary(a.raw)
    csv_out(a.tables/'method_ablation.csv',alternatives)
    csv_out(a.tables/'batch_fragmentation.csv',batch_shift(a.raw,r))
    csv_out(a.tables/'numerical_mode_comparison.csv',numerical_mode_pairs(r))
    write(a.tables/'runtime_correctness.json',correctness(a.raw,r))
    q=[x for x in r if x['evidence']=='QUALIFIED_OFFLINE_PAIR']
    g1=[x for x in q if x.get('numeric_10pct_candidate')=='True']
    default=[x for x in g1 if x['batch_invariant']=='False']
    invariant=[x for x in g1 if x['batch_invariant']=='True']
    variant_headroom=[x for x in alternatives if x.get('exact') and (x.get('reduction_pct') or 0)>=10]
    write(a.tables/'gate_decision.json',dict(g0=any(x.get('g0_concurrency')=='True' for x in q),
        qualified_orders=len(q),qualified_stage_fixtures=len({(x['run'],x['case']) for x in q}),
        physical_10pct_default_candidates=default,physical_10pct_batch_invariant_candidates=invariant,
        diagnostic_10pct_candidates=variant_headroom,
        g1=('REVIEW_REPRESENTATIVENESS' if default or variant_headroom else
            'PHYSICAL_GAIN_BATCH_INVARIANT_ONLY_NOT_PROMOTED' if invariant else 'FAIL_TESTED_CONFIGURATIONS'),
        g2='NOT_RUN_PHYSICAL_GATE',g3='NOT_RUN_PHYSICAL_GATE',g4='NOT_RUN_PHYSICAL_GATE',
        g5='NOT_ESTABLISHED',verdict=('PENDING_REVIEW' if default or variant_headroom else
             'CONDITIONAL_OVERLAP_BENEFIT' if invariant else 'NO_DV_OVERLAP_HEADROOM')))
    csv_out(a.tables/'overlap_decisions.csv',
        (dict(run=x['run'],case=x['case'],mode=x['mode'],evidence=x['evidence'],
              decision=('OBSERVED_BATCH_INVARIANT_ONLY' if x['batch_invariant']=='True' else 'REVIEW_CANDIDATE')
                       if x.get('numeric_10pct_candidate')=='True' else 'DO_NOT_PROMOTE',
              scope='Offline promotion, not an online controller action') for x in r))
    csv_out(a.tables/'multi_gpu_scaling.csv',
         (dict(gpu_budget=i,system='SISP',status='NOT_RUN_PHYSICAL_GATE',goodput=None,tpot=None) for i in range(2,9)))
    csv_out(a.tables/'baseline_comparison.csv',[
        dict(system='B0 Native P/DV',status='MEASURED_NATIVE_SCREEN',source='online_qps_sweep.csv'),
        dict(system='B1 Sequential microbatch',status='OFFLINE_BATCH_CONTRAST_ONLY',source='batch_fragmentation.csv'),
        dict(system='B2 Always overlap',status='OFFLINE_PAIR_REPLAY_ONLY',source='overlap_headroom.csv'),
        *(dict(system=s,status='NOT_RUN_PHYSICAL_GATE') for s in ['B3 Resource-aware','B4 Ready-queue','B5 SISP']),
        *(dict(system=s,status='PHASE_XI_REFERENCE_ONLY') for s in ['Agg + TP','PV/D + TP']),
        *(dict(system=s,status='PHASE_XI_EXTERNAL_REFERENCE_OR_HOLD',source='../UPSTREAM.md')
          for s in ['MineDraft','StarSD','SwiftSpec','SPECTRE','SpecStream']),
    ])


if __name__=='__main__':
    main()
