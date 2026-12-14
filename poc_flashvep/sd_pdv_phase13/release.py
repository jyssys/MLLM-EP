"""Build compact research evidence without publishing the raw prompts or traces."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median

from ..sd_pdv_phase7.common import digest, read, write
from .analysis import compare, csv_write, discover, performance
from .campaign import RAW
from .heldout import collect


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def correctness(out):
    runs=RAW/'runs'
    ar=runs/'exact_ar_a/agg/00_mixed_0.json'
    reference=read(ar)
    exact={}
    for scope,layout in (
            ('resume_exact_ar_repeat','agg'),('exact_eagle_native','pd'),('exact_eagle_sink','pd'),
            ('resume_exact_native_prefix','pd'),('resume_exact_sync','pd'),
            ('resume_exact_dflash_context','pd')):
        p=runs/scope/layout/'00_mixed_0.json'
        if not p.exists() or not read(p).get('summary'):
            exact[scope]={'status':'NOT_RUN_OR_INCOMPLETE'}
            continue
        result=read(p)
        rows=result['rows']
        exact[scope]=compare(reference,result) | dict(candidate_sha256=digest(p),reference_sha256=digest(ar),
             natural_eos=sum(r['natural'] and r.get('finish_reason')=='stop' for r in rows),
             rejection_rounds=sum(sum(a<d for a,d in zip(s.get('per_step_accepted',()),
                                                         s.get('per_step_drafted',()),strict=True))
                                  for r in rows if (s:=r.get('speculative_decoding'))),
             evidence='BATCH_INVARIANT_GREEDY_CORRECTNESS_ONLY')
    shadow={}
    for scope in ('exact_eagle_shadow_diff','resume_shadow_k0','resume_shadow_aligned','resume_shadow_native_prefix'):
        files=sorted((runs/scope/'pd').glob('sd13-role-*.profile1.json'))
        producers=[(p,d['producer']) for p in files if (d:=read(p)).get('producer')]
        if not producers:
            shadow[scope]={'status':'NOT_RUN_OR_INCOMPLETE'}
            continue
        p,producer=producers[0]
        records=producer['shadow']
        shadow[scope]=dict(receipt=str(p.relative_to(RAW)),sha256=digest(p),
            actual_native_prefix_exits=producer.get('native_prefix_exits'),
            checked_batches=len(records),exact_batches=sum(r['exact'] for r in records),
            checked_rows=sum(r['rows'] for r in records),changed_rows=sum(r.get('changed_rows',0) for r in records),
            mean_rmse=mean(r['rmse'] for r in records) if records and 'rmse' in records[0] else None,
            max_abs_k=max((r.get('max_abs_key',0) for r in records),default=None),
            max_abs_v=max((r.get('max_abs_value',0) for r in records),default=None),
            scope='Draft state shadow. The native write follows the candidate for sampled batches.')
    cuts={}
    for scope in ('resume_cancel_sink','resume_cancel_native_prefix'):
        p=runs/scope/'pd/00_i1k512_0.json'
        if not p.exists() or not (receipt:=read(p).get('expected_cancellation')):
            cuts[scope]={'status':'NOT_RUN_OR_INCOMPLETE'}
            continue
        retry=receipt['refill']
        ref=runs/'resume_cancel_reference/agg/00_i1k512_0.json'
        gold=read(ref)['rows'][0] if ref.exists() and read(ref).get('rows') else None
        match=(retry['prompt_sha256']==gold['prompt_sha256'] and retry['output_ids']==gold['output_ids']
               if gold is not None else None)
        kept=receipt['retained_prefix']
        prefix_match=gold['output_ids'][:len(kept)]==kept if gold is not None else None
        cuts[scope]=dict(actual_close=receipt['closed'],tokens_before_close=receipt['emitted_before_close'],
                        siblings_complete=receipt['siblings_complete'],refill_status=retry['status'],
                        refill_tokens=len(retry['output_ids']),refill_exact_to_independent_ar=match,
                        retained_prefix_exact_to_independent_ar=prefix_match,
                        receipt_sha256=digest(p))
    write(out/'correctness_receipts.json',dict(greedy=exact,draft_kv_shadow=shadow,cancellation=cuts,
             stochastic='NOT_RUN',production_safety='NOT_CLAIMED'))


def structural(out):
    handoff=read_csv(out/'handoff_accounting.csv')
    rows=[]
    for method,scope,draft_layers,feature_layers in (
            ('EAGLE3','eagle_native_events_retry',1,3),('DFlash','native_lifecycle_dflash',5,5)):
        for item,producer,consumer,bytes_,contract in (
                ('Target KV','P target','DV target',36*4096,'One-time NIXL import. DV extends the cache.'),
                ('Draft KV','P draft','DV draft',draft_layers*4096,'One-time NIXL import. No recurring cross-GPU dependency.'),
                ('Aux features','local target','local draft',feature_layers*4096*2,'Logical BF16 size. No hidden feature field in the NIXL page import.')):
            rows.append(dict(algorithm=method,component=item,producer=producer,consumer=consumer,
                             logical_bytes_per_context_token=bytes_,contract=contract,scope=scope,
                             evidence='SOURCE_AND_LAYOUT_ACCOUNTING'))
    csv_write(out/'native_state_lifecycle.csv',rows)
    phen=[]
    for scope in ('eagle_native_events_retry','native_lifecycle_dflash','resume_geometry_eagle',
                  'resume_nopad_eagle','resume_varlen_eagle','resume_dual_eagle',
                  'prefix_eagle_apc_matched','prefix_eagle_off_matched','boundary_eagle2_clip',
                  'resume_prefix_physical'):
        for case in sorted({r['case'] for r in handoff if r['scope']==scope}):
            part=[r for r in handoff if r['scope']==scope and r['case']==case]

            def med(key):
                vals=[float(r[key]) for r in part if r.get(key)]
                return median(vals) if vals else None

            phen.append(dict(scope=scope,case=case,requests=len(part),
                transfer_samples=sum(bool(r['raw_copy_bytes']) for r in part),
                median_nixl_payload_bytes=med('raw_copy_bytes'),median_nixl_service_sum_ms=med('raw_service_sum_ms'),
                median_p_reply_to_ack_ms=med('p_reply_to_source_ack_ms'),
                median_p_reply_to_scheduler_ready_ms=med('p_reply_to_kv_scheduler_ready_ms'),
                distinct_first_dv_queries=','.join(map(str,sorted({int(r['first_dv_scheduled']) for r in part
                                                                   if r['first_dv_scheduled']}))),
                input_residues_mod16=','.join(map(str,sorted({int(r['input_tokens'])%16 for r in part}))),
                evidence=part[0]['evidence']))
    csv_write(out/'structural_phenomena.csv',phen)
    raw=read(RAW/'runs/dflash_representations.json')
    replay=[]
    for n,method in sorted({(r['tokens'],r['mode']) for r in raw['rows']}):
        tests=[r for r in raw['rows'] if r['tokens']==n and r['mode']==method]
        replay.append(dict(tokens=n,mode=method,repeats=len(tests),
            wall_ms_median=median(r['wall_ms'] for r in tests),wire_bytes=tests[0]['logical_wire_bytes'],
            exact=tests[0]['exact_output'],evidence=raw['evidence']))
    csv_write(out/'representation_replay.csv',replay)
    write(out/'selection_lock.json',read(RAW/'selection_lock.json'))


def physical(out):
    from ..sd_pdv_phase6.device import analyze

    rows=[]
    timeline=[]
    evidence={}
    for scope in ('resume_cupti_native','resume_cupti_prefix'):
        folder=RAW/'runs'/scope/'pd'
        try:
            data=analyze(folder)
            plan=read(folder/'plan.json')
        except (OSError,ValueError,KeyError,RuntimeError) as exc:
            rows.append(dict(scope=scope,evidence='HOLD_PHYSICAL_CAPTURE',
                             failure=type(exc).__name__,detail=str(exc)))
            continue
        roles={s['uuid']:(int(s['gpu']),s['role']) for s in plan['servers']}
        for uuid,r in data['devices'].items():
            gpu,role=roles[uuid]
            rows.append(dict(scope=scope,gpu=gpu,role=role,kernel_active_fraction=r['active_fraction'],
                             window_s=data['window_ns']/1e9,planned_coverage=data['planned_coverage'],
                             unknown_fraction=data['unknown_stage_fraction'],evidence=data['evidence']))
        for event in data['actual_excerpt']:
            gpu,role=roles[event['gpu']]
            timeline.append(dict(scope=scope,gpu=gpu,role=role,stage=event['stage'],
                                 start_ns=event['start_ns'],end_ns=event['end_ns'],evidence=data['evidence']))
        evidence[scope]=dict(evidence=data['evidence'],window_ns=data['window_ns'],
                             full_gate=data['full_gate'],errors=data['errors'],roles=roles)
    csv_write(out/'gpu_kernel_activity.csv',rows)
    csv_write(out/'gpu_activity_excerpt.csv',timeline)
    write(out/'physical_capture_receipts.json',evidence)


def workload_controls(out):
    path=RAW/'control_lock.json'
    if not path.exists():
        csv_write(out/'workload_controls.csv',[dict(evidence='NOT_RUN')])
        return
    lock=read(path)
    rows=[]
    for name,command in lock['plans'].items():
        lease=RAW/'leases'/f'{name}.json'
        plan=RAW/'plans'/f'{name}.json'
        if not lease.is_file() or not plan.is_file():
            rows.append(dict(scope=name,evidence='NOT_RUN_OR_INCOMPLETE'))
            continue
        p=read(plan)
        if p['command']!=command or p['registered_epoch']<lock['epoch']:
            raise ValueError(f'The additional workload run differs from its lock: {name}.')
        folder=RAW/'runs'/name/'pd'
        for i,case in enumerate(lock['workloads']):
            cohort=folder/f'{i:02d}_{case}_0.json'
            if not cohort.exists() or not (d:=read(cohort)).get('summary'):
                rows.append(dict(scope=name,workload=case,evidence='HOLD_SERVING'))
                continue
            if (d['manifest_sha256']!=lock['bank_sha256'][case] or d['split']!='phase13hold'
                    or len(d['rows'])!=lock['n']):
                raise ValueError(f'The additional workload changed its request contract: {cohort}.')
            m=performance(d)
            rows.append(dict(scope=name,workload=case,qps=d['qps'],receipt_sha256=digest(cohort),
                evidence='SUSTAINED_CONTROL_ONE_START' if m['arrival_seconds']>=180 else 'SHORT_CONTROL_ONE_START') | m)
    csv_write(out/'workload_controls.csv',rows)
    write(out/'control_lock.json',lock)


def manifest(out):
    ledger=RAW/'raw_sha256.tsv'
    paths=[p for n in ('campaign_start.json','selection_lock.json','burner_initial.json','burner_final.json',
                       'control_lock.json')
           if (p:=RAW/n).is_file()]
    for directory in ('runs','jobs','plans','leases','inputs'):
        paths.extend(p for p in (RAW/directory).rglob('*') if p.is_file())
    with ledger.open('x',newline='') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(('sha256','bytes','path'))
        for p in sorted(set(paths)):
            writer.writerow((digest(p),p.stat().st_size,p.relative_to(RAW)))
    write(out/'artifact_manifest.json',dict(raw_root=str(RAW),raw_ledger_sha256=digest(ledger),
        files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file()},
        excluded='Model weights, compile caches, raw prompts and outputs, and live burner logs.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('collect','manifest'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.action=='collect':
        discover(RAW,a.out)
        collect(a.out)
        correctness(a.out)
        structural(a.out)
        physical(a.out)
        workload_controls(a.out)
    else:
        manifest(a.out)


if __name__=='__main__':
    main()
