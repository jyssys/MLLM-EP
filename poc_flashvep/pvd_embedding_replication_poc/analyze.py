"""Qualify local embedding execution without treating diagnostics as speedups."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from ..sd_pdv_motivation_discovery.config import DRAFTS, TARGET_REPO, snapshot
from ..sd_pdv_phase7.common import digest, read, write
from .campaign import RAW, preserve, phase13_active


def csv_write(path,rows):
    attrs=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=attrs,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_inventory():
    import torch
    from safetensors import safe_open
    from torch._subclasses.fake_tensor import FakeTensorMode

    result={}
    for role,ref in [('target',TARGET_REPO),('eagle3',DRAFTS['eagle3']),('dflash',DRAFTS['dflash'])]:
        folder=snapshot(ref)
        weights={}
        predicate=lambda k:any(x in k for x in ('embed_tokens','lm_head','d2t'))
        for path in sorted(folder.glob('*.safetensors')):
            with safe_open(path,framework='pt',device='cpu') as source:
                for key in source.keys():
                    if predicate(key):
                        value=source.get_slice(key)
                        weights[key]=dict(shape=value.get_shape(),dtype=value.get_dtype())
        for path in sorted(folder.glob('pytorch_model*.bin')):
            with FakeTensorMode():
                state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            for key in state:
                if predicate(key) and isinstance(state[key],torch.Tensor):
                    weights[key]=dict(shape=list(state[key].shape),dtype=str(state[key].dtype))
        result[role]=dict(repo=ref[0],revision=ref[1],config_sha256=digest(folder/'config.json'),
                          selected_checkpoint_keys=weights)
    return result


def lookup_kernels(audit,proposals):
    chosen={}
    for role in ('target','draft'):
        look=audit['lookup_checks'][role]
        ordinal=int(look['output_device'].split(':')[1])
        kernels=Counter(k['name'] for k in look['probe']['kernels']
                        if k['device_index']==ordinal and re.search(r'embed|index|gather',k['name'],re.I))
        chosen[role]=dict(cuda_ordinal=ordinal,lookup_kernels=dict(kernels),proposal_matches={},
                          proposal_embedding_fusions={})
        for label,p in proposals.items():
            shared=Counter(k['name'] for k in p['kernels']
                           if k['device_index']==ordinal and k['name'] in kernels)
            chosen[role]['proposal_matches'][label]=dict(shared)
            fused=Counter(k['name'] for k in p['kernels'] if k['device_index']==ordinal
                          and k['name'].startswith('triton_') and '_embedding_' in k['name'])
            chosen[role]['proposal_embedding_fusions'][label]=dict(fused)
    return chosen


def packets(rows):
    result=[]
    allowed={'input_ids','positions','idx_mapping','query_start_loc','seq_lens',
             'rejected','last','temp','seeds','sampled','next','final'}
    for phase in ('initial','recurrent','chunked_or_mixed','all'):
        selected=rows if phase=='all' else [r for r in rows if r['phase']==phase]
        if not selected:
            continue
        features=return_bytes=packed=rows_seen=0
        fields=Counter()
        for row in selected:
            batches=row['transfer_packets']
            if len(batches)!=1:
                raise ValueError('Do not infer a copy count from multiple or missing packs.')
            pack=batches[0]
            if pack['packed_bytes']!=row['p_or_v_to_d_bytes']:
                raise ValueError('Native byte counter and packet disagree.')
            if row['embedding_vector_fields']:
                raise ValueError('The observed packets include embedding vectors.')
            for field in pack['fields']:
                name=field['field']
                if (name not in allowed and re.fullmatch(r'aux\d+',name) is None
                     or field['source']==field['destination']):
                    raise ValueError(f'Unclassified payload field: {field}')
                fields[name]+=field['bytes']
            features+=row['target_feature_bytes']
            return_bytes+=row['d_to_v_proposal_bytes']
            packed+=row['p_or_v_to_d_bytes']
            rows_seen+=row['input_rows']
        physical_features=sum(v for k,v in fields.items() if k=='final' or k.startswith('aux'))
        if features!=physical_features:
            raise ValueError('The packed feature fields and native feature counter disagree.')
        result.append(dict(phase=phase,proposal_calls=len(selected),input_rows=rows_seen,
            target_to_draft_packed_bytes=packed,target_hidden_feature_bytes=features,
            token_id_bytes=fields['input_ids']+fields['last']+fields['next'],
            other_metadata_and_padding_bytes=packed-features-fields['input_ids']-fields['last']-fields['next'],
            draft_to_verify_token_bytes=return_bytes,embedding_vector_bytes=0,
            embedding_vector_copy_calls=0,p_to_d_or_v_to_d_pack_calls=len(selected),
            d_to_v_return_calls=len(selected),evidence='MEASURED_NATIVE_PROPOSAL_PAYLOAD',
            scope_limit='Payload counters, not DMA duration or a count of all CUDA copies.'))
    return result


def exact_pair(ref, variant):
    def index(value):
        indexed={(r['id'],r['prompt_sha256'],r['expected_output_tokens']):r for r in value['rows']}
        if len(indexed)!=len(value['rows']):
            raise ValueError('Duplicate prompt and request identity in a correctness arm.')
        return indexed
    a,b=index(ref),index(variant)
    overlap=a.keys()&b.keys()
    pairs=[(a[key],b[key]) for key in overlap if a[key]['status']==b[key]['status']=='OK']
    exact=finish_exact=eos_stop_matches=0
    first_diff=[]
    for left,right in pairs:
        ids_a,ids_b=left['output_ids'],right['output_ids']
        reason_a,reason_b=left.get('finish_reason'),right.get('finish_reason')
        finish_exact+=reason_a==reason_b
        if ids_a==ids_b:
            exact+=1
            eos_stop_matches+=bool(left.get('natural') and right.get('natural')
                                   and reason_a==reason_b=='stop')
        else:
            first_diff.append(next((i for i,(x,y) in enumerate(zip(ids_a,ids_b)) if x!=y),
                                   min(len(ids_a),len(ids_b))))
    return dict(reference=len(a),proposed=len(b),matched=len(overlap),exact=exact,
                finish_reason_exact=finish_exact,eos_stop_matches=eos_stop_matches,
                first_token_difference_zero_based=sorted(first_diff),
                passed=bool(overlap and exact==finish_exact==len(overlap)==len(a)==len(b)))


def release(root,out):
    out.mkdir()
    runtime={}
    place=[]
    memory=[]
    wire=[]
    serving=[]
    correctness={}
    for method in ('eagle3','dflash'):
        folder=root/'runs'/f'{method}_graph_audit'/'pv_d'
        path=folder/'runtime_embedding_audit.json'
        if not path.exists():
            runtime[method]=dict(status='HOLD_RUNTIME_OR_CORRECTNESS')
            continue
        audit=read(path)
        proposal_traces={p.stem.removeprefix('actual_proposal_').removesuffix('.kernels'):read(p)
                         for p in folder.glob('actual_proposal_*.kernels.json')}
        proof=lookup_kernels(audit,proposal_traces)
        packet_path=folder/'packet_fields.jsonl'
        rows=[json.loads(line) for line in packet_path.read_text().splitlines()] if packet_path.exists() else []
        counts=packets(rows)
        for stats in counts:
            wire.append({'method':method,**stats})
        for role in ('target','draft'):
            for kind,value in audit['placement'][role].items():
                item={k:v for k,v in value.items() if k not in ('data_ptr','storage_ptr')}
                place.append(dict(method=method,role=role,component=kind,**item,
                                  pointer_receipt=str(path),evidence='MEASURED_RESIDENT_PARAMETER'))
                memory.append(dict(method=method,role=role,component=kind,bytes=value['storage_bytes'],
                                   evidence='MEASURED_RESIDENT_STORAGE'))
            memory.append(dict(method=method,role=role,component='unique_parameter_total',
                               bytes=audit[f'{role}_unique_parameter_bytes'],evidence='MEASURED_RESIDENT_STORAGE'))
        for device,stats in audit['after_warmup_memory'].items():
            for metric,n in stats.items():
                memory.append(dict(method=method,role='target' if device=='cuda:0' else 'draft',
                                   component='after_warmup_'+metric,bytes=n,evidence='MEASURED_TORCH_ALLOCATOR'))
        startup_log='\n'.join(p.read_text(errors='replace') for p in folder.glob('agg-*.log'))
        cached=re.search(r'SD2 KV placement target=cuda:\d+ bytes=(\d+) draft=cuda:\d+ bytes=(\d+) blocks=(\d+) layout=(\w+)',startup_log)
        block_size=re.search(r"'block_size': (\d+)",startup_log)
        if cached:
            for role,n in zip(('target','draft'),cached.groups()[:2],strict=True):
                memory.append(dict(method=method,role=role,component='kv_backing_allocation',
                    bytes=int(n),evidence='MEASURED_RUNTIME_ALLOCATION',logical_blocks=int(cached[3]),
                    logical_tokens=int(block_size[1])*int(cached[3]) if block_size else None,
                    layout=cached[4]))
        startup_copy=re.search(r'SD2 feature draft copied Target embedding/head inputs: (\d+) bytes',startup_log)
        if startup_copy:
            memory.append(dict(method=method,role='draft',component='bootstrap_copy_embedding_plus_head',
                  bytes=int(startup_copy[1]),evidence='STARTUP_PAYLOAD_NOT_ADDITIONAL_RESIDENCE'))
        qualified_run=read(root/'leases'/f'{method}_graph_audit.json')['status']=='COLLECTED'
        draft=audit['placement']['draft']['embedding']
        target=audit['placement']['target']['embedding']
        trace=proof['draft']
        actual_graph_lookup=all(trace['proposal_matches'].get(stage) or
                                trace['proposal_embedding_fusions'].get(stage)
                                for stage in ('initial','recurrent'))
        local=(qualified_run and counts and proof['draft']['lookup_kernels'] and actual_graph_lookup and
               draft['physical_gpu']!=target['physical_gpu'] and audit['lookup_checks']['draft']['exact_to_local_parameter']
               and audit['lookup_checks']['draft']['output_device']==draft['cuda_device'] and audit['equal_embedding_weights'])
        verdict='ALREADY_REPLICATED_LOCAL_EMBEDDING' if local else 'HOLD_RUNTIME_OR_CORRECTNESS'
        safe=dict(audit)
        safe['placement']={role:{kind:{k:v for k,v in item.items() if k not in ('data_ptr','storage_ptr')}
                                for kind,item in parts.items()} for role,parts in safe['placement'].items()}
        runtime[method]=dict(status=verdict,hardware_proof=proof,runtime=safe,raw_pointer_receipt=str(path),
                             raw_packet_receipt=str(packet_path))
        memory.append(dict(method=method,role='draft',component='extra_replication_bytes_required',
                           bytes=0 if local else None,evidence='STRUCTURAL_NO_OP' if local else 'UNMEASURED'))
        for p in sorted(folder.glob('0*_*.json')):
            c=read(p)
            serving.append(dict(method=method,case=c.get('workload'),qps=c.get('qps'),offered=len(c.get('rows',[])),
                 completed=sum(r['status']=='OK' for r in c.get('rows',[])),evidence='FUNCTIONAL_AUDIT_ONLY',
                 note='Packet and profiler probes were active. No performance ranking.'))
        trials={}
        for filename in ('00_i1k512_0.json','01_longbench_0.json'):
            ar=root/'runs/exact_ar/agg'/filename
            arm=root/'runs'/f'exact_{method}'/'pv_d'/filename
            if ar.exists() and arm.exists():
                target_ref,testing=read(ar),read(arm)
                trials[filename]=exact_pair(target_ref,testing) | dict(
                    ref_artifact_sha256=digest(ar),tested_artifact_sha256=digest(arm))
        ar_gate=('PASSED_SCOPE_ONLY' if len(trials)==2 and all(t['passed'] for t in trials.values())
                 else 'HOLD_RUNTIME_OR_CORRECTNESS' if trials else 'NOT_RUN')
        correctness[method]=dict(gated_check='LOCAL_LOOKUP_AND_WEIGHT_EQUALITY',
            paired_target_ar_verdict=ar_gate,
            paired_target_ar=trials or {'status':'NOT_RUN'},
            proposed_variant='NOT_RUN_NO_CODE_CHANGE_TO_EMBEDDING')
    csv_write(out/'embedding_placement.csv',place or [dict(evidence='NOT_RUN')])
    csv_write(out/'memory_breakdown.csv',memory or [dict(evidence='NOT_RUN')])
    csv_write(out/'communication_breakdown.csv',wire or [dict(evidence='NOT_RUN')])
    csv_write(out/'embedding_microbenchmark.csv',[dict(arm='M0 versus M1',evidence='NOT_RUN',
                       reason='Do not manufacture a remote embedding baseline. Isolated lookup was an identity check.')])
    csv_write(out/'online_serving_results.csv',serving+[dict(arm='A/B/C',evidence='NOT_RUN',
                       note='The placement gate did not justify a new replication arm.')])
    write(out/'embedding_weight_audit.json',dict(checkpoints=checkpoint_inventory(),methods=runtime))
    write(out/'correctness_receipts.json',correctness)
    write(out/'gate_decision.json',dict(methods={k:v['status'] for k,v in runtime.items()},
          candidate_c='NOT_RUN_EXISTING_LOCAL_LOOKUP',
          additional_embedding_replication_bytes_avoided_per_proposal=0 if all(
            v['status']=='ALREADY_REPLICATED_LOCAL_EMBEDDING' for v in runtime.values()) else None,
          online_latency_gain='UNMEASURED',architecture_crossover='NOT_RUN',
          no_end_to_end_inference_from_probe=True))
    start=read(root/'campaign_start.json')
    p=preserve(start)
    sources=start['phase13_source_digests']
    source_same=all(digest(Path(path))==sha for path,sha in sources.items())
    if not p['passed'] or not source_same:
        raise RuntimeError('Protected worktree, runner, or checkpoint did not pass preservation.')
    write(out/'preservation.json',p | dict(phase13_sources_identical=source_same,n_sources=len(sources),
                                           phase13_active_at_close=phase13_active()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RAW)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    release(a.root,a.out)


if __name__=='__main__':
    main()
