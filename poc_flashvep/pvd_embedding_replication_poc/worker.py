"""Read resident weights and observe the existing packed transport."""

from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from ..sd_pdv_phase2.placement import Worker as Placed, parameter_storage_bytes
from ..sd_pdv_phase4.placed import Worker as GraphFallback
from ..sd_pdv_phase7.common import write


def fingerprint(tensor):
    bits=tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return sha256(memoryview(bits).cast('B')).hexdigest()


def parameter(model, name, physical_gpu):
    t=model.get_parameter(name)
    storage=t.untyped_storage()
    return dict(name=name,shape=list(t.shape),dtype=str(t.dtype),cuda_device=str(t.device),
                physical_gpu=physical_gpu,parameter_bytes=t.nbytes,storage_bytes=storage.nbytes(),
                data_ptr=hex(t.data_ptr()),storage_ptr=hex(storage.data_ptr()),sha256=fingerprint(t))


def graph_state(runner, draft):
    items={'target':runner.cudagraph_manager}
    for attr in ('query_cudagraph_manager','prefill_cudagraph_manager','decode_cudagraph_manager'):
        items[attr]=getattr(draft,attr,None)
    return {name:dict(mode=str(manager.cudagraph_mode),graphs=len(manager.graphs))
            for name,manager in items.items() if manager is not None}


def capture(folder,name,run,devices,enabled=True):
    """Capture only a diagnostic operation, never a performance sample."""
    if not enabled:
        return run(),dict(evidence='NOT_RUN',kernels=[])
    for device in devices:
        torch.cuda.synchronize(device)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
        result=run()
        for device in devices:
            torch.cuda.synchronize(device)
    path=folder/(name+'.chrome.json')
    trace.export_chrome_trace(str(path))
    events=[dict(name=e.name,device_index=e.device_index)
            for e in trace.events() if str(e.device_type).endswith('CUDA')]
    return result,dict(evidence='DIAGNOSTIC_CUPTI',trace_file=path.name,kernels=events)


class Audit:
    def compile_or_warm_up_model(self):
        result=super().compile_or_warm_up_model()
        runner=self.model_runner
        draft=runner.speculator
        target_model=runner.get_model()
        draft_model=draft.model
        target_gpu=int(os.environ['PVD_EMBED_PV_GPU'])
        draft_gpu=int(os.environ['PVD_EMBED_DRAFT_GPU'])
        folder=Path(os.environ['PVD_EMBED_AUDIT_DIR'])
        telemetry=os.environ.get('PVD_EMBED_ATTEST_TRACE')=='1'
        devs=(draft.target,draft.device)
        placement={}
        for role,model,gpu in (('target',target_model,target_gpu),('draft',draft_model,draft_gpu)):
            placement[role]={kind:parameter(model,name,gpu) for kind,name in (
                ('embedding','model.embed_tokens.weight'),('lm_head','lm_head.weight'))}
        tokens=[0,3,17,31,1024,4096,151665,151669,151935]
        checks={}
        outputs={}
        for role,model,device in (('target',target_model,draft.target),('draft',draft_model,draft.device)):
            with torch.inference_mode(),torch.cuda.device(device):
                ids=torch.tensor(tokens,device=device,dtype=torch.long)
                embed=model.model.embed_tokens
                reference=embed.weight.index_select(0,ids)
                call=lambda: model.embed_input_ids(ids)
                out,probe=capture(folder,role+'_local_lookup',call,devs,telemetry)
                checks[role]=dict(exact_to_local_parameter=torch.equal(out,reference),
                    input_device=str(ids.device), output_device=str(out.device),
                    shape=list(out.shape),dtype=str(out.dtype),per_vector_bytes=out[0].nbytes,
                    probe=probe)
                outputs[role]=out.cpu()
        startup={
            'method':os.environ['PVD_EMBED_METHOD'],'target_gpu':target_gpu,'draft_gpu':draft_gpu,
            'placement':placement,'lookup_checks':checks,
            'equal_embedding_weights':placement['target']['embedding']['sha256']==placement['draft']['embedding']['sha256'],
            'equal_lm_heads':placement['target']['lm_head']['sha256']==placement['draft']['lm_head']['sha256'],
            'equal_lookup_outputs_on_probe_ids':torch.equal(outputs['target'],outputs['draft']),
            'draft_has_own_embed_tokens':getattr(draft_model,'has_own_embed_tokens',None),
            'draft_has_own_lm_head':getattr(draft_model,'has_own_lm_head',None),
            'target_unique_parameter_bytes':parameter_storage_bytes(target_model),
            'draft_unique_parameter_bytes':parameter_storage_bytes(draft_model),
            'graph_state':graph_state(runner,draft),
            'peer_buffer':type(draft.peer).__name__,
            'after_warmup_memory':{str(device):dict(allocated=torch.cuda.memory_allocated(device),
                reserved=torch.cuda.memory_reserved(device),max_allocated=torch.cuda.max_memory_allocated(device))
                for device in devs}}
        write(folder/'runtime_embedding_audit.json',startup)
        self.watch_packets(draft,folder,devs,telemetry)
        return result

    def watch_packets(self,draft,folder,devs,telemetry):
        if draft.peer is None or not draft.mirror:
            raise RuntimeError('Use the retained packed, mirrored-cache worker.')
        pack,propose=draft.peer.copy,draft.propose
        packets=[]
        seen=set()
        captured=set()
        trace_rows=folder/'packet_fields.jsonl'

        @wraps(pack)
        def track_pack(tensors):
            received,nbytes=pack(tensors)
            packets.append(dict(packed_bytes=nbytes,fields=[dict(field=key,bytes=t.nbytes,
                dtype=str(t.dtype),shape=list(t.shape),source=str(t.device),
                destination=str(received[key].device)) for key,t in tensors.items()]))
            return received,nbytes

        @wraps(propose)
        def tracked(input_batch,*args,**kwargs):
            packets.clear()
            live=not(kwargs.get('dummy_run') or kwargs.get('is_profile'))
            ids=list(input_batch.req_ids)
            prefill=list(bool(v) for v in input_batch.is_prefilling_np)
            if ids and all(r not in seen for r in ids):
                phase='initial'
            elif ids and not any(prefill) and all(r in seen for r in ids):
                phase='recurrent'
            else:
                phase='chunked_or_mixed'
            run=lambda: propose(input_batch,*args,**kwargs)
            before=draft.target_to_draft_bytes,draft.draft_to_target_bytes,draft.feature_bytes
            diagnostic=None
            if live and ids and telemetry and phase in ('initial','recurrent') and phase not in captured:
                captured.add(phase)
                out,diagnostic=capture(folder,'actual_proposal_'+phase,run,devs)
                write(folder/('actual_proposal_'+phase+'.kernels.json'),diagnostic)
            else:
                out=run()
            if live and ids:
                after=draft.target_to_draft_bytes,draft.draft_to_target_bytes,draft.feature_bytes
                lhs,rhs,ctx=(x-y for x,y in zip(after,before,strict=True))
                with trace_rows.open('a') as f:
                    f.write(json.dumps(dict(step=draft.copy_steps,phase=phase,requests=len(ids),
                         input_rows=input_batch.num_tokens,prefill_requests=sum(prefill), transfer_packets=packets,
                         p_or_v_to_d_bytes=lhs,d_to_v_proposal_bytes=rhs,target_feature_bytes=ctx,
                         embedding_vector_fields=sum(field['field'] in ('embedding','input_embeds','embeds')
                             for packet in packets for field in packet['fields']),
                         diagnostic_kernel_profile=diagnostic is not None))+'\n')
                seen.update(ids)
            return out

        draft.peer.copy=track_pack
        draft.propose=tracked


class AuditPlaced(Audit,Placed):
    pass


class AuditGraphFallback(Audit,GraphFallback):
    pass
