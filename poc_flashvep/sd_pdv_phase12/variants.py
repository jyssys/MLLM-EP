"""Test alternative CUDA execution on the same frozen Native stage fixtures."""

import argparse
from contextlib import contextmanager, nullcontext
from random import Random
from statistics import median
import sys
from unittest.mock import patch

from ..sd_pdv_phase7.common import write
from . import replay


def graph_pair(a, path, stages, refs, metadata, *, child_nodes=False):
    import torch

    root=torch.cuda.Stream()
    dstream=torch.cuda.Stream()
    vstream=torch.cuda.Stream()
    graphs={}
    results={}
    modes={'D':['D'],'V':['V'],'SERIAL':['D','V'],'FORK_JOIN':['D','V']}
    for _ in range(4):
        for fn in stages.values():
            fn()
    torch.cuda.synchronize()
    for mode,sides in modes.items():
        graph=torch.cuda.CUDAGraph()
        val={}
        with torch.cuda.graph(graph,stream=root,capture_error_mode='thread_local'):
            if mode=='FORK_JOIN':
                dstream.wait_stream(root)
                vstream.wait_stream(root)
                for side,stream in (('D',dstream),('V',vstream)):
                    with torch.cuda.stream(stream):
                        val[side]=stages[side]()
                root.wait_stream(dstream)
                root.wait_stream(vstream)
            else:
                for side in sides:
                    val[side]=stages[side]()
        graphs[mode]=graph
        results[mode]=val
    rows=[]
    rng=Random(a.seed+487)
    order=list(modes)
    for i in range(a.reps+3):
        rng.shuffle(order)
        for mode in order:
            with torch.cuda.stream(root):
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                graphs[mode].replay()
                end.record()
            end.synchronize()
            exact=all(replay.stage_hash(s,t)==refs[s] for s,t in results[mode].items())
            if i>=3:
                rows.append(dict(mode=mode,rep=i-3,span_ms=begin.elapsed_time(end),exact=exact))
    write(path.with_suffix('.variant.json'),dict(variant='explicit_child_graph' if child_nodes else 'combined_graph',
          status='DIAGNOSTIC_EVENTS_ONLY',
          meta=metadata,trials=rows,reduction_pct=100*(1-median(r['span_ms'] for r in rows if r['mode']=='FORK_JOIN')/
          median(r['span_ms'] for r in rows if r['mode']=='SERIAL'))))


def checked(call,*args):
    status,*data=call(*args)
    if int(status):
        raise RuntimeError(f'{call.__name__}: {status.name} ({int(status)})')
    return data[0] if len(data)==1 else data


@contextmanager
def retain_child_graphs():
    """Compose live child graphs explicitly. Never re-launch during capture."""
    from cuda.bindings import driver as d
    import torch

    class ChildGraph(torch.cuda.CUDAGraph):
        def __new__(cls,keep_graph=False):
            return super().__new__(cls,True)

        def __init__(self,keep_graph=False):
            super().__init__(True)

        def capture_end(self):
            super().capture_end()
            self.instantiate()

        def replay(self):
            if not torch.cuda.is_current_stream_capturing():
                return super().replay()
            stream=d.CUstream(torch.cuda.current_stream().cuda_stream)
            capture,_,parent,frontier,_,n=checked(d.cuStreamGetCaptureInfo_v3,stream)
            if capture!=d.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE or n!=len(frontier or []):
                raise RuntimeError('The parent stream frontier is not available.')
            node=checked(d.cuGraphAddChildGraphNode,parent,frontier,n,d.CUgraph(self.raw_cuda_graph()))
            flags=int(d.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES)
            checked(d.cuStreamUpdateCaptureDependencies,stream,[node],1,flags)

    with patch.object(torch.cuda,'CUDAGraph',ChildGraph):
        yield


@contextmanager
def green_streams(sm):
    """Split SM resources once, then use the chosen group and its remainder."""
    from cuda.bindings import driver as d
    import torch

    dev=checked(d.cuDeviceGet,0)
    kind=d.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
    resource=checked(d.cuDeviceGetDevResource,dev,kind)
    parts,n,remaining=checked(d.cuDevSmResourceSplitByCount,1,resource,0,sm)
    if n!=1:
        raise RuntimeError(f'Expected one partition, got {n}.')
    handles=[]
    streams=[]
    contexts=[]
    counts=[]
    try:
        for part in (parts[0],remaining):
            desc=checked(d.cuDevResourceGenerateDesc,[part],1)
            h=checked(d.cuGreenCtxCreate,desc,dev,1)
            handles.append(h)
            stream=checked(d.cuGreenCtxStreamCreate,h,1,0)
            streams.append(stream)
            contexts.append(checked(d.cuCtxFromGreenCtx,h))
            actual=checked(d.cuGreenCtxGetDevResource,h,kind)
            counts.append(int(actual.sm.smCount))
        yield [torch.cuda.ExternalStream(int(s),device=0) for s in streams], contexts, counts
    finally:
        for s in streams:
            checked(d.cuStreamDestroy,s)
        for h in handles:
            checked(d.cuGreenCtxDestroy,h)


def partition_pair(a,path,stages,refs,metadata,sm):
    from cuda.bindings import driver as d
    import torch

    ordinary=replay.Timing(0)
    with green_streams(sm) as (streams,contexts,counts):
        timer=replay.Timing(0)
        timer.d,timer.v=streams
        guarded={}
        for role,ctx in zip(('D','V'),contexts,strict=True):
            def wrap(fn,context):
                def run():
                    checked(d.cuCtxPushCurrent,context)
                    try:
                        return fn()
                    finally:
                        checked(d.cuCtxPopCurrent)
                return run
            guarded[role]=wrap(stages[role],ctx)
        torch.cuda.synchronize()
        rows=[]
        for i in range(a.reps+3):
            ref=ordinary.measure(stages,'DV',i,refs)|dict(policy='FULL_DEVICE_SERIAL')
            restricted=timer.measure(guarded,'C_DV',i,refs)|dict(policy='GREEN_PARTITIONS')
            if i>=3:
                rows.extend((ref,restricted))
        write(path.with_suffix('.variant.json'),dict(variant='green_partition',meta=metadata,
              draft_requested_sm=sm,actual_partition_sms=counts, trials=rows,
              status='DIAGNOSTIC_EVENTS_ONLY'))


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--variant',choices=('combined_graph','explicit_child_graph','green_partition'),required=True)
    p.add_argument('--draft-sms',type=int,default=32)
    x,rest=p.parse_known_args()

    def measure(a,path,stages,baselines,metadata):
        refs={role:replay.stage_hash(role,tensors) for role,tensors in baselines.items()}
        try:
            if x.variant in ('combined_graph','explicit_child_graph'):
                graph_pair(a,path,stages,refs,metadata,child_nodes=x.variant=='explicit_child_graph')
            else:
                partition_pair(a,path,stages,refs,metadata,x.draft_sms)
        except Exception as exc:
            write(path.with_suffix('.variant.json'),dict(variant=x.variant,status='HOLD_VARIANT_RUNTIME',
                  meta=metadata,error=repr(exc)))
            raise

    if x.variant=='explicit_child_graph':
        # Set visibility before importing torch. Importing the subclass does
        # not select a device or allocate GPU memory.
        import os
        from subprocess import check_output
        gpu=rest[rest.index('--gpu')+1]
        os.environ['CUDA_VISIBLE_DEVICES']=check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid',
                                                         '--format=csv,noheader'],text=True).strip()
    with (patch.object(sys,'argv',[sys.argv[0],*rest]), patch.object(replay,'measured_pair',measure),
          (retain_child_graphs() if x.variant=='explicit_child_graph' else nullcontext())):
        replay.main()


if __name__=='__main__':
    main()
