"""Keep profiling and producer changes inside worker processes."""

import atexit
from collections import Counter
from functools import wraps
import os
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.v1.worker.gpu_worker import Worker

from ..sd_pdv_phase7.common import write
from ..sd_pdv_phase11 import worker as retained
from ..sd_pdv_phase6.worker import replace
from .producer import install


def state_bytes(runner, cache):
    stores = {}
    target = runner.get_model()
    draft = runner.get_draft_model()
    for scope, model in (('target', target), ('draft', draft)):
        if model is None:
            continue
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            tensor = t.untyped_storage()
            key = (str(t.device), tensor.data_ptr())
            if not tensor.nbytes():
                continue
            if key not in stores:
                stores[key] = (scope, name, tensor.nbytes())
            elif stores[key][0] != scope and stores[key][0] != 'shared':
                stores[key] = ('shared', name, tensor.nbytes())
    counts = Counter()
    for scope, name, size in stores.values():
        kind = 'embedding' if 'embed_tokens' in name else 'lm_head' if 'lm_head' in name else 'other'
        counts[scope + '_' + kind] += size
    groups = []
    for i, group in enumerate(cache.kv_cache_groups):
        spec = group.kv_cache_spec
        groups.append(dict(group=i, layers=list(group.layer_names),
                           spec=type(spec).__name__, page_size_bytes=spec.page_size_bytes,
                           block_size=spec.block_size,
                           eagle_group=bool(getattr(group, 'is_eagle_group', False))))
    return dict(model_storages=dict(counts), kv_groups=groups, cache_num_blocks=cache.num_blocks,
                backing_tensors=[dict(bytes=t.size, layers=t.layers, offset=t.offset,
                                      layer_stride=t.layer_stride, block_stride=t.block_stride)
                                 for t in cache.kv_cache_tensors],
                cache_config_bytes=sum(t.size for t in cache.kv_cache_tensors))


def cuda_snapshot():
    stats = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    return dict(allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), free_device_bytes=free,
                total_device_bytes=total, inactive_split_bytes=stats.get('inactive_split_bytes.all.current'))


class Phase13:
    def initialize_from_config(self, cache):
        if os.environ.get('SD13_DUAL')=='1':
            from vllm.v1.worker.gpu import model_runner
            from .resume import dual_graph_manager
            with patch.object(model_runner,'ModelCudaGraphManager',
                              dual_graph_manager(model_runner.ModelCudaGraphManager)):
                super().initialize_from_config(cache)
        elif os.environ.get('SD13_VARLEN')=='1':
            from vllm.v1.worker.gpu import model_runner
            original=model_runner.ModelCudaGraphManager

            def variable(*args, **kwargs):
                if kwargs.get('varlen_decode') or kwargs.get('ubatch_runner') is not None:
                    raise ValueError('Keep adaptive verification and DBO disabled.')
                return original(*args, **(kwargs | {'varlen_decode':True}))

            with patch.object(model_runner,'ModelCudaGraphManager',variable):
                super().initialize_from_config(cache)
        else:
            super().initialize_from_config(cache)
        self.sd13_active = False
        self.sd13_events = []
        self.sd13_rows = []
        self.sd13_skips = 0
        self.sd13_pass = 0
        self.sd13_batch = None
        self.sd13_graph_dispatch = Counter()
        self.sd13_path = Path(os.environ['SD13_STATE'])
        self.sd13_arm = os.environ['SD13_ALPHA']
        self.sd13_role = os.environ['SD13_ROLE']
        runner = self.model_runner
        self.sd13_state = state_bytes(runner, cache)
        self.sd13_init = cuda_snapshot()
        self.sd13_graph = None
        if self.sd13_role=='p' and hasattr(self,'sd6_sink'):
            from vllm.v1.core.sched.scheduler import Scheduler
            sink=self.sd6_sink

            def observe_ack(original):
                def tracked(scheduler, output):
                    result=original(scheduler,output)
                    if sink.on:
                        for req in sorted(output.finished_sending or ()):
                            sink.emit('kv_sender_ack',req=req)
                    return result
                return tracked

            replace(Scheduler,'_update_from_kv_xfer_finished',observe_ack)
        atexit.register(self.save_state, 'final')

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        runner = self.model_runner
        # Native startup exercises synthetic decode after a synthetic prefill.
        # Those requests have no producer-only max-token contract.
        if self.sd13_arm != 'native':
            if self.sd13_role != 'p' or not self.use_v2_model_runner:
                raise RuntimeError('The writer requires the dedicated V2 Prefill role.')
            install(runner, self.sd13_arm, shadow=os.environ.get('SD13_SHADOW') == '1',
                    shadow_prefill_only=os.environ.get('SD13_SHADOW_PREFILL') == '1')
        if os.environ.get('SD13_SAMPLE') == '1' and runner.speculator is not None:
            self.observe(runner.speculator, 'propose', 'draft_total')
            manager = runner.cudagraph_manager
            if manager is not None:
                def take_dispatch(original):
                    def measured(*args, **kwargs):
                        desc=original(*args,**kwargs)
                        if self.sd13_active and self.sd6_ids:
                            label=f'{desc.cg_mode.name}:{desc.uniform_token_count}:{desc.max_query_len}'
                            self.sd13_graph_dispatch[label]+=1
                        return desc
                    return measured
                replace(manager,'dispatch',take_dispatch)
            if self.sd13_role == 'p':
                for attr in ('_prefill', '_fused_multi_step_decode', '_multi_step_decode', '_precompute_context_kv'):
                    if hasattr(runner.speculator, attr):
                        self.observe(runner.speculator, attr, attr)
        self.sd13_graph = cuda_snapshot()
        self.save_state()
        return result

    def observe(self, instance, attr, label):
        original = getattr(instance, attr)

        @wraps(original)
        def measured(*args, **kwargs):
            if not self.sd13_active or len(self.sd13_events) >= 8192:
                self.sd13_skips += int(self.sd13_active)
                return original(*args, **kwargs)
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            previous = self.sd13_batch
            batch = args[0] if attr == 'propose' else previous
            if attr=='propose':
                self.sd13_batch=batch
            first.record()
            try:
                out = original(*args, **kwargs)
            finally:
                self.sd13_batch=previous
            last.record()
            metadata=dict(
                component=label, requests=list(batch.req_ids) if batch else [],
                scheduled=batch.num_scheduled_tokens.tolist() if batch else [],
                prefill=batch.is_prefilling_np.tolist() if batch else [])
            if attr=='propose':
                aux=args[4] if len(args)>4 else None
                metadata.update(aux_shapes=[list(t.shape) for t in aux] if aux else [],
                                aux_dtype=str(aux[0].dtype) if aux else None,
                                aux_bytes=sum(t.nbytes for t in aux) if aux else 0)
            self.sd13_events.append((first, last, metadata))
            return out

        setattr(instance, attr, measured)

    def save_state(self, stage=None):
        if not hasattr(self, 'sd13_path') or not self.sd13_path.parent.is_dir():
            return
        path = self.sd13_path if stage is None else self.sd13_path.with_suffix(f'.{stage}.json')
        write(path, self.sd13_state | dict(role=self.sd13_role, variant=self.sd13_arm,
              after_init=self.sd13_init, after_graph=self.sd13_graph, cuda_events=self.sd13_rows,
              event_overflow=self.sd13_skips,
              target_graph_dispatch=dict(self.sd13_graph_dispatch),
              producer=getattr(self.model_runner, 'sd13_producer', None)))

    def profile(self, is_start=True, *args, **kwargs):
        self.sd13_active = is_start
        result = super().profile(is_start, *args, **kwargs)
        if not is_start:
            self.sd13_rows.extend(x | dict(ms=begin.elapsed_time(end) if end.query() else None)
                                  for begin, end, x in self.sd13_events)
            self.sd13_events.clear()
            self.sd13_pass += 1
            self.save_state(f'profile{self.sd13_pass}')
        return result


class StateWorker(Phase13, Worker):
    pass


class NativeEvents(Phase13, retained.NativeEvents):
    pass


class NativePhysicalEvents(Phase13, retained.NativePhysicalEvents):
    pass
