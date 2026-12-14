"""Replay two independent, initialized Native V2 stages in one CUDA context.

This is an offline instrument. Both model runners retain their own KV blocks,
graph pool, activation buffers, and workspace. Do not use it as an online arm.
"""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import ctypes
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import subprocess

from ..sd_pdv_motivation_discovery.config import DRAFTS, TARGET_REPO, snapshot
from ..sd_pdv_phase7.common import digest, read, write
from .campaign import COLLECTOR, RAW


def shape(state, sched, k):
    if state is None or any(state.is_prefilling_np):
        return None
    ids = tuple(state.req_ids)
    if not ids or any(len(sched.scheduled_spec_decode_tokens.get(r, ())) != k for r in ids):
        return None
    if any(int(t) != k+1 for t in state.num_scheduled_tokens):
        return None
    return ids


def cpu_hash(tensors):
    h = sha256()
    for t in tensors:
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def stage_hash(role, tensors):
    if role == 'D':
        return cpu_hash(tensors)
    # Native allocates the rectangular token matrix with new_empty and writes
    # only the accepted/committed prefix. AsyncOutput consumes this same prefix.
    # Hash both count arrays and every valid token. Never read the unused tail.
    tokens, sampled, rejected = (t.detach().cpu() for t in tensors)
    if tokens.ndim!=2 or len(tokens)!=len(sampled) or len(sampled)!=len(rejected):
        raise ValueError('Unexpected Native rejection sampler output shape.')
    lengths = sampled.tolist()
    if any(n<0 or n>tokens.shape[1] for n in lengths):
        raise ValueError('Invalid committed prefix length.')
    return cpu_hash((sampled,rejected,*(row[:n] for row,n in zip(tokens,lengths,strict=True))))


class NoShape(RuntimeError):
    pass


class Engine:
    def __init__(self, a, name):
        from vllm import LLM
        from vllm.platforms import current_platform
        from vllm.v1.worker import workspace

        # Each runner's graphs own a different allocator pool. Preserve both
        # workspace managers for the duration of the experiment.
        platform = type(current_platform)
        platform._global_graph_pool = None
        self.llm = LLM(model=str(snapshot(TARGET_REPO)), dtype='bfloat16', tensor_parallel_size=1,
                       max_model_len=a.context, max_num_seqs=a.seqs, max_num_batched_tokens=8192,
                       enable_prefix_caching=False, enable_chunked_prefill=True,
                       kv_cache_memory_bytes=a.kv << 30, gpu_memory_utilization=.12,
                       speculative_config=dict(method=a.method, model=str(snapshot(DRAFTS[a.method])),
                                               num_speculative_tokens=a.k),
                       compilation_config=dict(cudagraph_mode='FULL_AND_PIECEWISE'),
                       disable_log_stats=True, async_scheduling=False)
        self.core = self.llm.llm_engine.engine_core.engine_core
        self.runner = self.core.model_executor.driver_worker.worker.model_runner
        self.workspace = workspace.current_workspace_manager()
        self.pool = self.runner.cudagraph_manager.pool
        self.mode = name
        self.ids = None
        self.want = 0
        self.hits = 0
        self.call = None
        self.meta = None
        self.graphs = Counter()
        self.install(a.k)

    @contextmanager
    def active(self):
        from vllm.config import set_current_vllm_config
        from vllm.v1.worker import workspace

        old = workspace._manager
        workspace._manager = self.workspace
        try:
            with set_current_vllm_config(self.runner.vllm_config):
                yield
        finally:
            workspace._manager = old

    def install(self, k):
        r = self.runner
        old_gather = r.gather_batch_req_state

        @wraps(old_gather)
        def gather(scheduler_output, dummy_run):
            state, count = old_gather(scheduler_output, dummy_run)
            self.ids = shape(state, scheduler_output, k) if self.call and not dummy_run else None
            if self.mode=='V':
                self.desc=None
            return state, count

        r.gather_batch_req_state = gather
        if self.mode == 'D':
            old = r.speculator.propose
            for key in ('query_cudagraph_manager','prefill_cudagraph_manager','decode_cudagraph_manager'):
                manager = getattr(r.speculator, key, None)
                if manager is None:
                    continue

                def wrapped(run, kind):
                    def run_graph(desc, *args, **kwargs):
                        if self.call is not None:
                            self.graphs[kind] += 1
                        return run(desc, *args, **kwargs)
                    return run_graph

                manager.run_fullgraph = wrapped(manager.run_fullgraph, key)

            @wraps(old)
            def proposal(batch, *args, **kwargs):
                if not self.ready(batch):
                    return old(batch, *args, **kwargs)

                def stage():
                    with self.active():
                        return (old(batch, *args, **kwargs),)

                self.graphs.clear()
                baseline = stage()
                meta = self.describe(batch) | dict(graph_calls=dict(self.graphs))
                self.call(stage, baseline, meta)
                self.call = None
                # Recreate the Native draft output for the normal engine exit.
                return stage()[0]

            r.speculator.propose = proposal
            return

        manager = r.cudagraph_manager
        run_graph = manager.run_fullgraph
        self.desc = None

        @wraps(run_graph)
        def record_desc(desc):
            if self.ids:
                self.desc = desc
            return run_graph(desc)

        manager.run_fullgraph = record_desc
        sample = r.sample

        @wraps(sample)
        def verification(hidden, batch, grammar):
            if self.desc is None or not self.ready(batch):
                return sample(hidden, batch, grammar)
            desc = self.desc
            if desc.cg_mode.name != 'FULL':
                raise AssertionError('Replay requires Native FULL Verify graphs.')

            def stage():
                with self.active():
                    out = run_graph(desc)
                    h = out[0] if isinstance(out, tuple) else out
                    sampled, n, rejected = sample(h, batch, grammar)
                    return sampled.sampled_token_ids, n, rejected

            result = sample(hidden, batch, grammar)
            baseline = result[0].sampled_token_ids, result[1], result[2]
            meta = self.describe(batch) | dict(graph_mode='FULL', graph_tokens=int(desc.num_tokens),
                committed_tokens=int(result[1].sum().item()), rejected_tokens=int(result[2].sum().item()))
            self.call(stage, baseline, meta)
            self.call = None
            return sample(hidden, batch, grammar)

        r.sample = verification

    def ready(self, batch):
        if not (self.call and self.ids == tuple(batch.req_ids) and batch.num_reqs == self.want):
            return False
        self.hits += 1
        return self.hits == 2

    def describe(self, b):
        return dict(batch=b.num_reqs, queries=b.num_tokens,
                    input_lengths=[int(p) for p in b.seq_lens[:b.num_reqs].cpu().tolist()],
                    reqs=list(b.req_ids), worker_pid=os.getpid())

    def generate(self, prompts, action):
        from vllm import SamplingParams

        self.call = action
        self.want = len(prompts)
        self.hits = 0
        if self.mode == 'V':
            self.desc = None
        ids = [dict(prompt_token_ids=t) for t in prompts]
        prefill_waves=(sum(map(len,prompts))+8191)//8192
        output=max(48,min(192,(prefill_waves+4)*(self.runner.num_speculative_steps+1)))
        with self.active():
            results = self.llm.generate(ids, SamplingParams(temperature=0, max_tokens=output,
                                        ignore_eos=True), use_tqdm=False)
        if self.call is not None:
            self.call = None
            raise NoShape(f'{self.mode}: no measured step with {self.want} full speculative requests.')
        return [tuple(x.outputs[0].token_ids) for x in results]


class Trace:
    def __init__(self, path):
        self.path = path
        self.lib = ctypes.CDLL(str(COLLECTOR))
        self.lib.sd_mark.argtypes = [ctypes.c_uint64]
        self.lib.sd_stop.argtypes = [ctypes.c_char_p]
        self.lib.sd_timestamp.restype = ctypes.c_uint64
        self.id = 0
        self.labels = {}
        if self.lib.sd_prepare():
            raise RuntimeError('CUPTI could not prepare.')

    def start(self):
        if self.lib.sd_start():
            raise RuntimeError('CUPTI could not start.')

    @contextmanager
    def mark(self, mode, rep, role):
        self.id += 1
        self.labels[self.id] = dict(mode=mode, rep=rep, role=role)
        self.lib.sd_mark(self.id)
        try:
            yield
        finally:
            self.lib.sd_pop()

    def stop(self):
        status = self.lib.sd_stop(os.fsencode(self.path.with_suffix('.activity.csv')))
        write(self.path.with_suffix('.markers.json'), dict(labels=self.labels, status=status))
        if status:
            raise RuntimeError(f'CUPTI could not write activity: {status}')


class Timing:
    """Stage CUDA events before an independent start gate, then join on device."""

    def __init__(self, priority):
        self.d = torch.cuda.Stream()
        self.v = torch.cuda.Stream(priority=priority)
        self.launch = torch.cuda.Stream()
        self.finish = torch.cuda.Stream()

    def measure(self, stages, mode, n, refs, *, trace=None, nvtx=False):
        names = dict(D=['D'], V=['V'], DV=['D','V'], VD=['V','D'], C_DV=['D','V'], C_VD=['V','D'])[mode]
        release = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        pairs = {}
        values = {}
        # The start delay need only cover CPU submission. It is not timed.
        with torch.cuda.stream(self.launch):
            torch.cuda._sleep(18_000_000 if not trace else 36_000_000)
            release.record()
        for side in names:
            stream = self.d if (side == 'D' or not mode.startswith('C')) else self.v
            with torch.cuda.stream(stream):
                stream.wait_event(release)
                enter, leave = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                enter.record()
                with (trace.mark(mode, n, side) if trace else
                      torch.cuda.nvtx.range('SD12_' + side) if nvtx else nullcontext()):
                    values[side] = stages[side]()
                leave.record()
                pairs[side] = (enter, leave)
        queued = not release.query()
        with torch.cuda.stream(self.finish):
            for _, event in pairs.values():
                self.finish.wait_event(event)
            done.record()
        done.synchronize()
        offsets = {side: [release.elapsed_time(enter), release.elapsed_time(leave)]
                   for side,(enter,leave) in pairs.items()}
        begins = [pair[0] for pair in offsets.values()]
        ends = [pair[1] for pair in offsets.values()]
        side_exact = {side:stage_hash(side,values[side]) == refs[side] for side in names}
        exact = all(side_exact.values())
        return dict(mode=mode, rep=n, prequeued=queued, exact=exact,
                    makespan_ms=max(ends)-min(begins), join_ms=release.elapsed_time(done),
                    offsets_ms=offsets, side_exact=side_exact)


def measured_pair(a, path, stages, baselines, metadata):
    if sum(m['queries'] for m in metadata.values()) > 8192:
        raise AssertionError('Outstanding scheduled query count exceeds the worker budget.')
    if not metadata['D']['graph_calls']:
        raise AssertionError('No Native Draft graph executed in the captured stage.')
    refs = {side:stage_hash(side,tensors) for side,tensors in baselines.items()}
    timer = Timing(a.priority)
    torch.cuda.synchronize()
    orders = ['D','V','DV','VD','C_DV','C_VD']
    rng = Random(a.seed)
    for _ in range(2):
        for mode in orders:
            timer.measure(stages,mode,-1,refs)
    clean = []
    for i in range(a.reps):
        rng.shuffle(orders)
        clean.extend(timer.measure(stages,mode,i,refs) for mode in orders)
    profiled = []
    if a.trace_reps:
        tracer = Trace(path)
        tracer.start()
        try:
            for i in range(a.trace_reps):
                rng.shuffle(orders)
                profiled.extend(timer.measure(stages,mode,i,refs,trace=tracer) for mode in orders)
        finally:
            tracer.stop()
    if a.nvtx_mode:
        with torch.cuda.nvtx.range('SD12_KERNEL_META'):
            for i in range(3):
                timer.measure(stages,a.nvtx_mode,i,refs,nvtx=True)
    after = []
    for i in range(min(8, a.reps)):
        rng.shuffle(orders)
        after.extend(timer.measure(stages,mode,i,refs) for mode in orders)
    resource_status, resources = 'NOT_RUN', []
    if a.gpm:
        from pynvml import NVMLError
        from .gpm import collect

        try:
            resources, resource_status = collect(a.gpu, stages)
        except NVMLError as exc:
            resource_status = f'GPM_HOLD: {exc}'
    write(path.with_suffix('.timing.json'),dict(meta=metadata, clean=clean, profiled=profiled,
         after=after, references=refs, algorithm=a.method, k=a.k, priority=a.priority,
         device=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         resource_windows=resources, resource_status=resource_status,
         stage_boundary='Native Draft.propose / Native Verify graph plus rejection sampler'))


def banks(case):
    banks = {}
    for side in ('D','V'):
        bank, count = case[side]
        rows = read(RAW/'inputs'/f'{bank}.development.json')['rows']
        # Independent document inputs. The two runners also allocate independent KV.
        lo = 0 if side == 'D' else (case['D'][1] if bank == case['D'][0] else 0)
        lo = case.get(side+'_offset',lo)
        bank_rows = []
        seen = set()
        for row in rows:
            p = tuple(row['prompt'])
            if p not in seen:
                bank_rows.append(p)
                seen.add(p)
        if lo + count > len(bank_rows):
            raise ValueError(f'Not enough disjoint prompts in {bank}.')
        banks[side] = [list(p) for p in bank_rows[lo:lo+count]]
    return banks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, choices=range(8), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--method', choices=('dflash','eagle3'), required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--kv', type=int, default=12)
    p.add_argument('--context', type=int, default=34816)
    p.add_argument('--seqs', type=int, default=32)
    p.add_argument('--seed', type=int, default=120377)
    p.add_argument('--reps', type=int, default=24)
    p.add_argument('--trace-reps', type=int, default=3)
    p.add_argument('--priority', type=int, choices=(-1,0), default=0)
    p.add_argument('--nvtx-mode', choices=('D','V','C_DV','C_VD'))
    p.add_argument('--gpm', action='store_true')
    a = p.parse_args()
    if (a.method, a.k) not in {('dflash',15),('eagle3',5),('dflash',7),('eagle3',3)}:
        p.error('Use a registered speculative configuration.')
    gpu = subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid',
                                   '--format=csv,noheader'], text=True).strip()
    a.out.mkdir()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      VLLM_USE_V2_MODEL_RUNNER='1', SD2_CUPTI_DRIVER_ONLY='1', SD2_CUPTI_KERNEL_ONLY='1')
    import sys
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    os.environ.setdefault('VLLM_CACHE_ROOT',str(RAW/'caches'/f'replay_{a.method}'))
    global torch
    import torch
    write(a.out/'replay_plan.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
         gpu_uuid=gpu, code_sha256=digest(__file__), case_sha256=digest(a.cases),
         target_snapshot=str(snapshot(TARGET_REPO)),draft_snapshot=str(snapshot(DRAFTS[a.method]))))
    with torch.inference_mode():
        draft, verify = Engine(a,'D'), Engine(a,'V')
        if draft.workspace is verify.workspace or draft.pool == verify.pool:
            raise RuntimeError('The Native graph pools or workspaces were not isolated.')
        storage = [{t.untyped_storage().data_ptr() for t in r.runner.kv_caches} for r in (draft,verify)]
        if not all(storage) or storage[0] & storage[1]:
            raise RuntimeError('The replay engines must not share resident KV allocations.')
        write(a.out/'runtime_isolation.json',dict(graph_pools_disjoint=True,workspace_disjoint=True,
             kv_storage_disjoint=True,kv_allocations=[len(s) for s in storage],pid=os.getpid(),
             cuda_logical_device=torch.cuda.current_device(),gpu_uuid=gpu,
             scope='offline native stage replay only'))
        failures = []
        for case in read(a.cases):
            print('CASE',case['id'],case['D'],case['V'],flush=True)
            paths = a.out/case['id']
            cohort = banks(case)

            def draft_ready(d, dref, dm):
                def verify_ready(v,vref,vm):
                    measured_pair(a, paths, dict(D=d,V=v), dict(D=dref,V=vref), dict(D=dm,V=vm))
                try:
                    verify.generate(cohort['V'],verify_ready)
                except NoShape as exc:
                    failures.append(dict(id=case['id'],error=repr(exc)))

            try:
                draft.generate(cohort['D'],draft_ready)
            except NoShape as exc:
                failures.append(dict(id=case['id'],error=repr(exc)))
            except (RuntimeError, ValueError) as exc:
                # A failure while a native step is in flight invalidates the current engine state.
                failures.append(dict(id=case['id'],error=repr(exc)))
                write(a.out/'failures.json',failures)
                raise
        write(a.out/'failures.json',failures)
    print('REPLAY_COMPLETE', len(read(a.cases)), flush=True)


if __name__ == '__main__':
    main()
