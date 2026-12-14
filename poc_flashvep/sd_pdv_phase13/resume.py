"""Falsify the need for placeholder queries at the imported prompt tail."""

from inspect import getsource
from textwrap import dedent

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


def imported_tail(request, computed):
    params = request.kv_transfer_params or {}
    return bool(params.get('remote_request_id') and not params.get('do_remote_decode')
                and request.num_output_tokens == request.num_preemptions == 0
                and computed == request.num_prompt_tokens - 1)


def make_schedule(original, *, pure=False):
    source = dedent(getsource(original))
    needle = 'and num_new_tokens == 1\n'
    if source.count(needle)!=1 or 'pad_spec_decode = True' not in source:
        raise RuntimeError('Unsupported scheduler shape. Do not patch ambiguous padding logic.')
    lines = source.splitlines(keepends=True)
    line = next(i for i,x in enumerate(lines) if x.lstrip() == needle)
    indent = lines[line][:len(lines[line])-len(lines[line].lstrip())]
    predicate='_sd13_imported_tail(request, num_computed_tokens)'
    if pure:
        predicate='(not scheduled_running_reqs and '+predicate+')'
    lines.insert(line+1,indent+'and not '+predicate+'\n')
    env=original.__globals__ | {'_sd13_imported_tail':imported_tail}
    exec(compile(''.join(lines), '<phase13 native imported-tail guard>', 'exec'), env)
    return env['schedule']


class NoResumePadding(AsyncScheduler):
    # Keep the native engine's async commit, rollback, token budget and KV
    # allocator. Only skip the -1 placeholders where no proposal exists yet.
    schedule = make_schedule(Scheduler.schedule)


class NoIdleResumePadding(AsyncScheduler):
    # Preserve uniform K+1 verification graphs for mixed admission batches.
    schedule = make_schedule(Scheduler.schedule,pure=True)


def dual_graph_manager(original):
    """Capture native K+1 graphs plus one-query admission graphs."""
    base=original._init_candidates
    source=dedent(getsource(base))
    old='decode_query_lens = [self.decode_query_len]'
    if source.count(old)!=1:
        raise RuntimeError('Unexpected graph capture families for the pinned runtime.')
    env=base.__globals__.copy()
    exec(compile(source.replace(old,'decode_query_lens = sorted({1, self.decode_query_len})'),
                 '<phase13 dual native graph widths>','exec'),env)

    class DualWidth(original):
        _init_candidates=env['_init_candidates']

    return DualWidth
