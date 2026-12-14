"""Use the matched native P/DV harness with scoped producer and observer hooks."""

import argparse
import asyncio
from hashlib import sha256
import json
import sys
from pathlib import Path
from unittest.mock import patch

import aiohttp

from ..sd_pdv_phase4 import serve as launch
from ..sd_pdv_phase6 import serve as observed
from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_phase7.common import write
from ..pd_prefill_acceleration_composability import benchmark
from .boundary import continuation


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--alpha', choices=('native', 'eagle_zero', 'eagle_sync', 'eagle_sink',
                                       'eagle_sink_aligned', 'eagle_native_prefix', 'dflash_context'),
                   default='native')
    p.add_argument('--state', action='store_true')
    p.add_argument('--sample-events', action='store_true')
    p.add_argument('--shadow-kv', action='store_true')
    p.add_argument('--shadow-prefill-only', action='store_true')
    p.add_argument('--p-graph', choices=('FULL_AND_PIECEWISE', 'FULL_DECODE_ONLY', 'PIECEWISE'))
    p.add_argument('--dv-graph', choices=('FULL_AND_PIECEWISE', 'FULL_DECODE_ONLY', 'PIECEWISE'))
    p.add_argument('--boundary-tokens', type=int)
    p.add_argument('--frontier-clip', action='store_true')
    p.add_argument('--reset-apc', action='store_true')
    p.add_argument('--dv-no-pad', choices=('native-graphs','variable-query-graphs','dual-width-idle'))
    options, rest = p.parse_known_args()
    def value(k, default=None):
        return rest[rest.index(k) + 1] if k in rest else default

    if value('--batch', '8192') != '8192' or '--prefill-no-draft' in rest:
        p.error('Keep the 8192 budget and native producer draft cache.')
    if options.alpha != 'native' or options.p_graph or options.dv_graph or options.dv_no_pad:
        if value('--layouts') != 'pd' or len(value('--gpus').split(',')) != 2:
            p.error('Producer interventions require 2GPU 1P/1DV.')
        method = value('--method')
        if options.alpha.startswith('eagle_') and method != 'eagle3':
            p.error('Select the matching EAGLE3 configuration.')
        if options.alpha == 'dflash_context' and method != 'dflash':
            p.error('Select the matching DFlash configuration.')
    observer = value('--observer', 'off')
    if options.sample_events and observer != 'host':
        p.error('Use the bounded host observer to read completed CUDA events.')
    if options.shadow_kv and (options.alpha not in ('eagle_sink','eagle_sink_aligned','eagle_native_prefix')
                              or '--correctness-only' not in rest):
        p.error('Shadow replay is only allowed for EAGLE sink correctness runs.')
    if options.shadow_prefill_only and not options.shadow_kv:
        p.error('The two prefill references require a shadow KV run.')
    if options.boundary_tokens is not None and (value('--layouts') != 'pd'
            or options.alpha != 'native' or '--correctness-only' not in rest):
        p.error('Use an unmodified 1P/1DV runtime for the frontier diagnostic.')
    if options.frontier_clip and (options.boundary_tokens is None or options.boundary_tokens<2 or '--apc' in rest):
        p.error('Clip a nonempty 1P/1DV continuation only with APC off.')
    if options.reset_apc and ('--apc' not in rest or observer != 'host'):
        p.error('Use the host observer and reset both APC caches before each matched warmup.')
    if options.dv_no_pad and (value('--method')=='ar' or options.alpha!='native' or
                              options.boundary_tokens is not None or '--cpu-async' in rest):
        p.error('Change only the imported DV tail in this ablation.')

    out = Path(value('--out'))
    original = launch.servers

    def servers(a, layout, physical, port):
        plan = original(a, layout, physical, port)
        for w in plan:
            cmd = w['cmd']
            role = w['role']
            alpha = options.alpha if role == 'p' else 'native'
            state_path = out / layout / f'sd13-role-{w["gpu"]}.json'
            w['env'].update(SD13_STATE=str(state_path), SD13_ROLE=role, SD13_ALPHA=alpha,
                            SD13_SAMPLE=str(int(options.sample_events)),
                            SD13_SHADOW=str(int(options.shadow_kv and role == 'p')),
                            SD13_SHADOW_PREFILL=str(int(options.shadow_prefill_only and role == 'p')),
                            SD13_VARLEN=str(int(options.dv_no_pad=='variable-query-graphs' and role=='d')),
                            SD13_DUAL=str(int(options.dv_no_pad=='dual-width-idle' and role=='d')))
            if options.reset_apc:
                if not w['url'].startswith('http://127.0.0.1:'):
                    raise ValueError('The reset control requires loopback-only servers.')
                w['env']['VLLM_SERVER_DEV_MODE'] = '1'
            if observer == 'off' and (options.state or alpha != 'native' or options.dv_no_pad):
                observed.put_flag(cmd, '--worker-cls', __package__ + '.worker.StateWorker')
            if role=='d' and options.dv_no_pad:
                scheduler = 'NoIdleResumePadding' if options.dv_no_pad=='dual-width-idle' else 'NoResumePadding'
                cmd.extend(['--async-scheduling', '--scheduler-cls', __package__+'.resume.'+scheduler])
            graph = options.p_graph if role == 'p' else options.dv_graph if role == 'd' else None
            if graph:
                i = cmd.index('--compilation-config') + 1
                compilation = json.loads(cmd[i])
                compilation['cudagraph_mode'] = graph
                cmd[i] = json.dumps(compilation)
            w['phase13_producer'] = alpha
        return plan

    command = list(sys.argv)
    sources = {file.name:file.read_bytes() for file in Path(__file__).parent.glob('*.py')}
    original_run = native.run_layout

    def run_layout(*args, **kwargs):
        if not options.reset_apc:
            return original_run(*args, **kwargs)
        original_cohort = native.cohort

        async def reset_cohort(a, plan, *tail, **options):
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
                async def clear(worker):
                    for _ in range(6):
                        async with session.post(worker['url'] + '/reset_prefix_cache') as response:
                            response.raise_for_status()
                            if (await response.json()).get('success') is True:
                                return
                        await asyncio.sleep(.4)
                    raise RuntimeError('APC reset did not drain. Do not compare this cohort.')
                await asyncio.gather(*(clear(w) for w in plan))
            report = await original_cohort(a, plan, *tail, **options)
            report['reset_prefix_cache_before_warmup'] = True
            return report

        with patch.object(native, 'cohort', reset_cohort):
            return original_run(*args, **kwargs)

    try:
        request = (benchmark.timed_request if options.boundary_tokens is None else
                   continuation(options.boundary_tokens, options.frontier_clip))
        with (patch.object(launch, 'servers', servers), patch.object(benchmark, 'timed_request', request),
              patch.object(native, 'run_layout', run_layout),
              patch.object(observed, '__package__', __package__),
              patch.object(sys, 'argv', [sys.argv[0], *rest])):
            observed.main()
    finally:
        if out.is_dir():
            snapshot = out/'phase13_source'
            snapshot.mkdir()
            for filename, content in sources.items():
                with (snapshot/filename).open('xb') as f:
                    f.write(content)
            write(out / 'phase13_invocation.json', dict(command=command, options=vars(options),
                  source_sha256={name:sha256(content).hexdigest() for name,content in sources.items()}))


if __name__ == '__main__':
    main()
