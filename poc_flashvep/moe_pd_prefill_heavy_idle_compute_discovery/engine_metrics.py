"""Collect exact vLLM engine token timing through its opt-in stat logger API."""

import argparse
import atexit
import json
import math
import os
from pathlib import Path
import re
import statistics

from vllm.v1.metrics.loggers import StatLoggerBase


PLUGIN_NAME = 'moe_idle_engine_metrics'
OUTPUT_ENV = 'MOE_IDLE_ENGINE_METRICS'
SCHEMA_VERSION = 1
VLLM_REQUEST = {
    'pull': re.compile(r'^cmpl-pd-study-(\d+):D-0$'),
    'push': re.compile(r'^cmpl-pd-study-(\d+)-0$'),
}


def prepare_stat_logger_overlay(root):
    """Expose a stat logger entry point for one subprocess via PYTHONPATH."""
    root = Path(root).resolve()
    entry = root / 'moe_idle_engine_metrics-0.1.dist-info'
    entry.mkdir(parents=True, exist_ok=True)
    files = {
        'METADATA': 'Metadata-Version: 2.1\nName: moe-idle-engine-metrics\nVersion: 0.1\n',
        'entry_points.txt': (f'[vllm.stat_logger_plugins]\n{PLUGIN_NAME} = '
                             f'{__package__}.engine_metrics:EngineMetricsLogger\n'),
    }
    for name, expected in files.items():
        path = entry / name
        try:
            with path.open('x') as writer:
                writer.write(expected)
        except FileExistsError:
            if path.read_text() != expected:
                raise ValueError(f'Conflicting stat logger entry point at {path}')
    return root


class EngineMetricsLogger(StatLoggerBase):
    """Buffer engine observations already computed by vLLM in its API process."""

    def __init__(self, vllm_config, engine_index=0):
        self._sink = Path(os.environ[OUTPUT_ENV]).open('x')
        self._next = []
        self._sink.write(json.dumps({'schema': SCHEMA_VERSION, 'engine_index': engine_index,
                                     'clock': 'unix_iteration_stats'}) + '\n')
        self._sink.flush()
        atexit.register(self._close)

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
        if iteration_stats is None:
            return
        gaps = iteration_stats.inter_token_latencies_iter
        finished = iteration_stats.finished_requests
        if not gaps and not finished:
            return
        rows = [{'request_id': req.request_id, 'prompt_tokens': req.num_prompt_tokens,
                 'output_tokens': req.num_generation_tokens, 'max_tokens': req.max_tokens_param,
                 'decode_s': req.decode_time, 'tpot_s': req.mean_time_per_output_token,
                 'reason': str(req.finish_reason), 'corrupted': req.is_corrupted}
                for req in finished]
        self._next.append({'epoch_s': iteration_stats.iteration_timestamp,
                           'itl_s': list(gaps), 'finished': rows})
        if len(self._next) >= 256:
            self.log()

    def log_engine_initialized(self):
        pass

    def log(self):
        if self._next:
            self._sink.write(''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in self._next))
            self._sink.flush()
            self._next.clear()

    def _close(self):
        if not self._sink.closed:
            self.log()
            self._sink.close()


def _percentile(values, fraction):
    if not values:
        return None
    position = fraction * (len(values) - 1)
    floor, ceil = math.floor(position), math.ceil(position)
    return 1000 * (values[floor] + (position - floor) * (values[ceil] - values[floor]))


def _summary(values):
    values = sorted(values)
    return {'count': len(values), 'mean_ms': statistics.fmean(values) * 1000 if values else None,
            'p50_ms': _percentile(values, .50), 'p95_ms': _percentile(values, .95),
            'p99_ms': _percentile(values, .99), 'max_ms': values[-1] * 1000 if values else None}


def _client_order(rows):
    if all('study_request_index' in row for row in rows):
        ids = [row['study_request_index'] for row in rows]
        if set(ids) == set(range(len(rows))):
            return dict(zip(ids, rows, strict=True))
    times = [row['arrival'] for row in rows]
    if len(set(times)) == len(rows):
        return dict(enumerate(sorted(rows, key=lambda row: row['arrival'])))
    raise ValueError('Cannot verify request indices without an explicit index or distinct schedule times')


def reduce_cohort(events, cohort, finish_grace_s=.05):
    """Join observations to a client cohort and check counts and timing semantics."""
    plan = json.loads((cohort / 'run.json').read_text())
    request_pattern = VLLM_REQUEST[plan.get('nixl_transport','pull')]
    clients = [json.loads(line) for line in (cohort / 'requests.jsonl').read_text().splitlines() if line]
    by_index = _client_order(clients)
    if not clients or finish_grace_s < 0:
        raise ValueError('Expected client rows and a nonnegative finish grace')
    origin = plan['clock_epoch_minus_mono']
    start = min(row['arrival'] for row in clients) + origin
    finish = max(row['finish'] for row in clients) + origin + finish_grace_s
    gaps, requests, issues = [], {}, []
    if (len(clients) != plan['count'] or len({row['id'] for row in clients}) != len(clients)
            or not all(row['status'] == 'OK' and row.get('tokens') for row in clients)):
        issues.append('Client cohort did not have unique, complete, positively sized outputs')
    with events.open() as source:
        header = json.loads(source.readline())
        if header != {'schema': SCHEMA_VERSION, 'engine_index': 0, 'clock': 'unix_iteration_stats'}:
            raise ValueError(f'Unexpected stat logger file header: {header}')
        for line in source:
            row = json.loads(line)
            observed = row['epoch_s']
            if not start <= observed <= finish:
                continue
            for gap in row['itl_s']:
                if not math.isfinite(gap) or gap < 0:
                    issues.append('Nonfinite or negative engine ITL')
                else:
                    gaps.append(gap)
            for req in row['finished']:
                identity = request_pattern.fullmatch(req['request_id'] or '')
                if not identity:
                    issues.append(f'Unrecognized D request: {req["request_id"]!r}')
                    continue
                index = int(identity[1])
                client = by_index.get(index)
                if client is None or index in requests:
                    issues.append(f'Unmatched or duplicate D request index {index}')
                    continue
                if not (client.get('d_submit', math.inf) + origin - .01 <= observed
                        <= client['finish'] + origin + finish_grace_s):
                    issues.append(f'Engine completion outside client D window for index {index}')
                output = req['output_tokens']
                if (req['corrupted'] or req['reason'] not in ('stop', 'length')
                        or req['prompt_tokens'] != client['input']
                        or req['max_tokens'] != client['expected_output']
                        or output != len(client.get('tokens', ()))
                        or not (0 < output <= client['expected_output'])
                        or (not plan.get('natural') and output != client['expected_output'])):
                    issues.append(f'D input, output or stop contract mismatch at index {index}')
                elapsed, tpot = req['decode_s'], req['tpot_s']
                if (not math.isfinite(elapsed) or not math.isfinite(tpot) or min(elapsed, tpot) < 0
                        or not math.isclose(elapsed, tpot * max(0, output - 1), abs_tol=1e-8)):
                    issues.append(f'Engine per-request output timing identity failed at index {index}')
                    continue
                requests[index] = req | {'client_request_id': client['id'], 'completed_epoch_s': observed}

    expected_gaps = sum(max(0, len(row.get('tokens', ())) - 1) for row in clients)
    if len(requests) != len(clients):
        issues.append(f'Joined {len(requests)}/{len(clients)} engine request completions')
    if len(gaps) != expected_gaps:
        issues.append(f'Observed {len(gaps)}/{expected_gaps} expected one-token engine intervals')
    if not math.isclose(sum(gaps), sum(req['decode_s'] for req in requests.values()), abs_tol=1e-6):
        issues.append('Pooled engine gaps do not sum to the matched decode durations')

    return {'case': plan['case'], 'role': 'D', 'evidence': 'DIAGNOSTIC',
            'capture_complete': not issues, 'issues': issues, 'stage_epoch_s': [start, finish],
            'client_requests': len(clients), 'engine_completions': len(requests),
            'expected_itl_count': expected_gaps, 'tpot': _summary([r['tpot_s'] for r in requests.values()]),
            'tbt': _summary(gaps), 'requests': requests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    overlay = commands.add_parser('overlay')
    overlay.add_argument('--out', type=Path, required=True)
    reduce = commands.add_parser('reduce')
    reduce.add_argument('--events', type=Path, required=True)
    reduce.add_argument('--cohort', type=Path, required=True)
    reduce.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'overlay':
        print(prepare_stat_logger_overlay(args.out))
    else:
        result = reduce_cohort(args.events, args.cohort)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
        if not result['capture_complete']:
            raise SystemExit('Engine timing capture incomplete; see issues in the output receipt')


if __name__ == '__main__':
    main()
