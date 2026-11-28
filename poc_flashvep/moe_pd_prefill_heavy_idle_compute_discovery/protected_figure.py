"""Plot measured TTFT and Decode tails from paired idle-assistance trials."""

import argparse
import json
import math
from pathlib import Path


TTFT_TARGET = 15
DECODE_LIMIT = 5
TAILS = (('tpot_ms_p95', 'TPOT p95'), ('itl_ms_p99', 'TBT p99'))
STYLES = {
    'target': ('o', '#13776a', 'TTFT and strict Decode pass'),
    'decode': ('s', '#326ca1', 'Strict Decode pass'),
    'fail': ('^', '#a4512c', 'Strict Decode miss'),
    'diagnostic': ('x', '#82838d', 'Diagnostic or ineligible pair'),
}


def load_pairs(sources):
    rows, skipped = [], []
    for title, path, diagnostic in sources:
        report = json.loads(Path(path).read_text())
        for trial in report['comparisons']:
            baseline, candidate = trial['baseline'], trial['candidate']
            relative = trial['relative']
            keys = ('ttft_ms_p95', TAILS[0][0], TAILS[1][0])
            if not all(relative.get(key) is not None and math.isfinite(relative[key]) for key in keys):
                skipped.append((title, baseline, candidate))
                continue
            before, after = (report['cases'][name] for name in (baseline, candidate))
            if diagnostic or not trial['eligible'] or any(row['evidence'] != 'MEASURED_ONLINE'
                                                           for row in (before, after)):
                kind = 'diagnostic'
            elif trial['performance_target']:
                kind = 'target'
            elif trial['decode_pass']:
                kind = 'decode'
            else:
                kind = 'fail'
            rows.append({'id': str(len(rows)+1), 'study': title, 'baseline': baseline,
                         'candidate': candidate, 'ttft_gain': -100*relative[keys[0]],
                         'tails': {key: 100*relative[key] for key, _ in TAILS}, 'kind': kind,
                         'n': trial['n'], 'qps': trial['qps'], 'abs_decode': after['decode_slo_ok'],
                         'greedy_matches': trial['same_greedy_outputs']})
    if not rows:
        raise ValueError('No comparison contains finite TTFT, TPOT and TBT percentiles')
    return rows, skipped


def label_points(axis, rows, key):
    """Keep labels away from neighboring points where panel space allows."""
    from matplotlib.transforms import Bbox

    renderer = axis.figure.canvas.get_renderer()
    occupied = []
    for row in rows:
        px, py = axis.transData.transform((row['ttft_gain'], row['tails'][key]))
        occupied.append(Bbox.from_extents(px-5, py-5, px+5, py+5))
    offsets = ((7, 6), (8, -8), (-8, 6), (-8, -8), (7, 14), (8, -15), (-8, 14), (-8, -15))
    panel = axis.get_window_extent(renderer)
    for row in rows:
        _, color, _ = STYLES[row['kind']]
        annotation = axis.annotate(row['id'], (row['ttft_gain'], row['tails'][key]), xytext=offsets[0],
                                   textcoords='offset points', color=color, fontsize=8, weight='bold')
        for dx, dy in offsets:
            annotation.set_position((dx, dy))
            annotation.set_horizontalalignment('left' if dx > 0 else 'right')
            annotation.set_verticalalignment('bottom' if dy > 0 else 'top')
            area = annotation.get_window_extent(renderer).expanded(1.16, 1.1)
            if panel.contains(*area.min) and panel.contains(*area.max) and not any(
                    area.overlaps(box) for box in occupied):
                occupied.append(area)
                break


def render(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({'svg.hashsalt': 'moe-protected-paired-figure', 'svg.fonttype': 'none'})
    height = 5.5 + .235*(len(rows)+2)
    fig = plt.figure(figsize=(13.5, height), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(4.2, .235*(len(rows)+2)))
    fig.suptitle('MoE PD idle assistance · paired client latency', x=.045, ha='left',
                 fontsize=17, weight='bold', color='#25323c')
    gains = [row['ttft_gain'] for row in rows]
    xlo, xhi = min(0, min(gains)-7), max(TTFT_TARGET+10, max(gains)+9)
    axes = []
    for column, (key, title) in enumerate(TAILS):
        axis = fig.add_subplot(grid[0, column])
        axes.append(axis)
        values = [row['tails'][key] for row in rows]
        axis.set(xlim=(xlo, xhi), xlabel='TTFT p95 reduction relative to paired control',
                 ylabel=f'{title} change')
        axis.set_yscale('symlog', linthresh=20, linscale=1.25)
        low, high = min(values), max(values)
        ylo, yhi = min(-7, low-max(6, abs(low)*.13)), max(12, high+max(6, abs(high)*.13))
        axis.set_ylim(ylo, yhi)
        axis.fill_between([TTFT_TARGET, xhi], ylo, DECODE_LIMIT, color='#e8f2ed', zorder=0)
        axis.axvline(TTFT_TARGET, color='#51796a', ls='--', lw=.8, zorder=1)
        axis.axhline(DECODE_LIMIT, color='#51796a', ls='--', lw=.8, zorder=1)
        axis.axhline(0, color='#929fa8', lw=.6, zorder=1)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}%'))
        landmarks = [-500, -200, -100, -50, -25, -10, 0, 5, 15, 30, 50, 100, 200, 500, 1000]
        ticks = [value for value in landmarks if ylo <= value <= yhi]
        axis.set_yticks(ticks, [f'{value:+g}%' if value else '0%' for value in ticks])
        axis.grid(axis='x', color='#dbe0e2', linewidth=.65, zorder=0)
        for row in rows:
            marker, color, _ = STYLES[row['kind']]
            axis.scatter(row['ttft_gain'], row['tails'][key], marker=marker, color=color, s=42, zorder=3)

    keys = fig.add_subplot(grid[1, :])
    keys.set(xlim=(0, 1), ylim=(0, 1))
    keys.set_axis_off()
    handles = [Line2D([], [], ls='', marker=marker, color=color, label=description, markersize=6)
               for kind, (marker, color, description) in STYLES.items() if any(r['kind']==kind for r in rows)]
    handles.append(Line2D([], [], ls='--', lw=.85, color='#51796a', label='15% TTFT and +5% per-tail limits'))
    keys.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 1.08), ncols=len(handles),
                borderaxespad=0, frameon=False, fontsize=8.6)

    keys.text(.0, .94, 'Decode status uses both tails and absolute attainment.', fontsize=8.1, color='#53636b')
    keys.text(.51, .94, 'Tail axes use a symmetric log scale beyond ±20%.', fontsize=8.1, color='#53636b')
    positions = (.018, .065, .259, .73, .824, .916)
    titles = ('ID', 'Study', 'Control → candidate', 'QPS / N', 'Decode SLO', 'Greedy match')
    for position, title in zip(positions, titles, strict=True):
        keys.text(position, .87, title, fontsize=8.5, weight='bold', color='#25323c')
    for i, row in enumerate(rows):
        dy = .76/len(rows)
        y = .82 - i*dy
        if i % 2 == 0:
            keys.axhspan(y-.70*dy, y+.31*dy, color='#f2f5f6', linewidth=0)
        _, color, _ = STYLES[row['kind']]
        names = ' → '.join(row[name].replace('_', ' ') for name in ('baseline', 'candidate'))
        n = row['n']
        values = (row['id'], row['study'], names, f'{row["qps"]:g} / {n}',
                  f'{row["abs_decode"]}/{n}', f'{row["greedy_matches"]}/{n}')
        for position, value in zip(positions, values, strict=True):
            keys.text(position, y, value, va='center', fontsize=7.5, color=color if position == positions[0] else '#25323c')

    fig.canvas.draw()
    for axis, (key, _) in zip(axes, TAILS, strict=True):
        label_points(axis, rows, key)
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = {'Date': None} if output.suffix.lower() == '.svg' else None
    fig.savefig(output, dpi=180, metadata=meta)
    if output.suffix.lower() == '.svg':
        output.write_text('\n'.join(line.rstrip() for line in output.read_text().splitlines())+'\n')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs=2, action='append', default=[], metavar=('LABEL', 'REPORT_JSON'))
    parser.add_argument('--diagnostic', nargs=2, action='append', default=[], metavar=('LABEL', 'REPORT_JSON'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not (args.input or args.diagnostic):
        parser.error('Supply at least one --input or --diagnostic report')
    rows, skipped = load_pairs([*(pair+[False] for pair in args.input), *(pair+[True] for pair in args.diagnostic)])
    render(rows, args.output)
    print(f'Saved {len(rows)} paired comparisons to {args.output}')
    for source, baseline, candidate in skipped:
        print(f'No finite paired latency for {source}: {baseline} → {candidate}')


if __name__ == '__main__':
    main()
