"""Plausibility check of the flow speeds: 1 s speeds from SkillCorner positions next to GSR truth and our estimates.

Not a score: different matches, leagues and match phases, so only the rough scale and shape can be compared.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import platform
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sports_analyzer.analytics import to_frames
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import windows
from sports_analyzer.skillcorner import FPS, iter_frames, match_files, player_teams, read_json
from sports_analyzer.skillcorner_eval import periods

CODE = ('scripts/compare_flow_speeds.py', 'sports_analyzer/skillcorner.py', 'sports_analyzer/skillcorner_eval.py',
        'sports_analyzer/flow.py', 'sports_analyzer/analytics.py')
# GSR clips are 25 fps, so evaluation.window frame pairs are window / GSR_FPS seconds.
GSR_FPS = 25
FAST = 7.0
QUANTILES = (10, 25, 50, 75, 90, 95, 99)
BIN, TOP, SHOWN_MAX = 0.25, 12.0, 10.0
QUANTILE_COLUMNS = ['source', 'dataset', 'series', 'n', 'mean', 'p10', 'p25', 'median', 'p75', 'p90', 'p95', 'p99',
                    'standing_share', 'over_7_share', 'too_fast_share']
HISTOGRAM_COLUMNS = ['source', 'dataset', 'series', 'low', 'high', 'count', 'share']
BLUE, TEXT, MUTED, GRID = '#257de0', '#191919', '#666666', '#e4e4e4'
ANALYTICS = ROOT / 'configs/analytics.yaml'


def write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open('w', newline='\n', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    return value


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def window_speeds(frames, spans, length, seconds):
    """(period, start, player, speed, detected at both ends) per window of `length` frames from each period start.

    `frames` maps a frame number to (period, {player: (x, y, detected)}); a missing end frame gives no sample.
    """
    out = []
    for period, (first, last) in sorted(spans.items()):
        for start, end in windows(first, last, length):
            a, b = frames.get(start), frames.get(end)
            if a is None or b is None or a[0] != period or b[0] != period:
                continue
            for player in sorted(set(a[1]) & set(b[1])):
                (x0, y0, d0), (x1, y1, d1) = a[1][player], b[1][player]
                out.append((period, start, player, math.hypot(x1 - x0, y1 - y0) / seconds, int(d0 and d1)))
    return out


def frame_checks(numbers, spans):
    """Per period the expected, present and missing frame numbers and the largest step; frames outside periods."""
    out, inside = {}, set()
    for period, (first, last) in sorted(spans.items()):
        found = sorted(n for n, p in numbers.items() if first <= n <= last)
        inside.update(found)
        steps = [b - a for a, b in zip(found, found[1:])]
        out[str(period)] = dict(first=first, last=last, expected=last - first + 1, present=len(found),
                                missing=last - first + 1 - len(found), largest_step=max(steps, default=None),
                                other_period=sum(numbers[n] != period for n in found))
    return dict(periods=out, outside_periods=len(set(numbers) - inside),
                outside_with_period=sum(numbers[n] is not None for n in set(numbers) - inside))


def quantile_row(values, standing, too_fast):
    values = np.asarray(values, float)
    if not len(values):
        return dict(n=0, **{k: None for k in QUANTILE_COLUMNS[4:]})
    q = dict(zip(QUANTILES, np.percentile(values, QUANTILES)))
    return dict(n=len(values), mean=float(values.mean()), **{f'p{k}': float(v) for k, v in q.items() if k != 50},
                median=float(q[50]), standing_share=float((values < standing).mean()),
                over_7_share=float((values > FAST).mean()), too_fast_share=float((values > too_fast).mean()))


def histogram(values, width=BIN, top=TOP):
    """Count and share per bin of `width` from 0 to `top`; the last bin is open."""
    values = np.asarray(values, float)
    bins = round(top / width)
    index = np.minimum((values // width).astype(int), bins - 1)
    counts = np.bincount(index, minlength=bins)
    return [dict(low=i * width, high=(i + 1) * width if i < bins - 1 else None, count=int(c),
                 share=float(c / len(values)) if len(values) else None) for i, c in enumerate(counts)]


def match_speeds(match_dir, length, seconds):
    """1 s samples of one SkillCorner match and the frame checks behind them; only window ends are kept."""
    paths = match_files(match_dir)
    match = read_json(paths['match'])
    teams, spans = player_teams(match), periods(match)
    ends = {f for first, last in spans.values() for w in windows(first, last, length) for f in w}
    numbers, frames, unknown, missing, positions, detected = {}, {}, 0, 0, 0, 0
    for raw in iter_frames(paths['tracking']):
        number = raw['frame']
        if number in numbers:
            raise ValueError(f'{paths["tracking"]}: frame {number} twice')
        numbers[number] = raw['period']
        if raw['period'] is None:
            continue
        players = {}
        for p in raw['player_data']:
            if p['player_id'] not in teams:
                unknown += 1
            elif p['x'] is None or p['y'] is None:
                missing += 1
            else:
                players[p['player_id']] = (p['x'], p['y'], bool(p['is_detected']))
                positions += 1
                detected += bool(p['is_detected'])
        if number in ends:
            frames[number] = (raw['period'], players)
    samples = window_speeds(frames, spans, length, seconds)
    facts = dict(match_id=match['id'], date_utc=match['date_time'], home=match['home_team']['name'],
                 away=match['away_team']['name'], windows=sum(len(windows(*s, length)) for s in spans.values()),
                 windows_without_end=sum(s not in frames or e not in frames for span in spans.values()
                                         for s, e in windows(*span, length)),
                 samples=len(samples), detected_samples=sum(s[4] for s in samples), player_positions=positions,
                 detected_position_share=detected / positions if positions else None,
                 missing_xy=missing, unknown_player_positions=unknown, frames=frame_checks(numbers, spans))
    return np.array([s[3] for s in samples]), np.array([s[4] for s in samples], bool), facts


def read_samples(path, names):
    """True speeds and, where estimated, the true, comp and uncomp speeds per GSR dataset of an eval run."""
    out = {n: dict(true=[], true_estimated=[], comp=[], uncomp=[], windows=set()) for n in names}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['dataset'] not in out:
                continue
            part = out[row['dataset']]
            part['true'].append(float(row['true']))
            part['windows'].add(int(row['end']) - int(row['start']))
            if row['estimated'] == '1':
                part['true_estimated'].append(float(row['true']))
                part['comp'].append(float(row['comp']))
                part['uncomp'].append(float(row['uncomp']))
    return out


def series_rows(series, standing, too_fast):
    quantiles, bins = [], []
    for (source, dataset, name), values in series.items():
        key = dict(source=source, dataset=dataset, series=name)
        quantiles.append(dict(key, **quantile_row(values, standing, too_fast)))
        bins += [dict(key, **b) for b in histogram(values)]
    return quantiles, bins


def plot(path, panels):
    """Stacked histograms sharing both axes, one per (title, values), with the median marked."""
    import matplotlib
    matplotlib.use('agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.size': 8, 'text.color': TEXT, 'axes.labelcolor': TEXT, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.edgecolor': MUTED})
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.0, 1.65 * len(panels) + 0.6), sharex=True, sharey=True)
    edges = np.arange(0, SHOWN_MAX + BIN / 2, BIN)
    behind = dict(facecolor='white', edgecolor='none', pad=1.5)
    for ax, (title, values) in zip(axes, panels):
        values = np.asarray(values, float)
        weights = np.full(len(values), 1 / len(values))
        ax.hist(values, bins=edges, weights=weights, color=BLUE, edgecolor='white',
                linewidth=0.3, zorder=2)
        median = float(np.median(values))
        ax.axvline(median, color=TEXT, linewidth=0.8, zorder=3)
        ax.text(median + 0.1, 0.92, f'median {median:.1f} m/s', transform=ax.get_xaxis_transform(), va='top',
                color=TEXT, fontsize=7.5, bbox=behind, zorder=4)
        beyond = float((values > SHOWN_MAX).mean())
        ax.text(1.0, 0.92, f'n = {len(values):,} player-seconds\n{beyond:.1%} above {SHOWN_MAX:.0f} m/s',
                transform=ax.transAxes, ha='right', va='top', color=MUTED, fontsize=7, linespacing=1.4,
                bbox=behind, zorder=4)
        ax.set_title(title, loc='left', color=TEXT, fontsize=8.5, pad=4)
        ax.grid(axis='y', color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color(GRID)
        ax.tick_params(length=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[-1].set_xlim(0, SHOWN_MAX)
    axes[-1].set_xticks(range(0, int(SHOWN_MAX) + 1))
    axes[-1].set_xlabel('speed over 1 s (m/s)')
    fig.supylabel(f'share of player-seconds per {BIN} m/s', fontsize=8, color=TEXT, x=0.01)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(path, dpi=200, facecolor='white', metadata={'Software': None})
    plt.close(fig)


def source_record(folder):
    record_path = folder.parent / f'{folder.name}.source.json'
    record = json.loads(record_path.read_text(encoding='utf-8')) if record_path.is_file() else {}
    commit = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'], capture_output=True,
                            text=True).stdout.strip() or None
    return dict({k: record.get(k) for k in ('name', 'repository', 'revision', 'licence', 'credit_requested',
                                            'citation')},
                source=shown(folder), source_commit=commit, source_json=shown(record_path) if record else None,
                source_json_sha256=sha256(record_path) if record else None)


def main():
    parser = ArgumentParser()
    parser.add_argument('--eval', type=Path, required=True, help='run folder of scripts/evaluate_flow.py')
    parser.add_argument('--skillcorner', type=Path,
                        help='SkillCorner open data clone; default skillcorner.path of configs/analytics.yaml, else '
                             'data/raw/skillcorner_opendata')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/flow.yaml')
    parser.add_argument('--datasets', nargs='+', help='datasets of the eval run; default all')
    parser.add_argument('--matches', nargs='+', type=int, help='SkillCorner match ids; default all')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/flow_speeds')
    args = parser.parse_args()
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings = config['evaluation']
    analytics = yaml.safe_load(ANALYTICS.read_text(encoding='utf-8'))
    args.skillcorner = (args.skillcorner or ROOT / analytics.get('skillcorner', {}).get(
        'path', 'data/raw/skillcorner_opendata')).resolve()
    args.eval = args.eval.resolve()
    if not (args.eval / 'manifest.json').is_file() or not (args.eval / 'samples.csv').is_file():
        parser.error(f'no manifest.json and samples.csv in {shown(args.eval)}')
    eval_run = json.loads((args.eval / 'manifest.json').read_text(encoding='utf-8'))
    if not eval_run.get('complete'):
        parser.error(f'{shown(args.eval)} is not a complete eval run')
    if eval_run['settings']['evaluation']['window'] != settings['window']:
        parser.error(f'window {settings["window"]} of {shown(args.config)} differs from the eval run')
    # Sources also list the tuning dataset of the constant, which has no rows in samples.csv.
    evaluated = list(dict.fromkeys(c['dataset'] for c in eval_run['clips']))
    names = args.datasets or evaluated
    unknown = [n for n in names if n not in evaluated]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the eval run has {evaluated}')
    folder = args.skillcorner / 'data/matches'
    available = sorted(int(p.name) for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    matches = args.matches or available
    if not available or set(matches) - set(available):
        parser.error(f'unknown matches {sorted(set(matches) - set(available))} in {shown(folder)}')
    seconds = settings['window'] / GSR_FPS
    length = to_frames(seconds, FPS)
    shown_on = settings['targets_on'] if settings['targets_on'] in names else names[0]
    target = new_run_dir(args.output)

    manifest = dict(
        complete=False, arguments={k: str(v) for k, v in vars(args).items()},
        eval_run=dict(run=shown(args.eval), samples_sha256=sha256(args.eval / 'samples.csv'),
                      manifest_sha256=sha256(args.eval / 'manifest.json'), datasets=names),
        skillcorner=source_record(args.skillcorner), config=shown(args.config), config_sha256=sha256(args.config),
        analytics_config=shown(ANALYTICS), analytics_config_sha256=sha256(ANALYTICS),
        settings=dict(window=settings['window'], window_seconds=seconds, skillcorner_frames=length,
                      standing=settings['standing'], fast=FAST, too_fast=settings['too_fast'], bin=BIN, top=TOP,
                      plotted_dataset=shown_on),
        code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), python=platform.python_version(),
        numpy=np.__version__, platform=platform.platform(),
        definitions=dict(
            window=f'non-overlapping windows of {length} frames ({seconds:g} s at {FPS} fps) from the first frame of '
                   f'each period of match.json; GSR: {settings["window"]} frame pairs at {GSR_FPS} fps from the '
                   'first frame of the clip',
            speed='straight-line distance between the positions at both window ends over the window seconds; a '
                  'player counts when both end frames exist, carry the window period and hold an x and y for him',
            players='every player_data entry whose id is a player of match.json (outfield players and goalkeepers); '
                    'SkillCorner gives no referee positions and the ball is not used',
            detected='SkillCorner tracking_extrapolated.jsonl gives a position for players outside the camera view '
                     'too, with is_detected false; detected = is_detected true at both window ends, the closer match '
                     'to players visible in a broadcast',
            gaps='frame numbers are checked per period (frames.periods per match); a window whose start or end frame '
                 'is missing gives no sample, nothing is filled in',
            gsr=f'samples.csv of the eval run: true for every row, estimate = comp and no compensation = uncomp on '
                f'the rows with estimated 1, true where estimated on the same rows',
            quantiles='numpy percentile, linear; standing_share: speed under standing; over_7_share and '
                      'too_fast_share: speed above 7 m/s and above too_fast',
            histogram=f'share per {BIN} m/s bin from 0 to {TOP:g} m/s, the last bin open',
            comparison='a plausibility check, not a score: SkillCorner covers whole A-League matches including '
                       'dead-ball phases, GSR 30 s broadcast clips of play in other leagues, so different matches, '
                       'players and phases; only the rough scale and shape of the distributions are comparable, not '
                       'single quantiles, and a match says nothing about an error on a single GSR sample'),
        started_utc=datetime.now(timezone.utc).isoformat())
    write_json(target / 'manifest.json', manifest)
    try:
        gsr = read_samples(args.eval / 'samples.csv', names)
        for n, part in gsr.items():
            if part['windows'] != {settings['window']}:
                raise ValueError(f'{n}: windows of {sorted(part["windows"])} frames in samples.csv, '
                                 f'not {settings["window"]}')
        speeds, flags, facts = [], [], []
        for match_id in matches:
            values, detected, fact = match_speeds(folder / str(match_id), length, seconds)
            speeds.append(values)
            flags.append(detected)
            facts.append(fact)
            print(f'{match_id}: {fact["samples"]} samples, {fact["detected_samples"]} detected, '
                  f'{time.perf_counter() - start:.0f} s', flush=True)
        speeds, flags = np.concatenate(speeds), np.concatenate(flags)
        series = {('skillcorner', 'skillcorner_opendata', 'all'): speeds,
                  ('skillcorner', 'skillcorner_opendata', 'detected'): speeds[flags]}
        for n, part in gsr.items():
            series.update({('gsr', n, 'true'): part['true'], ('gsr', n, 'true where estimated'): part['true_estimated'],
                           ('gsr', n, 'estimate'): part['comp'], ('gsr', n, 'no compensation'): part['uncomp']})
        quantiles, bins = series_rows(series, settings['standing'], settings['too_fast'])
        write_csv(target / 'quantiles.csv', rounded(quantiles), QUANTILE_COLUMNS)
        write_csv(target / 'histogram.csv', rounded(bins), HISTOGRAM_COLUMNS)
        title = eval_run['sources'][shown_on].get('title', shown_on)
        plot(target / 'speeds.png', [
            (f'SkillCorner, players seen by the camera at both ends ({len(matches)} full A-League matches)',
             series['skillcorner', 'skillcorner_opendata', 'detected']),
            (f'{title}, true speed from the pitch positions', gsr[shown_on]['true']),
            (f'{title}, our estimate', gsr[shown_on]['comp']),
            (f'{title}, our estimate without camera compensation', gsr[shown_on]['uncomp'])])
        files = ['quantiles.csv', 'histogram.csv', 'speeds.png']
        manifest.update(matches=facts, files={n: sha256(target / n) for n in files},
                        samples={f'{s} {d} {n}': len(v) for (s, d, n), v in series.items()})
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1),
                        finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(target / 'manifest.json', rounded(manifest))
    for row in quantiles:
        print(row['source'], row['dataset'], row['series'], row['n'], f'median {row["median"]:.2f}')
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
