"""The ball through detector gaps (sports_analyzer.ball_path) against the annotated ball of SoccerNet clips; CPU only.

Reads the ball boxes of a stored tracking run and the camera matrices of a stored flow run; no model run. Five ways to
the ball of a frame are scored: today's best box from the report confidence, the best box from the lowest stored
confidence, analytics.interpolate_ball on today's boxes with the analytics gap and with a longer one, and the path.
The holder uses the image rule of the clip mode (analytics.holder in image mode) on the annotated person boxes, so
only the ball differs. --tune sweeps the longest gap and the jump limit on tuning datasets; a report run reads the
frozen chosen block and judges the targets of the config.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from configparser import ConfigParser
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import write_csv
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_team_split import gsr_frames, tracking_frames
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr, soccernet
from sports_analyzer.analytics import HOLDER_ROLES, centre, feet, holder, interpolate_ball, nearest
from sports_analyzer.ball_path import ball_path, frame_heights
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256

CODE = ('scripts/evaluate_ball_path.py', 'sports_analyzer/ball_path.py', 'sports_analyzer/analytics.py')
TEAM_NAMES = ('left', 'right')
KEYS = ('max_gap', 'jump', 'start_score', 'keep_score')
HOLDERS = ('same', 'other', 'truth_only', 'ours_only', 'none')
BALLS = ('right', 'wrong', 'missing', 'false', 'empty')
WAYS = ('today', 'low', 'interpolated', 'interpolated_long')
CREDIT = dict(labels='SoccerNet Tracking 2023 and SoccerNet GSR 2025 annotations')


def clip_fps(form, clip_dir):
    if form == 'gsr':
        return float(gsr.read_clip(clip_dir)['info']['frame_rate'])
    parser = ConfigParser(interpolation=None)
    if not parser.read(Path(clip_dir) / 'seqinfo.ini', encoding='utf-8'):
        raise FileNotFoundError(f'Missing {Path(clip_dir) / "seqinfo.ini"}')
    return float(parser['Sequence']['frameRate'])


def choose_ball(balls, min_score):
    """Highest-scoring ball box per frame at `min_score` or more, {frame: (x1, y1, x2, y2)}; the first wins a tie."""
    chosen, best = {}, {}
    for frame, x1, y1, x2, y2, score in np.asarray(balls, float).reshape(-1, 6).tolist():
        frame = int(frame)
        if score >= min_score and score > best.get(frame, -np.inf):
            chosen[frame], best[frame] = (x1, y1, x2, y2), score
    return chosen


def annotated_people(truth):
    """Players and goalkeepers with their team (None if not left or right), and every ball as (track, xyxy) per frame.

    `truth` maps a frame to (track, kind, team, xyxy) rows as scripts/evaluate_team_split.py reads them.
    """
    people, balls = defaultdict(list), defaultdict(list)
    for frame, rows in truth.items():
        for track, kind, team, xyxy in rows:
            if xyxy is None:
                continue
            if kind in HOLDER_ROLES:
                people[frame].append((track, team if team in TEAM_NAMES else None, kind, tuple(xyxy)))
            elif kind == 'ball':
                balls[frame].append((track, tuple(xyxy)))
    return dict(people), dict(balls)


def person(track, team, role, xyxy):
    position, height = feet(xyxy)
    return dict(id=track, team=team, role=role, position=position, height=height)


def ball_key(track, xyxy, people):
    """Sort key of an annotated ball: distance to the nearest person in player heights, then the lower track."""
    distance = nearest(dict(ball=centre(xyxy), players=[person(*p) for p in people]), 'image')[1]
    return math.inf if distance is None else distance, track is None, track or 0


def reference_ball(people, balls):
    """One annotated ball box per frame by ball_key, whatever the order of the annotation file."""
    return {f: min(rows, key=lambda r: ball_key(*r, people.get(f, [])))[1] for f, rows in balls.items()}


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}


def ball_outcome(ours, truth, limit):
    """right, wrong or missing with an annotated ball; false or empty without one."""
    if truth is None:
        return 'false' if ours is not None else 'empty'
    if ours is None:
        return 'missing'
    return 'right' if math.dist(ours, truth) <= limit else 'wrong'


def holder_outcome(truth, ours):
    if truth is None:
        return 'none' if ours is None else 'ours_only'
    return 'truth_only' if ours is None else 'same' if truth == ours else 'other'


def gap_bin(gap, bins):
    """Label of the first bin edge at or above the gap: '1', '2', '3-5', ...; above the last edge '>last'."""
    low = 1
    for edge in bins:
        if gap <= edge:
            return str(edge) if low == edge else f'{low}-{edge}'
        low = edge + 1
    return f'>{bins[-1]}'


def interpolated(chosen, numbers, gap, fps):
    """{frame: centre} of analytics.interpolate_ball on {frame: xyxy}, one period over the frame numbers."""
    frames = [dict(frame=f, period=1, ball=centre(chosen[f]) if f in chosen else None) for f in numbers]
    return {f['frame']: tuple(f['ball']) for f in interpolate_ball(frames, gap, fps) if f['ball'] is not None}


def score(name, balls, filled, truth, people, settings):
    """Counts of one way to the ball over the annotated frames, and (gap, error) of the filled positions."""
    counts, errors = Counter(), []
    for frame, players in people.items():
        mine, true = balls.get(frame), truth.get(frame)
        outcome = ball_outcome(mine, true, settings['right_px'])
        counts[f'{name}_ball_{outcome}'] += 1
        if frame in filled and outcome in ('right', 'wrong'):
            counts[f'{name}_filled_{outcome}'] += 1
            errors.append((filled[frame], math.dist(mine, true)))
        found = [holder(dict(ball=b, players=players), settings['radius'], 'image') if b is not None else None
                 for b in (true, mine)]
        counts[f'{name}_holder_{holder_outcome(*found)}'] += 1
    return counts, errors


def name_of(rule):
    return f'path_g{rule["max_gap"]:g}_j{rule["jump"]:g}_k{rule["keep_score"]:g}'


def evaluate_clip(job):
    """Counts and filled errors of every way to the ball on one clip."""
    dataset, form, clip_dir, npz, flow_npz, rules, settings = job
    _, annotated = (tracking_frames if form == 'tracking' else gsr_frames)(clip_dir, 1)
    persons, ann_balls = annotated_people({int(Path(p).stem): rows for p, rows in annotated.items()})
    numbers = sorted(int(Path(p).stem) for p in annotated)
    truth = {f: centre(b) for f, b in reference_ball(persons, ann_balls).items()}
    people = {f: [person(*p) for p in persons.get(f, [])] for f in numbers}
    with np.load(npz) as data:
        tracks, boxes = data['tracks'], data['balls']
    with np.load(flow_npz) as data:
        rows = data['camera']
    heights = frame_heights(tracks, settings['height_ids'])
    today = choose_ball(boxes, settings['today'])
    span, fps = range(1, max(numbers) + 1), clip_fps(form, clip_dir)
    ways = dict(today={f: centre(b) for f, b in today.items()},
                low={f: centre(b) for f, b in choose_ball(boxes, settings['low']).items()},
                interpolated=interpolated(today, span, settings['ball_gap'], fps),
                interpolated_long=interpolated(today, span, settings['long_gap'], fps))
    filled = {k: {} for k in ways}
    for rule in rules:
        path = ball_path(boxes, rows, heights, rule)
        ways[name_of(rule)] = {f: v['position'] for f, v in path.items()}
        filled[name_of(rule)] = {f: v['gap'] for f, v in path.items() if v['filled']}
    counts, errors = Counter(frames=len(numbers), truth_frames=sum(f in truth for f in numbers)), {}
    for name, balls in ways.items():
        c, e = score(name, balls, filled[name], truth, people, settings)
        counts.update(c)
        errors[name] = e
    return dict(dataset=dataset, clip=Path(clip_dir).name, counts=counts, errors=errors)


def way_row(name, way, counts, errors, bins, right_px, rule=None):
    """Ball and holder shares of one way over a dataset; for a path the filled part and the pick score."""
    c = Counter({k[len(way) + 1:]: v for k, v in counts.items() if k.startswith(f'{way}_')})
    truth = counts['truth_frames']
    row = dict(dataset=name, way=way, **(rule or {}), frames=counts['frames'], truth_frames=truth,
               **{f'ball_{k}': c[f'ball_{k}'] for k in BALLS},
               **{f'ball_{k}_share': share(c[f'ball_{k}'], truth) for k in ('right', 'wrong', 'missing')},
               false_share=share(c['ball_false'], c['ball_false'] + c['ball_empty']),
               filled_right=c['filled_right'], filled_wrong=c['filled_wrong'],
               **{f'holder_{k}': c[f'holder_{k}'] for k in HOLDERS})
    row['pick'] = c['holder_same'] - c['holder_other'] - c['holder_ours_only']
    found = errors.get(way, [])
    for label in dict.fromkeys(gap_bin(g, bins) for g in [*range(1, bins[-1] + 1), bins[-1] + 1]):
        part = [e for g, e in found if gap_bin(g, bins) == label]
        row[f'filled_{label}_n'] = len(part)
        row[f'filled_{label}_median_px'] = float(np.median(part)) if part else math.nan
        row[f'filled_{label}_right'] = share(sum(e <= right_px for e in part), len(part))
    return row


def judged(rows, name, targets):
    """Each target met or missed on one dataset from its summary rows: today, interpolated and the frozen path."""
    ways = {r['way']: r for r in rows if r['dataset'] == name}
    today, plain = ways['today'], ways['interpolated']
    path = next(r for w, r in ways.items() if w.startswith('path_'))
    found = dict(
        T1=(path['holder_same'], today['holder_same'] * (1 + targets['T1']['min_gain'])),
        T2=(path['pick'], today['pick'] * (1 + targets['T2']['min_gain'])),
        T3=(max(share(path['ball_wrong'], today['ball_wrong']), share(path['ball_false'], today['ball_false'])),
            targets['T3']['max_ratio']),
        T4=(path['pick'], plain['pick']))
    met = dict(T1=found['T1'][0] >= found['T1'][1], T2=found['T2'][0] >= found['T2'][1],
               T3=found['T3'][0] <= found['T3'][1], T4=found['T4'][0] > found['T4'][1])
    return [dict(dataset=name, target=k, measure=targets[k]['measure'], value=found[k][0], limit=found[k][1],
                 met='met' if met[k] else 'missed') for k in ('T1', 'T2', 'T3', 'T4')]


def rule_blocks(config, names, tune):
    """Grid rules on tuning datasets for --tune, else the frozen chosen block, refused while a value is null."""
    if tune:
        report = [n for n in names if config['datasets'][n]['use'] != 'tuning']
        if report:
            raise ValueError(f'--tune runs on tuning datasets only, not on {report}')
        grid = config['grid']
        return [dict(config['proposal'], max_gap=g, jump=j, keep_score=k, start_score=max(k, config['proposal']
                                                                                          ['start_score']))
                for k in grid['keep_score'] for g in grid['max_gap'] for j in grid['jump']]
    block = config.get('chosen') or {}
    if any(block.get(k) is None for k in KEYS):
        raise ValueError(f'chosen: {list(KEYS)} must be set after --tune')
    return [{k: block[k] for k in KEYS}]


def class_ids(run, wanted):
    names = read_yaml(ROOT / run / 'manifest.json')['settings']['model_names']
    return [int(i) for i, n in names.items() if n in wanted]


def clip_jobs(config, names, rules, settings, limit):
    """One job per clip with its tracking and flow files (sha256 of the tracking file checked)."""
    jobs = []
    for name in names:
        spec = config['datasets'][name]
        lister = soccernet.clip_dirs if spec['format'] == 'tracking' else gsr.clip_dirs
        runs = ROOT / spec['tracking_run'], ROOT / spec['flow_run']
        records = {r['clip']: r for r in read_yaml(runs[0] / 'manifest.json')['clips'] if r['dataset'] == name}
        ids = class_ids(spec['tracking_run'], config['height_classes'])
        for clip_dir in lister(ROOT / spec['path'])[:limit]:
            record = records.get(clip_dir.name)
            npz, flow = runs[0] / name / f'{clip_dir.name}.npz', runs[1] / name / f'{clip_dir.name}.npz'
            if record is None or not flow.is_file():
                raise FileNotFoundError(f'{name}/{clip_dir.name}: no tracking record or flow file')
            if sha256(npz) != record['sha256']:
                raise ValueError(f'{shown(npz)} differs from its tracking run record')
            jobs.append((name, spec['format'], str(clip_dir), str(npz), str(flow), rules,
                         dict(settings, height_ids=ids)))
    return jobs


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/ball_path.yaml')
    parser.add_argument('--datasets', nargs='+', help='default: the tuning datasets with --tune, else the report ones')
    parser.add_argument('--tune', action='store_true', help='grid on tuning datasets')
    parser.add_argument('--clips', type=int, help='first n clips per dataset only, for a trial')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    start = time.perf_counter()
    config = read_yaml(args.config)
    datasets = config['datasets']
    names = args.datasets or [n for n, d in datasets.items() if (d['use'] == 'tuning') == args.tune]
    unknown = [n for n in names if n not in datasets]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(datasets)}')
    rules = rule_blocks(config, names, args.tune)
    image = read_yaml(ROOT / config['analytics_config'])['image']
    today = read_yaml(ROOT / config['scoring_config'])['report_confidence']
    settings = dict(right_px=config['right_px'], radius=image['radius'], ball_gap=image['ball_gap'],
                    long_gap=config['long_gap'], today=today, low=min(r['keep_score'] for r in rules))
    target = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(kind='tuning run' if args.tune else 'report run, settings frozen', complete=False,
                    settings=dict(settings, rules=rules, gap_bins=config['gap_bins']),
                    config=shown(args.config), config_sha256=sha256(args.config),
                    configs={p: sha256(ROOT / p) for p in (config['analytics_config'], config['scoring_config'])},
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: datasets[n] for n in names},
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        truth='annotated ball per frame, of several the one nearest to an annotated player '
                              '(reference_ball); its box centre',
                        today=f'best ball box per frame from {today}', low='best ball box per frame from the lowest '
                        'stored confidence', interpolated=f'analytics.interpolate_ball on today, gaps up to '
                        f'{image["ball_gap"]} s, one period', interpolated_long=f'the same with gaps up to '
                        f'{config["long_gap"]} s',
                        path='sports_analyzer.ball_path with the rule in the way name (longest gap in frames, jump '
                             'in median player box heights per frame, lowest box score in a path)',
                        ball=f'right: centre within {config["right_px"]} px of the annotated centre; wrong: farther; '
                             'missing: none with an annotated ball; false: a ball without one',
                        holder=f'analytics.holder, image mode, radius {image["radius"]} box heights, annotated '
                               'players and goalkeepers; same / other / truth_only / ours_only / none against the '
                               'holder with the annotated ball',
                        pick='frames with the same holder minus frames with another or an extra holder'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        jobs = clip_jobs(config, names, rules, settings, args.clips)
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        summary = []
        for n in names:
            part = [r for r in results if r['dataset'] == n]
            counts, errors = sum((r['counts'] for r in part), Counter()), defaultdict(list)
            for r in part:
                for k, v in r['errors'].items():
                    errors[k] += v
            summary += [way_row(n, w, counts, errors, config['gap_bins'], config['right_px']) for w in WAYS]
            summary += [way_row(n, name_of(r), counts, errors, config['gap_bins'], config['right_px'], r)
                        for r in rules]
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        verdicts = [] if args.tune else [v for n in names for v in judged(summary, n, config['targets'])]
        if verdicts:
            write_csv(target / 'targets.csv', tidy(verdicts), list(verdicts[0]))
        clips = [dict(dataset=r['dataset'], clip=r['clip'], **r['counts']) for r in results]
        write_csv(target / 'clips.csv', tidy(clips), list(dict.fromkeys(k for r in clips for k in r)))
        for r in summary:
            keys = ('way', 'ball_right', 'ball_wrong', 'ball_missing', 'ball_false', 'filled_right', 'filled_wrong',
                    *(f'holder_{k}' for k in HOLDERS), 'pick')
            print(r['dataset'], json.dumps(tidy({k: r[k] for k in keys})), flush=True)
        for v in verdicts:
            print(json.dumps(tidy(v)), flush=True)
        files = ['summary.csv', 'clips.csv'] + ['targets.csv'] * bool(verdicts)
        manifest.update(files={n: sha256(target / n) for n in files}, complete=True, targets=tidy(verdicts),
                        clips={n: sum(r['dataset'] == n for r in results) for n in names})
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
