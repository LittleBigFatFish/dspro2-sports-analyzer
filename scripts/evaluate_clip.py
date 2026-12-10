"""Clip mode on SoccerNet GSR against what happens in the next second; CPU only, nothing is tuned.

At the end frame of each one-second window of the optical flow report run the clip frame is built from the annotated
boxes (sports_analyzer.clip.build_frame: local ground map, camera-compensated feet displacement through the map) and
once more with the true velocity in the camera view axes of that frame on the same map positions; a third frame holds
the true pitch positions and velocities. Measured against the true positions one second later: the closing-down list
(movement.closing_down) and the movement state per player.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import write_csv
from scripts.evaluate_depth_speed import load_manifest, pitch_points
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_flow_direction import frame_state, read_samples
from scripts.evaluate_team_split import source_record
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.analytics import to_frames
from sports_analyzer.clip import build_frame, load_settings, read_yaml
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import status
from sports_analyzer.movement import TEAMS, band, closing_down

CODE = ('scripts/evaluate_clip.py', 'sports_analyzer/clip.py', 'sports_analyzer/ground.py',
        'sports_analyzer/movement.py', 'scripts/evaluate_flow_direction.py')
METHODS = ('ours', 'true_velocity', 'pitch')
RULES = ('end', 'within')
FIELD = ('player', 'goalkeeper')
CREDIT = dict(labels='SoccerNet Game State Reconstruction (GSR)')


def track_labels(clip_dir):
    """{track: (role, team)} with the most frequent role and team of each annotated track."""
    seen = defaultdict(list)
    for row in gsr.read_clip(clip_dir)['rows']:
        if row['track'] is not None:
            seen[row['track']].append((row['role'], row['team']))
    return {t: (Counter(r for r, _ in v).most_common(1)[0][0], Counter(k for _, k in v).most_common(1)[0][0])
            for t, v in seen.items()}


def flagged(frame, horizon, radius):
    return {frozenset((c['presser'], c['target'])) for c in closing_down(frame, horizon, radius)}


def true_gaps(points, a, b, frames):
    """True distances of tracks a and b at the given frames, NaN where one is missing."""
    out = []
    for f in frames:
        p, q = points.get(f, {}).get(a), points.get(f, {}).get(b)
        out.append(math.dist(p[:2], q[:2]) if p is not None and q is not None else math.nan)
    return np.array(out)


def moment(end, rows, shape, points, labels, group, settings, truth, rate, length, ahead):
    """Frames of one window end (ours, true velocity on the map, pitch), counted pairs and state rows."""
    seconds, start = length / rate, end - length
    people = [dict(id=int(r[1]), team=labels.get(int(r[1]), (None, None))[1], role=gsr.ROLES[int(r[2])],
                   box=tuple(r[3:7])) for r in rows]
    for p in people:
        p['team'] = p['team'] if p['team'] in TEAMS else None
    moved = {s['track']: (s['rx'], s['ry']) for s in group if s['estimated'] and math.isfinite(s['rx'])}
    ours = build_frame(end, people, None, shape, settings, moved, seconds)
    state = frame_state(rows, shape, points.get(end, {}), settings['ground'], truth)
    true = {}
    for p in people:
        p0, p1 = points.get(start, {}).get(p['id']), points.get(end, {}).get(p['id'])
        if p0 is not None and p1 is not None:
            true[p['id']] = (np.asarray(p1[:2]) - np.asarray(p0[:2])) / seconds
    side, away = state['axes'] if state['axes'] is not None else (None, None)
    on_map = {k: (float(v @ side), float(v @ away)) for k, v in true.items()} if side is not None else {}
    frames = dict(ours=ours, true_velocity=dict(ours, players=[dict(p, velocity=on_map.get(p['id']))
                                                              for p in ours['players']]),
                  pitch=dict(ours, players=[dict(p, position=tuple(points[end][p['id']][:2]),
                                                 velocity=tuple(float(x) for x in true[p['id']]))
                                            for p in ours['players'] if p['id'] in true]))
    flags = {m: flagged(f, settings['horizon'], settings['radius']) for m, f in frames.items()}
    usable = [p for p in ours['players'] if p['role'] in FIELD and p['team'] in TEAMS and p['position'] is not None
              and p['velocity'] is not None and p['id'] in on_map]
    pairs = []
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            if a['team'] == b['team']:
                continue
            gaps = true_gaps(points, a['id'], b['id'], range(end, end + ahead + 1))
            if not (settings['radius'] < gaps[0] <= settings['near_m']) or not math.isfinite(gaps[-1]):
                continue
            key = frozenset((a['id'], b['id']))
            pairs.append(dict(end=end, a=a['id'], b=b['id'], gap=gaps[0],
                              map_gap=math.dist(a['position'], b['position']),
                              end_true=int(gaps[-1] <= settings['radius']),
                              within_true=int(np.nanmin(gaps[1:]) <= settings['radius']),
                              **{m: int(key in flags[m]) for m in METHODS}))
    speeds = {s['track']: s['true'] for s in group}
    states = [dict(end=end, track=p['id'], true=speeds[p['id']], ours=math.hypot(*p['velocity']))
              for p in ours['players'] if p['velocity'] is not None and p['id'] in speeds
              and math.isfinite(speeds[p['id']]) and p['role'] in FIELD]
    counts = dict(moments=1, moments_map=int(ours['ground_map']), moments_view=int(side is not None),
                  samples=len(group), with_flow=len(moved), with_velocity=sum(p['velocity'] is not None
                                                                              for p in ours['players']))
    return pairs, states, counts


def evaluate_clip(job):
    """Counted pairs, state rows and counts of every window end of one clip with a full next second."""
    dataset, clip, npz, clip_dir, samples, settings, truth = job
    with np.load(npz) as data:
        boxes, shape = data['boxes'].astype(float), tuple(data['shape'].tolist())
    rate, points = pitch_points(clip_dir)
    labels, ahead = track_labels(clip_dir), to_frames(settings['horizon'], rate)
    by_end = defaultdict(list)
    for s in samples:
        by_end[s['end']].append(s)
    last = max(points) if points else 0
    pairs, states, counts = [], [], Counter()
    for end, group in sorted(by_end.items()):
        length = group[0]['end'] - group[0]['start']
        rows = boxes[boxes[:, 0] == end]
        if end + ahead > last or not len(rows):
            counts['moments_skipped'] += 1
            continue
        found, rows_states, c = moment(end, rows, shape, points, labels, group, settings, truth, rate, length, ahead)
        pairs += [dict(dataset=dataset, clip=clip, **p) for p in found]
        states += [dict(dataset=dataset, clip=clip, **s) for s in rows_states]
        counts.update(c)
    return dict(dataset=dataset, clip=clip, pairs=pairs, states=states, counts=dict(counts))


def pair_rows(name, pairs):
    """Base rate, precision and recall of each method's closing-down list per truth rule."""
    out = []
    for rule in RULES:
        truth = np.array([p[f'{rule}_true'] for p in pairs], bool)
        base = share(int(truth.sum()), len(truth))
        for method in METHODS:
            guess = np.array([p[method] for p in pairs], bool)
            hits = int((guess & truth).sum())
            precision = share(hits, int(guess.sum()))
            out.append(dict(kind='closing', dataset=name, rule=rule, method=method, pairs=len(truth),
                            positives=int(truth.sum()), base_rate=base, flagged=int(guess.sum()), hits=hits,
                            precision=precision, recall=share(hits, int(truth.sum())),
                            lift=precision / base if base else math.nan))
    return out


def state_rows(name, states, limits, names):
    """Same band and within one band of our speed against the true speed, and the most frequent true band."""
    true, ours = (band(np.array([s[k] for s in states], float), limits) for k in ('true', 'ours'))
    counts = np.bincount(true, minlength=len(names)) if len(true) else np.zeros(len(names), int)
    row = dict(kind='states', dataset=name, n=len(true), same=share(int((true == ours).sum()), len(true)),
               within_one=share(int((np.abs(true - ours) <= 1).sum()), len(true)),
               majority_band=names[int(counts.argmax())], majority=share(int(counts.max()), len(true)))
    row.update({f'{b}_n': int(counts[k]) for k, b in enumerate(names)})
    row.update({f'{b}_hit': share(int(((true == k) & (ours == k)).sum()), int(counts[k])) for k, b in enumerate(names)})
    return [row]


def judged(summary, name, goal, full):
    found = next((r for r in summary if r['kind'] == 'closing' and r['dataset'] == name and r['rule'] == 'end'
                  and r['method'] == 'ours'), None) if full else None
    lift = found and found['lift']
    return dict(goal, status=status([(lift, goal['min_ratio'], 'min')]),
                values=dict(lift=lift, precision=found and found['precision'], base_rate=found and found['base_rate'],
                            pairs=found and found['pairs']))


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/clip.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names from the config; default all')
    parser.add_argument('--limit', type=int, help='first clips per dataset only, a smoke test; judges no target')
    parser.add_argument('--output', type=Path, help='run folder root; default evaluation output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error('--workers and --limit must be at least 1')
    start = time.perf_counter()
    config = read_yaml(args.config)
    spec = config['evaluation']
    names = args.datasets or list(config['datasets'])
    unknown = [n for n in names if n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the config has {list(config["datasets"])}')
    settings = dict(load_settings(config, ROOT), near_m=spec['near_m'])
    truth = read_yaml(ROOT / spec['truth_from'])['truth']
    samples_dir = ROOT / spec['samples_run']
    load_manifest(samples_dir, 'optical flow evaluation')
    samples = read_samples(samples_dir / 'samples.csv', names)
    runs, jobs, totals = {}, [], {}
    for n in names:
        folder = ROOT / config['datasets'][n]['depth_run']
        run = runs.setdefault(folder, load_manifest(folder, 'box depth'))
        files = {c['clip']: folder / c['file'] for c in run['clips'] if c['dataset'] == n}
        by_clip = defaultdict(list)
        for s in samples:
            if s['dataset'] == n:
                by_clip[s['clip']].append(s)
        clips = sorted(by_clip)[:args.limit] if args.limit else sorted(by_clip)
        totals[n] = dict(clip_dirs=len(gsr.clip_dirs(ROOT / config['datasets'][n]['path'])), in_samples=len(by_clip),
                         run=len(clips))
        missing = [c for c in clips if c not in files]
        if missing:
            raise ValueError(f'{shown(folder)} has no boxes for {n} {missing[:3]}')
        jobs += [(n, c, str(files[c]), ROOT / config['datasets'][n]['path'] / c, by_clip[c], settings, truth)
                 for c in clips]
    target = new_run_dir(args.output or ROOT / spec['output'])
    manifest = dict(settings=dict(frame=settings, evaluation=spec, truth=truth, targets=config['targets'],
                                  limit=args.limit),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    configs={p: sha256(ROOT / config[p]) for p in ('ground_config', 'movement_config',
                                                                  'scoring_config')},
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: dict(source_record(config['datasets'][n]),
                                                    title=config['datasets'][n]['title'],
                                                    use=config['datasets'][n]['use']) for n in names},
                    inputs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json')) for f in (samples_dir, *runs)},
                    input_files={'samples.csv': sha256(samples_dir / 'samples.csv')}, clips_total=totals,
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        moment='end frame of a one-second window of samples.csv with annotated boxes (box depth run, '
                               'every fifth frame) and true positions one horizon later',
                        ours='clip.build_frame: ground map of the end frame from its annotated person boxes (frozen '
                             'ground settings, no depths), velocity = rx, ry (end feet minus the camera-moved start '
                             'feet, pixels of the end frame) through the map over the window',
                        true_velocity='same frame, velocity = true bbox_pitch_raw move over the window in the view '
                                      'axes of the end frame (side to the image right, away); frames without view '
                                      'axes have none',
                        pitch='true positions and true velocities on the pitch',
                        pairs='opponents (teams left and right, players and goalkeepers) with our velocity, true '
                              'velocity and map position, true distance now over the pressure radius and at most '
                              'near_m, true positions one horizon later',
                        end='true distance one horizon later within the pressure radius',
                        within='true distance within the radius at any frame of the next horizon',
                        flagged='pair in movement.closing_down of the method frame (map distance now over the radius, '
                                'closest straight-line approach within the horizon under it)',
                        base_rate='share of counted pairs that are positive; precision of flagging pairs at random',
                        states='players and goalkeepers with our velocity: band of its length against the band of '
                               'the true speed of samples.csv'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        pairs = [p for r in results for p in r['pairs']]
        states = [s for r in results for s in r['states']]
        write_csv(target / 'pairs.csv', tidy(pairs), ['dataset', 'clip', 'end', 'a', 'b', 'gap', 'map_gap',
                                                      'end_true', 'within_true', *METHODS])
        write_csv(target / 'states.csv', tidy(states), ['dataset', 'clip', 'end', 'track', 'true', 'ours'])
        summary = []
        for n in names:
            counts = Counter()
            for r in results:
                if r['dataset'] == n:
                    counts.update(r['counts'])
            summary.append(dict(kind='counts', dataset=n, clips=totals[n]['run'], **counts))
            summary += pair_rows(n, [p for p in pairs if p['dataset'] == n])
            summary += state_rows(n, [s for s in states if s['dataset'] == n], settings['limits'], settings['names'])
        name = spec['targets_on']
        full = args.limit is None and name in names and totals[name]['run'] == totals[name]['in_samples']
        result = judged(summary, name, config['targets']['A'], full)
        manifest['targets'] = dict(A=result, judged_on=name if full else None,
                                   note=f'on {name} only, without --limit and with every clip; else not_measured')
        summary.append(dict(kind='target', dataset=name, target='A', status=result['status'],
                            values=json.dumps(tidy(result['values']))))
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        manifest.update(files={f: sha256(target / f) for f in ('pairs.csv', 'states.csv', 'summary.csv')},
                        counts=[r for r in summary if r['kind'] == 'counts'],
                        clips=[dict(dataset=r['dataset'], clip=r['clip'], pairs=len(r['pairs']),
                                    states=len(r['states']), **r['counts']) for r in results])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print(f'Target A: {manifest["targets"]["A"]["status"]}', json.dumps(tidy(manifest['targets']['A']['values'])))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
