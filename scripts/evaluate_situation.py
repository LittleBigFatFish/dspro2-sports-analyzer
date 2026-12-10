"""Pressure, space and the team picture (sports_analyzer.situation) on GSR clips; CPU only.

--positions truth takes the true pitch positions and gives the descriptive numbers; noise adds random error to them
and map takes the positions from the ground map of each picture (sports_analyzer.ground); both are scored against the
outputs on the truth. --tune runs on tuning data with the proposal block; a report run reads the frozen chosen block.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import importlib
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
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import frame_grid, quantiles
from sports_analyzer.situation import LABELS, RULE_KEYS, SHAPE_KEYS, compare, kappa, label, situation, space_state

CODE = ('scripts/evaluate_situation.py', 'sports_analyzer/situation.py', 'sports_analyzer/analytics.py',
        'sports_analyzer/depth_speed.py')
GROUND_CODE = ('sports_analyzer/ground.py',)
ROLES = ('player', 'goalkeeper', 'referee')
POSITIONS = ('truth', 'noise', 'map')
TEAMS = gsr.TEAMS
CREDIT = dict(labels='SoccerNet Game State Reconstruction (GSR)')
SHARES = ('label_same', 'nearest_same', 'pressure_same', 'pressure_within1', 'space_same', 'direction_same',
          'attacking_same', 'ball_same')
BASES = dict(label_same='players', nearest_same='nearest_n', pressure_same='players', pressure_within1='players',
             space_same='players', direction_same='direction_n', attacking_same='attacking_n', ball_same='ball_n')


def read_frames(clip_dir, step):
    """Image shape (height, width), ball counts and frames on the step grid in the analytics pitch format.

    Positions are bbox_pitch_raw bottom middle, None where missing; every person keeps its xyxy box, the frame the
    box of its ball (ball_box).
    """
    data = json.loads((Path(clip_dir) / gsr.LABELS).read_text(encoding='utf-8'))
    images = {str(i['image_id']): i for i in data['images']}
    found, balls = defaultdict(lambda: dict(players=[], ball=None, ball_box=None)), Counter()
    for a in data['annotations']:
        attributes, image = a.get('attributes') or {}, images.get(str(a.get('image_id')))
        role = attributes.get('role')
        if a.get('supercategory') != 'object' or image is None or role not in (*ROLES, 'ball'):
            continue
        box, raw = a.get('bbox_image') or {}, a.get('bbox_pitch_raw') or {}
        point = (raw.get('x_bottom_middle'), raw.get('y_bottom_middle'))
        position = tuple(float(v) for v in point) if all(map(gsr.number, point)) else None
        xyxy = (box['x'], box['y'], box['x'] + box['w'], box['y'] + box['h']) \
            if all(gsr.number(box.get(k)) for k in 'xywh') else None
        frame = found[int(Path(image['file_name']).stem)]
        if role != 'ball':
            frame['players'].append(dict(id=a['track_id'], team=attributes.get('team'), role=role, position=position,
                                         box=xyxy))
        elif frame['ball_box'] is None and frame['ball'] is None:
            frame['ball'], frame['ball_box'] = position, xyxy
            balls['ball_annotated'] += 1
            balls['ball_position'] += position is not None
        else:
            balls['ball_extra'] += 1
    first = data['images'][0]
    grid = [f for f in frame_grid(1, int(data['info']['seq_length']), step) if f in found]
    return (first['height'], first['width']), dict(balls), [dict(frame=f, **found[f]) for f in grid]


def noisy(frame, sigma, rng):
    """Copy of a frame with N(0, sigma) metres added to each coordinate of the ball and every position."""
    def shift(xy):
        return None if xy is None else tuple(float(v) for v in np.asarray(xy[:2], float) + rng.normal(0, sigma, 2))
    return dict(frame, ball=shift(frame['ball']), players=[dict(p, position=shift(p['position']))
                                                           for p in frame['players']])


def rigid(source, target):
    """Orthogonal matrix (rotation or reflection) and shift with x @ R + t closest to the target, least squares."""
    a, b = np.asarray(source, float).reshape(-1, 2), np.asarray(target, float).reshape(-1, 2)
    u, _, vt = np.linalg.svd((a - a.mean(axis=0)).T @ (b - b.mean(axis=0)))
    rotation = u @ vt
    return rotation, b.mean(axis=0) - a.mean(axis=0) @ rotation


def feet(xyxy):
    return (xyxy[0] + xyxy[2]) / 2, xyxy[3]


def clipped(xyxy, shape):
    """Box clipped to the (height, width) image; None without area."""
    if xyxy is None:
        return None
    x1, x2 = (min(max(v, 0), shape[1]) for v in (xyxy[0], xyxy[2]))
    y1, y2 = (min(max(v, 0), shape[0]) for v in (xyxy[1], xyxy[3]))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def finite_point(xy):
    return xy is not None and len(xy) >= 2 and all(map(gsr.number, (float(xy[0]), float(xy[1]))))


def map_frame(frame, shape, ground, settings):
    """Frame with positions from the ground map of its person boxes (clipped), rigidly aligned to the true positions.

    Persons and a ball without a true position stay without one. None when the map does not fit or fewer than two
    persons have both positions.
    """
    boxes = {i: clipped(p['box'], shape) for i, p in enumerate(frame['players'])}
    boxes = {i: box for i, box in boxes.items() if box is not None}
    fit = ground.fit_frame(list(boxes.values()), shape, settings)
    if fit is None:
        return None
    mapped = {i: ground.to_ground(fit, feet(box)) for i, box in boxes.items()}
    mapped = {i: xy for i, xy in mapped.items() if finite_point(xy)}
    pairs = [(mapped[i], frame['players'][i]['position']) for i in mapped if frame['players'][i]['position']]
    if len(pairs) < 2:
        return None
    rotation, shift = rigid(*zip(*pairs))
    move = lambda xy: tuple(float(v) for v in np.asarray(xy[:2], float) @ rotation + shift)
    players = [dict(p, position=move(mapped[i]) if i in mapped and p['position'] is not None else None)
               for i, p in enumerate(frame['players'])]
    ball = None
    if frame['ball'] is not None and frame.get('ball_box') is not None:
        xy = ground.to_ground(fit, feet(clipped(frame['ball_box'], shape) or frame['ball_box']))
        ball = move(xy) if finite_point(xy) else None
    return dict(frame, players=players, ball=ball)


def player_rows(result, base):
    return [dict(base, frame=result['frame'], id=k, team=s['team'], role=s['role'], label=s['label'],
                 nearest=s['nearest'], distance=s['distance'], pressure=s['pressure'], space=space_state(s),
                 step=s['step'], space_dx=s['space'] and s['space'][0], space_dy=s['space'] and s['space'][1])
            for k, s in result['players'].items()]


def frame_row(result, base):
    row = dict(base, frame=result['frame'], players=len(result['players']), ball=int(result['around_ball'] is not None),
               attacking=result['attacking'])
    for team in TEAMS:
        shape = result['teams'].get(team, {})
        row.update({f'unmarked_{team}': len(result['unmarked'].get(team, [])),
                    f'ball_{team}': (result['around_ball'] or {}).get(team),
                    f'outfield_{team}': shape.get('players'), **{f'{k}_{team}': shape.get(k) for k in SHAPE_KEYS},
                    f'centroid_x_{team}': shape['centroid'][0] if shape else None,
                    f'centroid_y_{team}': shape['centroid'][1] if shape else None})
    return row


def agreement(truth, others):
    """Summed counts, confusion and pooled errors of paired situation outputs (None in others is skipped)."""
    counts, confusion, errors = Counter(), Counter(), defaultdict(list)
    for a, b in zip(truth, others):
        if b is None:
            continue
        c, m, e = compare(a, b)
        counts.update(c)
        confusion.update(m)
        for k, v in e.items():
            errors[k] += v
    return dict(counts), dict(confusion), dict(errors)


def clip_number(clip):
    return int(''.join(c for c in clip if c.isdigit()) or 0)


def evaluate_clip(job):
    """Truth rows of one clip, or the agreement of every noise level and repeat, or of the ground map."""
    dataset, clip_dir, positions, rule, settings, ground_settings = job
    clip = Path(clip_dir).name
    shape, balls, frames = read_frames(clip_dir, settings['step'])
    truth = [situation(f, rule) for f in frames]
    base = dict(dataset=dataset, clip=clip)
    out = dict(base, frames=len(frames), balls=balls, players=[], rows=[], runs=[])
    if positions == 'truth':
        out['players'] = [r for t in truth for r in player_rows(t, base)]
        out['rows'] = [frame_row(t, base) for t in truth]
    elif positions == 'noise':
        for sigma in settings['noise_m']:
            for repeat in range(settings['repeats']):
                rng = np.random.default_rng([settings['seed'], repeat, round(sigma * 1000), clip_number(clip)])
                others = [situation(noisy(f, sigma, rng), rule) for f in frames]
                out['runs'].append(dict(base, source=f'noise_{sigma:g}', noise_m=sigma, repeat=repeat, skipped=0,
                                        **dict(zip(('counts', 'confusion', 'errors'), agreement(truth, others)))))
    else:
        ground = importlib.import_module('sports_analyzer.ground')
        maps = [map_frame(f, shape, ground, ground_settings) for f in frames]
        others = [None if m is None else situation(m, rule) for m in maps]
        out['runs'].append(dict(base, source='map', noise_m=None, repeat=0, skipped=sum(m is None for m in maps),
                                **dict(zip(('counts', 'confusion', 'errors'), agreement(truth, others)))))
    return out


def truth_summary(players, rows, name, balls, frames):
    """Descriptive numbers of one dataset on the truth positions."""
    part = [p for p in players if p['dataset'] == name]
    fr = [r for r in rows if r['dataset'] == name]
    labels, spaces = Counter(p['label'] for p in part), Counter(p['space'] for p in part)
    pressure = Counter(min(p['pressure'], 3) for p in part)
    row = dict(kind='truth', dataset=name, frames=frames, players=len(part), **balls,
               frames_with_ball=sum(r['ball'] for r in fr), attacking_known=sum(r['attacking'] is not None for r in fr),
               no_opponent=sum(p['nearest'] is None for p in part))
    row['ball_share'] = share(row['frames_with_ball'], frames)
    row.update({f'label_{k}': labels[k] for k in LABELS}, **{f'share_{k}': share(labels[k], len(part)) for k in LABELS})
    row.update({f'pressure_{k}': share(pressure[k], len(part)) for k in range(4)})
    row.update({f'space_{k}': share(spaces[k], len(part)) for k in ('here', 'move', 'none')})
    numbers = dict(distance=[p['distance'] for p in part if p['distance'] is not None],
                   step=[p['step'] for p in part if p['space'] == 'move'])
    for team in TEAMS:
        numbers.update({f'unmarked_{team}': [r[f'unmarked_{team}'] for r in fr],
                        f'ball_{team}': [r[f'ball_{team}'] for r in fr if r[f'ball_{team}'] is not None],
                        **{f'{k}_{team}': [r[f'{k}_{team}'] for r in fr if r[f'{k}_{team}'] is not None]
                           for k in (*SHAPE_KEYS, 'outfield')}})
    for key, values in numbers.items():
        row.update({f'{key}_{k}': v for k, v in quantiles(values).items()})
        row[f'{key}_mean'] = float(np.mean(values)) if values else math.nan
    return row


def candidate_rows(players, names, candidates, minimum):
    """Label shares on the truth positions for every pressure and marked distance tried; marks nearly empty labels."""
    rows = []
    for name in names:
        distances = [p['distance'] for p in players if p['dataset'] == name]
        for pressure in candidates['pressure_m']:
            for marked in candidates['marked_m']:
                labels = Counter(label(d, pressure, marked) for d in distances)
                row = dict(kind='candidate', dataset=name, pressure_m=pressure, marked_m=marked, players=len(distances),
                           **{f'share_{k}': share(labels[k], len(distances)) for k in LABELS})
                row['nearly_empty'] = ' '.join(k for k in LABELS if not row[f'share_{k}'] >= minimum)
                rows.append(row)
    return rows


def agreement_summary(runs, name, source):
    """Shares, kappa, most frequent truth label share and median errors of one dataset and source, repeats pooled."""
    part = [r for r in runs if r['dataset'] == name and r['source'] == source]
    counts, confusion, errors = Counter(), Counter(), defaultdict(list)
    per_repeat = defaultdict(Counter)
    for r in part:
        counts.update(r['counts'])
        confusion.update(r['confusion'])
        per_repeat[r['repeat']].update(r['counts'])
        for k, v in r['errors'].items():
            errors[k] += v
    row = dict(kind='agreement', dataset=name, source=source, noise_m=part[0]['noise_m'] if part else None,
               repeats=len(per_repeat), clips=len({r['clip'] for r in part}), skipped=sum(r['skipped'] for r in part),
               **{k: counts[k] for k in sorted(set(BASES.values()))})
    row.update({k: share(counts[k], counts[BASES[k]]) for k in SHARES})
    truth_labels = Counter({k: sum(v for (a, _), v in confusion.items() if a == k) for k in LABELS})
    row['most_frequent'] = truth_labels.most_common(1)[0][0] if counts['players'] else None
    row['most_frequent_share'] = share(truth_labels.most_common(1)[0][1], counts['players'])
    row['kappa'] = kappa(confusion)
    found = [share(c['label_same'], c['players']) for c in per_repeat.values()]
    row.update(label_same_min=min(found, default=math.nan), label_same_max=max(found, default=math.nan))
    for k in (*SHAPE_KEYS, 'centroid'):
        row.update({f'{k}_error_{q}': v for q, v in quantiles(errors[k]).items()})
    row['confusion'] = json.dumps({f'{a}>{b}': v for (a, b), v in sorted(confusion.items())})
    return row


def rule_block(config, names, tune):
    """proposal for --tune on tuning datasets only; else the frozen chosen block, refused while a value is null."""
    if tune:
        report = [n for n in names if config['datasets'][n]['use'] != 'tuning']
        if report:
            raise ValueError(f'--tune runs on tuning datasets only, not on {report}')
        return config['proposal']
    block = config.get('chosen') or {}
    if any(block.get(k) is None for k in RULE_KEYS):
        raise ValueError(f'chosen: {list(RULE_KEYS)} must be set after --tune')
    return block


def ground_block(path):
    """fit_frame settings of the ground config (ground.settings_from) with few none: frames without the row fit are
    skipped, as the few-box variant needs model depths per box, which this script does not read."""
    if not path.is_file():
        raise ValueError(f'no ground config {shown(path)}')
    ground = importlib.import_module('sports_analyzer.ground')
    return dict(ground.settings_from(yaml.safe_load(path.read_text(encoding='utf-8')) or {}), few='none')


def main():
    parser = ArgumentParser()
    parser.add_argument('--positions', choices=POSITIONS, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/situation.yaml')
    parser.add_argument('--datasets', nargs='+', help='default: the tuning datasets with --tune, else the report ones')
    parser.add_argument('--tune', action='store_true', help='proposal block on tuning datasets')
    parser.add_argument('--output', type=Path, help='run folder root; default evaluation output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings, datasets = config['evaluation'], config['datasets']
    names = args.datasets or [n for n, d in datasets.items() if (d['use'] == 'tuning') == args.tune]
    unknown = [n for n in names if n not in datasets]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(datasets)}')
    rule = rule_block(config, names, args.tune)
    ground_path = ROOT / settings['ground_config']
    ground_settings = ground_block(ground_path) if args.positions == 'map' else None
    clips = {n: [d for d in gsr.clip_dirs(ROOT / datasets[n]['path'])
                 if not datasets[n].get('clips') or d.name in datasets[n]['clips']] for n in names}
    code = CODE + (GROUND_CODE if args.positions == 'map' else ())
    target = new_run_dir(args.output or ROOT / settings['output'])
    manifest = dict(settings=dict(evaluation=settings, rule=rule, tune=args.tune, positions=args.positions),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in code}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: datasets[n] for n in names},
                    clips_total={n: len(gsr.clip_dirs(ROOT / datasets[n]['path'])) for n in names},
                    ground=args.positions == 'map' and dict(config=shown(ground_path),
                                                            config_sha256=sha256(ground_path),
                                                            settings=ground_settings),
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        positions='bbox_pitch_raw bottom middle of every annotated player, goalkeeper, referee and '
                                  'ball, metres; frames 1, 1 + step, ...; referees and players without a team get no '
                                  'measure',
                        label='nearest opponent (player or goalkeeper of the other team) within pressure_m: '
                              'under_pressure; within marked_m: marked; farther or none visible: free; our own '
                              'definitions, not tuned for accuracy',
                        pressure='count of opponents within pressure_m',
                        space='nearest spot on rings space_steps_m in `directions` directions whose nearest opponent '
                              'is farther than marked_m; here when the player is free, none when no spot is open',
                        unmarked='free players of each team with their nearest opponent',
                        attacking='team of analytics.holder within holder_m of the ball',
                        around_ball='players of each team within ball_m of the ball',
                        team='outfield players (role player) of a team, at least min_team: width = y extent, depth '
                             '= x extent, spread = mean distance between teammates, centroid = mean position',
                        noise='N(0, noise_m) metres added to each coordinate of every position and the ball; seed '
                              '(seed, repeat, 1000 noise_m, clip number)',
                        map='ground.fit_frame on all annotated person boxes of the picture, clipped to the image, '
                            'feet point = bottom middle; frames without the row fit skipped (few none); positions '
                            'rigidly aligned (rotation or reflection and shift, no scale) to the true positions of '
                            'the frame by least squares, so direction, width, depth and centroid '
                            'are comparable; persons and ball without a true position are left out',
                        agreement='over the players placed in both: same label, same nearest opponent, pressure '
                                  'count equal and within one, same space state (here, move, none), move directions '
                                  'within max_angle; per frame: same attacking team, around-ball count equal per '
                                  'team; per team: |other - truth| / truth of width, depth, spread and the centroid '
                                  'distance in metres'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        jobs = [(n, str(d), args.positions, rule, settings, ground_settings) for n in names for d in clips[n]]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        files, summary = ['summary.csv'], []
        balls = {n: sum((Counter(r['balls']) for r in results if r['dataset'] == n), Counter()) for n in names}
        frames = {n: sum(r['frames'] for r in results if r['dataset'] == n) for n in names}
        if args.positions == 'truth':
            players, rows = [p for r in results for p in r['players']], [f for r in results for f in r['rows']]
            summary += [truth_summary(players, rows, n, dict(balls[n]), frames[n]) for n in names]
            if args.tune:
                summary += candidate_rows(players, names, settings['candidates'], settings['min_label_share'])
            write_csv(target / 'players.csv', tidy(players), list(dict.fromkeys(k for p in players for k in p)))
            write_csv(target / 'frames.csv', tidy(rows), list(dict.fromkeys(k for f in rows for k in f)))
            files += ['players.csv', 'frames.csv']
        else:
            runs = [run for r in results for run in r['runs']]
            sources = list(dict.fromkeys(run['source'] for run in runs))
            summary += [agreement_summary(runs, n, s) for n in names for s in sources]
            flat = [dict({k: v for k, v in run.items() if k not in ('counts', 'confusion', 'errors')}, **run['counts'])
                    for run in runs]
            write_csv(target / 'agreement.csv', tidy(flat), list(dict.fromkeys(k for f in flat for k in f)))
            files.append('agreement.csv')
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            keys = [k for k in r if k.startswith(('share_', 'ball_share', 'distance_median', 'nearly'))
                    or k in (*SHARES, 'most_frequent_share', 'kappa', 'skipped', 'players', 'frames')
                    or k.endswith('error_median')]
            print(r['kind'], r['dataset'], r.get('source', ''), r.get('pressure_m', ''), r.get('marked_m', ''),
                  json.dumps(tidy({k: r[k] for k in keys})), flush=True)
        manifest.update(files={n: sha256(target / n) for n in files}, balls={n: dict(v) for n, v in balls.items()},
                        frames=frames, clips=[dict(dataset=r['dataset'], clip=r['clip'], frames=r['frames'])
                                              for r in results])
        manifest['complete'] = True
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
