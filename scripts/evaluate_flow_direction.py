"""Ground velocity of a player from the optical flow and the local ground map, against the true velocity; CPU only.

Per one-second sample of an optical flow report run: the ground map of the start frame from its annotated person boxes
(frozen settings of configs/ground.yaml, frames without the row fit are skipped), the camera-compensated feet
displacement turned into m/s on that map, and the true velocity from the raw pitch positions in the camera view axes
(sideways to the image right, away from the camera). Speed, direction, components and the next second. Nothing is tuned.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import csv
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
from scripts.evaluate_depth_speed import load_manifest, pitch_points
from scripts.evaluate_flow import percentile, share, tidy
from scripts.evaluate_team_split import source_record
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.analytics import to_frames
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import status, truth_depth
from sports_analyzer.flow import rmse
from sports_analyzer.ground import feet, fit_frame, settings_from, view_axes
from sports_analyzer.movement import band, ground_velocity

CODE = ('scripts/evaluate_flow_direction.py', 'sports_analyzer/ground.py', 'sports_analyzer/movement.py',
        'sports_analyzer/depth_speed.py', 'scripts/evaluate_depth_speed.py')
KEY = ('dataset', 'clip', 'track', 'start', 'end')
VECTORS = ('true', 'ours', 'plain')
CREDIT = dict(labels='SoccerNet Game State Reconstruction (GSR)')


def number(text):
    return float(text) if text not in ('', None) else math.nan


def read_samples(path, names):
    """Rows of the optical flow samples.csv of the given datasets, numbers as floats (NaN where empty)."""
    with Path(path).open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['dataset'] in names]
    return [dict(dataset=r['dataset'], clip=r['clip'], track=int(r['track']), start=int(r['start']), end=int(r['end']),
                 true=number(r['true']), estimated=int(r['estimated']), rx=number(r['rx']), ry=number(r['ry']),
                 height=number(r['height'])) for r in rows]


def read_speeds(path, columns, names):
    """{(dataset, clip, track, start, end): (V0, V1, common, rx)} of speeds.csv, read by position."""
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        wanted = dict(columns, dataset=0, clip=1, track=2, start=5, end=6, rx=12)
        wrong = {k: header[i] for k, i in wanted.items() if header[i] != k}
        if wrong:
            raise ValueError(f'speeds.csv columns {wrong} do not carry the configured names')
        return {(r[0], r[1], int(r[2]), int(r[5]), int(r[6])): (number(r[columns['V0']]), number(r[columns['V1']]),
                                                                  int(r[columns['common']]), number(r[12]))
                for r in reader if r[0] in names}


def join(samples, speeds):
    """Samples with V0, V1 and common of the speeds run; refuses a missing row or a different displacement."""
    out, bad = [], []
    for s in samples:
        found = speeds.get(tuple(s[k] for k in KEY))
        if found is None:
            raise ValueError(f'no speeds.csv row for {tuple(s[k] for k in KEY)}')
        v0, v1, common, rx = found
        if not (math.isnan(rx) and math.isnan(s['rx']) or abs(rx - s['rx']) <= 1e-4):
            bad.append(tuple(s[k] for k in KEY))
        out.append(dict(s, V0=v0, V1=v1, common=common))
    if bad:
        raise ValueError(f'{len(bad)} rows differ in rx between the runs, first {bad[0]}')
    return out


def view_frame(pitch, image, axes):
    """Side axis turned to the image right: sign of the side term of u ~ side + away, and of away in v ~ side + away."""
    pitch, image = np.asarray(pitch, float).reshape(-1, 2), np.asarray(image, float).reshape(-1, 2)
    design = np.column_stack([pitch @ axes[0], pitch @ axes[1], np.ones(len(pitch))])
    u = np.linalg.lstsq(design, image[:, 0], rcond=None)[0]
    v = np.linalg.lstsq(design, image[:, 1], rcond=None)[0]
    sign = 1 if u[0] > 0 else -1
    return (sign * axes[0], axes[1]), sign, int(v[1] < 0)


def frame_state(rows, shape, known, settings, truth):
    """Map fit, view axes (side to the image right, away) and their checks of one start frame."""
    fit = fit_frame(rows[:, 3:7], shape, settings) if len(rows) else None
    state = dict(fit=fit, axes=None, view='few_points', sign=0, away_up=0)
    values = list(known.values())
    if len(values) >= truth['min_points']:
        depth, reason, _ = truth_depth([v[:2] for v in values], [v[2:] for v in values], truth['ransac_px'],
                                       truth['min_points'], truth['max_residual_px'])
        axes = view_axes([v[:2] for v in values], depth) if depth is not None else None
        state['view'] = reason if axes is not None or depth is None else 'flat'
        if axes is not None:
            state['axes'], state['sign'], state['away_up'] = view_frame([v[:2] for v in values],
                                                                        [v[2:] for v in values], axes)
    return state


def plain_velocity(rx, ry, height, seconds, player_height, gain):
    """(side, away) m/s of the plain image displacement: player heights, vertical part times gain, up the image away."""
    return player_height * rx / (height * seconds), -gain * player_height * ry / (height * seconds)


def evaluate_clip(job):
    """Per sample: map and view checks, ground-map and plain velocity (x right, y away), and the true velocity and the
    move of the next second after the window end in the view axes of the start frame (side right, away)."""
    dataset, clip, npz, clip_dir, samples, settings, truth, horizon, height_m, gain = job
    with np.load(npz) as data:
        boxes, shape = data['boxes'].astype(float), tuple(data['shape'].tolist())
    rate, points = pitch_points(clip_dir)
    ahead, states, out = to_frames(horizon, rate), {}, []
    for s in samples:
        start, end, track = s['start'], s['end'], s['track']
        rows = boxes[boxes[:, 0] == start]
        if start not in states:
            states[start] = frame_state(rows, shape, points.get(start, {}), settings, truth)
        state, seconds = states[start], (end - start) / rate
        mine = rows[rows[:, 1] == track]
        p0, p1 = (points.get(f, {}).get(track) for f in (start, end))
        p2 = points.get(end + ahead, {}).get(track)
        row = dict(index=s['index'], frame_fit=int(state['fit'] is not None), view=state['view'], sign=state['sign'],
                   away_up=state['away_up'], box=int(len(mine) == 1), boxes=len(rows), later=int(p2 is not None),
                   true_raw=math.nan, **{f'{v}_{a}': math.nan for v in (*VECTORS, 'later') for a in ('side', 'away')})
        if p0 is not None and p1 is not None:
            moved = (np.asarray(p1[:2]) - np.asarray(p0[:2])) / seconds
            row['true_raw'] = float(np.hypot(*moved))
        if state['fit'] is not None and len(mine) == 1 and math.isfinite(s['rx']):
            ours = ground_velocity(state['fit'], feet(mine[:, 3:7])[0], (s['rx'], s['ry']), seconds)
            row.update(ours_side=ours[0], ours_away=ours[1])
        if math.isfinite(s['rx']):
            plain = plain_velocity(s['rx'], s['ry'], s['height'], seconds, height_m, gain)
            row.update(plain_side=plain[0], plain_away=plain[1])
        if state['axes'] is not None and p0 is not None and p1 is not None:
            side, away = state['axes']
            row.update(true_side=float(moved @ side), true_away=float(moved @ away))
            if p2 is not None:
                later = np.asarray(p2[:2]) - np.asarray(p1[:2])
                row.update(later_side=float(later @ side), later_away=float(later @ away))
        out.append(row)
    return dict(dataset=dataset, clip=clip, rows=out, frames=len(states),
                frames_fit=sum(v['fit'] is not None for v in states.values()),
                frames_view=sum(v['axes'] is not None for v in states.values()),
                right=sum(v['sign'] == 1 for v in states.values()), left=sum(v['sign'] == -1 for v in states.values()),
                away_up=sum(v['away_up'] for v in states.values()))


def vectors(rows, name):
    return np.array([[r[f'{name}_side'], r[f'{name}_away']] for r in rows], float).reshape(-1, 2)


def angles(a, b):
    """Degrees between the rows of two (N, 2) vector arrays, 0 to 180; NaN where one is zero or not finite."""
    a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        cos = np.where(norm > 0, np.sum(a * b, axis=1) / norm, np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def random_directions(count, rng):
    turn = rng.uniform(-math.pi, math.pi, count)
    return np.column_stack([np.cos(turn), np.sin(turn)])


def direction_measures(errors, within):
    errors = np.asarray(errors, float)
    errors = errors[np.isfinite(errors)]
    out = dict(n=len(errors), median_deg=percentile(errors, 50), p90_deg=percentile(errors, 90))
    out.update({f'within_{w}': share(int((errors <= w).sum()), len(errors)) for w in within})
    return out


def position_errors(rows, horizon):
    """{method: distance of the predicted to the true position one horizon after the window end}."""
    later = vectors(rows, 'later')
    found = dict(stays=np.linalg.norm(later, axis=1))
    found.update({m: np.linalg.norm(later - vectors(rows, v) * horizon, axis=1)
                  for m, v in (('ours', 'ours'), ('plain', 'plain'), ('true_window', 'true'))})
    return found


def usable(r):
    return math.isfinite(r['ours_side']) and math.isfinite(r['true_side'])


def speed_rows(name, rows):
    """V0 and V1 on the common rows (reproduction), then ground-map speed, V0 and V1 on the rows all three have."""
    true = np.array([r['true'] for r in rows], float)
    common = np.array([r['common'] == 1 for r in rows], bool)
    ours = np.array([math.hypot(r['ours_side'], r['ours_away']) for r in rows], float)
    found = []
    for label, use in (('common', common), ('common_with_map', common & np.isfinite(ours))):
        line = dict(kind='speed', dataset=name, rows=label, n=int(use.sum()))
        for method, values in (('ours', ours), ('V0', np.array([r['V0'] for r in rows], float)),
                               ('V1', np.array([r['V1'] for r in rows], float))):
            if label == 'common' and method == 'ours':
                continue
            error = values[use] - true[use]
            line.update({f'{method}_rmse': rmse(values[use], true[use]),
                         f'{method}_mae': float(np.mean(np.abs(error))) if len(error) else math.nan,
                         f'{method}_bias': float(np.mean(error)) if len(error) else math.nan})
        found.append(line)
    raw = np.array([r['true_raw'] for r in rows], float)
    use = common & np.isfinite(ours) & np.isfinite(raw)
    found[-1].update(raw_true_gap_median=percentile(np.abs(raw[use] - true[use]), 50),
                     ours_rmse_raw_true=rmse(ours[use], raw[use]))
    return found


def direction_rows(name, rows, settings, rng):
    """Angle to the true velocity of the ground-map, plain image and random direction for moving players."""
    rows = [r for r in rows if usable(r)]
    true = vectors(rows, 'true')
    speed = np.linalg.norm(true, axis=1)
    guesses = dict(ours=vectors(rows, 'ours'), plain=vectors(rows, 'plain'), random=random_directions(len(rows), rng))
    found = []
    for limit in settings['moving_ms']:
        use = speed >= limit
        found += [dict(kind='direction', dataset=name, min_speed_ms=limit, method=m,
                       **direction_measures(angles(v[use], true[use]), settings['within_deg']))
                  for m, v in guesses.items()]
    return found


def component_rows(name, rows):
    """RMSE and bias (estimate minus truth) of the sideways and away velocity, ground map and plain image."""
    rows = [r for r in rows if usable(r) and math.isfinite(r['plain_side'])]
    true, found = vectors(rows, 'true'), []
    for method in ('ours', 'plain'):
        error = vectors(rows, method) - true
        found.append(dict(kind='components', dataset=name, method=method, n=len(rows),
                          side_rmse=rmse(error[:, 0], 0), side_bias=float(np.mean(error[:, 0])) if len(rows) else None,
                          away_rmse=rmse(error[:, 1], 0), away_bias=float(np.mean(error[:, 1])) if len(rows) else None,
                          true_side_sd=float(np.std(true[:, 0])) if len(rows) else None,
                          true_away_sd=float(np.std(true[:, 1])) if len(rows) else None))
    return found


def next_rows(name, rows, horizon, limits, names):
    """Median and 90th percentile of the position error one horizon after the window, overall and per true band."""
    rows = [r for r in rows if usable(r) and math.isfinite(r['later_side']) and math.isfinite(r['plain_side'])]
    errors, bands = position_errors(rows, horizon), band(np.linalg.norm(vectors(rows, 'true'), axis=1), limits)
    found = []
    for method, error in errors.items():
        found.append(dict(kind='next', dataset=name, method=method, band='all', n=len(error),
                          median=percentile(error, 50), p90=percentile(error, 90)))
        found += [dict(kind='next', dataset=name, method=method, band=b, n=int((bands == k).sum()),
                       median=percentile(error[bands == k], 50), p90=percentile(error[bands == k], 90))
                  for k, b in enumerate(names)]
    return found


def sign_rows(name, rows, settings):
    """Share of moving players whose ground-map side and away velocity have the sign of the true one."""
    rows = [r for r in rows if usable(r)]
    true, ours, plain = vectors(rows, 'true'), vectors(rows, 'ours'), vectors(rows, 'plain')
    use = np.linalg.norm(true, axis=1) >= max(settings['moving_ms'])
    found = dict(kind='signs', dataset=name, min_speed_ms=max(settings['moving_ms']), n=int(use.sum()))
    for k, axis in enumerate(('side', 'away')):
        moving = use & (np.abs(true[:, k]) >= 1.0)
        found.update({f'{axis}_n': int(moving.sum()),
                      f'ours_{axis}_same': share(int((np.sign(ours[moving, k]) == np.sign(true[moving, k])).sum()),
                                                 int(moving.sum())),
                      f'plain_{axis}_same': share(int((np.sign(plain[moving, k]) == np.sign(true[moving, k])).sum()),
                                                  int(moving.sum()))})
    return [found]


def count_row(name, rows, clips):
    """Samples and frames on the way from the flow run to the measured samples."""
    part = [c for c in clips if c['dataset'] == name]
    flow = [r for r in rows if r['estimated']]
    return dict(kind='counts', dataset=name, clips=len(part), samples=len(rows), with_flow=len(flow),
                common=sum(r['common'] == 1 for r in rows), start_frames=sum(c['frames'] for c in part),
                frames_fit=sum(c['frames_fit'] for c in part),
                frames_no_fit=sum(c['frames'] - c['frames_fit'] for c in part),
                frames_view=sum(c['frames_view'] for c in part), raw_side_right=sum(c['right'] for c in part),
                raw_side_left=sum(c['left'] for c in part), away_up=sum(c['away_up'] for c in part),
                flow_no_fit=sum(not r['frame_fit'] for r in flow), flow_no_box=sum(r['frame_fit'] and not r['box']
                                                                                  for r in flow),
                flow_no_truth=sum(math.isfinite(r['ours_side']) and not math.isfinite(r['true_side']) for r in flow),
                with_map=sum(math.isfinite(r['ours_side']) for r in flow), measured=sum(usable(r) for r in flow),
                with_later=sum(usable(r) and math.isfinite(r['later_side']) for r in flow))


def judged(summary, config, full):
    """Targets A and B on targets_on; not_measured unless every clip of that dataset ran."""
    name, goals = config['evaluation']['targets_on'], config['targets']
    keyed = lambda r, keys: all(r.get(k) == v for k, v in dict(dataset=name, **keys).items())
    find = lambda **keys: next((r for r in summary if keyed(r, keys)), None) if full else None
    a = find(kind='direction', min_speed_ms=goals['A']['min_speed_ms'], method='ours')
    ours, stays = find(kind='next', method='ours', band='all'), find(kind='next', method='stays', band='all')
    value_a = a and a['median_deg']
    gap = ours['median'] - stays['median'] if ours and stays else None
    return dict(A=dict(goals['A'], status=status([(value_a, goals['A']['max_deg'], 'max')]),
                       values=dict(median_deg=value_a, n=a and a['n'])),
                B=dict(goals['B'], status=status([(gap, 0.0, 'below')]),
                       values=dict(median_ours=ours and ours['median'], median_stays=stays and stays['median'], gap=gap,
                                   n=ours and ours['n'])))


def map_settings(config):
    ground = yaml.safe_load((ROOT / config['ground']).read_text(encoding='utf-8'))
    return dict(settings_from(ground), few=config['few']), ground['truth']


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/flow_direction.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names from the config; default all')
    parser.add_argument('--limit', type=int, help='first clips per dataset only, a smoke test; judges no target')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error('--workers and --limit must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings, inputs = config['evaluation'], config['inputs']
    names = args.datasets or list(config['datasets'])
    unknown = [n for n in names if n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the config has {list(config["datasets"])}')
    mapping, truth = map_settings(config)
    movement = yaml.safe_load((ROOT / config['movement']).read_text(encoding='utf-8'))
    horizon, limits, band_names = movement['next']['horizon_s'], movement['bands']['limits_kmh'], \
        movement['bands']['names']
    samples_dir, speeds_dir = ROOT / inputs['samples_run'], ROOT / inputs['speeds_run']
    for folder, what in ((samples_dir, 'optical flow evaluation'), (speeds_dir, 'depth speed')):
        load_manifest(folder, what)
    samples = join(read_samples(samples_dir / 'samples.csv', names),
                   read_speeds(speeds_dir / 'speeds.csv', inputs['columns'], names))
    for i, s in enumerate(samples):
        s['index'] = i
    runs, jobs, totals = {}, [], {}
    for n in names:
        spec = config['datasets'][n]
        folder = ROOT / spec['depth_run']
        run = runs.setdefault(folder, load_manifest(folder, 'box depth'))
        files = {c['clip']: folder / c['file'] for c in run['clips'] if c['dataset'] == n}
        by_clip = defaultdict(list)
        for s in samples:
            if s['dataset'] == n:
                by_clip[s['clip']].append(s)
        clips = sorted(by_clip)[:args.limit] if args.limit else sorted(by_clip)
        totals[n] = dict(clip_dirs=len(gsr.clip_dirs(ROOT / spec['path'])), in_samples=len(by_clip), run=len(clips))
        missing = [c for c in clips if c not in files]
        if missing:
            raise ValueError(f'{shown(folder)} has no boxes for {n} {missing[:3]}')
        jobs += [(n, c, str(files[c]), ROOT / spec['path'] / c, by_clip[c], mapping, truth, horizon,
                  settings['player_height_m'], settings['vertical_gain']) for c in clips]
    target = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(settings=dict(evaluation=settings, inputs=inputs, map=mapping, truth=truth, horizon_s=horizon,
                                  limits_kmh=limits, targets=config['targets'], limit=args.limit),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    ground_config_sha256=sha256(ROOT / config['ground']),
                    movement_config_sha256=sha256(ROOT / config['movement']),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: dict(source_record(config['datasets'][n]),
                                                    title=config['datasets'][n]['title'],
                                                    use=config['datasets'][n]['use']) for n in names},
                    inputs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json')) for f in
                            (samples_dir, speeds_dir, *runs)},
                    input_files={'samples.csv': sha256(samples_dir / 'samples.csv'),
                                 'speeds.csv': sha256(speeds_dir / 'speeds.csv')},
                    clips_total=totals, arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        samples='rows of the optical flow samples.csv (one player and one-second window) joined to '
                                'speeds.csv on dataset, clip, track, start, end; rx must agree',
                        map='ground map of the start frame from its annotated person boxes (box depth run, clipped); '
                            'frozen chosen settings of the ground config with few none: frames without the row fit '
                            'have no map',
                        ours='movement.ground_velocity of the feet point of the start box and the camera-compensated '
                             'displacement rx, ry over the window: (x sideways, y away) m/s',
                        plain='1.8 (rx, -gain ry) / (height seconds): the vector whose length is V0, up the image '
                              'counted as away',
                        truth='bbox_pitch_raw bottom middle at start and end; velocity in the view axes of the start '
                              'frame (view_axes of the truth homography); side turned so that it points to the image '
                              'right, by the sign of the side term of u ~ side + away over the frame',
                        speed='length of the velocity against the true speed of samples.csv (bbox_pitch, as V0 and '
                              'V1); common = rows every speed variant has',
                        direction='angle between estimate and true velocity, players with a true raw speed of at '
                                  'least min_speed_ms; random: uniform direction, seeded per dataset',
                        components='estimate minus truth per view axis; bias = mean',
                        next='true position at the window end plus velocity times the horizon against the true '
                             'position one horizon after the window end; stays = window end; true_window = the true '
                             'velocity of the window; band of the true raw speed of the window'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        rows = [dict(samples[r['index']], **r) for c in results for r in c['rows']]
        columns = list(dict.fromkeys(k for k in rows[0] if k != 'index'))
        write_csv(target / 'samples.csv', tidy([{k: r[k] for k in columns} for r in rows]), columns)
        summary = []
        for n in names:
            part = [r for r in rows if r['dataset'] == n]
            rng = np.random.default_rng([settings['seed'], list(config['datasets']).index(n)])
            summary.append(count_row(n, part, results))
            summary += speed_rows(n, part) + direction_rows(n, part, settings, rng) + component_rows(n, part)
            summary += sign_rows(n, part, settings) + next_rows(n, part, horizon, limits, band_names)
        name = settings['targets_on']
        full = args.limit is None and name in names and totals[name]['run'] == totals[name]['clip_dirs']
        result = judged(summary, config, full)
        manifest['targets'] = dict(result, judged_on=name if full else None,
                                   note=f'on {name} only, without --limit and with every clip; else not_measured')
        summary += [dict(kind='target', dataset=name, target=k, status=v['status'],
                         values=json.dumps(tidy(v['values']))) for k, v in result.items()]
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        manifest.update(files={f: sha256(target / f) for f in ('samples.csv', 'summary.csv')},
                        counts=[r for r in summary if r['kind'] == 'counts'],
                        clips=[{k: c[k] for k in c if k != 'rows'} for c in results])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    for k, v in manifest.get('targets', {}).items():
        if isinstance(v, dict):
            print(f'Target {k}: {v["status"]}', json.dumps(tidy(v['values'])))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
