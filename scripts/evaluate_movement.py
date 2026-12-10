"""Speed bands of the optical flow speed, and the next second on GSR pitch positions; CPU only.

--part bands reads the speeds.csv of a report run of scripts/evaluate_depth_speed.py; nothing is tuned there.
--part next reads the GSR labels: --tune tries the lookbacks on tuning data, a report run reads the frozen chosen block
of the config and judges the target.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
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
from scripts.evaluate_flow import percentile, share, tidy
from scripts.evaluate_team_split import source_record
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.analytics import to_frames
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import status
from sports_analyzer.flow import rmse
from sports_analyzer.movement import TEAMS, band, band_agreement, closest_approach, degrade, predict

CODE = ('scripts/evaluate_movement.py', 'sports_analyzer/movement.py', 'sports_analyzer/gsr.py')
ROLES = ('player', 'goalkeeper')
PARTS = ('bands', 'next')
CREDIT = dict(labels='SoccerNet Game State Reconstruction (GSR)')


def read_speeds(path, columns, variants, names):
    """{dataset: (N, 1 + variants) true speed and variant speeds} of the common rows, columns read by position."""
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        wrong = {k: header[i] for k, i in columns.items() if header[i] != k}
        if wrong:
            raise ValueError(f'speeds.csv columns {wrong} do not carry the configured names')
        rows = [r for r in reader if r[0] in names and r[columns['common']] == '1']
    keys = ['true', *variants]
    return {n: np.array([[float(r[columns[k]]) for k in keys] for r in rows if r[0] == n]).reshape(-1, len(keys))
            for n in names}


def band_rows(values, variants, limits, names):
    """Band agreement rows and table rows of every variant against the true speed of one dataset."""
    rows, tables, truth = [], [], band(values[:, 0], limits)
    counts = np.bincount(truth[truth >= 0], minlength=len(names))
    for i, v in enumerate(variants, 1):
        found, table = band_agreement(values[:, 0], values[:, i], limits)
        row = dict(found, variant=v, majority_band=names[int(counts.argmax())],
                   majority=share(int(counts.max()), int(counts.sum())), rmse=rmse(values[:, i], values[:, 0]))
        for k, name in enumerate(names):
            row.update({f'{name}_n': int(table[k].sum()), f'{name}_hit': share(int(table[k, k]), int(table[k].sum())),
                        f'{name}_estimated': int(table[:, k].sum())})
        rows.append(row)
        tables += [dict(variant=v, true=name, **dict(zip(names, map(int, table[k])))) for k, name in enumerate(names)]
    return rows, tables


def clip_positions(clip_dir):
    """Frame rate, (frames + 1, tracks, 2) bbox_pitch_raw bottom middle (NaN where missing), roles, teams, duplicates.

    Players and goalkeepers only; a track twice in one frame is left out there; role and team are the most frequent.
    """
    data = json.loads((Path(clip_dir) / gsr.LABELS).read_text(encoding='utf-8'))
    frames = {str(i['image_id']): int(Path(i['file_name']).stem) for i in data['images']}
    seen = defaultdict(list)
    for a in data['annotations']:
        attributes, raw = a.get('attributes') or {}, a.get('bbox_pitch_raw') or {}
        x, y = raw.get('x_bottom_middle'), raw.get('y_bottom_middle')
        if a.get('supercategory') == 'object' and attributes.get('role') in ROLES and a.get('track_id') is not None \
                and gsr.number(x) and gsr.number(y):
            seen[a['track_id']].append((frames[str(a['image_id'])], x, y, attributes['role'], attributes.get('team')))
    tracks = sorted(seen)
    positions = np.full((max(frames.values()) + 1, len(tracks), 2), np.nan)
    roles, teams, duplicates = [], [], 0
    for j, track in enumerate(tracks):
        counts = Counter(f for f, *_ in seen[track])
        for f, x, y, *_ in seen[track]:
            if counts[f] == 1:
                positions[f, j] = x, y
        duplicates += sum(c for c in counts.values() if c > 1)
        roles.append(Counter(s[3] for s in seen[track]).most_common(1)[0][0])
        teams.append(Counter(s[4] for s in seen[track]).most_common(1)[0][0])
    return data['info']['frame_rate'], positions, roles, teams, duplicates


def evaluate_clip(job):
    """Samples (a track at an origin with every lookback, the band second and the horizon) and opponent pairs."""
    dataset, clip, clip_dir, settings, horizon, radius = job
    rate, positions, roles, teams, duplicates = clip_positions(clip_dir)
    if rate != settings['frame_rate']:
        raise ValueError(f'{dataset} {clip}: frame rate {rate}, not {settings["frame_rate"]}')
    ahead, backs, second = to_frames(horizon, rate), [to_frames(s, rate) for s in settings['lookbacks_s']], rate
    last, teams = len(positions) - 1, np.array([t if t in TEAMS else '' for t in teams])
    out = defaultdict(list)
    for t0 in range(1 + max(*backs, second), last - ahead + 1, settings['step']):
        now, later, before = positions[t0], positions[t0 + ahead], positions[t0 - second]
        earlier = np.stack([positions[t0 - b] for b in backs], 1)
        ok = np.flatnonzero(np.isfinite(now).all(1) & np.isfinite(later).all(1) & np.isfinite(before).all(1)
                            & np.isfinite(earlier).all((1, 2)))
        base = sum(len(n) for n in out['now'])
        out['now'].append(now[ok])
        out['later'].append(later[ok])
        out['velocity'].append((now[ok, None] - earlier[ok]) / (np.array(backs, float)[None, :, None] / rate))
        out['speed_now'].append(np.linalg.norm(now[ok] - before[ok], axis=1) * rate / second)
        i, j = np.triu_indices(len(ok), 1)
        team_i, team_j = teams[ok[i]], teams[ok[j]]
        gap = np.linalg.norm(now[ok[j]] - now[ok[i]], axis=1)
        keep = (team_i != '') & (team_j != '') & (team_i != team_j) & (gap > radius) & (gap <= settings['near_m'])
        i, j = i[keep], j[keep]
        path = positions[t0 + 1:t0 + ahead + 1]
        with np.errstate(invalid='ignore'):
            closest = np.nanmin(np.linalg.norm(path[:, ok[j]] - path[:, ok[i]], axis=2), axis=0) if len(i) \
                else np.empty(0)
        out['pairs'].append(np.column_stack([i, j]).astype(int) + base)
        out['gap'].append(gap[keep])
        out['end'].append(np.linalg.norm(later[ok[j]] - later[ok[i]], axis=1) <= radius)
        out['within'].append(closest <= radius)
    shapes = dict(now=(0, 2), later=(0, 2), velocity=(0, len(backs), 2), speed_now=(0,), pairs=(0, 2), gap=(0,),
                  end=(0,), within=(0,))
    arrays = {k: np.concatenate([np.empty(s), *out[k]]) for k, s in shapes.items()}
    arrays['pairs'] = arrays['pairs'].astype(int)
    arrays['end'], arrays['within'] = arrays['end'].astype(bool), arrays['within'].astype(bool)
    return dict(dataset=dataset, clip=clip, tracks=positions.shape[1], frames=last, duplicates=duplicates,
                origins=len(out['now']), **arrays)


def join(results):
    """One set of arrays of several clips, pair indices shifted to the joined samples."""
    out, base = defaultdict(list), 0
    for r in results:
        for k in ('now', 'later', 'velocity', 'speed_now', 'gap', 'end', 'within'):
            out[k].append(r[k])
        out['pairs'].append(r['pairs'] + base)
        base += len(r['now'])
    return {k: np.concatenate(v) for k, v in out.items()}


def methods(data, lookbacks, chosen, settings, seed):
    """{name: (N, 2) velocity}: stays, keeps each lookback's velocity and, with a chosen lookback, degraded versions."""
    found = dict(stays=np.zeros_like(data['now']))
    found.update({f'keep_{s}': data['velocity'][:, k] for k, s in enumerate(lookbacks)})
    if chosen is not None:
        true = data['velocity'][:, lookbacks.index(chosen)]
        for k, angle in enumerate([0, *settings['angle_errors_deg']]):
            found[f'degraded_{angle}'] = degrade(true, np.random.default_rng([seed, k]), settings['speed_error_ms'],
                                                 angle)
    return found


def summary(errors):
    errors = np.asarray(errors, float)
    return dict(n=len(errors), median=percentile(errors, 50), p90=percentile(errors, 90))


def position_rows(name, data, velocities, horizon, limits, names, reference):
    """Median and 90th percentile of the position error after the horizon per method, overall and per speed band."""
    bands, rows = band(data['speed_now'], limits), []
    speed = np.linalg.norm(reference, axis=1)
    for method, v in velocities.items():
        error = np.linalg.norm(predict(data['now'], v, horizon) - data['later'], axis=1)
        line = dict(kind='position', dataset=name, method=method,
                    speed_rmse=rmse(np.linalg.norm(v, axis=1), speed) if method.startswith('degraded') else math.nan)
        rows.append(dict(line, band='all', **summary(error)))
        rows += [dict(line, band=b, **summary(error[bands == k])) for k, b in enumerate(names)]
    return rows


def pressure_rows(name, data, velocities, horizon, radius):
    """Precision and recall of "within the radius after the horizon" (end) and "at any time within it" (within)."""
    i, j = data['pairs'][:, 0], data['pairs'][:, 1]
    rows = []
    for method, v in velocities.items():
        a, b = predict(data['now'][i], v[i], horizon), predict(data['now'][j], v[j], horizon)
        guesses = dict(end=np.linalg.norm(b - a, axis=1) <= radius,
                       within=closest_approach(data['now'][i], v[i], data['now'][j], v[j], horizon)[0] <= radius)
        for kind, guess in guesses.items():
            truth = data[kind]
            hits = int((guess & truth).sum())
            rows.append(dict(kind='pressure', dataset=name, method=method, rule=kind, pairs=len(truth),
                             positives=int(truth.sum()), base_rate=share(int(truth.sum()), len(truth)),
                             flagged=int(guess.sum()), hits=hits, precision=share(hits, int(guess.sum())),
                             recall=share(hits, int(truth.sum()))))
    return rows


def check_mode(config, names, part, tune):
    """Refuses --tune outside part next or on a report dataset, and a next report run without the chosen block."""
    if part == 'bands':
        if tune:
            raise ValueError('--tune is for --part next only; the band limits are fixed')
        return None
    if tune:
        report = [n for n in names if config['datasets'][n]['use'] != 'tuning']
        if report:
            raise ValueError(f'--tune runs on tuning datasets only, not on {report}')
        return None
    chosen = (config.get('chosen') or {}).get('lookback_s')
    if chosen not in config['evaluation']['lookbacks_s']:
        raise ValueError(f'chosen: lookback_s must be one of {config["evaluation"]["lookbacks_s"]} after --tune')
    return chosen


def target(rows, name, chosen, complete):
    """Target A on one dataset: median error with the chosen lookback's velocity minus that of stays, below 0."""
    find = lambda method: next((r for r in rows if r['kind'] == 'position' and r['dataset'] == name
                                and r['method'] == method and r['band'] == 'all'), None)
    keep, stays = find(f'keep_{chosen}'), find('stays')
    gap = keep['median'] - stays['median'] if complete and keep and stays else None
    values = dict(median_keep=keep and keep['median'], median_stays=stays and stays['median'], gap=gap)
    return dict(status=status([(gap, 0.0, 'below')]), values=values)


def run_bands(config, names, target_dir, manifest):
    settings, spec = config['evaluation'], config['bands']
    path = ROOT / settings['speeds_run'] / 'speeds.csv'
    manifest['speeds_run'] = dict(run=settings['speeds_run'], speeds_sha256=sha256(path),
                                  manifest_sha256=sha256(ROOT / settings['speeds_run'] / 'manifest.json'))
    values = read_speeds(path, settings['columns'], settings['variants'], names)
    rows, tables = [], []
    for name in names:
        found, table = band_rows(values[name], settings['variants'], spec['limits_kmh'], spec['names'])
        rows += [dict(kind='bands', dataset=name, **r) for r in found]
        tables += [dict(dataset=name, **r) for r in table]
    write_csv(target_dir / 'summary.csv', tidy(rows), list(dict.fromkeys(k for r in rows for k in r)))
    write_csv(target_dir / 'confusion.csv', tidy(tables), list(tables[0]))
    for r in rows:
        print(r['dataset'], r['variant'], json.dumps(tidy({k: v for k, v in r.items() if k not in ('kind',)})))
    return ['summary.csv', 'confusion.csv'], dict(rows={n: len(values[n]) for n in names})


def run_next(config, names, chosen, tune, workers, target_dir, manifest):
    settings, spec, bands = config['evaluation'], config['next'], config['bands']
    horizon, radius, lookbacks = spec['horizon_s'], spec['pressure_radius_m'], list(settings['lookbacks_s'])
    jobs, totals = [], {}
    for name in names:
        dirs = gsr.clip_dirs(ROOT / config['datasets'][name]['path'])
        totals[name] = len(dirs)
        wanted = config['datasets'][name].get('clips')
        jobs += [(name, d.name, d, settings, horizon, radius) for d in dirs if wanted is None or d.name in wanted]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate_clip, jobs))
    rows = []
    for name in names:
        data = join([r for r in results if r['dataset'] == name])
        velocities = methods(data, lookbacks, chosen, settings, settings['seed'] + list(config['datasets']).index(name))
        reference = data['velocity'][:, lookbacks.index(chosen)] if chosen is not None else data['velocity'][:, -1]
        rows += position_rows(name, data, velocities, horizon, bands['limits_kmh'], bands['names'], reference)
        rows += pressure_rows(name, data, velocities, horizon, radius)
    if tune:
        for name in names:
            found = [r for r in rows if r['kind'] == 'position' and r['dataset'] == name and r['band'] == 'all'
                     and r['method'].startswith('keep_')]
            best = min(found, key=lambda r: r['median'])
            manifest.setdefault('lowest', {})[name] = dict(method=best['method'], median=best['median'], n=best['n'])
    else:
        name = settings['targets_on']
        complete = name in names and sum(r['dataset'] == name for r in results) == totals.get(name)
        result = dict(config['targets']['A'], **target(rows, name, chosen, complete))
        manifest['targets'] = dict(A=result, judged_on=name if complete else None,
                                   note=f'A on {name} only, with every clip in the run; else not_measured')
        rows.append(dict(kind='target', dataset=name, target='A', status=result['status'],
                         values=json.dumps(tidy(result['values']))))
    write_csv(target_dir / 'summary.csv', tidy(rows), list(dict.fromkeys(k for r in rows for k in r)))
    for r in rows:
        if r['kind'] == 'position' and r['band'] == 'all' or r['kind'] == 'pressure':
            keys = ('n', 'median', 'p90', 'speed_rmse') if r['kind'] == 'position' else \
                ('pairs', 'positives', 'base_rate', 'flagged', 'hits', 'precision', 'recall')
            print(r['kind'], r['dataset'], r['method'], r.get('rule', ''), json.dumps(tidy({k: r[k] for k in keys})))
    clips = [dict(dataset=r['dataset'], clip=r['clip'], tracks=r['tracks'], frames=r['frames'], origins=r['origins'],
                  samples=len(r['now']), pairs=len(r['pairs']), duplicates=r['duplicates']) for r in results]
    return ['summary.csv'], dict(clips_total=totals, clips=clips)


def main():
    parser = ArgumentParser()
    parser.add_argument('--part', choices=PARTS, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/movement.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names from the config; default all')
    parser.add_argument('--tune', action='store_true', help='lookbacks on tuning datasets; judges no target')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    names = args.datasets or [n for n in config['datasets'] if args.part == 'next'
                              or config['datasets'][n]['use'] == 'report']
    unknown = [n for n in names if n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the config has {list(config["datasets"])}')
    chosen = check_mode(config, names, args.part, args.tune)
    target_dir = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(part=args.part, settings=dict(bands=config['bands'], next=config['next'],
                                                  evaluation=config['evaluation'], chosen=config.get('chosen'),
                                                  tune=args.tune),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: dict(source_record(config['datasets'][n]),
                                                    use=config['datasets'][n]['use']) for n in names},
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        bands='band of a speed in m/s times 3.6 against the km/h limits; a speed on a limit is in the '
                              'upper band',
                        band_check='rows of speeds.csv with common = 1; true band against the band of V0 and V1; '
                                   'same, within one band, per true band hit rate; majority = share of the most '
                                   'frequent true band',
                        positions='players and goalkeepers, bbox_pitch_raw bottom middle (metres); a track twice in '
                                  'a frame is left out there',
                        samples='a track at an origin (every step frames) with a position at the origin, after the '
                                'horizon, one second before and at every lookback before',
                        velocity='position now minus the position one lookback before, over the lookback',
                        error='distance between the predicted position (now + velocity x horizon) and the true one',
                        speed_band='band of the true speed over the second before the origin',
                        pressure='opponent pairs (teams left and right) with a distance now over the radius and at '
                                 'most near_m; end: within the radius after the horizon; within: at any frame up to '
                                 'the horizon (truth) or at the closest approach of the straight paths (prediction); '
                                 'stays flags no pair',
                        degraded='velocity of the chosen lookback with a normal speed error (sd speed_error_ms, '
                                 'speed at least 0) and the direction turned by 0 or angle degrees, sign random; '
                                 'seeded per dataset and variant'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        if args.part == 'bands':
            files, extra = run_bands(config, names, target_dir, manifest)
        else:
            files, extra = run_next(config, names, chosen, args.tune, args.workers, target_dir, manifest)
        manifest.update(extra, files={n: sha256(target_dir / n) for n in files})
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    for name, best in manifest.get('lowest', {}).items():
        print(f'Lowest {name}: {best["method"]}, median {best["median"]:.4f} m on {best["n"]} samples')
    if 'targets' in manifest:
        print(f'Target A: {manifest["targets"]["A"]["status"]}', json.dumps(tidy(manifest['targets']['A']['values'])))
    print('Report:', shown(target_dir), flush=True)


if __name__ == '__main__':
    main()
