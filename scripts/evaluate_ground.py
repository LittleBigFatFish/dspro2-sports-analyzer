"""Local ground map of single GSR frames against the raw pitch positions: pair distances and nearest opponents; CPU.

Boxes (annotated people, every fifth frame) and model depths come from the runs of scripts/run_box_depth.py named in
the config. --tune tries every map variant and factor on tuning data; a report run reads the frozen chosen block.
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import write_csv
from scripts.evaluate_depth_speed import load_manifest, pitch_points
from scripts.evaluate_flow import clip_labels, share, tidy
from scripts.evaluate_team_split import source_record
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import alpha, status, touches_border, truth_depth
from sports_analyzer.ground import (AXES, RATIOS, ROW_AXES, fit_frame, nearest_opponents, oracle_factor, pair_index,
                                    pair_measures, place, row_line, settings_from, variant, view_axes)

CODE = ('scripts/evaluate_ground.py', 'sports_analyzer/ground.py', 'sports_analyzer/depth_speed.py',
        'sports_analyzer/gsr.py', 'scripts/evaluate_depth_speed.py', 'scripts/evaluate_flow.py')
ROW_VARIANTS = tuple(f'{r}_{a}' for r in RATIOS for a in AXES)
FEW_AXES = tuple(a for a in AXES if a not in ROW_AXES)
GROUPS = ('all', 'sideways', 'away', 'near', 'mid', 'far')


def few_name(mode, axis, value=None):
    return f'few_{mode}{value:g}_{axis}' if value is not None else f'few_{mode}_{axis}'


def tune_variants(alphas):
    """Variant name, settings with factor 1, alpha for every row variant and every few-box variant."""
    out = [(n, variant(n), None) for n in ROW_VARIANTS]
    out += [(few_name('own', a), variant(few_name('own', a)), None) for a in FEW_AXES]
    return out + [(few_name('depth', a, v), variant(few_name('depth', a)), v) for v in alphas for a in FEW_AXES]


def report_variants(chosen):
    """The variants of the factors block with factor 1 and the chosen alpha for the few depth ones."""
    return [(n, variant(n), chosen['alpha']) for n in chosen['factors']]


def evaluate_clip(job):
    """Per frame: counts, the people with a pitch position, their true and side / away positions, and per variant
    their map positions x and y1 (factor 1); row variants on frames with the row fit, few variants on the others."""
    dataset, clip, npz, clip_dir, column, variants, mapping, truth = job
    with np.load(npz) as data:
        boxes, frame_rows, shape = data['boxes'].astype(float), data['frames'], tuple(data['shape'].tolist())
    _, points = pitch_points(clip_dir)
    teams = {f: {t: v[1] for t, v in tracks.items()} for f, tracks in clip_labels(clip_dir)[1].items()}
    frames = []
    for frame in frame_rows[:, 0].astype(int).tolist():
        rows = boxes[boxes[:, 0] == frame]
        xyxy, depth, known = rows[:, 3:7], rows[:, column], points.get(frame, {})
        tracks = rows[:, 1].astype(int).tolist()
        people = [i for i, t in enumerate(tracks) if t in known]
        fitted = row_line(xyxy, shape, mapping['min_boxes'], mapping['border_px'])
        off = ~touches_border(xyxy, shape, mapping['border_px'])
        info = dict(dataset=dataset, clip=clip, frame=frame, boxes=len(rows), off_border=int(off.sum()),
                    people=len(people), row_fit=int(fitted is not None),
                    slope=fitted[0] if fitted else math.nan, horizon=-fitted[1] / fitted[0] if fitted else math.nan,
                    alpha=alpha(xyxy, depth, off, mapping['min_boxes']), truth='', view=0)
        record = dict(info=info, tracks=[tracks[i] for i in people], variants={},
                      teams=[teams.get(frame, {}).get(tracks[i]) for i in people],
                      true=np.array([known[tracks[i]][:2] for i in people], float).reshape(-1, 2))
        if known:
            values = list(known.values())
            true_depth, reason, _ = truth_depth([v[:2] for v in values], [v[2:] for v in values], truth['ransac_px'],
                                                truth['min_points'], truth['max_residual_px'])
            info['truth'] = reason
            axes = view_axes([v[:2] for v in values], true_depth) if true_depth is not None else None
            if axes is not None:
                info['view'] = 1
                record['side'], record['away'] = record['true'] @ axes[0], record['true'] @ axes[1]
        if len(people) >= 2:
            for name, choice, value in variants:
                if (name.startswith('few_')) == (fitted is not None):
                    continue
                fit = fit_frame(xyxy, shape, dict(mapping, **dict(choice, alpha=value)), depth)
                if fit is not None:
                    record['variants'][name] = place(fit)[people]
        frames.append(record)
    return frames


def parts(frames, name):
    """Pair arrays of one variant over frames: dx, dy1, true distance, sideways (1, 0, -1 without view), oracle f."""
    out = defaultdict(list)
    for f in frames:
        pos = f['variants'].get(name)
        if pos is None:
            continue
        i, j = pair_index(len(pos))
        out['dx'].append(pos[j, 0] - pos[i, 0])
        out['dy'].append(pos[j, 1] - pos[i, 1])
        out['true'].append(np.linalg.norm(f['true'][j] - f['true'][i], axis=1))
        if 'away' in f:
            side, away = np.abs(f['side'][j] - f['side'][i]), np.abs(f['away'][j] - f['away'][i])
            out['sideways'].append((side >= away).astype(int))
            out['oracle'].append(np.full(len(i), oracle_factor(pos[:, 1], f['away'])))
        else:
            out['sideways'].append(np.full(len(i), -1))
            out['oracle'].append(np.full(len(i), math.nan))
    keys = ('dx', 'dy', 'true', 'sideways', 'oracle')
    return {k: np.concatenate(out[k]) if out[k] else np.empty(0) for k in keys}


def masks(p, bands):
    true = p['true']
    return dict(all=np.ones(len(true), bool), sideways=p['sideways'] == 1, away=p['sideways'] == 0,
                near=true < bands[0], mid=(true >= bands[0]) & (true <= bands[1]), far=true > bands[1])


def scored(p, factor, settings, groups=GROUPS):
    """Pair measures per group with one factor, or with the per-frame oracle factor when factor is None."""
    scale = p['oracle'] if factor is None else factor
    estimate = np.hypot(p['dx'], scale * p['dy'])
    found = masks(p, settings['bands'])
    use = np.isfinite(estimate)
    out = {}
    for g in groups:
        measures = pair_measures(estimate[use & found[g]], p['true'][use & found[g]], settings['within'])
        out.update({f'{g}_{k}' if g != 'all' else f'pair_{k}': v for k, v in measures.items()})
    return out


def nearest(frames, name, factor):
    """Agreement of the nearest opponent on the map and on the pitch, and the error of its distance."""
    agree, error, rel = [], [], []
    for f in frames:
        pos = f['variants'].get(name)
        if pos is None:
            continue
        scale = oracle_factor(pos[:, 1], f['away']) if factor is None and 'away' in f else factor
        if scale is None or not math.isfinite(scale):
            continue
        teams = np.array(f['teams'], object)
        mine, mine_d = nearest_opponents(np.column_stack([pos[:, 0], scale * pos[:, 1]]), teams)
        true, true_d = nearest_opponents(f['true'], teams)
        use = (mine >= 0) & (true >= 0)
        agree += (mine[use] == true[use]).tolist()
        error += np.abs(mine_d[use] - true_d[use]).tolist()
        rel += (np.abs(mine_d[use] - true_d[use]) / np.maximum(true_d[use], 1e-9)).tolist()
    median = lambda v: float(np.median(v)) if v else math.nan
    return dict(nearest_agree=float(np.mean(agree)) if agree else math.nan, nearest_abs=median(error),
                nearest_rel=median(rel), players=len(agree))


def common_frames(frames, names):
    return [f for f in frames if all(n in f['variants'] for n in names)]


def grid(spec):
    return np.geomspace(*spec[:2], int(spec[2])).tolist()


def axis_of(name):
    return name.rsplit('_', 1)[1]


def tuning_rows(frames, names, settings):
    """Pair measures (all pairs) per variant and grid factor on the frames every variant of the set has."""
    rows, best = [], {}
    for group, members in names.items():
        part = common_frames(frames, members)
        for name in members:
            p = parts(part, name)
            for factor in grid(settings['grids'][axis_of(name)]):
                rows.append(dict(kind='grid', set=group, variant=name, factor=factor, frames=len(part),
                                 **scored(p, factor, settings, ('all',))))
                if name not in best or rows[-1]['pair_rel'] < best[name]['pair_rel']:
                    best[name] = rows[-1]
    return rows, best


def variant_rows(frames, name, factor, settings, label):
    """Full measures of one variant at one factor (None: per-frame oracle) on the given frames."""
    p = parts(frames, name)
    return dict(kind='variant', set=label, variant=name if factor is not None else f'{name}_oracle', factor=factor,
                frames=sum(name in f['variants'] for f in frames), **scored(p, factor, settings),
                **nearest(frames, name, factor))


def served(frames, chosen):
    """Frames the chosen settings serve, with the chosen variant renamed to 'chosen'."""
    out = []
    for f in frames:
        name = chosen['main'] if f['info']['row_fit'] else chosen.get('few')
        if name and name in f['variants']:
            out.append(dict(f, variants=dict(chosen=f['variants'][name], factor=chosen['factors'][name])))
    return out


def chosen_rows(frames, settings, label):
    """Measures of the chosen map on its frames, each frame with its own variant factor."""
    scaled = [dict(f, variants=dict(chosen=np.column_stack([f['variants']['chosen'][:, 0],
                                                          f['variants']['factor'] * f['variants']['chosen'][:, 1]])))
              for f in frames]
    return dict(kind='variant', set=label, variant='chosen', factor=1.0, frames=len(scaled),
                **scored(parts(scaled, 'chosen'), 1.0, settings), **nearest(scaled, 'chosen', 1.0))


def check_mode(config, names, tune):
    """Refuses --tune on a dataset that is not tuning data, and a report run without the chosen block."""
    if tune:
        report = [n for n in names if config['datasets'][n]['use'] != 'tuning']
        if report:
            raise ValueError(f'--tune runs on tuning datasets only, not on {report}')
        return None
    settings_from(config)
    chosen = config['chosen']
    if chosen.get('alpha') is None or any(not v > 0 for v in chosen['factors'].values()):
        raise ValueError('chosen: alpha must be set and every factor positive')
    return chosen


def frame_counts(frames, name):
    part = [f['info'] for f in frames if f['info']['dataset'] == name]
    truth = Counter(f['truth'] for f in part)
    return dict(kind='frames', dataset=name, frames=len(part), with_pairs=sum(f['people'] >= 2 for f in part),
                row_fit=sum(f['row_fit'] for f in part), few=sum(not f['row_fit'] and f['people'] >= 2 for f in part),
                view=sum(f['view'] for f in part), people=sum(f['people'] for f in part),
                boxes=sum(f['boxes'] for f in part), **{f'truth_{k or "none"}': v for k, v in sorted(truth.items())},
                alpha_median=float(np.nanmedian([f['alpha'] for f in part])) if part else math.nan)


def judged(summary, name, config):
    """Target status on dataset `name` from its chosen row; None values where not measured."""
    row = next((r for r in summary if r.get('dataset') == name and r.get('variant') == 'chosen'), None)
    values = dict(pair_rel=row and row['pair_rel'], nearest_agree=row and row['nearest_agree'])
    goals = config['targets']
    return dict(pairs=dict(measure=goals['pairs']['measure'], target=goals['pairs']['target'],
                           status=status([(values['pair_rel'], goals['pairs']['max_rel'], 'max')]),
                           value=values['pair_rel']),
                nearest=dict(measure=goals['nearest']['measure'], target=goals['nearest']['target'],
                             status=status([(values['nearest_agree'], goals['nearest']['min_agreement'], 'min')]),
                             value=values['nearest_agree']))


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/ground.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names; default the tuning ones with --tune, else report')
    parser.add_argument('--tune', action='store_true', help='every variant and factor on tuning datasets; no target')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings, mapping, truth = config['evaluation'], config['map'], config['truth']
    names = args.datasets or [n for n, s in config['datasets'].items() if (s['use'] == 'tuning') == args.tune]
    unknown = [n for n in names if n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(config["datasets"])}')
    chosen = check_mode(config, names, args.tune)
    runs, clips = {}, []
    for n in names:
        folder = ROOT / config['datasets'][n]['depth_run']
        run = runs.setdefault(folder, load_manifest(folder, 'box depth'))
        if n not in run['sources']:
            raise ValueError(f'{shown(folder)} has no dataset {n}')
        regions = list(run['settings']['regions'])
        column = 7 + regions.index(settings['region'])
        clips += [(n, c['clip'], folder / c['file'], column) for c in run['clips'] if c['dataset'] == n]
    totals = {n: len(gsr.clip_dirs(ROOT / config['datasets'][n]['path'])) for n in names}
    variants = tune_variants(settings['alpha_grid']) if args.tune else report_variants(chosen)
    target = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(settings=dict(map=mapping, truth=truth, evaluation=settings, chosen=chosen, tune=args.tune,
                                  variants=[n for n, _, _ in variants]),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    sources={n: dict(source_record(config['datasets'][n]), title=config['datasets'][n]['title'],
                                     use=config['datasets'][n]['use']) for n in names},
                    depth_runs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json'), model=r['model'])
                                for f, r in runs.items()},
                    clips_total=totals, arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        people='annotated players, goalkeepers and referees of the box depth run (clipped boxes, '
                               'every fifth frame) with a bbox_pitch_raw bottom middle; truth = that point',
                        map='sports_analyzer/ground.py: x = (u - width / 2) 1.8 / h, y = factor * base / h at the feet '
                            'point; h from the row fit (row), the depth fit (depth), own box heights or the depth '
                            'model with a fixed alpha (few); base per axis as in ground.axis_base',
                        row_fit='at least min_boxes boxes off the border and a positive slope; few-box frames are '
                                'the frames with two or more people without it',
                        view='camera view direction on the pitch = gradient of the true depth (homography as in '
                             'evaluate_depth_speed, needs min_points); sideways pair: |side part| >= |away part|',
                        oracle='per frame the least squares factor of true away position on y1 (factor 1)',
                        pairs='all pairs of people of a frame; relative error = |map - true| / true distance',
                        nearest='players with a team and an opponent with a position, on map and pitch; agree when '
                                'the nearest opponent is the same person; error = |map - true| nearest distance',
                        common='variant comparisons use the frames every variant of the set has'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        jobs = [(n, c, str(path), ROOT / config['datasets'][n]['path'] / c, column, variants, mapping, truth)
                for n, c, path, column in clips]
        with ProcessPoolExecutor(args.workers) as pool:
            frames = [f for result in pool.map(evaluate_clip, jobs) for f in result]
        summary = [frame_counts(frames, n) for n in names]
        files = ['frames.csv', 'summary.csv']
        write_csv(target / 'frames.csv', tidy([f['info'] for f in frames]), list(frames[0]['info']))
        sets, tuning = {}, []
        for n in names:
            part = [f for f in frames if f['info']['dataset'] == n]
            if args.tune:
                few = [v for v, _, _ in variants if v.startswith('few_')]
                rows, best = tuning_rows(part, dict(row=list(ROW_VARIANTS), few=few), settings)
                tuning += [dict(r, dataset=n) for r in rows]
                factors = {v: r['factor'] for v, r in best.items()}
            else:
                factors = chosen['factors']
            row_names = [v for v in factors if not v.startswith('few_')]
            few_names = [v for v in factors if v.startswith('few_')]
            row_part, few_part = common_frames(part, row_names), common_frames(part, few_names)
            lines = [variant_rows(row_part, v, factors[v], settings, 'row') for v in row_names]
            lines += [variant_rows(row_part, v, None, settings, 'row') for v in ('row_distance', 'depth_distance')]
            lines += [variant_rows(few_part, v, factors[v], settings, 'few') for v in few_names]
            if chosen:
                both = served(part, chosen)
                lines.append(chosen_rows(both, settings, 'served'))
                lines.append(chosen_rows([f for f in both if f['info']['row_fit']], settings, 'served_row'))
                lines.append(chosen_rows([f for f in both if not f['info']['row_fit']], settings, 'served_few'))
            summary += [dict(r, dataset=n) for r in lines]
            sets[n] = dict(row_frames=len(row_part), few_frames=len(few_part), factors=factors)
        if args.tune:
            write_csv(target / 'tuning.csv', tidy(tuning), list(dict.fromkeys(k for r in tuning for k in r)))
            files.append('tuning.csv')
            manifest['lowest'] = {n: s['factors'] for n, s in sets.items()}
        else:
            name = settings['targets_on']
            full = name in names and sum(c[0] == name for c in clips) == totals.get(name)
            result = judged(summary if full else [], name, config)
            manifest['targets'] = dict(result, judged_on=name if full else None,
                                       note=f'on {name} only, with every clip in the depth run; else not_measured')
            summary += [dict(kind='target', dataset=name, target=k, status=v['status'], measure=v['measure'],
                             wanted=v['target'], value=v['value']) for k, v in result.items()]
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            keys = [k for k in r if k not in ('kind', 'dataset', 'set', 'variant', 'measure', 'wanted')]
            print(r['kind'], r['dataset'], r.get('set', ''), r.get('variant', ''),
                  json.dumps(tidy({k: r[k] for k in keys})), flush=True)
        manifest.update(sets=sets, files={n: sha256(target / n) for n in files},
                        counts=[r for r in summary if r['kind'] == 'frames'],
                        clips=[dict(dataset=n, clip=c) for n, c, _, _ in clips])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    for name, result in manifest.get('targets', {}).items():
        if isinstance(result, dict) and 'status' in result:
            print(f'Target {name}: {result["status"]}', json.dumps(tidy(result['value'])))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
