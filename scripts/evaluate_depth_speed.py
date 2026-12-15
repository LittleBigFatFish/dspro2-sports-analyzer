"""Depth per box against GSR pitch positions, box heights and feet rows, and speed variants with depth; CPU only.

Reads a run of scripts/run_box_depth.py and, with --eval, the samples.csv of a run of scripts/evaluate_flow.py on the
same GSR clips. --tune tries the k grid on tuning data; a report run reads the frozen chosen block of the config.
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
from scripts.evaluate_flow import share, tidy
from scripts.run_flow import CREDIT as FLOW_CREDIT, environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import (REFERENCES, agreement, change, flow_speed, frame_measures, logs, quantiles,
                                         radial_speed, speed_measures, status, steadiness, truth_depth)
from sports_analyzer.flow import rmse

CODE = ('scripts/evaluate_depth_speed.py', 'sports_analyzer/depth_speed.py', 'sports_analyzer/flow.py',
        'sports_analyzer/gsr.py', 'scripts/run_box_depth.py', 'scripts/evaluate_flow.py')
ROLES = ('player', 'goalkeeper', 'referee')
VARIANTS = ('V0', 'V1', 'V2', 'V3', 'V4', 'V5')
# Tuned variants and the quantity whose change they use; the model one is the chosen region.
TUNED = dict(V3=None, V4='geo', V5='true')
MEASURES = ('order_true', 'order_row', 'true_row', 'spread_depth', 'spread_row', 'spread_true', 'alpha')
INTEGERS = ('track', 'start', 'end', 'standing', 'estimated')
NUMBERS = ('true', 'true_dx', 'comp', 'rx', 'ry', 'height')
TARGET_KEYS = dict(A=('order_true_median',), B=('spread_depth_median', 'spread_row_median', 'spread_gap'),
                   C=('standing_model_relative',),
                   D=('rmse_best', 'rmse_V0', 'rmse_V1', 'rmse_V4', 'rmse_ratio_v0', 'rmse_gap_v1', 'rmse_gap_v4'),
                   E=(*(f'towards_rmse_{v}' for v in VARIANTS), 'towards_n'))
SAMPLE_COLUMNS = ['dataset', 'clip', 'track', 'role', 'team', 'start', 'end', 'true', 'true_dx', 'standing',
                  'estimated', 'comp', 'rx', 'ry', 'height', 'seconds', 'depth_frames']


def pitch_points(clip_dir):
    """Frame rate and per frame {track: (X, Y, u, v)}: bbox_pitch_raw bottom middle and the image feet point."""
    data = json.loads((Path(clip_dir) / gsr.LABELS).read_text(encoding='utf-8'))
    frames = {str(i['image_id']): int(Path(i['file_name']).stem) for i in data['images']}
    points = defaultdict(dict)
    for a in data['annotations']:
        if a.get('supercategory') != 'object' or (a.get('attributes') or {}).get('role') not in ROLES:
            continue
        box, raw = a.get('bbox_image') or {}, a.get('bbox_pitch_raw') or {}
        values = [raw.get('x_bottom_middle'), raw.get('y_bottom_middle'), *(box.get(k) for k in 'xywh')]
        if all(map(gsr.number, values)):
            px, py, x, y, w, h = values
            points[frames[str(a['image_id'])]][a['track_id']] = (px, py, x + w / 2, y + h)
    return data['info']['frame_rate'], points


def frame_levels(tracks, depths, row, fits, true, regions):
    """Per quantity {track: value}: L (log depth per region, minus log row-fit height, log true depth) and heights."""
    keyed = lambda values: dict(zip(tracks, np.asarray(values, float).tolist()))
    level = {r: keyed(logs(depths[:, i])) for i, r in enumerate(regions)}
    level.update(geo=keyed(-logs(row)), true=keyed(logs(true) if true is not None else np.full(len(tracks), math.nan)))
    height = dict(row=keyed(row), **{r: keyed(f) for r, f in zip(regions, fits)})
    return level, height


def add_changes(samples, levels, regions, minimum):
    """Changes of every quantity for both references and the mean fitted heights at both ends, on each sample."""
    windows = defaultdict(list)
    for s in samples:
        windows[s['start'], s['end']].append(s)
    for (start, end), group in windows.items():
        found = start in levels and end in levels
        changes, mean = {}, {}
        if found:
            (a, ha), (b, hb) = levels[start], levels[end]
            changes = {(k, ref): change(a[k], b[k], ref, minimum) for k in a for ref in REFERENCES}
            mean = {k: (ha[k], hb[k]) for k in ha}
        for s in group:
            track = s['track']
            s['depth_frames'] = int(found)
            for key in [*regions, 'geo', 'true']:
                for ref in REFERENCES:
                    s[f'change_{key}_{ref}'] = changes.get((key, ref), {}).get(track, math.nan)
            for key in ['row', *regions]:
                pair = mean.get(key, ({}, {}))
                s[f'h_{key}'] = (pair[0].get(track, math.nan) + pair[1].get(track, math.nan)) / 2


def evaluate_clip(job):
    """Frame rows of one clip (or still set) and its samples with depth changes and fitted heights."""
    dataset, clip, form, npz, clip_dir, samples, regions, settings = job
    with np.load(npz) as data:
        boxes, frame_rows, shape = data['boxes'].astype(float), data['frames'], data['shape']
    rate, points = pitch_points(clip_dir) if form == 'gsr' else (None, {})
    frames, levels = [], {}
    for i, frame in enumerate(frame_rows[:, 0].astype(int).tolist()):
        rows = boxes[boxes[:, 0] == frame]
        tracks, true = rows[:, 1].astype(int).tolist(), None
        info = dict(dataset=dataset, clip=clip, frame=frame)
        if form == 'gsr':
            known = points.get(frame, {})
            depth, reason, residual = truth_depth([v[:2] for v in known.values()], [v[2:] for v in known.values()],
                                                  settings['ransac_px'], settings['min_points'],
                                                  settings['max_residual_px'])
            info.update(truth=reason, residual_px=residual, points=len(known))
            if depth is not None:
                found = dict(zip(known, depth.tolist()))
                true = np.array([found.get(t, math.nan) for t in tracks])
        measures, row, fits = frame_measures(rows[:, 3:7], rows[:, 7:], shape[i] if form == 'stills' else shape, true,
                                             settings['min_boxes'], settings['border_px'])
        frames += [dict(info, region=r, **m) for r, m in zip(regions, measures)]
        levels[frame] = frame_levels(tracks, rows[:, 7:], row, fits, true, regions)
    for s in samples:
        s['seconds'] = (s['end'] - s['start']) / rate
    add_changes(samples, levels, regions, settings['min_others'])
    return dict(dataset=dataset, clip=clip, frames=frames, samples=samples)


def chosen_block(config):
    """The frozen chosen block; refuses a missing or null value."""
    block = config.get('chosen') or {}
    picks = {v: block.get(v) or {} for v in TUNED}
    values = [block.get('region'), block.get('best_depth_variant'), *(p.get(k) for p in picks.values()
                                                                       for k in ('k', 'reference'))]
    if any(v is None for v in values):
        raise ValueError('chosen: region, V3, V4, V5 (k, reference) and best_depth_variant must be set after --tune')
    if block['region'] not in config['regions'] or block['best_depth_variant'] not in ('V2', 'V3'):
        raise ValueError(f'chosen: region must be one of {list(config["regions"])}, best_depth_variant V2 or V3')
    if any(p['reference'] not in REFERENCES or not p['k'] > 0 for p in picks.values()):
        raise ValueError(f'chosen: reference must be one of {REFERENCES} and k positive')
    return block


def check_mode(config, names, tune):
    """Refuses --tune on a dataset that is not tuning data, and a report run without the chosen block."""
    if tune:
        report = [n for n in names if config['datasets'][n]['use'] != 'tuning']
        if report:
            raise ValueError(f'--tune runs on tuning datasets only, not on {report}')
        return None
    return chosen_block(config)


def read_samples(folder, names):
    """Rows of samples.csv of the given datasets with counts as int and numbers as float (NaN when empty)."""
    with (folder / 'samples.csv').open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['dataset'] in names]
    for r in rows:
        r.update({k: int(r[k]) for k in INTEGERS}, **{k: float(r[k]) if r[k] != '' else math.nan for k in NUMBERS})
    return rows


def column(samples, key):
    return np.array([s[key] for s in samples], float)


def check_flow(samples, v0, tolerance=1e-4):
    """Stops when V0 differs from the stored comp of a sample with an estimate."""
    for s, value in zip(samples, v0):
        if s['estimated'] == 1 and not abs(value - s['comp']) <= tolerance:
            raise ValueError(f'{s["dataset"]} {s["clip"]} track {s["track"]} start {s["start"]}: V0 {value} '
                             f'against the stored comp {s["comp"]}')


def base_speeds(samples, region, settings):
    """V0, V1 and V2 per sample; NaN without an estimate or a fitted height."""
    rx, ry, seconds = column(samples, 'rx'), column(samples, 'ry'), column(samples, 'seconds')
    ph, gain = settings['player_height_m'], settings['vertical_gain']
    out = {v: flow_speed(rx, ry, column(samples, key), seconds, ph, gain)
           for v, key in (('V0', 'height'), ('V1', 'h_row'), ('V2', f'h_{region}'))}
    estimated = column(samples, 'estimated') == 1
    return {v: np.where(estimated, values, math.nan) for v, values in out.items()}


def tuned_speed(samples, key, reference, k, settings):
    """V3, V4 or V5 per sample from the change of quantity `key`; NaN without an estimate."""
    values = radial_speed(column(samples, 'rx'), column(samples, f'change_{key}_{reference}'), k,
                          column(samples, 'height'), column(samples, 'seconds'), settings['player_height_m'])
    return np.where(column(samples, 'estimated') == 1, values, math.nan)


def all_speeds(samples, chosen, settings):
    """V0 to V5 per sample with the chosen region, references and k."""
    out = base_speeds(samples, chosen['region'], settings)
    for v, key in TUNED.items():
        out[v] = tuned_speed(samples, key or chosen['region'], chosen[v]['reference'], chosen[v]['k'], settings)
    return out


def tuning_rows(samples, names, regions, settings):
    """RMSE per region, variant, reference and k on the samples with every variant for both references."""
    rows = []
    for name in names:
        part = [s for s in samples if s['dataset'] == name]
        true = column(part, 'true')
        for region in regions:
            base = base_speeds(part, region, settings)
            keys = [f'change_{k}_{ref}' for k in (region, 'geo', 'true') for ref in REFERENCES]
            common = np.all([np.isfinite(base[v]) for v in base] + [np.isfinite(column(part, k)) for k in keys], 0)
            line = dict(kind='speed', dataset=name, region=region, n=int(common.sum()), samples=len(part))
            rows += [dict(line, variant=v, reference='', k='', rmse=rmse(base[v][common], true[common])) for v in base]
            for v, key in TUNED.items():
                for ref in REFERENCES:
                    for k in settings['k_grid']:
                        values = tuned_speed(part, key or region, ref, k, settings)
                        rows.append(dict(line, variant=v, reference=ref, k=k, rmse=rmse(values[common], true[common])))
    return rows


def frame_summary(frames, name, region, threshold):
    """Truth counts and quantiles of the frame measures of one dataset and region."""
    part = [f for f in frames if f['dataset'] == name and f['region'] == region]
    reasons = Counter(f.get('truth') for f in part if 'truth' in f)
    row = dict(kind='frames', dataset=name, region=region, frames=len(part), boxes=sum(f['boxes'] for f in part),
               depth_boxes=sum(f['depth_boxes'] for f in part), frames_truth=reasons.pop('ok', 0),
               **{f'no_truth_{k}': v for k, v in sorted(reasons.items())})
    row['depth_share'] = share(row['depth_boxes'], row['boxes'])
    for m in MEASURES:
        row.update({f'{m}_{k}': v for k, v in quantiles([f[m] for f in part]).items()})
    order = [f['order_true'] for f in part if math.isfinite(f['order_true'])]
    row['order_true_share'] = share(sum(v >= threshold for v in order), len(order))
    return row


def steadiness_row(samples, name, region):
    """Measure C: standing samples per quantity and reference, and model against true change on all samples."""
    part = [s for s in samples if s['dataset'] == name]
    standing = [s for s in part if s['standing'] == 1]
    row = dict(kind='steadiness', dataset=name, region=region, samples=len(part), standing=len(standing))
    for ref in REFERENCES:
        for key, label in ((region, 'model'), ('geo', 'geo'), ('true', 'true')):
            value, n = steadiness([s[f'change_{key}_{ref}'] for s in standing])
            row.update({f'standing_{label}_{ref}': value, f'standing_{label}_{ref}_n': n})
        found = agreement([s[f'change_{region}_{ref}'] for s in part], [s[f'change_true_{ref}'] for s in part])
        row.update({f'model_true_{k}_{ref}': v for k, v in found.items()})
    return row


def speed_rows(samples, values, name, settings):
    """Measures of every variant on the samples where all have a value, and of V0 on all its samples."""
    index = np.array([s['dataset'] == name for s in samples], bool)
    true, dx = column(samples, 'true')[index], column(samples, 'true_dx')[index]
    common = np.all([np.isfinite(values[v][index]) for v in VARIANTS], 0)
    line = dict(kind='speed', dataset=name, samples_total=int(index.sum()),
                samples_estimated=int(np.isfinite(values['V0'][index]).sum()), samples_common=int(common.sum()))
    groups = settings['moving'], settings['sideways']
    rows = [dict(line, variant=v, set='common', **speed_measures(values[v][index][common], true[common], dx[common],
                                                                 *groups)) for v in VARIANTS]
    v0 = np.isfinite(values['V0'][index])
    return rows + [dict(line, variant='V0', set='all_v0', **speed_measures(values['V0'][index][v0], true[v0], dx[v0],
                                                                           *groups))]


def target_values(summary, name, region, best, speeds_judged):
    """Values of A to D and the towards-or-away RMSE per variant (E) on one dataset; None where not measured."""
    find = lambda **keys: next((r for r in summary if all(r.get(k) == v for k, v in keys.items())), None)
    frames, steady = find(kind='frames', dataset=name, region=region), find(kind='steadiness', dataset=name,
                                                                            region=region)
    values = {k: None for keys in TARGET_KEYS.values() for k in keys}
    if frames:
        values.update({k: frames[k] for k in ('order_true_median', 'spread_depth_median', 'spread_row_median')},
                      spread_gap=frames['spread_depth_median'] - frames['spread_row_median'])
    if steady and speeds_judged:
        values['standing_model_relative'] = steady['standing_model_relative']
    rows = {v: find(kind='speed', dataset=name, variant=v, set='common') for v in VARIANTS}
    if speeds_judged and all(rows.values()):
        rmse_of = {v: r['rmse'] for v, r in rows.items()}
        values.update(rmse_best=rmse_of[best], rmse_V0=rmse_of['V0'], rmse_V1=rmse_of['V1'], rmse_V4=rmse_of['V4'],
                      rmse_ratio_v0=share(rmse_of[best], rmse_of['V0']), rmse_gap_v1=rmse_of[best] - rmse_of['V1'],
                      rmse_gap_v4=rmse_of[best] - rmse_of['V4'],
                      **{f'towards_rmse_{v}': r['towards_rmse'] for v, r in rows.items()},
                      towards_n=rows['V0']['towards_n'])
    return values


def targets(values, config):
    """Status of A to D, and E as reported values."""
    parts = dict(A=[('order_true_median', config['A']['min_order'], 'min')],
                 B=[('spread_gap', config['B']['max_gap'], 'max')],
                 C=[('standing_model_relative', config['C']['max_change'], 'max')],
                 D=[('rmse_ratio_v0', config['D']['max_ratio'], 'max'), ('rmse_gap_v1', 0.0, 'below'),
                    ('rmse_gap_v4', 0.0, 'below')], E=[])
    out = {}
    for name, checks in parts.items():
        out[name] = dict(measure=config[name]['measure'], target=config[name]['target'],
                         status=status([(values[k], limit, kind) for k, limit, kind in checks]) if checks
                         else 'reported', values={k: values[k] for k in TARGET_KEYS[name]},
                         limits={k: limit for k, limit, _ in checks})
    return out


def verdict(result):
    """Usable on broadcasts needs A and C; improves the speed needs D."""
    def all_of(names):
        found = [result[n]['status'] for n in names]
        return 'missed' if 'missed' in found else 'met' if set(found) == {'met'} else 'not_measured'
    return dict(usable_on_broadcasts=all_of('AC'), improves_the_speed=all_of('D'))


def load_manifest(folder, what):
    path = folder / 'manifest.json'
    if not path.is_file():
        raise ValueError(f'no manifest.json in {shown(folder)}')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        raise ValueError(f'{shown(folder)}: a complete {what} run is needed')
    return manifest


def main():
    parser = ArgumentParser()
    parser.add_argument('--depth', type=Path, required=True, help='run folder of scripts/run_box_depth.py')
    parser.add_argument('--eval', type=Path, help='run folder of scripts/evaluate_flow.py on the same GSR clips')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/depth_speed.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names of the depth run; default all')
    parser.add_argument('--tune', action='store_true', help='k grid on tuning datasets; judges no target')
    parser.add_argument('--output', type=Path, help='run folder root; default evaluation output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    args.depth, args.eval = (p and p.resolve() for p in (args.depth, args.eval))
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings, regions = config['evaluation'], list(config['regions'])
    depth_run = load_manifest(args.depth, 'box depth')
    names = args.datasets or list(depth_run['sources'])
    unknown = [n for n in names if n not in depth_run['sources'] or n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the depth run has {list(depth_run["sources"])}')
    if list(depth_run['settings']['regions']) != regions:
        parser.error(f'regions of the depth run {list(depth_run["settings"]["regions"])} differ from {regions}')
    chosen = check_mode(config, names, args.tune)
    eval_run, samples, missing = None, [], Counter()
    gsr_names = [n for n in names if config['datasets'][n]['format'] == 'gsr']
    clips = [c for c in depth_run['clips'] if c['dataset'] in names]
    if args.eval:
        eval_run = load_manifest(args.eval, 'flow scoring')
        given = {k: eval_run['settings']['evaluation'][k] for k in ('window', 'player_height_m', 'vertical_gain')}
        if given != {k: settings[k] for k in given}:
            parser.error(f'flow scoring run settings {given} differ from the config')
        samples = read_samples(args.eval, gsr_names)
        have = {(c['dataset'], c['clip']) for c in clips}
        missing['samples_without_depth_clip'] = sum((s['dataset'], s['clip']) not in have for s in samples)
        samples = [s for s in samples if (s['dataset'], s['clip']) in have]
    by_clip = defaultdict(list)
    for s in samples:
        if s['end'] - s['start'] != settings['window']:
            raise ValueError(f'{s["dataset"]} {s["clip"]}: window {s["start"]} to {s["end"]}, not '
                             f'{settings["window"]} frames')
        by_clip[s['dataset'], s['clip']].append(s)
    paths = {n: depth_run['sources'][n].get('path') for n in gsr_names}
    totals = {n: len(gsr.clip_dirs(ROOT / paths[n])) for n in gsr_names}
    target = new_run_dir(args.output or ROOT / settings['output'])
    manifest = dict(settings=dict(evaluation=settings, regions=config['regions'], chosen=chosen, tune=args.tune),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=dict(depth_run['credit'], flow=FLOW_CREDIT),
                    sources={n: depth_run['sources'][n] for n in names},
                    depth_run=dict(run=shown(args.depth), manifest_sha256=sha256(args.depth / 'manifest.json'),
                                   model=depth_run['model']),
                    eval_run=args.eval and dict(run=shown(args.eval),
                                                manifest_sha256=sha256(args.eval / 'manifest.json'),
                                                samples_sha256=sha256(args.eval / 'samples.csv')),
                    clips_total=totals, arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        truth='per GSR frame: homography (RANSAC, ransac_px) from bbox_pitch_raw bottom middle to the '
                              'image feet point (x + w / 2, y + h) of every annotated player, goalkeeper and referee '
                              'with both; true depth = third component of H [X, Y, 1], sign fixed so the median is '
                              'positive; no truth with fewer than min_points, a median residual above max_residual_px '
                              'or a non-positive value',
                        fits='per frame on the boxes not within border_px of the image edge, at least min_boxes: row '
                             'h = a bottom + b; depth log h = c - alpha log d; truth log h = c - alpha log z; least '
                             'squares refitted once without residuals over 3 x 1.4826 x the median absolute residual; '
                             'heights predicted leave-one-out',
                        order='Spearman over the boxes with both values, at least min_boxes; order_row and true_row '
                              'use minus the bottom row',
                        spread='root mean square of log(h / predicted) over the fitted boxes',
                        change='L at the window end minus L at the start; relative: minus the median of the other '
                               'tracks (at least min_others); L = log d (model), -log row-fit height (geo), log z '
                               '(true)',
                        steadiness='median of |exp(change) - 1| over the samples with standing = 1',
                        speeds='V0 = 1.8 |(rx, g ry)| / (height s); V1, V2: height from the row fit or the depth fit '
                               '(mean of both ends); V3, V4, V5: 1.8 |(rx, k change)| / (height s) with the model, '
                               'geo or true change',
                        common='samples with an estimate and a value for every variant; tuning: also both references',
                        groups='sideways: true >= moving and |true_dx| / true >= sideways; towards: true >= moving '
                               'and the share under sideways'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        jobs = []
        for c in clips:
            spec = config['datasets'][c['dataset']]
            clip_dir = ROOT / paths[c['dataset']] / c['clip'] if spec['format'] == 'gsr' else None
            jobs.append((c['dataset'], c['clip'], spec['format'], str(args.depth / c['file']), clip_dir,
                         by_clip.get((c['dataset'], c['clip']), []), regions, settings))
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        frames = [f for r in results for f in r['frames']]
        samples = [s for r in results for s in r['samples']]
        missing['samples_without_depth_frames'] = sum(not s['depth_frames'] for s in samples)
        summary = [frame_summary(frames, n, r, settings['order_share']) for n in names for r in regions]
        with_samples = [n for n in gsr_names if any(s['dataset'] == n for s in samples)]
        summary += [steadiness_row(samples, n, r) for n in with_samples for r in regions]
        speed_columns = []
        if samples:
            for region in regions:
                for v, values in base_speeds(samples, region, settings).items():
                    if v == 'V0':
                        check_flow(samples, values)
                    key = v if v != 'V2' else f'V2_{region}'
                    for s, value in zip(samples, values):
                        s[key] = value
                    speed_columns.append(key)
        if chosen and samples:
            variant_speeds = all_speeds(samples, chosen, settings)
            for s, *row in zip(samples, *(variant_speeds[v] for v in VARIANTS)):
                s.update(dict(zip(VARIANTS, row)), common=int(all(math.isfinite(x) for x in row)))
            summary += [r for n in with_samples for r in speed_rows(samples, variant_speeds, n, settings)]
        files = ['frames.csv', 'summary.csv']
        write_csv(target / 'frames.csv', tidy(frames), list(dict.fromkeys(k for f in frames for k in f)))
        if samples:
            extra = [f'change_{k}_{ref}' for k in (*regions, 'geo', 'true') for ref in REFERENCES]
            extra += [f'h_{k}' for k in ('row', *regions)] + list(dict.fromkeys(speed_columns))
            extra += [*VARIANTS[1:], 'common'] if chosen else []
            write_csv(target / 'speeds.csv', tidy([{k: s.get(k) for k in SAMPLE_COLUMNS + extra} for s in samples]),
                      SAMPLE_COLUMNS + extra)
            files.append('speeds.csv')
        if args.tune:
            tuning = [r for r in summary if r['kind'] in ('frames', 'steadiness')]
            tuning += tuning_rows(samples, with_samples, regions, settings)
            write_csv(target / 'tuning.csv', tidy(tuning), list(dict.fromkeys(k for r in tuning for k in r)))
            files.append('tuning.csv')
            for r in (r for r in tuning if r['kind'] == 'speed' and r['variant'] in TUNED):
                key = r['dataset'], r['region'], r['variant']
                best = manifest.setdefault('lowest', {}).get('/'.join(key))
                if best is None or r['rmse'] < best['rmse']:
                    manifest['lowest']['/'.join(key)] = dict(k=r['k'], reference=r['reference'], rmse=r['rmse'],
                                                             n=r['n'])
            for r in (r for r in tuning if r['kind'] == 'speed' and r['variant'] not in TUNED):
                manifest.setdefault('controls', {})['/'.join((r['dataset'], r['region'], r['variant']))] = \
                    dict(rmse=r['rmse'], n=r['n'])
        else:
            name, judged, values = settings['targets_on'], None, target_values([], '', '', '', False)
            if name in names and config['datasets'][name]['use'] == 'report':
                depth_full = sum(c['dataset'] == name for c in clips) == totals.get(name)
                eval_full = eval_run is not None and \
                    sum(c['dataset'] == name for c in eval_run['clips']) == totals.get(name)
                if depth_full:
                    judged = name
                    values = target_values(summary, name, chosen['region'], chosen['best_depth_variant'], eval_full)
            result = targets(values, config['targets'])
            manifest['targets'] = dict(result, verdict=verdict(result), judged_on=judged or None,
                                       note=f'A to E on {name} only, as a report dataset with every clip in the depth '
                                            'run (C, D and E also in the flow scoring run); else not_measured')
            summary += [dict(kind='target', dataset=name, target=k, status=v['status'], measure=v['measure'],
                             wanted=v['target'], values=json.dumps(tidy(v['values'])))
                        for k, v in result.items()]
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            if r['kind'] in ('frames', 'steadiness', 'speed'):
                keys = [k for k in r if k.endswith('_median') or k.startswith(('standing_model', 'rmse', 'towards_rmse',
                                                                                 'frames', 'samples_common'))]
                print(r['kind'], r['dataset'], r.get('region', ''), r.get('variant', ''), r.get('set', ''),
                      json.dumps(tidy({k: r[k] for k in keys})), flush=True)
        manifest.update(join=dict(missing, samples=len(samples)), files={n: sha256(target / n) for n in files},
                        clips=[dict(dataset=r['dataset'], clip=r['clip'], frames=len(r['frames']) // len(regions),
                                    samples=len(r['samples'])) for r in results])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print('Join:', json.dumps(manifest['join']))
    for key, best in manifest.get('lowest', {}).items():
        controls = {v: manifest['controls'][f'{key.rsplit("/", 1)[0]}/{v}']['rmse'] for v in ('V0', 'V1', 'V2')}
        print(f'Lowest {key}: k {best["k"]}, {best["reference"]}, RMSE {best["rmse"]:.4f} on {best["n"]} samples',
              json.dumps(tidy(controls)))
    for name, result in manifest.get('targets', {}).items():
        if isinstance(result, dict) and 'status' in result:
            print(f'Target {name}: {result["status"]}', json.dumps(tidy(result['values'])))
    if 'targets' in manifest:
        print('Verdict:', json.dumps(manifest['targets']['verdict']))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
