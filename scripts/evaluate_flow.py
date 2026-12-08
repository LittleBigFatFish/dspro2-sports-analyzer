"""Player and team speed from a flow run against the GSR pitch positions, plus cut and synthetic checks; CPU only.

Reads a run of scripts/run_flow.py made on annotated boxes and, with --tracks-run, one made on our own tracks of the
same clips. Speeds are in approximate metres per second from a fixed player height; no pitch calibration.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import tracking_clips, write_csv
from scripts.evaluate_team_split import source_record
from scripts.run_flow import CREDIT, environment, labelled_boxes
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.analytics import feet
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import (CAMERA_COLUMNS, MOTION_COLUMNS, by_frame, camera_motion, corner_error, displacement,
                                  mae, pearson, random_warp, rmse, spearman, speed, window_matrix, window_samples,
                                  windows)
from sports_analyzer.tracking import match_boxes

CODE = ('scripts/evaluate_flow.py', 'sports_analyzer/flow.py', 'sports_analyzer/analytics.py', 'sports_analyzer/gsr.py',
        'sports_analyzer/tracking.py', 'scripts/run_flow.py', 'scripts/build_gsr_view.py')
LABELLED = ('player', 'goalkeeper')
DENSE = [MOTION_COLUMNS.index('dx_dense'), MOTION_COLUMNS.index('dy_dense')]
SAMPLE_COLUMNS = ['dataset', 'clip', 'track', 'role', 'team', 'start', 'end', 'true', 'true_dx', 'standing',
                  'estimated', 'comp', 'uncomp', 'dense', 'rx', 'ry', 'height', 'own_estimated', 'own_track',
                  'own_comp', 'own_uncomp', 'own_dense', 'own_rx', 'own_ry', 'own_height']
# Summary columns printed per row.
SHOWN = ('coverage', 'spearman_comp', 'spearman_uncomp', 'spearman_gain', 'standing_median', 'rmse_comp', 'rmse_uncomp',
         'rmse_const', 'rmse_ratio', 'dense_ratio', 'team_pearson', 'team_share', 'direction_share_plus',
         'direction_share_minus', 'too_fast_share', 'valid_share', 'residual_median', 'cut_false_alarms',
         'splice_recall', 'synthetic_median_px', 'synthetic_p95_px')


def share(a, b):
    return a / b if b else math.nan


def percentile(values, q):
    values = np.asarray(values, float)
    return float(np.percentile(values, q)) if len(values) else math.nan


def tidy(value):
    """Rounded plain values for CSV and JSON; NaN becomes None."""
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    return value


def clip_labels(clip_dir):
    """GSR clip and per frame {track: (role, team, xyxy, pitch or None)} of the boxes run_flow uses."""
    clip, boxes = labelled_boxes(clip_dir)
    frames = defaultdict(dict)
    for frame, row, xyxy in boxes:
        finite = gsr.number(row['pitch_x']) and gsr.number(row['pitch_y'])
        frames[frame][row['track']] = (row['role'], row['team'], xyxy, (row['pitch_x'], row['pitch_y']) if finite
                                       else None)
    return clip, frames


def truth(frames, first, last, length, seconds):
    """Ground-truth samples: player or goalkeeper tracks boxed and with a pitch position at both ends of a window."""
    samples = []
    for start, end in windows(first, last, length):
        a, b = frames.get(start, {}), frames.get(end, {})
        for track in sorted(set(a) & set(b)):
            (role, team, _, p), q = a[track], b[track][3]
            if role in LABELLED and p is not None and q is not None:
                dx, dy = q[0] - p[0], q[1] - p[1]
                samples.append(dict(track=track, role=role, team=team or 'none', start=start, end=end,
                                    true=math.hypot(dx, dy) / seconds, true_dx=dx / seconds))
    return samples


def window_speeds(rows, start_box, end_box, matrix, seconds, settings):
    """Compensated, uncompensated and dense speed of one track over a window from its motion rows in frame order."""
    (start, height), (end, _) = feet(start_box), feet(end_box)
    vectors = np.vstack([displacement(start, end, matrix), displacement(start, end), rows[:, DENSE].sum(0)])
    height = float(np.mean([height, *rows[:, MOTION_COLUMNS.index('height')]]))
    comp, uncomp, dense = speed(vectors, height, seconds, settings['player_height_m'], settings['vertical_gain'])
    return dict(comp=float(comp), uncomp=float(uncomp), dense=float(dense), rx=float(vectors[0, 0]),
                ry=float(vectors[0, 1]), height=height)


def add_estimates(samples, camera, motion, boxes, links, seconds, first, last, settings, prefix=''):
    """Speeds of the samples whose linked flow track has a row for every pair of a usable window."""
    found = window_samples(camera, motion, settings['window'], first, last)
    rows = by_frame(camera)
    for s in samples:
        track = links.get((s['track'], s['start']))
        s[f'{prefix}estimated'] = int((track, s['start']) in found)
        if s[f'{prefix}estimated']:
            speeds = window_speeds(found[track, s['start']], boxes[s['start']][track], boxes[s['end']][track],
                                   window_matrix(rows, s['start'], s['end']), seconds, settings)
            s.update({f'{prefix}{k}': v for k, v in speeds.items()})
            if prefix:
                s[f'{prefix}track'] = track


def own_links(samples, frames, tracks, threshold):
    """(annotated track, start) to the predicted track matched to it at both window ends (match_boxes, IoU)."""
    matched = {}
    for frame in {s[k] for s in samples for k in ('start', 'end')}:
        rows, annotated = tracks[tracks[:, 0] == frame], list(frames.get(frame, {}).items())
        match = match_boxes(rows[:, 3:7], [v[2] for _, v in annotated], threshold)
        matched[frame] = {annotated[a][0]: int(t) for t, a in zip(rows[:, 1], match) if a >= 0}
    links = {}
    for s in samples:
        a, b = matched[s['start']].get(s['track']), matched[s['end']].get(s['track'])
        if a is not None and a == b:
            links[s['track'], s['start']] = a
    return links


def evaluate_clip(job):
    """Ground-truth samples of one GSR clip with the estimates of the flow run and, if given, of the own-tracks run."""
    dataset, clip_dir, flow_file, own, settings = job
    clip, frames = clip_labels(clip_dir)
    images = sorted(clip['images'], key=lambda i: i['frame'])
    first, last, window = images[0]['frame'], images[-1]['frame'], settings['window']
    seconds = window / clip['info']['frame_rate']
    samples = [dict(dataset=dataset, clip=clip['clip'], **s) for s in truth(frames, first, last, window, seconds)]
    out = dict(dataset=dataset, clip=clip['clip'], samples=samples, windows=len(windows(first, last, window)),
               images=[str(clip['image_dir'] / i['file_name']) for i in (images[0], images[-1])])
    if flow_file is None:
        return out
    boxes = {f: {t: v[2] for t, v in rows.items()} for f, rows in frames.items()}
    with np.load(flow_file) as data:
        out['camera'], motion = data['camera'], data['motion']
    add_estimates(samples, out['camera'], motion, boxes, {(s['track'], s['start']): s['track'] for s in samples},
                  seconds, first, last, settings)
    if own is not None:
        entry = own.get(clip['clip']) or own.get(gsr.clip_key(clip['info']))
        if entry is None:
            raise ValueError(f'{dataset} {clip["clip"]}: not in the own-tracks flow run')
        with np.load(entry[0]) as data:
            camera, motion = data['camera'], data['motion']
        if not np.array_equal(camera[:, 0], out['camera'][:, 0]):
            raise ValueError(f'{dataset} {clip["clip"]}: frames differ from {entry[2]} of the own-tracks run')
        with np.load(entry[1]) as data:
            tracks = data['tracks']
        predicted = {int(f): {int(r[1]): r[3:7] for r in tracks[tracks[:, 0] == f]} for f in np.unique(tracks[:, 0])}
        add_estimates(samples, camera, motion, predicted, own_links(samples, frames, tracks, settings['iou']), seconds,
                      first, last, settings, 'own_')
        out.update(own_camera=camera, own_clip=entry[2])
    return out


def constant_speed(samples, dataset):
    """Constant baseline: median true speed of the samples of one (tuning) dataset."""
    return percentile([s['true'] for s in samples if s['dataset'] == dataset], 50)


def measures(samples, constant, settings, prefix=''):
    """Measures A to D and G and the share above too_fast of one variant, each with its counts."""
    rows = [s for s in samples if s.get(f'{prefix}estimated')]
    value = lambda key: np.array([s[key] for s in rows], float)
    true, comp, uncomp, rx, dx = value('true'), value(f'{prefix}comp'), value(f'{prefix}uncomp'), \
        value(f'{prefix}rx'), value('true_dx')
    moving = np.abs(dx) >= settings['direction_speed']
    eligible, sign = int(moving.sum()), settings['image_x_sign']
    right = {s: int((np.sign(rx[moving]) == s * np.sign(dx[moving])).sum()) for s in (1, -1)}
    still, fixed = comp[true < settings['standing']], np.full(len(rows), constant)
    fast = int((comp > settings['too_fast']).sum())
    possible = sum(abs(s['true_dx']) >= settings['direction_speed'] for s in samples)
    out = dict(coverage=share(len(rows), len(samples)), coverage_num=len(rows), coverage_den=len(samples),
               spearman_comp=spearman(comp, true), spearman_uncomp=spearman(uncomp, true), spearman_n=len(rows))
    out.update(spearman_gain=out['spearman_comp'] - out['spearman_uncomp'], standing_median=percentile(still, 50),
               standing_n=len(still), rmse_comp=rmse(comp, true), rmse_uncomp=rmse(uncomp, true),
               rmse_const=rmse(fixed, true), mae_comp=mae(comp, true), mae_uncomp=mae(uncomp, true),
               mae_const=mae(fixed, true), error_n=len(rows))
    return dict(out, rmse_ratio=share(out['rmse_comp'], out['rmse_const']),
                direction_share=share(right[sign], eligible), direction_num=right[sign], direction_den=eligible,
                direction_possible=int(possible),
                direction_share_plus=share(right[1], eligible), direction_num_plus=right[1],
                direction_share_minus=share(right[-1], eligible), direction_num_minus=right[-1],
                too_fast_share=share(fast, len(rows)), too_fast_num=fast, too_fast_den=len(rows))


def dense_measures(samples):
    """Measure E on the samples with both a dense and a compensated estimate."""
    rows = [s for s in samples if s.get('estimated') and math.isfinite(s['dense'])]
    true = [s['true'] for s in rows]
    out = dict(dense_n=len(rows), rmse_dense=rmse([s['dense'] for s in rows], true),
               rmse_comp_dense_set=rmse([s['comp'] for s in rows], true))
    return dict(out, dense_ratio=share(out['rmse_dense'], out['rmse_comp_dense_set']))


def team_points(samples, minimum):
    """Per dataset, clip, window and team: ground-truth samples, those with an estimate, and their mean estimated and
    mean true speed."""
    groups = defaultdict(list)
    for s in samples:
        if s['team'] in gsr.TEAMS:
            groups[s['dataset'], s['clip'], s['start'], s['team']].append(s)
    points = []
    for (d, c, w, t), group in sorted(groups.items()):
        done = [s for s in group if s.get('estimated')]
        mean = lambda key: float(np.mean([s[key] for s in done])) if done else math.nan
        points.append(dict(dataset=d, clip=c, start=w, team=t, samples_total=len(group), samples=len(done),
                           estimate=mean('comp'), true=mean('true'), counted=int(len(done) >= minimum)))
    return points


def team_measures(points, gap):
    """Measure F: Pearson r over counted team points; more active team named right where both count and differ."""
    counted = [p for p in points if p['counted']]
    pairs = defaultdict(dict)
    for p in counted:
        pairs[p['dataset'], p['clip'], p['start']][p['team']] = p
    both = [tuple(w[t] for t in gsr.TEAMS) for w in pairs.values() if len(w) == 2]
    apart = [(a, b) for a, b in both if abs(a['true'] - b['true']) >= gap]
    right = sum(np.sign(a['estimate'] - b['estimate']) == np.sign(a['true'] - b['true']) for a, b in apart)
    return dict(team_points=len(counted), team_pearson=pearson([p['estimate'] for p in counted],
                                                                [p['true'] for p in counted]),
                team_share=share(int(right), len(apart)), team_share_num=int(right), team_share_den=len(apart))


def camera_summary(cameras):
    camera = np.concatenate([np.empty((0, len(CAMERA_COLUMNS)), np.float32), *cameras])
    column = lambda name: camera[:, CAMERA_COLUMNS.index(name)].astype(float)
    residual = column('residual_px')[np.isfinite(column('residual_px'))]
    return dict(pairs=len(camera), valid_pairs=int(column('valid').sum()),
                valid_share=share(int(column('valid').sum()), len(camera)), cut_pairs=int(column('cut').sum()),
                residual_median=percentile(residual, 50), residual_p90=percentile(residual, 90),
                inlier_share_median=percentile(column('inlier_share'), 50))


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def splice_pairs(clips, count, rng):
    """Up to `count` distinct ordered pairs of different clips, drawn with the seeded generator."""
    pairs = [(a, b) for a in clips for b in clips if a != b]
    return [pairs[i] for i in rng.choice(len(pairs), min(count, len(pairs)), replace=False)] if pairs else []


def splice(job):
    """Pair statistics of the last frame of one clip followed by the first frame of another, without boxes."""
    before, after, camera = job
    return camera_motion(read(before), read(after), [], [], camera)[1]


def synthetic(folder, limit, settings, camera):
    """Known random warp of seeded still images: largest corner error of the estimated camera matrix."""
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    rng = np.random.default_rng(settings['seed'])
    rows = []
    for i in sorted(rng.choice(len(paths), min(limit or len(paths), len(paths)), replace=False)):
        image = read(paths[i])
        matrix = random_warp(rng, image.shape, settings['shift'], settings['rotation'], settings['zoom'])
        estimate, stats = camera_motion(image, cv2.warpAffine(image, matrix, image.shape[1::-1]), [], [], camera)
        rows.append(dict(image=shown(paths[i]), height=image.shape[0], width=image.shape[1], valid=stats['valid'],
                         tracked=stats['tracked'], inliers=stats['inliers'],
                         error_px=corner_error(matrix, estimate, image.shape)))
    errors = [r['error_px'] for r in rows]
    return rows, dict(synthetic_n=len(rows), synthetic_valid=sum(r['valid'] for r in rows),
                      synthetic_median_px=percentile(errors, 50), synthetic_p95_px=percentile(errors, 95),
                      synthetic_max_px=max(errors, default=math.nan))


def cut_check(name, part, settings, camera, workers):
    """Seeded splices of the clips of one dataset, last frame of one then first frame of another, with their stats."""
    pairs = splice_pairs([c['images'] for c in part], settings['cuts']['splices'],
                         np.random.default_rng(settings['cuts']['seed']))
    with ProcessPoolExecutor(workers) as pool:
        stats = list(pool.map(splice, [(a[1], b[0], camera) for a, b in pairs]))
    return [dict(dataset=name, before=shown(a[1]), after=shown(b[0]), **s) for (a, b), s in zip(pairs, stats)]


def summary_rows(names, clips, points, splices, constant, sources, totals, settings, dense, own):
    """Rows per dataset and the pooled 'overall' row, annotated and, with an own-tracks run, own_tracks."""
    summary = []
    for name in [*names, 'overall']:
        part = [c for c in clips if name in (c['dataset'], 'overall')]
        group = [s for c in part for s in c['samples']]
        total = totals[name] if name in totals else sum(totals.values())
        base = dict(dataset=name, use='+'.join(sorted({sources[c['dataset']]['use'] for c in part})),
                    clips=len(part), clips_total=total, partial=int(len(part) < total),
                    windows=sum(c['windows'] for c in part), samples=len(group), constant=constant)
        row = dict(base, variant='annotated', **camera_summary([c['camera'] for c in part]),
                   **measures(group, constant, settings), **(dense_measures(group) if dense else {}),
                   **team_measures([p for p in points if name in (p['dataset'], 'overall')], settings['team_gap']))
        if splices is not None:
            done = [s for s in splices if name in (s['dataset'], 'overall')]
            flagged = sum(s['cut'] for s in done)
            row.update(cut_false_alarms=row['cut_pairs'], cut_pairs_checked=row['pairs'], splices=len(done),
                       splices_flagged=flagged, splice_recall=share(flagged, len(done)))
        summary.append(row)
        if own:
            summary.append(dict(base, variant='own_tracks', **camera_summary([c['own_camera'] for c in part]),
                                **measures(group, constant, settings, 'own_')))
    return summary


def write_report(target, summary, samples, points, splices, synthetic_rows):
    write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
    write_csv(target / 'samples.csv', tidy(samples), SAMPLE_COLUMNS)
    write_csv(target / 'teams.csv', tidy(points), ['dataset', 'clip', 'start', 'team', 'samples_total', 'samples',
                                                   'estimate', 'true', 'counted'])
    files = ['summary.csv', 'samples.csv', 'teams.csv']
    for name, rows in (('splices.csv', splices), ('synthetic.csv', synthetic_rows)):
        if rows:
            write_csv(target / name, tidy(rows), list(rows[0]))
            files.append(name)
    return files


def status(parts):
    """met, missed or not_measured from (value, limit, 'min' or 'max') parts; a measured miss decides."""
    measured = [(v, limit, kind) for v, limit, kind in parts if v is not None and math.isfinite(v)]
    if any(v < limit if kind == 'min' else v > limit for v, limit, kind in measured):
        return 'missed'
    return 'met' if len(measured) == len(parts) else 'not_measured'


def target_rows(summary, synthetic_row, config):
    """Rows the targets are judged on: A to G on the annotated row of targets_on, H's false alarms on false_alarms_on
    (each a report dataset with every clip in the run), I on a report still set; None or None values otherwise."""
    settings, h = config['evaluation'], config['targets']['H']

    def report(name):
        row = next((r for r in summary if r['dataset'] == name and r['variant'] == 'annotated'), None)
        return row if row and row['use'] == 'report' and not row['partial'] else None
    row, alarms = report(settings['targets_on']), report(settings['false_alarms_on'])
    cuts = dict(cut_false_alarms=alarms['cut_false_alarms'] if alarms and alarms.get('cut_pairs_checked', 0)
                >= h['min_pairs'] else None,
                splice_recall=row['splice_recall'] if row and row.get('splices', 0) >= settings['cuts']['splices']
                else None)
    return row, cuts, synthetic_row if synthetic_row and synthetic_row['use'] == 'report' else None


def targets(row, cuts, still, config):
    """Status of targets A to I: A to G from `row`, H from `cuts`, I from the synthetic row `still`."""
    parts = dict(A=[('coverage', config['A']['min_coverage'], 'min')],
                 B=[('spearman_comp', config['B']['min_spearman'], 'min'),
                    ('spearman_gain', config['B']['min_gain'], 'min')],
                 C=[('standing_median', config['C']['max_median'], 'max')],
                 D=[('rmse_comp', config['D']['max_rmse'], 'max'), ('rmse_ratio', config['D']['max_ratio'], 'max')],
                 E=[('dense_ratio', config['E']['max_ratio'], 'max')],
                 F=[('team_pearson', config['F']['min_pearson'], 'min'),
                    ('team_share', config['F']['min_share'], 'min')],
                 G=[('direction_share', config['G']['min_share'], 'min')],
                 H=[('cut_false_alarms', config['H']['max_false_alarms'], 'max'),
                    ('splice_recall', config['H']['min_recall'], 'min'),
                    ('eye_precision', config['H']['min_precision'], 'min')],
                 I=[('synthetic_median_px', config['I']['max_median_px'], 'max')])
    out = {}
    for name, checks in parts.items():
        source = dict(H=cuts, I=still).get(name, row)
        values = {key: (source or {}).get(key) for key, _, _ in checks}
        out[name] = dict(measure=config[name]['measure'], target=config[name]['target'],
                         status=status([(values[k], limit, kind) for k, limit, kind in checks]), values=values,
                         limits={k: limit for k, limit, _ in checks})
    return out


def verdict(result):
    """Usable movement needs A to D, information for tactics F too; E decides whether dense flow is kept."""
    def all_of(names):
        found = [result[n]['status'] for n in names]
        return 'missed' if 'missed' in found else 'met' if set(found) == {'met'} else 'not_measured'
    dense = dict(met='adds', missed='does not add').get(result['E']['status'], 'not_measured')
    return dict(usable=all_of('ABCD'), tactics=all_of('ABCDF'), dense=dense)


def load_run(folder, source):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete') or manifest['settings']['source'] != source:
        raise ValueError(f'{shown(folder)}: a complete flow run with source {source} is needed')
    return manifest


def own_index(folder, manifest):
    """Clip name and, for SoccerNet Tracking folders, the GSR overlap key, to (flow file, tracks file, name)."""
    index, keys = {}, {}
    for c in manifest['clips']:
        entry = (str(folder / c['file']), str(ROOT / c['tracks_file']), f'{c["dataset"]}/{c["clip"]}')
        index[c['clip']] = entry
        path = ROOT / manifest['sources'][c['dataset']]['path']
        if (path / c['clip'] / 'gameinfo.ini').is_file():
            keys.setdefault(path, tracking_clips(path))
            index[keys[path][c['clip']]['key']] = entry
    return index


def main():
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='flow run folder made with --source annotated')
    parser.add_argument('--tracks-run', type=Path, help='flow run folder made with --source tracks on the same clips')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/flow.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names of the run; default all')
    parser.add_argument('--cuts', action='store_true', help='false alarms of the run and seeded artificial splices')
    parser.add_argument('--synthetic', help='still image set of evaluation.synthetic.stills for the known-warp check')
    parser.add_argument('--limit', type=int, help='images of the synthetic check, drawn with its seed; default all')
    parser.add_argument('--output', type=Path, help='run folder root; default evaluation output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    args.run, args.tracks_run = (p and p.resolve() for p in (args.run, args.tracks_run))
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings, tuning = config['evaluation'], config['evaluation']['constant_from']
    stills = settings['synthetic']['stills']
    missing = [shown(p) for p in (args.run, args.tracks_run) if p and not (p / 'manifest.json').is_file()]
    if missing:
        parser.error(f'no manifest.json in {missing}')
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    if config['datasets'].get(tuning, {}).get('use') != 'tuning':
        parser.error(f'constant_from must name a tuning dataset, not {tuning}')
    if args.synthetic and (args.synthetic not in stills or not (ROOT / stills[args.synthetic]['path']).is_dir()):
        parser.error(f'--synthetic takes a still set with an existing folder, one of {list(stills)}')
    flow_run = load_run(args.run, 'annotated')
    own_run = args.tracks_run and load_run(args.tracks_run, 'tracks')
    names = args.datasets or list(flow_run['sources'])
    unknown = [n for n in names if n not in flow_run['sources']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the run has {list(flow_run["sources"])}')
    camera, dense = flow_run['settings']['camera'], flow_run['settings']['dense']['enabled']
    totals = {n: len(gsr.clip_dirs(ROOT / flow_run['sources'][n]['path'])) for n in names}
    target = new_run_dir(args.output or ROOT / settings['output'])
    runs = dict(annotated=dict(run=shown(args.run), manifest_sha256=sha256(args.run / 'manifest.json')))
    if own_run:
        runs['tracks'] = dict(run=shown(args.tracks_run), manifest_sha256=sha256(args.tracks_run / 'manifest.json'),
                              tracking_run=own_run.get('tracking_run'), sources=own_run['sources'])
    sources = {n: flow_run['sources'][n] for n in names}
    sources.setdefault(tuning, dict(source_record(config['datasets'][tuning]), use=config['datasets'][tuning]['use']))
    manifest = dict(settings=dict(evaluation=settings, camera=camera, dense=dense), complete=False,
                    config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources=sources, flow_runs=runs, clips_total=totals,
                    synthetic=args.synthetic and dict(stills[args.synthetic], name=args.synthetic),
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        sample='player or goalkeeper track with a box and a finite bbox_pitch bottom middle at both '
                               'ends of a window of `window` frame pairs; windows do not overlap and start at the '
                               'first frame',
                        true='pitch distance between the window ends over window frames / frame_rate of the clip',
                        estimate='the track has a motion row for every pair of the window and every pair is valid and '
                                 'not a cut',
                        comp='|(rx, g ry)| / mean box height over frames start..end * player_height_m / window '
                             'seconds, r = feet(end) - chained matrix applied to feet(start); uncomp: r = feet(end) - '
                             'feet(start); dense: r = sum of the per-pair dense vectors',
                        constant=f'median true speed of every sample of the tuning dataset {tuning} (all its clips), '
                                 'applied unchanged',
                        own='a predicted track matched (match_boxes, IoU >= iou) to the annotated track at both window '
                            'ends, with an estimate in the own-tracks flow run; boxes and heights from the tracking '
                            'run',
                        team='samples with an estimate per clip, window and GSR team; a team counts with at least '
                             'team_min_samples; share: windows where both count and the true means differ by team_gap',
                        direction='samples with |true pitch x speed| >= direction_speed; right if sign(rx) = '
                                  'image_x_sign * sign(true x); shown for both signs; direction_possible counts the '
                                  'ground-truth samples with or without an estimate',
                        partial='1 when the flow run holds fewer clips of the dataset than clips_total',
                        cuts='false alarms: cut pairs of the run (GSR clips have no cuts); splices: distinct ordered '
                             'pairs of different run clips of one dataset, last frame then first frame, no boxes',
                        synthetic='seeded still images warped by a seeded random_warp (cv2.warpAffine, black border); '
                                  'error: largest distance of the four image corners'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        own = own_index(args.tracks_run, own_run) if own_run else None
        jobs = [(c['dataset'], str(ROOT / flow_run['sources'][c['dataset']]['path'] / c['clip']),
                 str(args.run / c['file']), own, settings) for c in flow_run['clips'] if c['dataset'] in names]
        tuning_jobs = [(tuning, str(d), None, None, settings)
                       for d in gsr.clip_dirs(ROOT / config['datasets'][tuning]['path'])]
        with ProcessPoolExecutor(args.workers) as pool:
            clips = list(pool.map(evaluate_clip, jobs))
            constant = constant_speed([s for c in pool.map(evaluate_clip, tuning_jobs) for s in c['samples']], tuning)
        manifest['constant'] = dict(dataset=tuning, use='tuning', clips=len(tuning_jobs), value=constant)
        print(f'Constant: {constant:.3f} m/s, median true speed of {tuning} ({len(tuning_jobs)} clips)', flush=True)
        samples = [s for c in clips for s in c['samples']]
        for s in samples:
            s['standing'] = int(s['true'] < settings['standing'])
        points = team_points(samples, settings['team_min_samples'])
        splices = [s for n in names for s in cut_check(n, [c for c in clips if c['dataset'] == n], settings, camera,
                                                         args.workers)] if args.cuts else []
        summary = summary_rows(names, clips, points, splices if args.cuts else None, constant, sources, totals,
                               settings, dense, own_run)
        synthetic_rows, synthetic_row = [], None
        if args.synthetic:
            synthetic_rows, measured = synthetic(ROOT / stills[args.synthetic]['path'], args.limit,
                                                 settings['synthetic'], camera)
            synthetic_row = dict(dataset=args.synthetic, use=stills[args.synthetic]['use'], variant='synthetic',
                                 **measured)
            summary.append(synthetic_row)
        for row in summary:
            print(row['dataset'], row['variant'], json.dumps(tidy({k: row[k] for k in SHOWN if k in row})), flush=True)
        files = write_report(target, summary, samples, points, splices, synthetic_rows)
        row, cuts, still = target_rows(summary, synthetic_row, config)
        result = targets(row, cuts, still, config['targets'])
        manifest.update(targets=dict(result, verdict=verdict(result),
                                     judged_on=dict(targets=settings['targets_on'] if row else None,
                                                    false_alarms=settings['false_alarms_on']
                                                    if cuts['cut_false_alarms'] is not None else None,
                                                    synthetic=args.synthetic if still else None),
                                     note=f'A to G on {settings["targets_on"]} and H false alarms on '
                                          f'{settings["false_alarms_on"]}, each only as a report dataset with every '
                                          'clip in the run (else not_measured); H recall on its splices; I on a '
                                          'report still set; the third part of H (cuts by eye on MultiSports val) '
                                          'is not measured here'),
                        clips=[dict(dataset=c['dataset'], clip=c['clip'], windows=c['windows'],
                                    samples=len(c['samples']),
                                    estimated=sum(s['estimated'] for s in c['samples']),
                                    own_clip=c.get('own_clip'),
                                    own_estimated=sum(s.get('own_estimated', 0) for s in c['samples']))
                               for c in clips],
                        files={n: sha256(target / n) for n in files})
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    for name, result in manifest['targets'].items():
        if isinstance(result, dict) and 'status' in result:
            print(f'Target {name}: {result["status"]}', json.dumps(tidy(result['values'])))
    print('Verdict:', json.dumps(manifest['targets']['verdict']))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
