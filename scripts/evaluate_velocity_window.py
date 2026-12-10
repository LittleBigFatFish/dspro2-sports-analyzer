"""How short a velocity window is still worth having, and how much gaps and young tracks add; CPU only, no model.

Part windows (SoccerNet GSR train, annotated boxes and tracks, flow run over the annotated boxes): at end frames
26, 51, ... the clip frame velocity (feet displacement without the camera through the local ground map) over windows
of several lengths against the true velocity over the same window and the true move of the following second, in the
view axes of the end frame. Part coverage (SoccerNet Tracking train, our stored tracks and flow): share of our player
boxes matched to annotated players that get a displacement under the gap and young-track settings of the clip mode.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import json
import math
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_clip import check_runs, clip_source
from scripts.build_gsr_view import write_csv
from scripts.evaluate_depth_speed import pitch_points
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_flow_direction import frame_state
from scripts.evaluate_stitch import frame_matches
from scripts.evaluate_team_split import tracking_frames
from scripts.run_flow import environment, labelled_boxes
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.analytics import to_frames
from sports_analyzer.clip import build_frame, feet, load_settings, read_yaml
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import CAMERA_COLUMNS, by_frame, displacement, usable, window_matrix
from sports_analyzer.movement import band
from sports_analyzer.stitch import pieces

CODE = ('scripts/evaluate_velocity_window.py', 'sports_analyzer/clip.py', 'sports_analyzer/flow.py',
        'sports_analyzer/ground.py')
FIELD = ('player', 'goalkeeper')


def angle(a, b):
    """Angle in degrees between two 2D vectors."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return math.degrees(abs(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))))


def on_axes(vector, axes):
    side, away = axes
    return np.array([float(np.asarray(vector) @ side), float(np.asarray(vector) @ away)])


def window_clip(job):
    """Rows (moment, track, window) with our map velocity, the true one over the window and the next-second move."""
    clip, clip_dir, flow_file, settings, truth, lengths = job
    with np.load(flow_file) as data:
        camera, shape = data['camera'], tuple(data['shape'].tolist())
    _, labelled = labelled_boxes(clip_dir)
    boxes = defaultdict(list)
    for frame, row, xyxy in labelled:
        boxes[frame].append([frame, row['track'], gsr.ROLES.index(row['role']), *xyxy])
    rate, points = pitch_points(clip_dir)
    ahead, rows, out = to_frames(settings['horizon'], rate), by_frame(camera), []
    last = max(points) if points else 0
    skipped = defaultdict(int)
    for end in range(1 + max(lengths), last - ahead + 1, max(lengths)):
        now = np.array(boxes.get(end, []), float).reshape(-1, 7)
        state = frame_state(now, shape, points.get(end, {}), settings['ground'], truth) if len(now) else None
        if state is None or state['axes'] is None:
            skipped['no_view_axes'] += 1
            continue
        people = [dict(id=int(r[1]), team=None, role=gsr.ROLES[int(r[2])], box=tuple(r[3:7])) for r in now]
        for length in lengths:
            start = end - length
            if not usable(rows, start, end):
                skipped[f'camera_{length}'] += 1
                continue
            before = {int(r[1]): r[3:7] for r in boxes.get(start, [])}
            matrix = window_matrix(rows, start, end)
            moved = {p['id']: tuple(displacement(feet(before[p['id']]), feet(p['box']), matrix)[0])
                     for p in people if p['id'] in before}
            frame = build_frame(end, people, None, shape, settings, moved, length / rate)
            for p in frame['players']:
                track = p['id']
                known = [points.get(f, {}).get(track) for f in (start, end, end + ahead)]
                if p['role'] not in FIELD or p['velocity'] is None or any(k is None for k in known):
                    continue
                p0, p1, p2 = (np.asarray(k[:2], float) for k in known)
                out.append(dict(clip=clip, end=end, track=track, window=length, seconds=length / rate,
                                ours_x=p['velocity'][0], ours_y=p['velocity'][1],
                                **dict(zip(('true_x', 'true_y'), on_axes((p1 - p0) * rate / length, state['axes']))),
                                **dict(zip(('next_x', 'next_y'), on_axes(p2 - p1, state['axes'])))))
    return dict(clip=clip, rows=out, skipped=dict(skipped))


def window_summary(rows, lengths, limits, horizon, min_speed):
    """Per window: direction and speed errors, next-second position error against staying, same band."""
    out = []
    for length in lengths:
        part = [r for r in rows if r['window'] == length]
        ours = np.array([[r['ours_x'], r['ours_y']] for r in part], float).reshape(-1, 2)
        true = np.array([[r['true_x'], r['true_y']] for r in part], float).reshape(-1, 2)
        later = np.array([[r['next_x'], r['next_y']] for r in part], float).reshape(-1, 2)
        speed, true_speed, next_speed = (np.linalg.norm(v, axis=1) for v in (ours, true, later / horizon))
        fast = true_speed >= min_speed
        fast_next = next_speed >= min_speed
        error = np.linalg.norm(ours * horizon - later, axis=1)
        stays = np.linalg.norm(later, axis=1)
        median = lambda v: float(np.median(v)) if len(v) else math.nan
        out.append(dict(window=length, seconds=part[0]['seconds'] if part else math.nan, n=len(part),
                        n_fast=int(fast.sum()),
                        direction_median=median([angle(a, b) for a, b in zip(ours[fast], true[fast])]),
                        direction_next_median=median([angle(a, b) for a, b in zip(ours[fast_next], later[fast_next])]),
                        speed_error_median=median(np.abs(speed - true_speed)),
                        speed_bias_median=median(speed - true_speed),
                        next_error_median=median(error), stays_median=median(stays),
                        beats_stays=share(int((error < stays).sum()), len(part)),
                        same_band=share(int((band(speed, limits) == band(true_speed, limits)).sum()), len(part))))
    return out


def pick_window(summary, max_direction):
    """Shortest window whose next-second median error beats staying and whose median direction error is at most
    max_direction degrees."""
    fit = [r for r in summary if r['next_error_median'] < r['stays_median'] and r['direction_median'] <= max_direction]
    return min(fit, key=lambda r: r['window'], default=None)


def available(present, bad, end, length, max_missing, shortest):
    """Whether a box at `end` gets a displacement: `present` and `bad` are prefix sums over frames (index = frame) of
    the track being boxed and of camera pairs that are invalid or cuts; rules of clip.relaxed_displacements."""
    start = end - length
    low = max(start, 1)
    first = low + int(np.flatnonzero(np.diff(present[low - 1:end + 1]))[0])
    if first > start and (shortest is None or end - first < shortest):
        return False
    if bad[end] - bad[first]:
        return False
    return (end - first + 1) - (present[end] - present[first - 1]) <= max_missing


def coverage_clip(job):
    """Matched player boxes of one clip and how many get a displacement per (max_missing, shortest window) setting."""
    clip, clip_dir, track_file, flow_file, fps, grid, keep, threshold = job
    with np.load(track_file) as data:
        tracks = data['tracks']
    with np.load(flow_file) as data:
        camera = data['camera']
    _, annotated = tracking_frames(clip_dir, 1)
    truth = {int(Path(p).stem): [r for r in rows if r[1] in FIELD and r[3] is not None]
             for p, rows in annotated.items()}
    parts = pieces(tracks, keep)
    matches = frame_matches(tracks, parts, truth, threshold)
    last = int(max(tracks[:, 0].max(), camera[:, 0].max()))
    flags = np.zeros(last + 1, int)
    valid, cut = CAMERA_COLUMNS.index('valid'), CAMERA_COLUMNS.index('cut')
    known = np.zeros(last + 1, bool)
    for r in camera:
        known[int(r[0])] = True
        flags[int(r[0])] = int(r[valid] != 1 or r[cut] != 0)
    flags[~known] = 1
    flags[0] = 0
    bad = np.cumsum(flags)
    ids = tracks[:, 1].astype(int)
    present = {}
    for t in parts:
        boxed = np.zeros(last + 1, int)
        boxed[tracks[ids == t, 0].astype(int)] = 1
        present[t] = np.cumsum(boxed)
    length = round(fps)
    counts = {i: sum(available(present[t], bad, f, length, k, w) for f, t, _ in matches)
              for i, (k, w) in enumerate(grid)}
    return dict(clip=clip, matched=len(matches), counts=counts)


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/clip.yaml')
    parser.add_argument('--limit', type=int, help='first clips of each part only, a smoke test')
    parser.add_argument('--output', type=Path, help='run folder root; default output of the evaluation block')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error('--workers and --limit must be at least 1')
    start = time.perf_counter()
    config = read_yaml(args.config)
    spec = config['evaluation']['velocity_window']
    settings = load_settings(config, ROOT)
    truth = read_yaml(ROOT / config['evaluation']['truth_from'])['truth']
    flow = ROOT / spec['flow_run']
    flow_manifest = json.loads((flow / 'manifest.json').read_text(encoding='utf-8'))
    clips = sorted(c['clip'] for c in flow_manifest['clips'] if c['dataset'] == spec['dataset'])
    clips = clips[:args.limit] if args.limit else clips
    files = {c['clip']: flow / c['file'] for c in flow_manifest['clips']}
    rate = spec['frame_rate']
    lengths = [to_frames(s, rate) for s in spec['windows_s']]
    window_jobs = [(c, ROOT / spec['path'] / c, files[c], settings, truth, lengths) for c in clips]
    cover = spec['coverage']
    tracking, cover_flow = (ROOT / cover[k] for k in ('tracking_run', 'flow_run'))
    run = json.loads((tracking / 'manifest.json').read_text(encoding='utf-8'))
    keep = [int(k) for k, v in run['settings']['model_names'].items() if v in cover['classes']]
    grid = [(k, None if w is None else to_frames(w, rate)) for k, w in product(cover['max_missing'],
                                                                                 cover['min_window_s'])]
    cover_clips = sorted(c['clip'] for c in run['clips'] if c['dataset'] == cover['dataset'])
    cover_clips = cover_clips[:args.limit] if args.limit else cover_clips
    teams_config = read_yaml(ROOT / config['teams_config'])
    cover_jobs = []
    for clip in cover_clips:
        found, _, record, flow_record = check_runs(tracking, cover_flow, clip)
        _, path, fps = clip_source(found, record, teams_config)
        cover_jobs.append((clip, path, tracking / record['file'], cover_flow / flow_record['file'], fps, grid, keep,
                           cover['iou']))
    target = new_run_dir(args.output or ROOT / config['evaluation']['output'])
    manifest = dict(mode='velocity_window', settings=dict(frame=settings, spec=spec, truth=truth, limit=args.limit),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    inputs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json'))
                            for f in (flow, tracking, cover_flow)},
                    arguments={k: str(v) for k, v in vars(args).items()}, clips=dict(windows=clips,
                                                                                     coverage=len(cover_clips)),
                    definitions=dict(
                        moments='end frames 1 + longest window, then every longest window, with the next second in '
                                'the clip and view axes from the true positions',
                        ours='clip.build_frame velocity from the annotated boxes: feet displacement without the camera '
                             'over the window through the local ground map of the end frame (side, away)',
                        true='true pitch move over the same window per second, in the view axes of the end frame',
                        next='true pitch move over the following horizon; next_error: our velocity times the horizon '
                             'against it; stays: its length',
                        direction='median angle between ours and the true window velocity for true speeds of at '
                                  'least min_speed; direction_next: against the next-second move',
                        coverage='our player-class boxes matched to annotated player and goalkeeper boxes (IoU, one '
                                 'to one) on SoccerNet Tracking train, with a displacement under (max_missing, '
                                 'shortest window) as clip.relaxed_displacements; setting (0, None) is the default'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            windows = list(pool.map(window_clip, window_jobs))
            covered = list(pool.map(coverage_clip, cover_jobs))
        rows = [r for w in windows for r in w['rows']]
        write_csv(target / 'windows.csv', tidy(rows), list(rows[0]))
        common = defaultdict(set)
        for r in rows:
            common[r['clip'], r['end'], r['track']].add(r['window'])
        both = {k for k, v in common.items() if len(v) == len(lengths)}
        summary = [dict(kind='window', sample='all', **r)
                   for r in window_summary(rows, lengths, settings['limits'], settings['horizon'], spec['min_speed'])]
        summary += [dict(kind='window', sample='common', **r) for r in window_summary(
            [r for r in rows if (r['clip'], r['end'], r['track']) in both], lengths, settings['limits'],
            settings['horizon'], spec['min_speed'])]
        best = pick_window([r for r in summary if r['sample'] == 'common'], spec['max_direction_deg'])
        matched = sum(c['matched'] for c in covered)
        for i, (k, w) in enumerate(grid):
            total = sum(c['counts'][i] for c in covered)
            summary.append(dict(kind='coverage', max_missing=k, min_window_frames=w, matched=matched,
                                with_displacement=total, share=share(total, matched)))
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        manifest.update(complete=True, picked=best and dict(window=best['window'], seconds=best['seconds']),
                        skipped={w['clip']: w['skipped'] for w in windows},
                        files={f: sha256(target / f) for f in ('windows.csv', 'summary.csv')})
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print('Picked:', json.dumps(tidy(manifest['picked'])))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
