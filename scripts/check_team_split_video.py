"""Team split per clip and per tracked player on video without team labels, with sheets for an eye check; no accuracy.

Reads a run of scripts/run_tracking.py on a video dataset; CPU only, no model is loaded.
An explicitly selected single-shot clip can also produce a possession estimate.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import platform
import random
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import utc_folder, write_csv
from scripts.check_team_split_stills import COLOURS, draw_sheet
from scripts.evaluate_tracked_teams import by_frame
from scripts.run_tracking import shown
from sports_analyzer.analytics import feet, supported_ball_centres, video_possession
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.sportsaction import read_frames
from sports_analyzer.teams import frame_positions, grass_hue, mark_outliers, outsider_teams, shirt_feature, \
    small_group, track_features

KINDS = (0, 1, 'neither', None)
KIND_NAMES = {0: 'group_0', 1: 'group_1', 'neither': 'neither', None: 'no_feature'}
LEGEND = {0: 'group 0 magenta', 1: 'group 1 yellow', 'neither': 'neither grey', None: 'no feature grey'}
SUFFIX = {0: '', 1: '', 'neither': ' n', None: ' -'}
CLIP_COLUMNS = ['video', 'source', 'frames', 'pred_tracks', 'split_tracks', 'featured_tracks', 'group_0_tracks',
                'group_1_tracks', 'keeper_tracks', 'neither_tracks', 'no_feature_tracks', 'track_boxes',
                'share_boxes_group_0', 'share_boxes_group_1', 'share_boxes_neither', 'share_boxes_no_feature',
                'smaller_group_share', 'warning', 'sampled']
SUMMARY_COLUMNS = ['dataset', 'clips', 'frames', 'pred_tracks', 'track_boxes', 'warnings', 'share_warning',
                   'share_boxes_teams', 'share_boxes_neither', 'share_boxes_no_feature', 'median_tracks',
                   'median_featured_tracks', 'median_smaller_group_share']
SAMPLE_COLUMNS = ['index', 'sheet', 'video', 'source', 'frames', 'sheet_frames', 'pred_tracks', 'group_0_tracks',
                  'group_1_tracks', 'neither_tracks', 'no_feature_tracks', 'smaller_group_share', 'warning']
CODE = ('scripts/check_team_split_video.py', 'scripts/check_team_split_stills.py', 'scripts/evaluate_tracked_teams.py',
        'scripts/run_tracking.py', 'sports_analyzer/teams.py', 'sports_analyzer/sportsaction.py',
        'scripts/build_gsr_view.py', 'sports_analyzer/dataset_preparation.py')


def split_tracks(tracks, split_ids):
    """Tracks whose most frequent class is one of `split_ids`, as in evaluate_tracked_teams."""
    ids = np.unique(tracks[:, 1].astype(int)).tolist()
    return {t for t in ids if Counter(tracks[tracks[:, 1] == t, 2].astype(int).tolist()).most_common(1)[0][0]
            in split_ids}


def feature_frames(tracks, step):
    """Frames with track boxes at which shirt features are read: every `step`-th frame from frame 1."""
    return {int(f) for f in np.unique(tracks[:, 0]) if (int(f) - 1) % step == 0}


def video_split(tracks, split, images, step, teams_config):
    """Team split of evaluate_tracked_teams on decoded frames {frame: BGR image} instead of image files."""
    feature, samples, boxes = teams_config['feature'], [], []
    for frame, rows in sorted(by_frame(tracks).items()):
        rows = [r for r in rows.tolist() if int(r[1]) in split]
        if (frame - 1) % step or not rows:
            continue
        image = images[frame]
        grass = grass_hue(image, feature) if feature.get('grass') else None
        for row in rows:
            samples.append((int(row[1]), shirt_feature(image, tuple(row[3:7]), feature, grass)))
            boxes.append((frame, int(row[1]), tuple(row[3:7])))
    features = track_features(samples)
    assignment, marked = mark_outliers(features, teams_config['outliers']['limit'], teams_config['outliers']['rounds'])
    outsiders = outsider_teams(features, assignment, marked, frame_positions(boxes), teams_config['keeper'])
    return features, assignment, marked, {**assignment, **{t: g for t, g in outsiders.items() if g is not None}}


def track_labels(tracks, split, features, teams):
    """0 or 1 for tracks with a team, 'neither' for featured split tracks without one, None for the rest."""
    return {t: teams[t] if t in teams else 'neither' if t in split and t in features else None for t in tracks}


def clip_counts(tracks, labels, assignment, threshold):
    """Tracks and share of track boxes per kind, and the smaller group of the two-group split with its warning."""
    ids, counts = np.unique(tracks[:, 1].astype(int), return_counts=True)
    boxes = dict(zip(ids.tolist(), counts.tolist()))
    total = sum(boxes.values())
    row = dict(pred_tracks=len(boxes), track_boxes=total)
    for k in KINDS:
        members = [t for t in boxes if labels.get(t) == k]
        row[f'{KIND_NAMES[k]}_tracks'] = len(members)
        row[f'share_boxes_{KIND_NAMES[k]}'] = round(sum(boxes[t] for t in members) / max(total, 1), 5)
    share, warning = small_group(assignment, threshold)
    return dict(row, smaller_group_share=round(share, 4), warning=int(warning))


def sheet_frames(frames, last, positions):
    """Frame nearest to each position (fraction of the clip) among `frames`, all frames 1..last if there are none."""
    candidates = np.array(sorted(frames) or range(1, last + 1))
    return [int(candidates[np.abs(candidates - (1 + p * (last - 1))).argmin()]) for p in positions]


def sample_clips(names, n, seed):
    """Seeded sample of clip names, sorted."""
    names = sorted(names)
    return sorted(random.Random(seed).sample(names, min(n, len(names))))


def band(width, items, scale):
    """Black legend band with (text, BGR colour) items in one line."""
    out = np.zeros((int(48 * scale), width, 3), np.uint8)
    x, thick = int(10 * scale), max(1, round(2 * scale))
    for text, colour in items:
        cv2.putText(out, text, (x, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] + int(30 * scale)
    return out


def draw_frame(image, rows, labels, sheet, caption):
    """One frame: boxes in the group colours of draw_sheet, the track id above each box, a legend band below."""
    ids = [int(r[1]) for r in rows]
    kinds = [labels.get(t) for t in ids]
    groups = [k if k in (0, 1) else None for k in kinds]
    drawn, factor = draw_sheet(image, [tuple(r[3:7]) for r in rows], groups, sheet, caption)
    canvas = drawn[:image.shape[0] * factor]
    width = canvas.shape[1]
    font = sheet['label_scale'] * max(1, width / 1280)
    for row, track, kind, group in zip(rows, ids, kinds, groups):
        x, y = int(round(row[3] * factor)), int(round(row[4] * factor)) - 6
        cv2.putText(canvas, f'{track}{SUFFIX[kind]}', (x, max(y, 12)), cv2.FONT_HERSHEY_SIMPLEX, font,
                    COLOURS[group], 1, cv2.LINE_AA)
    items = [(caption, (255, 255, 255))] + [(f'{LEGEND[k]}: {kinds.count(k)}', COLOURS[k if k in (0, 1) else None])
                                           for k in KINDS]
    return np.vstack([canvas, band(width, items, max(0.55, width / 1900))]), factor


def clip_sheet(images, tracks, labels, sheet, title):
    """The sheet frames of a clip stacked from top to bottom."""
    frames = by_frame(tracks)
    parts = [draw_frame(images[f], frames.get(f, np.empty((0, 8))).tolist(), labels, sheet,
                        f'{title} f{f}')[0] for f in sorted(images)]
    width = max(p.shape[1] for p in parts)
    gap = np.full((8, width, 3), 255, np.uint8)
    return np.vstack([x for p in parts for x in (np.pad(p, ((0, 0), (0, width - p.shape[1]), (0, 0))), gap)][:-1])


def process_clip(job):
    record, run, step, teams_config, split_ids, threshold, sheet_job, *options = job
    npz, video = run / record['file'], ROOT / record['video']
    if sha256(npz) != record['sha256'] or sha256(video) != record['video_sha256']:
        raise ValueError(f'{record["clip"]}: tracks or video differ from the tracking run')
    possession = options[0] if options else None
    with np.load(npz) as arrays:
        tracks = arrays['tracks']
        if possession:
            if 'balls' not in arrays or 'shape' not in arrays:
                raise ValueError(f'{record["clip"]}: tracking run has no ball boxes or frame shape')
            balls, shape = arrays['balls'], arrays['shape']
    split = split_tracks(tracks, split_ids)
    wanted = feature_frames(tracks, step)
    chosen = sheet_frames(set(np.unique(tracks[:, 0]).astype(int).tolist()), record['frames'], sheet_job['positions']) \
        if sheet_job else []
    images, decoded = read_frames(video, wanted | set(chosen))
    if decoded != record['frames'] or set(images) != wanted | set(chosen):
        raise ValueError(f'{record["clip"]}: {decoded} frames decoded, the tracking run has {record["frames"]}')
    features, assignment, marked, teams = video_split(tracks, split, images, step, teams_config)
    labels = track_labels(np.unique(tracks[:, 1].astype(int)).tolist(), split, features, teams)
    if possession:
        capture = cv2.VideoCapture(str(video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f'{record["clip"]}: no usable source frame rate')
        finally:
            capture.release()
        result = possession_result(record['frames'], tracks, split, labels, balls, shape, fps, possession)
        result.update(clip=record['clip'], source_fps=fps,
                      timebase='one-based source frame; time zero at first frame',
                      scope='single-shot CFR video estimate; groups are clip-local',
                      tracks_sha256=record['sha256'], settings=possession['settings'])
        possession['file'].write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    row = dict(video=record['clip'], source=record['game'], frames=record['frames'], split_tracks=len(split),
               featured_tracks=len(features), keeper_tracks=len(teams) - len(assignment),
               **clip_counts(tracks, labels, assignment, threshold), sampled=int(bool(sheet_job)))
    if sheet_job:
        drawn = clip_sheet({f: images[f] for f in chosen}, tracks, labels, sheet_job['sheet'], sheet_job['title'])
        if not cv2.imwrite(sheet_job['path'], drawn, [cv2.IMWRITE_JPEG_QUALITY, sheet_job['sheet']['jpeg_quality']]):
            raise OSError(f'could not write {sheet_job["path"]}')
    return row, chosen


def possession_result(count, tracks, split, labels, balls, shape, fps, options):
    settings = options['settings']
    grouped_players = by_frame(tracks)
    grouped_balls = by_frame(balls)
    height, width = map(int, shape)
    if height <= 0 or width <= 0 or not np.isfinite(balls).all() or not np.isfinite(tracks).all():
        raise ValueError('Invalid track boxes, ball boxes or frame dimensions')
    centres = supported_ball_centres(
        [[(row[1:5], row[5]) for row in grouped_balls.get(f, ())]
         for f in range(1, count + 1)],
        settings['ball_confidence'], settings['ball_max_step_fraction'] * math.hypot(width, height))
    team_names = {0: 'team_1', 1: 'team_2'}
    frames = []
    for f, ball in enumerate(centres, 1):
        players = []
        for row in grouped_players.get(f, ()):
            track_id = int(row[1])
            if track_id in split:
                position, box_height = feet(row[3:7])
                if box_height > 0:
                    players.append(dict(id=track_id, role='player', position=position,
                                        height=box_height, team=team_names.get(labels.get(track_id))))
        frames.append(dict(frame=f, ball=ball, players=players))
    result = video_possession(frames, fps, settings['radius'], settings['hold'])
    result['team_tracks'] = {str(t): team_names.get(labels.get(t)) for t in sorted(split)}
    result['frames_with_accepted_ball'] = sum(ball is not None for ball in centres)
    return result


def summarise(dataset, rows):
    total = sum(r['track_boxes'] for r in rows)
    share = lambda key: round(sum(r[key] * r['track_boxes'] for r in rows) / max(total, 1), 5)
    warnings = sum(r['warning'] for r in rows)
    return dict(dataset=dataset, clips=len(rows), frames=sum(r['frames'] for r in rows),
                pred_tracks=sum(r['pred_tracks'] for r in rows), track_boxes=total, warnings=warnings,
                share_warning=round(warnings / max(len(rows), 1), 4),
                share_boxes_teams=round(share('share_boxes_group_0') + share('share_boxes_group_1'), 5),
                share_boxes_neither=share('share_boxes_neither'), share_boxes_no_feature=share('share_boxes_no_feature'),
                median_tracks=float(np.median([r['pred_tracks'] for r in rows])),
                median_featured_tracks=float(np.median([r['featured_tracks'] for r in rows])),
                median_smaller_group_share=float(np.median([r['smaller_group_share'] for r in rows])))


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/teams_video.yaml')
    parser.add_argument('--run', type=Path, help='tracking run folder; default run from the config')
    parser.add_argument('--dataset', help='tracking source name, e.g. local_video; defaults to the config')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--possession-clip', help='Estimate possession for one reviewed single-shot CFR clip by clip id')
    args = parser.parse_args()
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    tracking_path = ROOT / config['tracking_config']
    tracking = yaml.safe_load(tracking_path.read_text(encoding='utf-8'))
    teams_path = ROOT / tracking['teams_config']
    teams_config = yaml.safe_load(teams_path.read_text(encoding='utf-8'))
    scoring, threshold, dataset = tracking['scoring'], teams_config['warning_share'], args.dataset or config['dataset']
    run = args.run or ROOT / config['run']
    run_manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    if not run_manifest.get('complete') or dataset not in run_manifest['sources']:
        raise ValueError(f'{shown(run)}: not a finished tracking run of {dataset}')
    names = {int(k): v for k, v in run_manifest['settings']['model_names'].items()}
    split_ids = [k for k, v in names.items() if v in scoring['split_classes']]
    if len(split_ids) != len(scoring['split_classes']):
        raise ValueError(f'Split classes {scoring["split_classes"]} not all in the model classes {names}')
    records = [c for c in run_manifest['clips'] if c['dataset'] == dataset]
    if not records or any('video' not in r or 'video_sha256' not in r for r in records):
        raise ValueError(f'{shown(run)}: {dataset!r} has no usable video records')
    if args.possession_clip:
        records = [r for r in records if r['clip'] == args.possession_clip]
        if len(records) != 1:
            raise ValueError(f'Expected exactly one clip named {args.possession_clip!r} in {dataset!r}')
    chosen = sample_clips([r['clip'] for r in records], config['sample']['clips'], config['sample']['seed'])
    target = utc_folder(args.output or ROOT / config['output'])
    (target / 'sheets').mkdir()
    sheets = {clip: f'sheets/{dataset}_{i:02d}_{clip}.jpg' for i, clip in enumerate(chosen, 1)}
    jobs = [(r, run, scoring['feature_step'], teams_config, split_ids, threshold,
             dict(path=str(target / sheets[r['clip']]), positions=config['positions'], sheet=config['sheet'],
                  title=f'{chosen.index(r["clip"]) + 1:02d} {r["clip"]}') if r['clip'] in sheets else None)
            for r in records]
    if args.possession_clip:
        analytics_path = ROOT / 'configs/analytics.yaml'
        image = yaml.safe_load(analytics_path.read_text(encoding='utf-8'))['image']
        try:
            settings = dict(radius=image['radius'], hold=image['hold'],
                            ball_confidence=config['possession']['ball_confidence'],
                            ball_max_step_fraction=config['possession']['ball_max_step_fraction'])
        except KeyError as exc:
            raise ValueError(f'{args.config}: missing possession setting {exc}') from exc
        jobs = [(*jobs[0], dict(file=target / 'possession.json', settings=settings))]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(process_clip, jobs))
    rows = [row for row, _ in results]
    samples = [dict({k: row[k] for k in SAMPLE_COLUMNS if k in row}, index=chosen.index(row['video']) + 1,
                    sheet=sheets[row['video']], sheet_frames=' '.join(map(str, frames)))
               for row, frames in results if row['video'] in sheets]
    samples.sort(key=lambda s: s['index'])
    summary = summarise(dataset, rows)
    write_csv(target / 'clips.csv', rows, CLIP_COLUMNS)
    write_csv(target / 'summary.csv', [summary], SUMMARY_COLUMNS)
    write_csv(target / 'sample.csv', samples, SAMPLE_COLUMNS)
    manifest = dict(kind='visual review of predicted tracks without team ground truth',
                    settings=dict(dataset=dataset, feature_step=scoring['feature_step'],
                                  split_classes=scoring['split_classes'], split_class_ids=split_ids,
                                  warning_share=threshold, feature=teams_config['feature'],
                                  outliers=teams_config['outliers'], keeper=teams_config['keeper'],
                                  per_track=True, sample=config['sample'], positions=config['positions'],
                                  sheet=config['sheet'],
                                  colours={LEGEND[k]: list(COLOURS[k if k in (0, 1) else None]) for k in KINDS},
                                  labels='track id above each box; suffix n: neither team, suffix -: no feature'),
                    definitions=dict(
                        group='team 0 or 1 of the split, goalkeepers put into a group by the keeper rule included',
                        neither='track with a shirt feature left out by the neither-team rule and given no team by '
                                'the keeper rule',
                        no_feature='track without a shirt feature at the sampled frames (or outside the split classes)',
                        shares='share of all predicted track boxes of the clip',
                        smaller_group_share='share of the split tracks (before the keeper rule) in the smaller group; '
                                            'warning when under warning_share'),
                    seed=config['sample']['seed'],
                    tracking_run=dict(run=shown(run), manifest_sha256=sha256(run / 'manifest.json'),
                                      settings=run_manifest['settings'], clips=len(records),
                                      frames=sum(r['frames'] for r in records)),
                    configs={shown(args.config): sha256(args.config), config['tracking_config']: sha256(tracking_path),
                             tracking['teams_config']: sha256(teams_path)},
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(),
                    arguments={k: str(v) for k, v in vars(args).items()}, python=platform.python_version(),
                    numpy=np.__version__, opencv=cv2.__version__, pyyaml=yaml.__version__, device='cpu',
                    platform=platform.platform(), created_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=round(time.perf_counter() - start, 1), source=run_manifest['sources'][dataset],
                    credit=run_manifest.get('credit'),
                    files={n: sha256(target / n) for n in ('clips.csv', 'summary.csv', 'sample.csv')})
    if args.possession_clip:
        manifest['configs']['configs/analytics.yaml'] = sha256(analytics_path)
        manifest['code_sha256']['sports_analyzer/analytics.py'] = sha256(ROOT / 'sports_analyzer/analytics.py')
        manifest['files']['possession.json'] = sha256(target / 'possession.json')
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)
    print('Report:', shown(target))


if __name__ == '__main__':
    main()
