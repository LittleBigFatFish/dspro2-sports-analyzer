"""Camera movement per frame pair and movement per track from optical flow; CPU only, no model is loaded.

Source annotated: SoccerNet GSR clips with their annotated boxes. Source tracks: the clips of a run of
scripts/run_tracking.py, masked with its stored detections and measured on its tracks.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_team_split import source_record
from scripts.run_tracking import clip_frames, shown
from sports_analyzer import gsr
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import CAMERA_COLUMNS, MOTION_COLUMNS, clip_flow
from sports_analyzer.soccernet import clip_box
from sports_analyzer.tracking import read_frames, read_video

CODE = ('scripts/run_flow.py', 'sports_analyzer/flow.py', 'sports_analyzer/analytics.py', 'sports_analyzer/gsr.py',
        'sports_analyzer/tracking.py', 'scripts/run_tracking.py')
# Annotated roles masked and measured; cls is the index in gsr.ROLES.
ROLES = ('player', 'goalkeeper', 'referee')
CREDIT = dict(library='OpenCV (Apache 2.0)', corners='Shi and Tomasi, good features to track',
              sparse='Lucas and Kanade, pyramidal implementation by Bouguet',
              check='Kalal, Mikolajczyk and Matas, forward-backward error', fit='Fischler and Bolles, RANSAC',
              dense='Kroeger et al., DIS optical flow', labels='SoccerNet Game State Reconstruction (GSR)')


def labelled_boxes(clip_dir):
    """GSR clip and (frame, label row, xyxy clipped to the image) of its annotated players, goalkeepers and referees."""
    clip = gsr.read_clip(clip_dir)
    images = {i['image_id']: i for i in clip['images']}
    boxes = []
    for row in clip['rows']:
        image = images[row['image_id']]
        if row['role'] in ROLES:
            xyxy, _ = clip_box(row['x'], row['y'], row['w'], row['h'], image['width'], image['height'])
            if xyxy is not None:
                boxes.append((image['frame'], row, xyxy))
    return clip, boxes


def annotated_boxes(clip_dir):
    """Rows track, cls, x1, y1, x2, y2 per frame of the annotated players, goalkeepers and referees, clipped."""
    frames = defaultdict(list)
    for frame, row, xyxy in labelled_boxes(clip_dir)[1]:
        frames[frame].append((row['track'], gsr.ROLES.index(row['role']), *xyxy))
    return {f: np.array(rows, float) for f, rows in frames.items()}


def per_frame(rows, columns):
    return {int(f): rows[rows[:, 0] == f][:, columns] for f in np.unique(rows[:, 0])}


def run_clip(job):
    """Flow over one clip; writes <dataset>/<clip>.npz and .json under the run folder and returns the record."""
    dataset, clip, form, path, tracks_file, settings, dense, target = job
    out = Path(target) / dataset / f'{clip}.npz'
    out.parent.mkdir(exist_ok=True)
    extra, stored = {}, None
    if tracks_file is None:
        boxes = annotated_boxes(path)
        masks = {f: rows[:, 2:] for f, rows in boxes.items()}
    else:
        with np.load(tracks_file) as data:
            boxes, masks = per_frame(data['tracks'], [1, 2, 3, 4, 5, 6]), per_frame(data['detections'], [2, 3, 4, 5])
            stored = tuple(data['shape'].tolist())
        extra = dict(tracks_file=shown(tracks_file), tracks_sha256=sha256(tracks_file))
    start = time.perf_counter()
    frames = read_video(path) if form == 'video' else read_frames(clip_frames(form, path)[1])
    camera, motion, shape = clip_flow(frames, masks, boxes, settings, dense if dense['enabled'] else None)
    seconds = time.perf_counter() - start
    if stored is not None and stored != tuple(shape):
        raise ValueError(f'{dataset} {clip}: frames of size {shape}, the tracking run has {stored}')
    temporary = out.with_name(f'{out.stem}.tmp.npz')
    np.savez_compressed(temporary, camera=camera, motion=motion, shape=np.array(shape))
    os.replace(temporary, out)
    column = lambda name: camera[:, CAMERA_COLUMNS.index(name)]
    record = dict(dataset=dataset, clip=clip, frames=len(camera) + 1, pairs=len(camera),
                  valid_pairs=int(column('valid').sum()), cuts=int(column('cut').sum()),
                  tracks=len(np.unique(motion[:, 1])), seconds=round(seconds, 2),
                  fps=round((len(camera) + 1) / seconds, 1), file=out.relative_to(target).as_posix(),
                  sha256=sha256(out), **extra)
    out.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                opencv_threads=cv2.getNumThreads(), pyyaml=yaml.__version__, device='cpu', cpu_count=os.cpu_count(),
                platform=platform.platform())


def annotated_jobs(datasets, names, args):
    jobs = []
    for name in names:
        if datasets[name]['format'] != 'gsr':
            raise ValueError(f'{name}: source annotated reads GSR clips only, not {datasets[name]["format"]}')
        dirs = [d for d in gsr.clip_dirs(ROOT / datasets[name]['path']) if not args.clips or d.name in args.clips]
        jobs += [(name, d.name, 'gsr', str(d), None) for d in dirs[:args.limit]]
    return jobs


def tracks_jobs(run_manifest, names, args):
    """Clips of the tracking run; image folders are found with the dataset paths of the run's teams config."""
    teams = yaml.safe_load((ROOT / run_manifest['teams_config']).read_text(encoding='utf-8'))['datasets']
    jobs = []
    for name in names:
        clips = [c for c in run_manifest['clips']
                 if c['dataset'] == name and (not args.clips or c['clip'] in args.clips)]
        for c in clips[:args.limit]:
            if 'video' in c:
                jobs.append((name, c['clip'], 'video', str(ROOT / c['video']), str(args.run / c['file'])))
            else:
                path = ROOT / run_manifest['sources'][name]['path'] / c['clip']
                jobs.append((name, c['clip'], teams[name]['format'], str(path), str(args.run / c['file'])))
    return jobs


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/flow.yaml')
    parser.add_argument('--source', choices=('annotated', 'tracks'), default='annotated')
    parser.add_argument('--run', type=Path, help='run folder of scripts/run_tracking.py, for --source tracks')
    parser.add_argument('--datasets', nargs='+', help='dataset names; default all from the config, or all of the run')
    parser.add_argument('--clips', nargs='+', help='clip names; default all')
    parser.add_argument('--limit', type=int, help='first n clips per dataset only, for a trial')
    parser.add_argument('--dense', action='store_true', help='also DIS dense flow in the track boxes')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if (args.source == 'tracks') != (args.run is not None):
        parser.error('--run goes with --source tracks, and only there')
    args.run = args.run and args.run.resolve()
    if args.run and not (args.run / 'manifest.json').is_file():
        parser.error(f'no manifest.json in {shown(args.run)}')
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    dense = dict(config['dense'], enabled=args.dense or config['dense']['enabled'])
    run_manifest = json.loads((args.run / 'manifest.json').read_text(encoding='utf-8')) if args.run else None
    available = run_manifest['sources'] if run_manifest else config['datasets']
    names = args.datasets or list(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(available)}')
    if run_manifest:
        if not run_manifest.get('complete'):
            raise ValueError(f'{shown(args.run)} is not complete')
        jobs = tracks_jobs(run_manifest, names, args)
        classes = run_manifest['settings']['model_names']
        sources = {n: run_manifest['sources'][n] for n in names}
    else:
        jobs = annotated_jobs(config['datasets'], names, args)
        classes = {gsr.ROLES.index(r): r for r in ROLES}
        sources = {n: dict(source_record(config['datasets'][n]), title=config['datasets'][n]['title'],
                           use=config['datasets'][n]['use']) for n in names}
    if not jobs:
        raise ValueError(f'No clips of {names} selected')
    target = new_run_dir(args.output or ROOT / config['output'])
    settings = dict(camera=config['camera'], dense=dense, source=args.source, classes=classes,
                    columns=dict(camera=list(CAMERA_COLUMNS), motion=list(MOTION_COLUMNS)))
    manifest = dict(settings=settings, complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources=sources, arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        frame='frames from 1; a pair row carries its later frame c, the earlier one is c - 1',
                        matrix='m00..m12: 2x3 matrix taking a full-resolution pixel of frame c - 1 to frame c; the '
                               'identity on invalid or cut pairs',
                        motion='dx_box, dy_box: feet point (bottom centre of the box) of frame c minus that of c - 1; '
                               'dx_cam, dy_cam: matrix applied to the earlier feet point minus that point; the '
                               'movement without the camera is box minus cam',
                        dense='median over the box core in frame c - 1 of DIS flow minus the flow of the matrix, '
                              'full-resolution pixels; NaN when dense is off or the core is too small',
                        shot='0 at the first frame, one more after every pair flagged as cut',
                        boxes='annotated: player, goalkeeper and referee boxes clipped to the image, masked and '
                              'measured; tracks: every stored detection masked, every stored track measured',
                        residual_px='median distance of the RANSAC inliers to their predicted position, '
                                    'full-resolution pixels'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    if run_manifest:
        manifest.update(tracking_run=shown(args.run), tracking_manifest_sha256=sha256(args.run / 'manifest.json'),
                        tracking_settings=run_manifest['settings'])
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    clips = []
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            work = [(*job, config['camera'], dense, str(target)) for job in jobs]
            for i, record in enumerate(pool.map(run_clip, work), 1):
                clips.append(record)
                print(f'{i}/{len(jobs)} {record["dataset"]} {record["clip"]}: {record["pairs"]} pairs, '
                      f'{record["valid_pairs"]} valid, {record["cuts"]} cuts, {record["tracks"]} tracks, '
                      f'{record["fps"]} fps', flush=True)
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        frames, seconds = sum(c['frames'] for c in clips), sum(c['seconds'] for c in clips)
        manifest.update(complete=len(clips) == len(jobs) and 'error' not in manifest, clips=clips, frames=frames,
                        clip_seconds=round(seconds, 1), fps=round(frames / max(seconds, 1e-9), 1),
                        seconds_this_call=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat(),
                        timing='clip seconds: image reading and flow of all pairs in one worker process, without label '
                               'reading and saving; clips run side by side in the workers')
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Flow:', shown(target), f'{frames} frames in {seconds:.0f} s, {manifest["fps"]} fps', flush=True)


if __name__ == '__main__':
    main()
