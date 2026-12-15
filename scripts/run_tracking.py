"""Detector plus ByteTrack over every frame of the clips with team labels; tracks and ball boxes per clip, a manifest.

Clips already written to the run folder are skipped, so `--resume <run folder>` continues a stopped run.
Video datasets (video_datasets in the config, run with --datasets) are decoded in order from frame 1.
Use --video for a single local clip without dataset annotations.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib.metadata import version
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
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))

from scripts.build_gsr_view import utc_folder
from scripts.evaluate_team_split import source_record
from sports_analyzer import gsr, soccernet, sportsaction
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.tracking import (BALL_COLUMNS, DETECTION_COLUMNS, TRACK_COLUMNS, ball_id, check_confidence,
                                      check_lap, class_ids, load_model, new_tracker, read_frames, read_video,
                                      track_clip, tracker_settings)

CODE = ('scripts/run_tracking.py', 'sports_analyzer/tracking.py', 'sports_analyzer/soccernet.py',
        'sports_analyzer/gsr.py', 'sports_analyzer/sportsaction.py')
LOCAL_VIDEO = 'local_video'
CREDIT = dict(method='ByteTrack, as shipped with Ultralytics (ultralytics.trackers.byte_tracker.BYTETracker)',
              citation='Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022',
              repository='https://github.com/ifzhang/ByteTrack')


def shown(path):
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def clip_frames(form, clip_dir):
    """Game, (frame, image path) for every frame in order, and (height, width)."""
    if form == 'tracking':
        clip = soccernet.read_clip(clip_dir)
        frames = [(f, clip['image_dir'] / f'{f:06d}{clip["extension"]}') for f in range(1, clip['length'] + 1)]
        return clip['game'], frames, (clip['height'], clip['width'])
    clip = gsr.read_clip(clip_dir)
    images = sorted(clip['images'], key=lambda i: i['frame'])
    return clip['game'], [(i['frame'], clip['image_dir'] / i['file_name']) for i in images], \
        (images[0]['height'], images[0]['width'])


def video_files(spec):
    """(video path, annotated frame count) of the dataset's videos of one split and sport, sorted."""
    gt = sportsaction.load_annotations(ROOT / spec['annotations'])
    videos = sportsaction.split_videos(gt, spec['videos'], spec['sport'])
    files = [(ROOT / spec['path'] / f'{v}.mp4', gt['nframes'][v]) for v in videos]
    missing = [shown(p) for p, _ in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} videos missing, e.g. {missing[0]}')
    return files


def counted(frames, seen):
    """Passes (frame, image) pairs through and keeps (frame, (height, width)) of each in `seen`."""
    for frame, image in frames:
        seen.append((frame, image.shape[:2]))
        yield frame, image


def run_video(model, tracker, detector, classes, ball, job, target):
    """run_clip for a video file: frames are decoded in order, the record also holds the video and its hash."""
    dataset, _, path, annotated = job
    out = target / dataset / f'{path.stem}.npz'
    record_path = out.with_suffix('.json')
    if out.is_file() and record_path.is_file():
        return json.loads(record_path.read_text(encoding='utf-8')), True
    out.parent.mkdir(exist_ok=True)
    seen = []
    start = time.perf_counter()
    tracks, detections, balls = track_clip(model, counted(read_video(path), seen), detector, classes, tracker, ball)
    seconds = time.perf_counter() - start
    shapes = {s for _, s in seen}
    if not seen or len(shapes) != 1:
        raise ValueError(f'{shown(path)}: {len(seen)} frames decoded, sizes {sorted(shapes)}')
    temporary = out.with_name(f'{out.stem}.tmp.npz')
    np.savez_compressed(temporary, tracks=tracks, detections=detections, balls=balls, shape=np.array(seen[0][1]))
    os.replace(temporary, out)
    game = None if dataset == LOCAL_VIDEO else sportsaction.source_video(f'{path.parent.name}/{path.stem}')
    record = dict(dataset=dataset, clip=path.stem, game=game,
                  frames=len(seen), first_frame=seen[0][0], last_frame=seen[-1][0], annotated_frames=annotated,
                  tracks=len(np.unique(tracks[:, 1])), track_boxes=len(tracks), detections=len(detections),
                  balls=len(balls), seconds=round(seconds, 2), fps=round(len(seen) / seconds, 1),
                  file=out.relative_to(target).as_posix(), sha256=sha256(out), video=shown(path),
                  video_sha256=sha256(path))
    record_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record, False


def annotation_record(spec):
    """Annotation file, split and sport of a video dataset; empty for the image-folder datasets."""
    if 'annotations' not in spec:
        return {}
    return dict(annotations=spec['annotations'], annotations_sha256=sha256(ROOT / spec['annotations']),
                videos=spec['videos'], sport=spec['sport'], format=spec['format'])


def checked_weights(path, manifest):
    """sha256 of the weights, listed by file name in models/MANIFEST.json or by path in a training run manifest."""
    digest = sha256(path)
    files = json.loads(manifest.read_text(encoding='utf-8'))['files']
    if isinstance(files, dict):
        path, folder = path.resolve(), manifest.resolve().parent
        listed = files.get(path.relative_to(folder).as_posix()) if path.is_relative_to(folder) else None
    else:
        listed = {f['file']: f['sha256'] for f in files}.get(path.name)
    if listed != digest:
        raise ValueError(f'{shown(path)}: sha256 {digest} does not match {shown(manifest)} ({listed})')
    return digest


def environment(device):
    import torch
    import ultralytics
    gpu = str(device) != 'cpu' and torch.cuda.is_available()
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), ultralytics=ultralytics.__version__, lap=version('lap'),
                numpy=np.__version__, opencv=cv2.__version__, pyyaml=yaml.__version__, device=str(device),
                gpu=torch.cuda.get_device_name(int(device)) if gpu else None, platform=platform.platform(),
                env={k: os.environ.get(k) for k in ('YOLO_OFFLINE', 'YOLO_AUTOINSTALL', 'YOLO_CONFIG_DIR')})


def run_clip(model, tracker, detector, classes, ball, job, target):
    dataset, form, clip_dir = job
    out = target / dataset / f'{clip_dir.name}.npz'
    record_path = out.with_suffix('.json')
    if out.is_file() and record_path.is_file():
        return json.loads(record_path.read_text(encoding='utf-8')), True
    out.parent.mkdir(exist_ok=True)
    game, frames, shape = clip_frames(form, clip_dir)
    start = time.perf_counter()
    tracks, detections, balls = track_clip(model, read_frames(frames), detector, classes, tracker, ball)
    seconds = time.perf_counter() - start
    temporary = out.with_name(f'{out.stem}.tmp.npz')
    np.savez_compressed(temporary, tracks=tracks, detections=detections, balls=balls, shape=np.array(shape))
    os.replace(temporary, out)
    record = dict(dataset=dataset, clip=clip_dir.name, game=game, frames=len(frames), first_frame=frames[0][0],
                  last_frame=frames[-1][0], tracks=len(np.unique(tracks[:, 1])), track_boxes=len(tracks),
                  detections=len(detections), balls=len(balls), seconds=round(seconds, 2),
                  fps=round(len(frames) / seconds, 1), file=out.relative_to(target).as_posix(), sha256=sha256(out))
    record_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record, False


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tracking.yaml')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--datasets', nargs='+', help='dataset names; default all from the config')
    inputs.add_argument('--video', type=Path, help='single local clip; no dataset annotations required')
    parser.add_argument('--limit', type=int, help='first n clips per dataset only, for a trial')
    parser.add_argument('--resume', type=Path, help='existing run folder; clips already written are skipped')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    args = parser.parse_args()
    if args.video is not None and (args.resume is not None or args.limit is not None):
        parser.error('--video starts a new single-clip run; omit --resume and --limit')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    teams_path = ROOT / config['teams_config']
    jobs = []
    if args.video is not None:
        path = args.video.resolve()
        if not path.is_file():
            parser.error(f'Local video does not exist: {path}')
        jobs.append((LOCAL_VIDEO, 'video', path, None))
        sources = {LOCAL_VIDEO: dict(title='Local video', use='visual review only',
                                     format='video', ground_truth=False)}
    else:
        datasets = yaml.safe_load(teams_path.read_text(encoding='utf-8'))['datasets']
        datasets = {**datasets, **config.get('video_datasets', {})}
        names = args.datasets or config['datasets']
        sources = {}
        for name in names:
            spec = datasets[name]
            if spec['format'] == 'video':
                jobs += [(name, 'video', p, n) for p, n in video_files(spec)[:args.limit]]
            else:
                reader = soccernet if spec['format'] == 'tracking' else gsr
                dirs = reader.clip_dirs(ROOT / spec['path'])
                jobs += [(name, spec['format'], d) for d in dirs[:args.limit]]
            sources[name] = dict(source_record(spec), title=spec['title'], use=spec['use'],
                                 **annotation_record(spec))
    if not jobs:
        parser.error('No clips were selected')
    check_lap()
    tracker_path = ROOT / config['tracker']
    tracker_config = tracker_settings(tracker_path)
    detector = config['detector']
    check_confidence(detector['confidence'], tracker_config)
    weights = ROOT / config['weights']
    weights_manifest = ROOT / config['weights_manifest']
    digest = checked_weights(weights, weights_manifest)
    model = load_model(weights)
    classes = class_ids(model.names, config['track_classes'])
    ball = ball_id(model.names, config.get('ball_class'), config['track_classes'])
    settings = dict(weights=config['weights'], weights_sha256=digest, weights_manifest=config['weights_manifest'],
                    weights_manifest_sha256=sha256(weights_manifest), track_classes=config['track_classes'],
                    class_ids=classes, ball_class=config.get('ball_class'), ball_class_id=ball,
                    model_names={int(k): v for k, v in model.names.items()}, detector=detector,
                    tracker=tracker_config, tracker_config=config['tracker'], tracker_sha256=sha256(tracker_path),
                    columns=dict(tracks=list(TRACK_COLUMNS), detections=list(DETECTION_COLUMNS),
                                 balls=list(BALL_COLUMNS)),
                    box='detector box of the frame; Ultralytics track() reports the Kalman-filtered box instead')
    target = args.resume or utc_folder(args.output or ROOT / config['output'])
    manifest_path = target / 'manifest.json'
    if args.resume:
        old = json.loads(manifest_path.read_text(encoding='utf-8'))['settings']
        if json.loads(json.dumps(settings)) != old:
            raise ValueError(f'{shown(target)} was written with other settings; start a new run instead')
    manifest = dict(settings=settings, complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    teams_config=config['teams_config'], teams_config_sha256=sha256(teams_path),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(),
                    environment=environment(detector['device']), credit=CREDIT,
                    sources=sources,
                    arguments={k: str(v) for k, v in vars(args).items()}, started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    tracker = new_tracker(tracker_config)
    clips = []
    for i, job in enumerate(jobs, 1):
        run = run_video if job[1] == 'video' else run_clip
        record, skipped = run(model, tracker, detector, classes, ball, job, target)
        clips.append(record)
        print(f'{i}/{len(jobs)} {record["dataset"]} {record["clip"]}: {"skipped, already written" if skipped else ""}'
              f'{record["frames"]} frames, {record["tracks"]} tracks, {record["fps"]} fps', flush=True)
    frames, seconds = sum(c['frames'] for c in clips), sum(c['seconds'] for c in clips)
    manifest.update(complete=len(clips) == len(jobs), clips=clips, frames=frames, clip_seconds=round(seconds, 1),
                    fps=round(frames / max(seconds, 1e-9), 1), seconds_this_call=round(time.perf_counter() - start, 1),
                    finished_utc=datetime.now(timezone.utc).isoformat(),
                    timing='clip seconds: image reading, detection and tracking of all frames, without saving')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Tracks:', shown(target), f'{frames} frames in {seconds:.0f} s, {manifest["fps"]} fps', flush=True)


if __name__ == '__main__':
    main()
