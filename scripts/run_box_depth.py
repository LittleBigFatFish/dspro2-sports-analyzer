"""Depth per player box from a YOLO26 depth checkpoint on GSR clips, a tracking run's clips and still images; GPU.

Only the region medians per box and a few numbers per frame are kept, no depth maps.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'True')
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

import cv2
import numpy as np
import yaml

from scripts.evaluate_team_split import source_record
from scripts.run_flow import annotated_boxes, per_frame
from scripts.run_tracking import checked_weights, clip_frames, environment, shown
from sports_analyzer import gsr
from sports_analyzer.comparison import build_view, new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth import depth_map
from sports_analyzer.depth_speed import (batches, box_depths, clip_rows, depth_stats, frame_grid, person_ids, sample,
                                         yolo_rows)
from sports_analyzer.tracking import read_frames, read_video

CODE = ('scripts/run_box_depth.py', 'sports_analyzer/depth_speed.py', 'sports_analyzer/depth.py',
        'scripts/run_flow.py', 'sports_analyzer/gsr.py', 'sports_analyzer/tracking.py', 'sports_analyzer/comparison.py')
FRAME_COLUMNS = ('frame', 'depth_min', 'depth_median', 'depth_max', 'ms')
ROLES = ('player', 'goalkeeper', 'referee')
CREDIT = dict(model='Ultralytics YOLO26 depth (yolo26n-depth.pt), AGPL-3.0',
              prototype='Johan Roth, depth prototype scripts/run_depth.py and sports_analyzer/depth.py',
              labels='SoccerNet Game State Reconstruction (GSR)')


def box_columns(regions):
    return ['frame', 'track', 'cls', 'x1', 'y1', 'x2', 'y2', *(f'depth_{r}' for r in regions)]


def predict(model, images, settings, device):
    """Depth maps of a list of images from one predict call and the wall milliseconds per image."""
    start = time.perf_counter()
    results = model.predict(images, device=device, imgsz=settings['imgsz'], batch=len(images), quantize=32,
                            save=False, verbose=False)
    maps = [depth_map(r, image.shape) for r, image in zip(results, images)]
    return maps, (time.perf_counter() - start) * 1000 / len(images)


def measure(model, items, regions, settings, device):
    """Box rows and frame rows for (frame, image, rows track, cls, x1, y1, x2, y2) items, in batches; shapes."""
    boxes, frames, shapes = [], [], []
    for batch in batches(items, settings['batch']):
        maps, ms = predict(model, [image for _, image, _ in batch], settings, device)
        for (frame, image, rows), depth in zip(batch, maps):
            values = box_depths(depth, rows[:, 2:6], list(regions.values()))
            boxes.append(np.column_stack([np.full(len(rows), frame), rows, values]))
            frames.append([frame, *depth_stats(depth), ms])
            shapes.append(image.shape[:2])
    empty = np.empty((0, 7 + len(regions)))
    return np.concatenate([empty, *boxes]).astype(np.float32), np.array(frames, np.float32), shapes


def gsr_items(clip_dir, step):
    boxes = annotated_boxes(clip_dir)
    _, frames, shape = clip_frames('gsr', clip_dir)
    grid = set(frame_grid(frames[0][0], frames[-1][0], step))
    for frame, image in read_frames([(f, p) for f, p in frames if f in grid]):
        yield frame, image, clip_rows(boxes.get(frame, []), image.shape)


def track_items(video, tracks, first, last, step, persons, stored):
    boxes = per_frame(tracks[np.isin(tracks[:, 2], persons)], [1, 2, 3, 4, 5, 6])
    grid = set(frame_grid(first, last, step))
    for frame, image in read_video(video):
        if image.shape[:2] != stored:
            raise ValueError(f'{shown(video)}: frame {frame} of size {image.shape[:2]}, the tracking run has {stored}')
        if frame in grid:
            yield frame, image, clip_rows(boxes.get(frame, []), image.shape)


def still_items(root, view, persons):
    for index, record in enumerate(view):
        image = cv2.imread(str(root / record['image']))
        if image is None:
            raise FileNotFoundError(root / record['image'])
        label = root / 'labels' / record['split'] / f'{Path(record["image"]).stem}.txt'
        lines = label.read_text(encoding='utf-8-sig').splitlines() if label.is_file() else []
        yield index, image, yolo_rows(lines, image.shape[1], image.shape[0], persons)


def save(target, dataset, name, boxes, frames, shape, regions, seconds, extra):
    """Writes <dataset>/<name>.npz and .json under the run folder and returns the record."""
    out = Path(target) / dataset / f'{name}.npz'
    out.parent.mkdir(exist_ok=True)
    temporary = out.with_name(f'{out.stem}.tmp.npz')
    np.savez_compressed(temporary, boxes=boxes, frames=frames, shape=np.array(shape))
    os.replace(temporary, out)
    found = {r: int(np.isfinite(boxes[:, 7 + i]).sum()) for i, r in enumerate(regions)}
    record = dict(dataset=dataset, clip=name, frames=len(frames), boxes=len(boxes), boxes_depth=found,
                  seconds=round(seconds, 2), inference_ms=round(float(frames[:, -1].sum()), 1) if len(frames) else 0,
                  fps=round(len(frames) / max(seconds, 1e-9), 1), file=out.relative_to(target).as_posix(),
                  sha256=sha256(out), **extra)
    out.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


def gsr_jobs(name, spec, args):
    wanted = args.clips or spec.get('clips')
    dirs = [d for d in gsr.clip_dirs(ROOT / spec['path']) if not wanted or d.name in wanted]
    if spec.get('clips') and not args.clips and len(dirs) != len(spec['clips']):
        raise ValueError(f'{name}: {len(dirs)} of the {len(spec["clips"])} listed clips found')
    return [dict(name=d.name, clip_dir=d) for d in dirs[:args.limit]]


def tracks_jobs(name, spec, args):
    run = ROOT / spec['tracks_run']
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        raise ValueError(f'{shown(run)} is not complete')
    clips = {c['clip']: c for c in manifest['clips'] if c['dataset'] == spec.get('run_dataset', name)}
    chosen = sample(clips, spec['sample']['clips'], spec['sample']['seed'])
    chosen = [c for c in chosen if not args.clips or c in args.clips][:args.limit]
    persons = person_ids(manifest['settings']['model_names'])
    return [dict(name=c, record=clips[c], run=run, persons=persons) for c in chosen], manifest


def run_dataset(model, name, spec, regions, settings, args, target):
    """Records of one dataset; clips one by one, stills as one file."""
    records, step = [], settings['step']
    if spec['format'] == 'stills':
        root = ROOT / spec['root']
        view = build_view(root, dict(spec, max_images=(spec.get('sample') or {}).get('images'),
                                     seed=(spec.get('sample') or {}).get('seed')), [spec['split']], ROOT)
        view = view[:args.limit]
        names = yaml.safe_load((root / spec.get('data_yaml', 'data.yaml')).read_text(encoding='utf-8'))['names']
        persons = person_ids(names)
        start = time.perf_counter()
        boxes, frames, shapes = measure(model, still_items(root, view, persons), regions, settings, args.device)
        records.append(save(target, name, 'stills', boxes, frames, shapes, regions, time.perf_counter() - start,
                            dict(images=[r['image'] for r in view], image_sha256=[r['image_sha256'] for r in view],
                                 classes={str(k): v for k, v in dict(enumerate(names) if isinstance(names, list)
                                                                     else names).items()},
                                 person_classes=persons)))
        print(f'{name}: {len(frames)} images, {len(boxes)} boxes', flush=True)
        return records
    jobs = gsr_jobs(name, spec, args) if spec['format'] == 'gsr' else tracks_jobs(name, spec, args)[0]
    for i, job in enumerate(jobs, 1):
        start = time.perf_counter()
        if spec['format'] == 'gsr':
            items = gsr_items(job['clip_dir'], step)
            extra = dict(clip_dir=shown(job['clip_dir']), classes={gsr.ROLES.index(r): r for r in ROLES})
        else:
            c = job['record']
            with np.load(job['run'] / c['file']) as data:
                tracks, stored = data['tracks'], tuple(data['shape'].tolist())
            items = track_items(ROOT / c['video'], tracks, c['first_frame'], c['last_frame'], step, job['persons'],
                                stored)
            extra = dict(video=c['video'], tracks_file=shown(job['run'] / c['file']),
                         tracks_sha256=sha256(job['run'] / c['file']), person_classes=job['persons'])
        boxes, frames, shapes = measure(model, items, regions, settings, args.device)
        if len(set(shapes)) > 1:
            raise ValueError(f'{name} {job["name"]}: frames of sizes {sorted(set(shapes))}')
        records.append(save(target, name, job['name'], boxes, frames, shapes[0], regions, time.perf_counter() - start,
                            extra))
        r = records[-1]
        print(f'{i}/{len(jobs)} {name} {job["name"]}: {r["frames"]} frames, {r["boxes"]} boxes, {r["fps"]} fps',
              flush=True)
    return records


def source(name, spec):
    if spec['format'] == 'gsr':
        return dict(source_record(spec), title=spec['title'], use=spec['use'], clips=spec.get('clips'))
    if spec['format'] == 'tracks':
        manifest_path = ROOT / spec['tracks_run'] / 'manifest.json'
        run = json.loads(manifest_path.read_text(encoding='utf-8'))
        return dict(run['sources'][spec.get('run_dataset', name)], title=spec['title'], use=spec['use'],
                    tracks_run=spec['tracks_run'], tracks_manifest_sha256=sha256(manifest_path), sample=spec['sample'])
    keys = ('title', 'use', 'root', 'split', 'audit_run', 'full_frames_only', 'apply_exclusions', 'extra_exclusions',
            'exclude_groups', 'sample', 'licence', 'credit')
    return {k: spec[k] for k in keys if k in spec}


def load_model(path):
    from ultralytics import YOLO
    model = YOLO(str(path))
    if model.task != 'depth':
        raise ValueError(f'Expected a depth checkpoint, got task {model.task!r}')
    return model


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/depth_speed.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names; default all from the config')
    parser.add_argument('--clips', nargs='+', help='clip names; default those of the config, else all')
    parser.add_argument('--limit', type=int, help='first n clips (or images) per dataset only, for a trial')
    parser.add_argument('--device', default='0')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    args = parser.parse_args()
    if args.device != 'cpu' and not args.device.isdecimal():
        parser.error('use cpu or a single CUDA device index')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    names = args.datasets or list(config['datasets'])
    unknown = [n for n in names if n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(config["datasets"])}')
    model_path, models_manifest = ROOT / config['model'], ROOT / config['models_manifest']
    digest = checked_weights(model_path, models_manifest)
    regions = config['regions']
    target = new_run_dir(args.output or ROOT / config['output'])
    settings = dict(imgsz=config['imgsz'], batch=config['batch'], step=config['step'], regions=regions,
                    device=args.device, columns=dict(boxes=box_columns(regions), frames=list(FRAME_COLUMNS)))
    manifest = dict(settings=settings, complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(),
                    environment=environment(args.device),
                    model=dict(file=config['model'], sha256=digest, manifest=config['models_manifest'],
                               manifest_sha256=sha256(models_manifest), check='sha256 matches models/MANIFEST.json'),
                    credit=CREDIT, sources={n: source(n, config['datasets'][n]) for n in names},
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        frames='gsr and tracks: frames first, first + step, ... of the clip; stills: frame is the '
                               'index into the sorted image list of the record',
                        boxes='gsr: annotated player, goalkeeper and referee boxes (cls = index in gsr.ROLES); tracks: '
                              'the person track boxes of the frame; stills: person label boxes (track = index in the '
                              'image, cls = label class); all clipped to the image',
                        depth='median of the finite, positive pixels of the depth map in the region of the box, shares '
                              'x0, x1, y0, y1; NaN without such a pixel; model metres, not calibrated',
                        frame_row='frame, min, median and max of the finite, positive depth pixels, wall '
                                  'milliseconds per image of its predict call (batch time over batch size, with the '
                                  'copy to the CPU)',
                        shape='height, width; for stills one row per image'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    clips = []
    try:
        model = load_model(model_path)
        for name in names:
            clips += run_dataset(model, name, config['datasets'][name], regions, settings, args, target)
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        frames, seconds = sum(c['frames'] for c in clips), sum(c['seconds'] for c in clips)
        boxes = sum(c['boxes'] for c in clips)
        found = {r: sum(c['boxes_depth'][r] for c in clips) for r in regions}
        manifest.update(complete='error' not in manifest, clips=clips, frames=frames, boxes=boxes, boxes_depth=found,
                        clip_seconds=round(seconds, 1), fps=round(frames / max(seconds, 1e-9), 1),
                        inference_ms_per_frame=round(sum(c['inference_ms'] for c in clips) / max(frames, 1), 2),
                        seconds_this_call=round(time.perf_counter() - start, 1),
                        finished_utc=datetime.now(timezone.utc).isoformat(),
                        timing='clip seconds: image reading, inference, region medians and saving of one clip')
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    shares = ', '.join(f'{r} {found[r] / max(boxes, 1):.4f}' for r in regions)
    print('Box depth:', shown(target), f'{frames} frames in {seconds:.0f} s, {manifest["fps"]} fps, {boxes} boxes, '
          f'share with depth: {shares}', flush=True)


if __name__ == '__main__':
    main()
