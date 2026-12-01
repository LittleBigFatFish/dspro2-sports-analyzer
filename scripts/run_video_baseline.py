"""Export detections and shot-local player tracks for one continuous local clip."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')
os.environ.setdefault('YOLO_OFFLINE', 'True')

import cv2

from sports_analyzer.comparison import environment, new_run_dir, sha256

CLASSES = {0: 'ball', 1: 'player', 2: 'referee'}
PARAMETERS = dict(imgsz=1280, conf=.25, batch=1, rect=True, max_det=300, nms=False,
                  iou=.7, quantize=32, save=False, verbose=False)
COLOURS = {0: (0, 230, 250), 1: (80, 235, 100), 2: (80, 150, 255)}


def records_for_frame(boxes, tracker):
    """Associate only player detections and attach IDs to the original boxes."""
    players = boxes.cls == 1
    player_indices = players.nonzero()[0]
    association = {int(player_indices[int(row[7])]): int(row[4])
                   for row in tracker.update(boxes[players])}
    return [dict(class_id=int(cls), label=CLASSES[int(cls)], confidence=float(score),
                 xyxy=xyxy.tolist(), track_id=association.get(i))
            for i, (xyxy, score, cls) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls))]


def draw_frame(frame, row):
    for box in row['detections']:
        x1, y1, x2, y2 = map(round, box['xyxy'])
        colour = COLOURS[box['class_id']]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        suffix = f" #{box['track_id']}" if box['track_id'] is not None else ""
        cv2.putText(frame, box['label'] + suffix, (x1, max(14, y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, colour, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (min(550, frame.shape[1]-1), 28), (18, 18, 18), -1)
    cv2.putText(frame, f"Source {row['timestamp_s']:.2f}s | Player IDs | Teams pending",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)


def process_clip(args, target, model, tracker, synchronize):
    counts, track_ids = Counter(), set()
    writer = None
    synchronize()
    started = perf_counter()
    capture = cv2.VideoCapture(str(args.source))
    frames_written = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError('Cannot open a video with a usable frame rate')
        with (target / 'detections.jsonl').open('w', encoding='utf-8') as output:
            stop = args.start + args.frames if args.frames is not None else None
            index = 0
            while stop is None or index < stop:
                ok, frame = capture.read()
                if not ok:
                    if stop is not None or index < capture.get(cv2.CAP_PROP_FRAME_COUNT):
                        raise ValueError(f'Video decode ended at source frame {index}')
                    break
                if index >= args.start:
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(str(target/'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                                 fps, (width, height))
                        if not writer.isOpened():
                            raise OSError('Could not open overlay video writer')
                    result, = model.predict(frame, device=args.device, **PARAMETERS)
                    boxes = records_for_frame(result.boxes.cpu().numpy(), tracker)
                    row = dict(frame_index=index, timestamp_s=index/fps, width=width, height=height,
                               detections=boxes)
                    output.write(json.dumps(row, allow_nan=False) + '\n')
                    counts.update(box['label'] for box in boxes)
                    if any(box['class_id'] == 0 for box in boxes):
                        counts['frames_with_ball'] += 1
                    track_ids.update(box['track_id'] for box in boxes if box['track_id'] is not None)
                    draw_frame(frame, row)
                    writer.write(frame)
                    frames_written += 1
                index += 1
    finally:
        if writer is not None:
            writer.release()
        capture.release()
    if not frames_written:
        raise ValueError('No frames in the selected range')
    synchronize()
    elapsed = perf_counter() - started
    return dict(frames=frames_written, source_fps=fps, source_start_s=args.start/fps,
                source_end_s=(args.start+frames_written)/fps, width=width, height=height,
                frame_timebase='source frame index divided by reported FPS',
                ball_detections=counts['ball'], player_detections=counts['player'],
                referee_detections=counts['referee'], frames_with_ball=counts['frames_with_ball'],
                distinct_player_track_ids=len(track_ids),
                end_to_end_s=elapsed, processed_fps=frames_written/elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--sha256', help='Expected checkpoint SHA-256')
    parser.add_argument('--device', default='0', choices=['0', 'cpu'])
    parser.add_argument('--start', type=int, default=0, help='First source frame (zero-based)')
    parser.add_argument('--frames', type=int, help='Number of consecutive frames')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/video_baseline')
    args = parser.parse_args()
    args.device = 0 if args.device == '0' else 'cpu'
    if args.start < 0 or (args.frames is not None and args.frames < 1):
        parser.error('Require a nonnegative start and a positive frame count')
    if not args.source.is_file() or not args.model.is_file():
        parser.error('Provide an existing local clip and checkpoint')
    model_hash = sha256(args.model)
    if args.sha256 and args.sha256.lower() != model_hash:
        parser.error(f'Checkpoint hash mismatch: {model_hash}')

    try:
        lap_version = version('lap')
    except ImportError:
        parser.error('ByteTrack requires lap==0.5.12. Install it in an isolated video environment.')
    import torch
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, ROOT as ULTRALYTICS_ROOT, YAML

    def synchronize():
        if args.device != 'cpu':
            torch.cuda.synchronize(args.device)

    target = new_run_dir(args.output)
    tracker_config = ULTRALYTICS_ROOT/'cfg/trackers/bytetrack.yaml'
    settings = YAML.load(tracker_config)
    manifest = dict(status='failed', source=str(args.source.resolve()), source_sha256=sha256(args.source),
                    model=str(args.model.resolve()), model_sha256=model_hash, classes=CLASSES,
                    inference=PARAMETERS, tracker=settings, lap=lap_version, opencv=cv2.__version__,
                    script_sha256=sha256(Path(__file__)), requested_start=args.start,
                    requested_frames=args.frames, teams_status='awaiting_team_assignment',
                    possession_status='not_evaluated', coverage=None, team_shares=None,
                    **environment(args.device))
    try:
        start = perf_counter()
        model = YOLO(str(args.model))
        if model.task != 'detect' or model.names != CLASSES:
            raise ValueError(f'Expected detect classes {CLASSES}, got {model.task}: {model.names}')
        tracker = BYTETracker(IterableSimpleNamespace(**settings))
        manifest['model_and_tracker_init_s'] = perf_counter() - start
        manifest.update(process_clip(args, target, model, tracker, synchronize))
        manifest['status'] = 'ok'
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
    (target/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(target, flush=True)
    if manifest['status'] != 'ok':
        print(manifest['error'], file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
