"""Detector plus ByteTrack over the frames of one clip in order; the tracker starts empty for every clip."""
import os

os.environ.setdefault('YOLO_OFFLINE', 'True')
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import yaml

TRACK_COLUMNS = ('frame', 'track', 'cls', 'x1', 'y1', 'x2', 'y2', 'score')
DETECTION_COLUMNS = ('frame', 'cls', 'x1', 'y1', 'x2', 'y2', 'score')
BALL_COLUMNS = ('frame', 'x1', 'y1', 'x2', 'y2', 'score')
TRACKER_KEYS = ('tracker_type', 'track_high_thresh', 'track_low_thresh', 'new_track_thresh', 'track_buffer',
                'match_thresh', 'fuse_score')


def check_lap():
    if find_spec('lap') is None:
        raise RuntimeError('ByteTrack needs the package lap (pinned in requirements-video.txt); '
                           'it is missing in this environment and is not installed automatically')


def tracker_settings(path):
    """ByteTrack settings from a repo YAML; every key of the Ultralytics default is required."""
    settings = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    missing = [k for k in TRACKER_KEYS if k not in settings]
    if missing or settings['tracker_type'] != 'bytetrack':
        raise ValueError(f'{path}: expected a bytetrack config with {list(TRACKER_KEYS)}, missing {missing}')
    return settings


def new_tracker(settings):
    """Ultralytics BYTETracker built from the given settings, not from the package's YAML."""
    check_lap()
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    return BYTETracker(IterableSimpleNamespace(**settings))


def load_model(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing local model weights: {path}')
    from ultralytics import YOLO
    return YOLO(str(path), task='detect')


def class_ids(names, wanted):
    """Model class ids of the wanted class names; fails on a name the model does not have."""
    ids = {name: int(i) for i, name in dict(names).items()}
    missing = [n for n in wanted if n not in ids]
    if missing:
        raise ValueError(f'Model has no class {missing}; it has {sorted(ids)}')
    return [ids[n] for n in wanted]


def ball_id(names, ball_class, tracked):
    """Model class id of the ball, None without a ball class; the ball must not be one of the tracked classes."""
    if ball_class is None:
        return None
    if ball_class in tracked:
        raise ValueError(f'Ball class {ball_class} is also a tracked class {tracked}')
    return class_ids(names, [ball_class])[0]


def check_confidence(confidence, settings):
    if confidence > settings['track_low_thresh']:
        raise ValueError(f'Detector confidence {confidence} is above track_low_thresh {settings["track_low_thresh"]}; '
                         'the second ByteTrack stage would get no low-score boxes')


def read_frames(items, ahead=16):
    """(frame, BGR image) for (frame, path) pairs in order, up to `ahead` images read in background threads."""
    queue = deque()
    with ThreadPoolExecutor(4) as pool:
        for frame, path in items:
            queue.append((frame, path, pool.submit(cv2.imread, str(path))))
            if len(queue) > ahead:
                yield finished(queue.popleft())
        while queue:
            yield finished(queue.popleft())


def finished(item):
    frame, path, future = item
    image = future.result()
    if image is None:
        raise FileNotFoundError(path)
    return frame, image


def read_video(path, ahead=16):
    """(frame, BGR image) of a video file in order, frames from 1, up to `ahead` frames decoded in a background thread."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(path)
    try:
        with ThreadPoolExecutor(1) as pool:
            queue = deque(pool.submit(capture.read) for _ in range(ahead))
            number = 0
            while True:
                ok, image = queue.popleft().result()
                if not ok:
                    break
                queue.append(pool.submit(capture.read))
                number += 1
                yield number, image
    finally:
        capture.release()


def detect(model, images, settings, classes):
    """(N, 6) float32 arrays x1, y1, x2, y2, score, class id, one per image, from one predict call."""
    results = model.predict(source=list(images), device=settings['device'], imgsz=settings['imgsz'],
                            conf=settings['confidence'], classes=classes, nms=settings.get('nms'), rect=True,
                            save=False, verbose=False)
    return [r.boxes.data.cpu().numpy().astype(np.float32).reshape(-1, 6) for r in results]


def as_results(boxes, shape):
    """Ultralytics Boxes, the input track() hands to the tracker."""
    from ultralytics.engine.results import Boxes
    return Boxes(boxes, shape)


def step(tracker, frame, boxes, shape):
    """One tracker update; rows frame, track, class, x1, y1, x2, y2, score with the detector's box of that frame."""
    out = np.asarray(tracker.update(as_results(boxes, shape), None), np.float32).reshape(-1, 8)
    idx = out[:, 7].astype(int)
    return np.column_stack([np.full(len(out), frame), out[:, 4], boxes[idx, 5], boxes[idx, :4],
                            boxes[idx, 4]]).astype(np.float32).reshape(-1, 8)


def stack(parts, width):
    return np.concatenate(parts).astype(np.float32) if parts else np.empty((0, width), np.float32)


def split_ball(boxes, ball):
    """Detector rows of the tracked classes and of the ball class, each in the detector's order."""
    if ball is None:
        return boxes, np.empty((0, 6), np.float32)
    is_ball = boxes[:, 5] == ball
    return boxes[~is_ball], boxes[is_ball]


def track_clip(model, frames, settings, classes, tracker, ball=None):
    """Detector and tracker over (frame, BGR image) pairs of one clip in order; returns (tracks, detections, balls).

    Tracks have TRACK_COLUMNS, detections DETECTION_COLUMNS (every detector box passed to the tracker), balls
    BALL_COLUMNS (boxes of class id `ball` from the same predict call, not tracked; none if `ball` is None).
    """
    tracker.reset()
    tracks, detections, balls = [], [], []
    wanted = classes if ball is None else [*classes, ball]
    for chunk in batched(frames, settings['batch']):
        numbers, images = zip(*chunk)
        for frame, image, found in zip(numbers, images, detect(model, images, settings, wanted)):
            boxes, ball_boxes = split_ball(found, ball)
            detections.append(np.column_stack([np.full(len(boxes), frame), boxes[:, 5], boxes[:, :5]]))
            balls.append(np.column_stack([np.full(len(ball_boxes), frame), ball_boxes[:, :5]]))
            tracks.append(step(tracker, frame, boxes, image.shape[:2]))
    return stack(tracks, 8), stack(detections, 7), stack(balls, 6)


def retrack(detections, frames, shape, tracker):
    """Tracker alone over stored detections (DETECTION_COLUMNS) for the given frame numbers in order."""
    tracker.reset()
    by_frame = {int(f): detections[detections[:, 0] == f] for f in np.unique(detections[:, 0])}
    tracks = []
    for frame in frames:
        rows = by_frame.get(frame, np.empty((0, 7), np.float32))
        tracks.append(step(tracker, frame, rows[:, [2, 3, 4, 5, 6, 1]].reshape(-1, 6), shape))
    return stack(tracks, 8)


def track_rows(tracks, names):
    """(frame, track id, class name, (x1, y1, x2, y2), score) per row of a track array."""
    return [(int(f), int(t), names[int(c)], (float(x1), float(y1), float(x2), float(y2)), float(s))
            for f, t, c, x1, y1, x2, y2, s in tracks.tolist()]


def iou(a, b):
    """IoU matrix of (N, 4) and (M, 4) xyxy boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    inter = np.prod(np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]),
                            0, None), 2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], 1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match_boxes(predicted, annotated, threshold):
    """Annotated index per predicted box, -1 if none: one to one, highest IoU first, at `threshold` or more."""
    overlap = iou(predicted, annotated)
    match = np.full(len(overlap), -1)
    pairs = np.argwhere(overlap >= threshold)
    used = set()
    for p, a in pairs[np.argsort(-overlap[pairs[:, 0], pairs[:, 1]], kind='stable')]:
        if match[p] < 0 and a not in used:
            match[p] = a
            used.add(a)
    return match


def track_quality(pairs, labels, players):
    """Fragmentation, purity and team mixing from (predicted track, annotated track) pairs of matched boxes.

    `labels` maps team-labelled annotated tracks (players and goalkeepers) to 0 or 1, `players` holds the outfield ones.
    """
    by_predicted, by_annotated = defaultdict(Counter), defaultdict(set)
    for predicted, annotated in pairs:
        by_predicted[predicted][annotated] += 1
        by_annotated[annotated].add(predicted)
    found = [a for a in by_annotated if a in players]
    row = Counter(player_tracks_found=len(found), pieces=sum(len(by_annotated[a]) for a in found))
    for counts in by_predicted.values():
        main = max(sorted(counts), key=counts.get)
        if main in players:
            row['pure_boxes'] += counts[main]
            row['pure_total'] += sum(counts.values())
        teams = [sum(n for a, n in counts.items() if labels.get(a) == k) for k in (0, 1)]
        row['team_tracks'] += sum(teams) > 0
        if min(teams):
            row['mixed_tracks'] += 1
            row['mixed_player_boxes'] += sum(n for a, n in counts.items() if a in players)
            row['mixed_minority_boxes'] += min(teams)
    return row


def box_outcome(label, track, teams, flip, featured, split):
    """What an annotated box ends as: right or wrong team (team if unlabelled), marked, no_feature, apart or missed."""
    if track is None:
        return 'missed'
    if track in teams:
        return 'team' if label is None else 'right' if teams[track] ^ flip == label else 'wrong'
    return 'apart' if track not in split else 'no_feature' if track not in featured else 'marked'


def better_flip(players, assignment):
    """Group-to-label flip with more outfield boxes right, from (label, predicted track) pairs, as in score_split."""
    right = [sum(1 for label, t in players if t in assignment and assignment[t] ^ f == label) for f in (0, 1)]
    return int(right[1] > right[0])
