"""Compare detector confidence on a fixed video window without running the tracker."""
from argparse import ArgumentParser
from importlib.metadata import version
from itertools import batched, islice
from pathlib import Path
import csv
import json
import math

from scripts.run_tracking import ROOT, checked_weights
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.tracking import ball_id, class_ids, detect, load_model, read_video, split_ball

import cv2
import yaml


def score_frame(boxes, reference):
    """Match one ball by its centre, counting any additional predictions as false."""
    x, y, radius = reference
    for x1, y1, x2, y2, *_ in boxes:
        if math.hypot((x1 + x2) / 2 - x, (y1 + y2) / 2 - y) <= radius:
            return 1, len(boxes) - 1
    return 0, len(boxes)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--weights-manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tracking.yaml')
    parser.add_argument('--frames', type=int, nargs=2, default=(17, 23), metavar=('FIRST', 'LAST'))
    parser.add_argument('--lower', type=float, nargs='+', default=[0.05, 0.02, 0.01])
    parser.add_argument('--ball-centre', type=int, nargs=4, action='append', default=[],
                        metavar=('FRAME', 'X', 'Y', 'RADIUS'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings = config['detector']
    baseline = settings['confidence']
    first, last = args.frames
    if first < 1 or last < first:
        parser.error('--frames must be a positive inclusive interval')
    if len(set(args.lower)) != len(args.lower) or not all(0 < v < baseline for v in args.lower):
        parser.error(f'--lower values must be distinct and strictly between 0 and {baseline}')
    references = {}
    for frame, x, y, radius in args.ball_centre:
        if frame in references or not first <= frame <= last or min(x, y) < 0 or radius <= 0:
            parser.error('--ball-centre requires one in-window reference per frame and a positive radius')
        references[frame] = (x, y, radius)

    digest = checked_weights(args.weights, args.weights_manifest)
    video_digest = sha256(args.video)
    model = load_model(args.weights)
    tracked = config['track_classes']
    ball = ball_id(model.names, config['ball_class'], tracked)
    if ball is None:
        parser.error('the detector config must define a ball class')
    classes = [*class_ids(model.names, tracked), ball]

    # Preserve the original batch boundaries and include the full last batch where possible.
    batch_size = settings['batch']
    batch_start = ((first - 1) // batch_size) * batch_size
    batch_end = ((last + batch_size - 1) // batch_size) * batch_size
    stream = read_video(args.video)
    try:
        frames = list(islice(stream, batch_start, batch_end))
    finally:
        stream.close()
    if not frames or frames[-1][0] < last:
        parser.error(f'video ended before frame {last}')
    height, width = frames[0][1].shape[:2]
    if any(x >= width or y >= height for x, y, _ in references.values()):
        parser.error('--ball-centre coordinates must be inside the video frame')

    thresholds = [baseline, *args.lower]
    candidates = {conf: {} for conf in thresholds}
    for chunk in batched(frames, batch_size):
        numbers, images = zip(*chunk)
        for confidence in thresholds:
            predictions = detect(model, images, {**settings, 'confidence': confidence}, classes)
            if len(predictions) != len(numbers):
                raise RuntimeError('detector result count does not match the input batch')
            for frame, prediction in zip(numbers, predictions):
                if first <= frame <= last:
                    candidates[confidence][frame] = split_ball(prediction, ball)[1]

    args.output.mkdir(parents=True, exist_ok=False)
    rows, comparison = [], []
    for confidence, by_frame in candidates.items():
        frame_counts = {}
        unreviewed = 0
        for frame, image in frames:
            if frame not in by_frame:
                continue
            boxes = by_frame[frame]
            reference = references.get(frame)
            if reference is None:
                unreviewed += len(boxes)
            else:
                hit, false = score_frame(boxes, reference)
                frame_counts[frame] = dict(detected=bool(hit), false_candidates=false)
            overlay = image.copy()
            for x1, y1, x2, y2, score, _ in boxes.tolist():
                rows.append(dict(confidence=confidence, frame=frame, score=score,
                                 x1=x1, y1=y1, x2=x2, y2=y2))
                x, y = round(x1), round(y1)
                cv2.rectangle(overlay, (x, y), (round(x2), round(y2)), (255, 0, 255), 2)
                cv2.putText(overlay, f'{score:.3f}', (x, max(14, y - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
            if reference is not None:
                x, y, radius = reference
                cv2.circle(overlay, (x, y), radius, (0, 255, 0), 2)
            path = args.output / f'conf-{confidence:g}-frame-{frame:03d}.jpg'
            if not cv2.imwrite(str(path), overlay):
                raise OSError(f'Could not write {path}')
        total = sum(len(boxes) for boxes in by_frame.values())
        false = sum(row['false_candidates'] for row in frame_counts.values()) if references else None
        baseline_false = comparison[0]['false_candidates'] if comparison else false
        comparison.append(dict(confidence=confidence, candidates=total,
                               delta_candidates=total - sum(map(len, candidates[baseline].values())),
                               reviewed_frames=frame_counts, false_candidates=false,
                               delta_false_candidates=None if false is None else false - baseline_false,
                               unreviewed_candidates=unreviewed))

    with (args.output / 'candidates.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, ['confidence', 'frame', 'score', 'x1', 'y1', 'x2', 'y2'])
        writer.writeheader()
        writer.writerows(rows)

    summary = dict(git=git_state(), weights_sha256=digest, video_sha256=video_digest,
                   ultralytics=version('ultralytics'), torch=version('torch'), settings=settings,
                   frame_window=[first, last], references=references, thresholds=comparison)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
