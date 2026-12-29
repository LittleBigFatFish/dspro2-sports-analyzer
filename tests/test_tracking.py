from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import json
import os
import unittest

import cv2
import numpy as np
import yaml

from scripts import run_tracking
from sports_analyzer import tracking
from sports_analyzer.dataset_preparation import sha256
from sports_analyzer.tracking import (ball_id, better_flip, box_outcome, check_confidence, class_ids, iou,
                                      match_boxes, new_tracker, read_frames, retrack, split_ball, track_clip,
                                      track_quality, track_rows, tracker_settings)

ROOT = Path(__file__).resolve().parents[1]

SETTINGS = dict(tracker_type='bytetrack', track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                track_buffer=30, match_thresh=0.8, fuse_score=True)
DETECTOR = dict(device='cpu', imgsz=64, confidence=0.1, nms=None, batch=2)


class Array:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeModel:
    """Two boxes per frame, the second with a low score; records each predict call."""
    def __init__(self):
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append((len(source), kwargs))
        results = []
        for image in source:
            shift = float(image[0, 0, 0])
            data = np.array([[10 + shift, 10, 20 + shift, 40, 0.9, 0], [50, 5, 60, 30, 0.15, 0]], np.float32)
            results.append(mock.Mock(boxes=mock.Mock(data=Array(data))))
        return results


class FakeTracker:
    """Track id = detection index + 1 for boxes at track_high_thresh or more; Kalman box shifted by one pixel."""
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def update(self, boxes, image):
        keep = np.flatnonzero(boxes[:, 4] >= 0.25)
        return np.array([[*(boxes[i, :4] + 1), i + 1, boxes[i, 4], boxes[i, 5], i] for i in keep], np.float32)


class BallModel:
    """Players (1), referees (2) and, on `ball_frames`, two balls (0) in score order; keeps the asked classes only."""
    def __init__(self, ball_frames=(1, 3, 4, 5)):
        self.ball_frames, self.calls = ball_frames, []

    def predict(self, source, classes, **kwargs):
        self.calls.append(list(classes))
        results = []
        for image in source:
            f = int(image[0, 0, 0])
            rows = [[10 + f, 10, 20 + f, 40, 0.9, 1], [30, 30, 32, 32, 0.8, 0], [50, 5, 60, 30, 0.6, 2],
                    [70 + f, 40, 72 + f, 42, 0.3, 0], [80, 5, 90, 30, 0.15, 1]]
            rows = [r for r in rows if r[5] in classes and (r[5] != 0 or f in self.ball_frames)]
            results.append(mock.Mock(boxes=mock.Mock(data=Array(np.array(rows, np.float32).reshape(-1, 6)))))
        return results


class RecordingTracker(FakeTracker):
    """FakeTracker that keeps a copy of every input."""
    def __init__(self):
        super().__init__()
        self.inputs = []

    def update(self, boxes, image):
        self.inputs.append(boxes.copy())
        return super().update(boxes, image)


def frames(n):
    return [(f, np.full((48, 64, 3), f, np.uint8)) for f in range(1, n + 1)]


def tracked(model, ball, n=5):
    tracker = RecordingTracker()
    with mock.patch.object(tracking, 'as_results', lambda boxes, shape: boxes):
        return (*track_clip(model, iter(frames(n)), DETECTOR, [1, 2], tracker, ball), tracker.inputs)


class TrackingTest(unittest.TestCase):
    def test_offline_environment(self):
        self.assertIsNotNone(os.environ.get('YOLO_OFFLINE'))
        self.assertEqual(os.environ.get('YOLO_AUTOINSTALL'), 'False')

    def test_missing_lap_fails_clearly(self):
        with mock.patch.object(tracking, 'find_spec', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'lap'):
                new_tracker(SETTINGS)

    def test_tracker_settings_need_every_key(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'tracker.yaml'
            path.write_text('tracker_type: bytetrack\ntrack_high_thresh: 0.25\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'track_low_thresh'):
                tracker_settings(path)
            path.write_text(''.join(f'{k}: {v}\n' for k, v in SETTINGS.items()), encoding='utf-8')
            self.assertEqual(tracker_settings(path), SETTINGS)

    def test_repo_tracker_config(self):
        settings = tracker_settings(Path(__file__).resolve().parents[1] / 'configs/bytetrack.yaml')
        self.assertEqual(settings, SETTINGS)

    def test_confidence_must_reach_second_stage(self):
        check_confidence(0.1, SETTINGS)
        with self.assertRaisesRegex(ValueError, 'track_low_thresh'):
            check_confidence(0.25, SETTINGS)

    def test_class_ids_from_names(self):
        self.assertEqual(class_ids({0: 'person', 32: 'sports ball'}, ['person']), [0])
        self.assertEqual(class_ids({0: 'ball', 1: 'player', 2: 'referee'}, ['player', 'referee']), [1, 2])
        with self.assertRaisesRegex(ValueError, 'player'):
            class_ids({0: 'person'}, ['player'])

    def test_read_frames_in_order(self):
        with TemporaryDirectory() as folder:
            items = []
            for f in (3, 1, 2):
                path = Path(folder) / f'{f:06d}.png'
                cv2.imwrite(str(path), np.full((4, 4, 3), f * 10, np.uint8))
                items.append((f, path))
            read = list(read_frames(items, ahead=1))
            self.assertEqual([f for f, _ in read], [3, 1, 2])
            self.assertEqual([int(image[0, 0, 0]) for _, image in read], [30, 10, 20])
            with self.assertRaises(FileNotFoundError):
                list(read_frames([(9, Path(folder) / 'missing.png')]))

    def test_track_clip_with_fake_model(self):
        model, tracker = FakeModel(), FakeTracker()
        with mock.patch.object(tracking, 'as_results', lambda boxes, shape: boxes):
            tracks, detections, _ = track_clip(model, iter(frames(5)), DETECTOR, [0], tracker)
        self.assertEqual(tracker.resets, 1)
        self.assertEqual([n for n, _ in model.calls], [2, 2, 1])
        self.assertEqual(model.calls[0][1]['conf'], 0.1)
        self.assertEqual(model.calls[0][1]['classes'], [0])
        self.assertEqual(detections.shape, (10, 7))
        self.assertEqual(tracks.shape, (5, 8))
        self.assertEqual(tracks[:, 0].tolist(), [1, 2, 3, 4, 5])
        # the detector's box, not the tracker's shifted one
        self.assertEqual(tracks[2, 3:7].tolist(), [13, 10, 23, 40])
        rows = track_rows(tracks, {0: 'person'})
        self.assertEqual(rows[0], (1, 1, 'person', (11.0, 10.0, 21.0, 40.0), tracks[0, 7].item()))

    def test_retrack_repeats_tracks(self):
        tracker = FakeTracker()
        with mock.patch.object(tracking, 'as_results', lambda boxes, shape: boxes):
            tracks, detections, _ = track_clip(FakeModel(), frames(4), DETECTOR, [0], tracker)
            again = retrack(detections, range(1, 5), (48, 64), tracker)
        np.testing.assert_array_equal(again, tracks)
        self.assertEqual(tracker.resets, 2)

    def test_ball_id(self):
        names = {0: 'ball', 1: 'player', 2: 'referee'}
        self.assertEqual(ball_id(names, 'ball', ['player', 'referee']), 0)
        self.assertIsNone(ball_id(names, None, ['player', 'referee']))
        with self.assertRaisesRegex(ValueError, r"no class \['ball'\]"):
            ball_id({0: 'person', 32: 'sports ball'}, 'ball', ['person'])
        with self.assertRaisesRegex(ValueError, 'also a tracked class'):
            ball_id(names, 'ball', ['ball', 'player'])

    def test_split_ball_keeps_order(self):
        boxes = np.array([[0, 0, 1, 1, 0.9, 1], [2, 2, 3, 3, 0.8, 0], [4, 4, 5, 5, 0.6, 2], [6, 6, 7, 7, 0.3, 0]],
                         np.float32)
        kept, balls = split_ball(boxes, 0)
        np.testing.assert_array_equal(kept, boxes[[0, 2]])
        np.testing.assert_array_equal(balls, boxes[[1, 3]])
        kept, balls = split_ball(boxes, None)
        self.assertIs(kept, boxes)
        self.assertEqual((balls.shape, balls.dtype), ((0, 6), np.float32))
        kept, balls = split_ball(boxes[[0, 2]], 0)
        self.assertEqual((kept.shape, balls.shape), ((2, 6), (0, 6)))
        self.assertEqual(split_ball(np.empty((0, 6), np.float32), 0)[1].shape, (0, 6))

    def test_ball_boxes_leave_tracker_input_unchanged(self):
        with_ball, without = BallModel(), BallModel()
        tracks, detections, balls, inputs = tracked(with_ball, 0)
        old_tracks, old_detections, no_balls, old_inputs = tracked(without, None)
        # one predict call per batch, the ball class asked for in the same call
        self.assertEqual(with_ball.calls, [[1, 2, 0]] * 3)
        self.assertEqual(without.calls, [[1, 2]] * 3)
        self.assertEqual(len(inputs), 5)
        for new, old in zip(inputs, old_inputs, strict=True):
            self.assertEqual(new.tobytes(), old.tobytes())
            self.assertNotIn(0, new[:, 5])
        self.assertEqual(tracks.tobytes(), old_tracks.tobytes())
        self.assertEqual(detections.tobytes(), old_detections.tobytes())
        self.assertEqual(detections.shape, (15, 7))
        # two balls on every frame but frame 2
        self.assertEqual(balls.shape, (8, 6))
        self.assertEqual(balls.dtype, np.float32)
        self.assertEqual(balls[:, 0].tolist(), [1, 1, 3, 3, 4, 4, 5, 5])
        np.testing.assert_allclose(balls[:2], [[1, 30, 30, 32, 32, 0.8], [1, 71, 40, 73, 42, 0.3]], rtol=1e-6)
        self.assertEqual((no_balls.shape, no_balls.dtype), ((0, 6), np.float32))

    def test_clip_without_ball_boxes(self):
        _, detections, balls, _ = tracked(BallModel(ball_frames=()), 0, n=3)
        self.assertEqual(balls.shape, (0, 6))
        self.assertEqual(detections.shape, (9, 7))

    def test_iou(self):
        overlap = iou([(0, 0, 10, 10)], [(0, 0, 10, 10), (5, 0, 15, 10), (20, 20, 30, 30)])
        np.testing.assert_allclose(overlap, [[1, 1 / 3, 0]])
        self.assertEqual(iou(np.empty((0, 4)), [(0, 0, 1, 1)]).shape, (0, 1))

    def test_match_boxes_one_to_one(self):
        annotated = [(0, 0, 10, 10), (100, 0, 110, 10)]
        predicted = [(1, 0, 11, 10), (0, 0, 10, 10), (100, 0, 104, 10), (50, 50, 60, 60)]
        # the exact box wins the first annotation; the second box at IoU 0.4 stays unmatched
        self.assertEqual(match_boxes(predicted, annotated, 0.5).tolist(), [-1, 0, -1, -1])
        self.assertEqual(match_boxes(predicted, annotated, 0.3).tolist(), [-1, 0, 1, -1])
        self.assertEqual(match_boxes(np.empty((0, 4)), annotated, 0.5).tolist(), [])
        self.assertEqual(match_boxes(predicted, [], 0.5).tolist(), [-1, -1, -1, -1])

    def test_track_quality(self):
        labels = {'a': 0, 'b': 1, 'k': 1}
        players = {'a', 'b'}
        # track 1 follows a, then switches to b; track 2 picks a up again; track 3 is a referee
        pairs = [(1, 'a')] * 8 + [(1, 'b')] * 2 + [(2, 'a')] * 5 + [(3, 'r')] * 4
        row = track_quality(pairs, labels, players)
        self.assertEqual(row['player_tracks_found'], 2)
        self.assertEqual(row['pieces'], 3)
        self.assertEqual((row['pure_boxes'], row['pure_total']), (13, 15))
        self.assertEqual((row['team_tracks'], row['mixed_tracks']), (2, 1))
        self.assertEqual((row['mixed_player_boxes'], row['mixed_minority_boxes']), (10, 2))

    def test_keeper_counts_for_team_mixing(self):
        row = track_quality([(1, 'a')] * 6 + [(1, 'k')] * 3, {'a': 0, 'k': 1}, {'a'})
        self.assertEqual((row['mixed_tracks'], row['mixed_player_boxes'], row['mixed_minority_boxes']), (1, 6, 3))

    def test_box_outcome(self):
        teams, featured, split = {1: 0, 2: 1}, {1: None, 2: None, 3: None}, {1, 2, 3, 4}
        self.assertEqual(box_outcome(0, None, teams, 0, featured, split), 'missed')
        self.assertEqual(box_outcome(0, 1, teams, 0, featured, split), 'right')
        self.assertEqual(box_outcome(0, 1, teams, 1, featured, split), 'wrong')
        self.assertEqual(box_outcome(None, 2, teams, 0, featured, split), 'team')
        self.assertEqual(box_outcome(0, 3, teams, 0, featured, split), 'marked')
        self.assertEqual(box_outcome(0, 4, teams, 0, featured, split), 'no_feature')
        self.assertEqual(box_outcome(0, 5, teams, 0, featured, split), 'apart')

    def test_better_flip(self):
        assignment = {1: 0, 2: 1}
        self.assertEqual(better_flip([(0, 1), (1, 2), (1, 2)], assignment), 0)
        self.assertEqual(better_flip([(1, 1), (0, 2), (0, 2), (1, 2)], assignment), 1)
        self.assertEqual(better_flip([], assignment), 0)


class RunTrackingTest(unittest.TestCase):
    def test_checked_weights_in_either_manifest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / 'run/weights/best.pt'
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b'weights')
            digest = sha256(weights)
            run, listing = root / 'run/manifest.json', root / 'MANIFEST.json'
            write = lambda path, files: path.write_text(json.dumps(dict(files=files)), encoding='utf-8')
            write(run, {'weights/best.pt': digest, 'weights/last.pt': '0' * 64})
            write(listing, [dict(file='best.pt', sha256=digest)])
            self.assertEqual(run_tracking.checked_weights(weights, run), digest)
            self.assertEqual(run_tracking.checked_weights(weights, listing), digest)
            # a training run lists paths from its folder, not file names
            write(run, {'best.pt': digest})
            with self.assertRaisesRegex(ValueError, r'does not match .*manifest\.json \(None\)'):
                run_tracking.checked_weights(weights, run)
            write(run, {'weights/best.pt': '0' * 64})
            with self.assertRaisesRegex(ValueError, r'manifest\.json \(0+\)'):
                run_tracking.checked_weights(weights, run)
            write(listing, [dict(file='last.pt', sha256=digest)])
            with self.assertRaisesRegex(ValueError, r'MANIFEST\.json \(None\)'):
                run_tracking.checked_weights(weights, listing)
            write(listing, [dict(file='best.pt', sha256='0' * 64)])
            with self.assertRaisesRegex(ValueError, r'MANIFEST\.json \(0+\)'):
                run_tracking.checked_weights(weights, listing)
            # the same file outside the run folder is not the listed one
            outside = root / 'weights/best.pt'
            outside.parent.mkdir()
            outside.write_bytes(b'weights')
            write(run, {'weights/best.pt': digest})
            with self.assertRaisesRegex(ValueError, r'manifest\.json \(None\)'):
                run_tracking.checked_weights(outside, run)

    def test_repo_config(self):
        config = yaml.safe_load((ROOT / 'configs/tracking.yaml').read_text(encoding='utf-8'))
        self.assertEqual(config['track_classes'], ['player', 'referee'])
        self.assertEqual(config['ball_class'], 'ball')
        self.assertTrue(set(config['scoring']['split_classes']) <= set(config['track_classes']))
        self.assertEqual(Path(config['weights']).relative_to(Path(config['weights_manifest']).parent).as_posix(),
                         'weights/best.pt')

    def run_job(self, run, job, target, ball):
        with mock.patch.object(tracking, 'as_results', lambda boxes, shape: boxes):
            return run(BallModel(), RecordingTracker(), DETECTOR, [1, 2], ball, job, target)

    def check_npz(self, path, balls, shape):
        with np.load(path) as data:
            self.assertEqual(sorted(data.files), ['balls', 'detections', 'shape', 'tracks'])
            self.assertEqual((data['tracks'].shape[1], data['detections'].shape[1]), (8, 7))
            self.assertEqual(data['balls'].shape, (balls, 6))
            self.assertEqual(data['shape'].tolist(), shape)

    def test_run_clip_writes_balls(self):
        clip = lambda form, clip_dir: ('7', [(f, Path(f'{f:06d}.jpg')) for f in range(1, 6)], (48, 64))
        with TemporaryDirectory() as folder, mock.patch.object(run_tracking, 'clip_frames', clip), \
                mock.patch.object(run_tracking, 'read_frames', lambda items: iter(frames(len(items)))):
            target = Path(folder)
            record, skipped = self.run_job(run_tracking.run_clip, ('sn', 'tracking', Path('SNMOT-001')), target, 0)
            self.assertFalse(skipped)
            self.assertEqual((record['balls'], record['detections'], record['frames']), (8, 15, 5))
            self.check_npz(target / 'sn/SNMOT-001.npz', 8, [48, 64])
            self.assertEqual(json.loads((target / 'sn/SNMOT-001.json').read_text(encoding='utf-8')), record)
            self.assertEqual(self.run_job(run_tracking.run_clip, ('sn', 'tracking', Path('SNMOT-001')), target, 0),
                             (record, True))
            record, _ = self.run_job(run_tracking.run_clip, ('sn', 'tracking', Path('SNMOT-002')), target, None)
            self.assertEqual((record['balls'], record['detections']), (0, 15))
            self.check_npz(target / 'sn/SNMOT-002.npz', 0, [48, 64])

    def test_run_video_writes_balls(self):
        with TemporaryDirectory() as folder, \
                mock.patch.object(run_tracking, 'read_video', lambda path: iter(frames(3))):
            root = Path(folder)
            video = root / 'videos/football/v_abc_c001.mp4'
            video.parent.mkdir(parents=True)
            video.write_bytes(b'video')
            (root / 'out').mkdir()
            record, skipped = self.run_job(run_tracking.run_video, ('mv', 'video', video, 3), root / 'out', 0)
            self.assertEqual((skipped, record['game'], record['frames'], record['balls']), (False, 'v_abc', 3, 4))
            self.assertEqual(record['video_sha256'], sha256(video))
            self.check_npz(root / 'out/mv/v_abc_c001.npz', 4, [48, 64])

    def test_local_video_writes_tracks_without_dataset_metadata(self):
        with TemporaryDirectory() as folder, \
                mock.patch.object(run_tracking, 'read_video', lambda path: iter(frames(3))), \
                mock.patch.object(run_tracking.sportsaction, 'source_video') as source_video:
            root = Path(folder)
            video = root / 'weekend match.mp4'
            video.write_bytes(b'video')
            (root / 'out').mkdir()
            job = (run_tracking.LOCAL_VIDEO, 'video', video, None)
            record, skipped = self.run_job(run_tracking.run_video, job, root / 'out', 0)
            source_video.assert_not_called()
            self.assertFalse(skipped)
            self.assertIsNone(record['game'])
            self.assertIsNone(record['annotated_frames'])
            self.assertEqual(record['video_sha256'], sha256(video))
            self.check_npz(root / 'out/local_video/weekend match.npz', 4, [48, 64])


if __name__ == '__main__':
    unittest.main()
