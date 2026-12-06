from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import os
import unittest

import cv2
import numpy as np

from sports_analyzer import tracking
from sports_analyzer.tracking import (better_flip, box_outcome, check_confidence, class_ids, iou, match_boxes,
                                      new_tracker, read_frames, retrack, track_clip, track_quality, track_rows,
                                      tracker_settings)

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


def frames(n):
    return [(f, np.full((48, 64, 3), f, np.uint8)) for f in range(1, n + 1)]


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
            tracks, detections = track_clip(model, iter(frames(5)), DETECTOR, [0], tracker)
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
            tracks, detections = track_clip(FakeModel(), frames(4), DETECTOR, [0], tracker)
            again = retrack(detections, range(1, 5), (48, 64), tracker)
        np.testing.assert_array_equal(again, tracks)
        self.assertEqual(tracker.resets, 2)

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


if __name__ == '__main__':
    unittest.main()
