"""Exercise player-only association without loading a checkpoint."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_video_baseline.py'
SPEC = spec_from_file_location('run_video_baseline', SCRIPT)
video = module_from_spec(SPEC)
SPEC.loader.exec_module(video)


class Detections:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = map(np.asarray, (xyxy, conf, cls))

    def __getitem__(self, mask):
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])


class AssociationTests(TestCase):
    def test_tracks_only_players_and_retains_original_boxes(self):
        boxes = Detections([[0, 0, 2, 2], [1, 1, 6, 11], [7, 1, 12, 11], [10, 1, 15, 11]],
                           [.8, .9, .6, .85], [0, 1, 2, 1])
        # ByteTrack returns filtered detection index 1 and a smoothed box.
        tracker = Mock()
        tracker.update.return_value = np.array([[20, 21, 25, 32, 42, .85, 1, 1]])
        records = video.records_for_frame(boxes, tracker)
        self.assertEqual(tracker.update.call_args.args[0].cls.tolist(), [1, 1])
        self.assertEqual([row['track_id'] for row in records], [None, None, None, 42])
        self.assertEqual(records[-1]['xyxy'], [10, 1, 15, 11])

    def test_tracker_advances_without_player_observations(self):
        tracker = Mock()
        tracker.update.return_value = []
        boxes = Detections([[0, 0, 2, 2]], [.8], [0])
        result = video.records_for_frame(boxes, tracker)
        self.assertEqual(tracker.update.call_args.args[0].cls.size, 0)
        self.assertIsNone(result[0]['track_id'])
