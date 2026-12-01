from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from sports_analyzer.depth import depth_map, frames, visualize


class DepthTests(TestCase):
    def test_map_preserves_values_and_checks_shape(self):
        raw = np.array([[1., np.nan], [0., 4.]], dtype=np.float32)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = raw
        result = SimpleNamespace(depth=SimpleNamespace(data=tensor))
        np.testing.assert_array_equal(depth_map(result, (2, 2, 3)), raw)
        with self.assertRaisesRegex(ValueError, 'aligned'):
            depth_map(result, (4, 3, 3))
        with self.assertRaisesRegex(ValueError, 'no depth map'):
            depth_map(SimpleNamespace(), (2, 2, 3))

    def test_invalid_visualization_does_not_modify_raw(self):
        raw = np.array([[1., np.nan], [0., 4.]], dtype=np.float32)
        frame = np.full((2, 2, 3), 255, np.uint8)
        color, overlay, stats = visualize(raw, frame)
        self.assertEqual(stats['valid_pixels'], 2)
        self.assertEqual(color[0, 1].tolist(), [0, 0, 0])
        self.assertEqual(overlay[1, 0].tolist(), [0, 0, 0])
        self.assertTrue(np.isnan(raw[0, 1]))
        self.assertEqual(visualize(np.zeros((2, 2)), frame)[2]['valid_pixels'], 0)

    def test_video_selection_reports_original_frame_indices(self):
        stream = Mock()
        stream.isOpened.return_value = True
        stream.get.side_effect = [25, 5]
        frame = np.zeros((2, 2, 3), np.uint8)
        stream.read.side_effect = [(True, frame)] * 5
        with patch('sports_analyzer.depth.cv2.VideoCapture', return_value=stream):
            sample = list(frames(Path('clip.mp4'), 1, 2, 2))
        self.assertEqual([(index, time) for index, time, _ in sample], [(1, .04), (3, .12)])
        stream.release.assert_called_once()

    def test_undecodable_video_reports_failure(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'invalid.mp4'
            path.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'Cannot open video'):
                list(frames(path, 0, 1, 1))
