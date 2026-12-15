import math
import unittest

import numpy as np

from scripts.evaluate_velocity_window import angle, available, on_axes, pick_window, window_summary
from sports_analyzer.clip import displacements, relaxed_displacements
from sports_analyzer.flow import CAMERA_COLUMNS


def camera(first, last, cut=(), invalid=()):
    rows = np.zeros((last - first + 1, len(CAMERA_COLUMNS)), np.float32)
    rows[:, 0] = np.arange(first, last + 1)
    rows[:, 1], rows[:, 5] = 1, 1
    rows[:, CAMERA_COLUMNS.index('valid')] = [f not in invalid for f in range(first, last + 1)]
    rows[:, CAMERA_COLUMNS.index('cut')] = [f in cut for f in range(first, last + 1)]
    return rows


def track(t, frames, step=2.0):
    return [[f, t, 1, 10 + step * f, 0, 20 + step * f, 40, 0.9] for f in frames]


def motion_of(tracks):
    seen = {(int(r[0]), int(r[1])) for r in tracks}
    return np.array([[f, t, 1, 0, 0, 0, 0, 0, 0, 40, 0, 40] for f, t in sorted(seen) if (f - 1, t) in seen], float)


class RelaxedTests(unittest.TestCase):
    def test_defaults_match_full_window(self):
        tracks = np.array(track(1, range(1, 27)) + track(2, range(10, 27)), float)
        full, reason = displacements(camera(2, 30), motion_of(tracks), tracks, 26, 25)
        relaxed, other, windows = relaxed_displacements(camera(2, 30), tracks, 26, 25)
        self.assertEqual((full, reason), (relaxed, other))
        self.assertEqual(windows, {1: 25})

    def test_gaps_and_young_tracks(self):
        tracks = np.array(track(1, [f for f in range(1, 27) if f not in (8, 9)]) + track(2, range(17, 27)), float)
        moved, _, windows = relaxed_displacements(camera(2, 30), tracks, 26, 25, max_missing=2)
        self.assertEqual(list(moved), [1])
        self.assertAlmostEqual(moved[1][0], 50.0)
        moved, _, windows = relaxed_displacements(camera(2, 30), tracks, 26, 25, max_missing=2, min_length=5)
        self.assertEqual(windows, {1: 25, 2: 9})
        self.assertAlmostEqual(moved[2][0], 2.0 * 9 * 25 / 9)
        self.assertEqual(relaxed_displacements(camera(2, 30), tracks, 26, 25, 2, 10)[2], {1: 25})
        self.assertEqual(relaxed_displacements(camera(2, 30, cut={20}), tracks, 26, 25, 2, 5)[0], {})

    def test_available_matches_relaxed(self):
        tracks = np.array(track(1, [f for f in range(1, 31) if f not in (8, 9)]) + track(2, range(17, 31)), float)
        cams = camera(2, 30, invalid={28})
        present = {}
        for t in (1, 2):
            boxed = np.zeros(31, int)
            boxed[tracks[tracks[:, 1] == t, 0].astype(int)] = 1
            present[t] = np.cumsum(boxed)
        flags = np.zeros(31, int)
        flags[1] = 1
        flags[28] = 1
        bad = np.cumsum(np.r_[0, flags[1:]])
        for end, k, w in ((26, 0, None), (26, 2, None), (26, 2, 5), (27, 2, 12), (30, 2, 5), (12, 0, 5)):
            moved, _, _ = relaxed_displacements(cams, tracks, end, 25, k, w)
            for t in (1, 2):
                if (end, t) in {(int(r[0]), int(r[1])) for r in tracks}:
                    self.assertEqual(available(present[t], bad, end, 25, k, w), t in moved, (end, k, w, t))


class WindowTests(unittest.TestCase):
    def test_angle_and_axes(self):
        self.assertAlmostEqual(angle((1, 0), (0, 2)), 90.0)
        self.assertAlmostEqual(angle((1, 0), (-1, 0)), 180.0)
        axes = (np.array([0.0, 1.0]), np.array([-1.0, 0.0]))
        self.assertEqual(on_axes((2.0, 3.0), axes).tolist(), [3.0, -2.0])

    def test_summary_and_pick(self):
        rows = [dict(window=5, seconds=0.2, ours_x=3.0, ours_y=0.0, true_x=3.0, true_y=0.3, next_x=3.0, next_y=0.0),
                dict(window=5, seconds=0.2, ours_x=0.0, ours_y=0.0, true_x=0.1, true_y=0.0, next_x=0.0, next_y=1.0),
                dict(window=10, seconds=0.4, ours_x=0.0, ours_y=3.0, true_x=3.0, true_y=0.0, next_x=3.0, next_y=0.0)]
        out = window_summary(rows, [5, 10], [7, 14, 20, 25], 1.0, 2.0)
        first, second = out
        self.assertEqual((first['n'], first['n_fast']), (2, 1))
        self.assertAlmostEqual(first['direction_median'], math.degrees(math.atan2(0.3, 3.0)))
        self.assertEqual(first['beats_stays'], 0.5)
        self.assertAlmostEqual(second['direction_median'], 90.0)
        self.assertEqual(pick_window(out, 20)['window'], 5)
        self.assertIsNone(pick_window(out[1:], 20))


if __name__ == '__main__':
    unittest.main()
