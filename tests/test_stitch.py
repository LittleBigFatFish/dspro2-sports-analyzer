import itertools
import unittest

import numpy as np

from scripts.evaluate_stitch import id_true_positives, judge, lived, pick, switches
from sports_analyzer.flow import CAMERA_COLUMNS
from sports_analyzer.stitch import (assign, chains, gap_camera, hungarian, offset, pieces, relabel, select)

SETTINGS = dict(max_gap_s=1.0, position_limit=1.0, spread_per_s=1.0, height_ratio=1.5, shirt_limit=0.7)


def camera_row(frame, shift=0.0, cut=0, valid=1):
    row = np.zeros(len(CAMERA_COLUMNS), np.float32)
    row[:7] = (frame, 1, 0, shift, 0, 1, 0)
    row[CAMERA_COLUMNS.index('cut')], row[CAMERA_COLUMNS.index('valid')] = cut, valid
    return row


def pair(a, b, gap=5, distance=0.5, cut=False, shirt=0.2, other_team=False):
    return dict(a=a, b=b, gap=gap, distance=distance, cut=cut, shirt=shirt, other_team=other_team)


class StitchTests(unittest.TestCase):
    def test_pieces_keep_class_and_last_movement(self):
        tracks = np.array([[1, 7, 1, 0, 0, 10, 20, .9], [2, 7, 1, 2, 0, 12, 20, .9], [3, 7, 1, 4, 0, 14, 20, .9],
                           [2, 8, 2, 50, 0, 60, 20, .9]], float)
        motion = np.array([[2, 7, 1, 2, 0, 1, 0, 0, 0, 20, 0, 20], [3, 7, 1, 2, 0, 0, 0, 0, 0, 20, 0, 20]], float)
        parts = pieces(tracks, [1], motion)
        self.assertEqual(list(parts), [7])
        self.assertEqual((parts[7]['first'], parts[7]['last'], parts[7]['boxes']), (1, 3, 3))
        self.assertEqual(parts[7]['end'], (4, 0, 14, 20))
        self.assertEqual(parts[7]['velocity'], (1.5, 0.0))

    def test_gap_camera_chains_and_sees_cuts(self):
        rows = {f: camera_row(f, 2.0) for f in range(2, 6)}
        matrix, cut = gap_camera(rows, 1, 5)
        self.assertAlmostEqual(matrix[0, 2], 8.0)
        self.assertFalse(cut)
        rows[4] = camera_row(4, 2.0, cut=1)
        rows[3] = camera_row(3, 50.0, valid=0)
        matrix, cut = gap_camera(rows, 1, 5)
        self.assertAlmostEqual(matrix[0, 2], 6.0)
        self.assertTrue(cut)

    def test_offset_in_box_heights(self):
        a = dict(last=10, end=(0, 0, 10, 20), velocity=(1.0, 0.0))
        b = dict(first=12, start=(12, 0, 22, 20))
        rows = {11: camera_row(11, 5.0), 12: camera_row(12, 5.0)}
        distance, cut = offset(a, b, rows, 25.0)
        self.assertAlmostEqual(distance, 0.0)
        self.assertFalse(cut)

    def test_select_gates(self):
        table = [pair(1, 2), pair(3, 4, cut=True), pair(5, 6, other_team=True), pair(7, 8, shirt=0.9),
                 pair(9, 10, distance=1.3), pair(11, 12, gap=30), pair(13, 14, shirt=None)]
        kept = select(table, SETTINGS, 25.0)
        self.assertEqual([(a, b) for a, b, _ in kept], [(1, 2), (13, 14)])
        self.assertTrue(all(0 <= c < 1 for _, _, c in kept))
        self.assertEqual(len(select([pair(9, 10, distance=1.1, gap=5)], SETTINGS, 25.0)), 1)

    def test_assign_best_total_not_greedy(self):
        edges = [('a', 'x', 0.1), ('a', 'y', 0.2), ('b', 'x', 0.25), ('c', 'z', 0.4)]
        self.assertEqual(assign(edges), [('a', 'y'), ('b', 'x'), ('c', 'z')])
        self.assertEqual(assign([]), [])

    def test_hungarian_brute_force(self):
        rng = np.random.default_rng(1)
        for n in (1, 3, 5):
            cost = rng.random((n, n))
            best = min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
            found = hungarian(cost)
            self.assertAlmostEqual(sum(cost[i, found[i]] for i in range(n)), best)

    def test_chains_and_relabel(self):
        mapping = chains([(1, 4), (4, 9)], [1, 4, 9, 5])
        self.assertEqual(mapping, {1: 1, 4: 1, 9: 1, 5: 5})
        rows = np.array([[1, 4, 0], [2, 9, 0], [3, 6, 0]], float)
        self.assertEqual(relabel(rows, mapping)[:, 1].tolist(), [1, 1, 6])
        self.assertEqual(rows[:, 1].tolist(), [4, 9, 6])


class MeasureTests(unittest.TestCase):
    def test_judge(self):
        self.assertEqual(judge([(1, 2), (3, 4), (5, 6)], {1: 'A', 2: 'A', 3: 'A', 4: 'B', 5: 'C'}),
                         dict(right=1, wrong=1, not_judged=1))

    def test_switches_and_idtp(self):
        matches = [(1, 10, 'A'), (2, 10, 'A'), (3, 11, 'A'), (4, 11, 'A'), (1, 12, 'B'), (2, 12, 'B')]
        before = {10: 10, 11: 11, 12: 12}
        after = {10: 10, 11: 10, 12: 12}
        self.assertEqual((switches(matches, before), switches(matches, after)), (1, 0))
        self.assertEqual((id_true_positives(matches, before), id_true_positives(matches, after)), (4, 6))

    def test_lived(self):
        frames = {10: [1, 2, 3], 11: [5, 6, 7]}
        matches = [(3, 10, 'A'), (7, 11, 'A')]
        self.assertEqual(lived(matches, frames, {10: 10, 11: 11}, 2), (2, 2))
        self.assertEqual(lived(matches, frames, {10: 10, 11: 11}, 3), (0, 0))
        self.assertEqual(lived(matches, frames, {10: 10, 11: 10}, 3), (1, 0))

    def test_pick(self):
        rows = [dict(setting=0, right=0, wrong=0, wrong_share=float('nan')),
                dict(setting=1, right=10, wrong=1, wrong_share=0.09), dict(setting=2, right=8, wrong=0,
                                                                          wrong_share=0.0),
                dict(setting=3, right=8, wrong=0, wrong_share=0.0)]
        self.assertEqual(pick(rows, 0.05)['setting'], 2)
        self.assertIsNone(pick(rows[:2], 0.05))


if __name__ == '__main__':
    unittest.main()
