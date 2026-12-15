from pathlib import Path
import unittest

import numpy as np
import yaml

from scripts.evaluate_ball_path import (ball_outcome, gap_bin, holder_outcome, interpolated, judged, name_of,
                                        rule_blocks)
from sports_analyzer.ball_path import (IDENTITY, ball_path, camera, candidates, carry, chosen, fill, frame_heights,
                                       pieces)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/ball_path.yaml').read_text(encoding='utf-8'))
RULE = dict(max_gap=5, jump=0.5, start_score=0.25, keep_score=0.1)


def shift(dx):
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])


def rows(count, dx=0.0, cuts=()):
    """Flow camera rows for frames 2..count: a pan of dx pixels per frame, cut flags at the given frames."""
    return [[f, 1, 0, dx, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, float(f in cuts), 1] for f in range(2, count + 1)]


def box(frame, x, y, score, size=10):
    return [frame, x - size / 2, y - size / 2, x + size / 2, y + size / 2, score]


class PartTests(unittest.TestCase):
    def test_candidates_and_camera(self):
        self.assertEqual(candidates([box(1, 50, 60, 0.3), box(1, 0, 0, 0.05)], 0.1), {1: [(50.0, 60.0, 0.3)]})
        matrices, cuts = camera(rows(3, 2.0, cuts=(3,)))
        self.assertEqual(sorted(matrices), [2, 3])
        self.assertEqual(cuts, {3})
        self.assertTrue(np.allclose(matrices[2], shift(2.0)))

    def test_carry_moves_forward_and_back(self):
        matrices = {2: shift(3.0), 3: shift(3.0)}
        self.assertEqual(carry((10.0, 5.0), 1, 3, matrices), (16.0, 5.0))
        self.assertEqual(carry((16.0, 5.0), 3, 1, matrices), (10.0, 5.0))
        self.assertEqual(carry((1.0, 1.0), 4, 6, {}), (1.0, 1.0))
        self.assertTrue(np.allclose(IDENTITY, shift(0.0)))

    def test_path_beats_score(self):
        # the ball moves 2 px a frame; a strong far box in frame 3 is no jump a ball can make
        found = {1: [(100, 100, 0.9)], 2: [(102, 100, 0.2)], 3: [(104, 100, 0.2), (400, 100, 0.95)],
                 4: [(106, 100, 0.3)]}
        parts = pieces(found, {}, set(), lambda f: 20.0, RULE)
        self.assertEqual(sorted(len(p) for p in parts), [1, 4])
        self.assertEqual(chosen(parts, 0.25)[3][:2], (104, 100))
        self.assertNotIn(2, chosen([[(2, 0, 0, 0.2)]], 0.25))

    def test_fill_follows_the_camera_and_blends(self):
        points = {1: (100.0, 100.0, 0.9), 5: (120.0, 100.0, 0.9)}
        out = fill(points, {f: shift(4.0) for f in range(2, 6)}, set(), lambda f: 20.0, RULE)
        self.assertEqual(sorted(out), [1, 2, 3, 4, 5])
        self.assertEqual((out[3]['filled'], out[3]['gap']), (True, 3))
        self.assertEqual(out[3]['position'], (110.0, 100.0))
        self.assertFalse(out[5]['filled'])

    def test_no_fill_over_a_cut_a_long_gap_or_a_jump(self):
        points = {1: (100.0, 100.0, 0.9), 4: (104.0, 100.0, 0.9)}
        self.assertEqual(sorted(fill(points, {}, {3}, lambda f: 20.0, RULE)), [1, 4])
        self.assertEqual(sorted(fill(points, {}, set(), lambda f: 20.0, dict(RULE, max_gap=1))), [1, 4])
        far = {1: (100.0, 100.0, 0.9), 4: (200.0, 100.0, 0.9)}
        self.assertEqual(sorted(fill(far, {}, set(), lambda f: 20.0, RULE)), [1, 4])

    def test_ball_path_end_to_end(self):
        balls = [box(1, 100, 100, 0.9), box(2, 103, 100, 0.12), box(6, 115, 100, 0.5), box(6, 500, 500, 0.05)]
        out = ball_path(balls, rows(6, 1.0), {f: 30.0 for f in range(1, 7)}, RULE)
        self.assertEqual(sorted(out), [1, 2, 3, 4, 5, 6])
        self.assertEqual([out[f]['filled'] for f in (2, 3, 6)], [False, True, False])
        self.assertEqual(out[3]['gap'], 3)

    def test_frame_heights(self):
        tracks = [[1, 1, 1, 0, 0, 10, 50, 0.9], [1, 2, 1, 0, 0, 10, 70, 0.9], [1, 3, 2, 0, 0, 10, 200, 0.9]]
        self.assertEqual(frame_heights(tracks, [1]), {1: 60.0})


class ScriptTests(unittest.TestCase):
    def test_outcomes_and_bins(self):
        self.assertEqual([ball_outcome(o, t, 20) for o, t in (((0, 0), (10, 0)), ((0, 0), (30, 0)), (None, (0, 0)),
                                                              ((0, 0), None), (None, None))],
                         ['right', 'wrong', 'missing', 'false', 'empty'])
        self.assertEqual([holder_outcome(*p) for p in ((None, None), (None, 3), (3, None), (3, 3), (3, 4))],
                         ['none', 'ours_only', 'truth_only', 'same', 'other'])
        bins = [1, 2, 5, 10]
        self.assertEqual([gap_bin(g, bins) for g in (1, 2, 3, 5, 6, 11)], ['1', '2', '3-5', '3-5', '6-10', '>10'])

    def test_interpolated_fills_short_gaps(self):
        out = interpolated({1: (0, 0, 10, 10), 3: (20, 0, 30, 10)}, range(1, 5), 0.5, 25)
        self.assertEqual(out[2], (15.0, 5.0))
        self.assertNotIn(4, out)

    def test_targets_are_judged_per_dataset(self):
        row = lambda way, same, pick, wrong, false: dict(dataset='d', way=way, holder_same=same, pick=pick,
                                                         ball_wrong=wrong, ball_false=false)
        rows = [row('today', 100, 80, 10, 5), row('interpolated', 115, 95, 15, 8), row('path_g25_j0.5_k0.25', 121, 93,
                                                                                         20, 11)]
        found = {v['target']: v['met'] for v in judged(rows, 'd', CONFIG['targets'])}
        self.assertEqual(found, dict(T1='met', T2='met', T3='missed', T4='missed'))

    def test_rules(self):
        grid = rule_blocks(CONFIG, ['sn_tracking_train'], True)
        self.assertEqual(len(grid), len(CONFIG['grid']['max_gap']) * len(CONFIG['grid']['jump']) *
                         len(CONFIG['grid']['keep_score']))
        self.assertTrue(all(r['start_score'] >= r['keep_score'] for r in grid))
        with self.assertRaises(ValueError):
            rule_blocks(CONFIG, ['sn_tracking_test'], True)
        chosen_rule = rule_blocks(CONFIG, ['sn_tracking_test'], False)[0]
        self.assertEqual(name_of(chosen_rule), f'path_g{chosen_rule["max_gap"]:g}_j{chosen_rule["jump"]:g}_k'
                                               f'{chosen_rule["keep_score"]:g}')


if __name__ == '__main__':
    unittest.main()
