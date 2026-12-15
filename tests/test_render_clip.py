from collections import Counter
from pathlib import Path
import unittest

import numpy as np
import yaml

from scripts.render_clip import belongs, frames_wanted, layout, map_room, panel_lines, shots_of
from sports_analyzer.clip import (anchor_centres, hold, hold_one, map_scale, median_spread, retag, rolling,
                                  stable_tags)
from sports_analyzer.flow import CAMERA_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/clip.yaml').read_text(encoding='utf-8'))
VIDEO = dict(CONFIG['video'], **{k: CONFIG['drawing'][k] for k in ('arrow', 'predicted', 'predicted_share')})


class TagTests(unittest.TestCase):
    def test_order_of_first_appearance_then_left_to_right(self):
        tracks = np.array([[3, 50, 1, 900, 0, 950, 90, 1], [1, 70, 1, 500, 0, 550, 90, 1],
                           [1, 60, 1, 100, 0, 150, 90, 1], [2, 60, 1, 110, 0, 160, 90, 1],
                           [5, 80, 1, 10, 0, 50, 90, 1], [9, 90, 1, 0, 0, 40, 90, 1]], np.float32)
        roles = {50: 'player', 60: 'player', 70: 'referee', 80: 'player'}
        self.assertEqual(stable_tags(tracks, roles, 1, 8), {60: 1, 70: 2, 50: 3, 80: 4})
        self.assertEqual(stable_tags(tracks, roles, 2, 4), {60: 1, 50: 2})

    def test_retag_keeps_ids(self):
        frame = dict(frame=1, players=[dict(id=60, tag='P2'), dict(id=50, tag='P1')])
        self.assertEqual([(p['id'], p['tag']) for p in retag(frame, {60: 1, 50: 3})['players']],
                         [(60, 'P1'), (50, 'P3')])


class HoldTests(unittest.TestCase):
    def test_link_shown_after_on_and_kept_after_off(self):
        state, shown = {}, []
        for present in [{'a'}, {'a'}, {'a'}, set(), set(), set(), set()]:
            shown.append('a' in hold(state, present, 3, 2))
        self.assertEqual(shown, [False, False, True, True, True, False, False])

    def test_short_flicker_never_shown(self):
        state = {}
        found = [hold(state, present, 3, 2) for present in [{'b'}, set(), {'b'}, {'b'}, set()]]
        self.assertEqual(found, [set()] * 5)
        self.assertEqual(state, {})

    def test_gap_shorter_than_off_keeps_link(self):
        state = {}
        found = [bool(hold(state, p, 2, 2)) for p in [{'c'}, {'c'}, set(), {'c'}, set(), set(), set()]]
        self.assertEqual(found, [False, True, True, True, True, True, False])

    def test_holder_changes_after_frames(self):
        state = {}
        found = [hold_one(state, v, 3) for v in [7, 7, 9, 9, 7, 9, 9, 9, None, None, None]]
        self.assertEqual(found, [7, 7, 7, 7, 7, 7, 7, 9, 9, 9, None])

    def test_pass_and_press_follow_the_shown_holder(self):
        self.assertTrue(belongs((1, 2, 'pass'), 1))
        self.assertFalse(belongs((1, 2, 'pass'), 2))
        self.assertTrue(belongs((3, 1, 'press'), 1))
        self.assertFalse(belongs((3, 1, 'press'), None))
        self.assertTrue(belongs((3, 4, 'mark'), None))
        self.assertTrue(belongs((3, 4, 'closes'), 1))

    def test_rolling_mean_and_reset(self):
        history = {}
        self.assertEqual(rolling(history, 1, (1.0, 0.0), 2), (1.0, 0.0))
        self.assertEqual(rolling(history, 1, (3.0, 2.0), 2), (2.0, 1.0))
        self.assertEqual(rolling(history, 1, (5.0, 2.0), 2), (4.0, 2.0))
        self.assertIsNone(rolling(history, 1, None, 2))
        self.assertEqual(rolling(history, 1, (9.0, 9.0), 2), (9.0, 9.0))


class MapTests(unittest.TestCase):
    def test_median_spread(self):
        middle, spread = median_spread([(0, 0), (2, 0), (4, 10)])
        self.assertEqual(middle, (2.0, 0.0))
        self.assertEqual(spread, (2.0, 10.0))
        self.assertIsNone(median_spread([]))

    def test_scale_fits_share_of_frames(self):
        spreads = [(10, 5)] * 9 + [(100, 5)]
        scale = map_scale(spreads, (400, 400), 0.9, 0.0)
        self.assertAlmostEqual(scale, 400 / 2 / np.quantile([10] * 9 + [100], 0.9))
        self.assertIsNone(map_scale([], (400, 400), 0.9, 0.0))

    def test_centres_smoothed_within_a_shot(self):
        medians = [(0.0, 0.0), (2.0, 0.0), None, (4.0, 0.0), (100.0, 0.0)]
        centres = anchor_centres(medians, [0, 0, 0, 0, 1], 1)
        self.assertEqual(centres, [(1.0, 0.0), (1.0, 0.0), (3.0, 0.0), (4.0, 0.0), (100.0, 0.0)])
        self.assertEqual(anchor_centres([None], [0], 3), [None])

    def test_layout_inside_the_frame(self):
        view = layout(VIDEO)
        for name in ('picture', 'map'):
            x, y, w, h = view[name]
            self.assertTrue(0 <= x and x + w <= VIDEO['width'] and 0 <= y and y + h <= VIDEO['height'])
        self.assertTrue(all(v > 0 for v in map_room(view['map'], VIDEO)[2:]))


class ClipTests(unittest.TestCase):
    def test_frames_wanted(self):
        args = type('Args', (), dict(start=2.0, seconds=1.0, every=5))
        self.assertEqual(frames_wanted(args, 1, 750, 25), [51, 56, 61, 66, 71])
        whole = type('Args', (), dict(start=0.0, seconds=None, every=1))
        self.assertEqual(len(frames_wanted(whole, 1, 30, 25)), 30)

    def test_shots_start_at_cuts(self):
        rows = np.zeros((5, len(CAMERA_COLUMNS)), np.float32)
        rows[:, 0] = [2, 3, 4, 5, 6]
        rows[2, CAMERA_COLUMNS.index('cut')] = 1
        shots, cuts = shots_of(rows, [1, 2, 3, 4, 5, 6])
        self.assertEqual(shots, [0, 0, 0, 1, 1, 1])
        self.assertEqual(cuts, {4})

    def test_panel_lines(self):
        frame = dict(frame=10, ball=(0, 0), ground_map=True,
                     players=[dict(id=5, tag='P1', team='left', role='player'),
                              dict(id=6, tag='P2', team='right', role='player')])
        m = dict(frame=frame, holder=5, holder_text='room to carry', links=[(6, 5, 'press')],
                 counts=dict(pressure=Counter(left=1), free=Counter(left=2), side='left',
                             states=Counter(jogging=2)))
        lines = panel_lines(m, VIDEO, False)
        self.assertEqual(lines[0], 'Ball: P1 (left): room to carry')
        self.assertEqual(lines[1], 'Press: P2 on P1')
        self.assertIn('free attackers (left): 2', lines[2])
        self.assertEqual(lines[3], 'Moving: jogging 2')
        self.assertIn('camera cut', panel_lines(m, VIDEO, True)[0])


if __name__ == '__main__':
    unittest.main()
