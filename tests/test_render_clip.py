from collections import Counter
from pathlib import Path
import unittest

import numpy as np
import yaml

from scripts.render_clip import (belongs, display_setup, draw_map, frames_wanted, layout, map_room, panel_lines,
                                 render, shots_of, steady)
from sports_analyzer.clip import (anchor_centres, hold, hold_one, map_scale, median_spread, retag, rolling,
                                  stable_tags)
from sports_analyzer.flow import CAMERA_COLUMNS
from sports_analyzer.picture import space_tones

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

    def test_lost_opponents_clear_held_pass_immediately(self):
        def sample(both):
            m = moment(('left', 'right') if both else ('left',))
            m['frame']['moved'] = {}
            m['result'] = dict(links=[(1, 3, 'pass')] if both else [], holder=1,
                               texts={1: 'pass to P3' if both else 'opponents unavailable'})
            m['closing'] = []
            m['sits'] = {p['id']: dict(team=p['team'], label='free') for p in m['frame']['players']
                         if p['team']}
            return m

        items = [sample(True), sample(False), sample(True)]
        video = dict(VIDEO, link_on_s=0, link_off_s=1, panel_refresh_s=1)
        settings = display_setup(ROOT / 'configs/clip.yaml')['settings']
        steady(items, [0, 0, 0], video, settings, 25, 1)
        self.assertEqual(items[0]['links'], [(1, 3, 'pass')])
        self.assertEqual(items[1]['links'], [])
        self.assertEqual(items[1]['holder_text'], 'opponents unavailable')
        self.assertIn('unavailable', panel_lines(items[1], video, False)[1])
        self.assertEqual(items[2]['links'], [(1, 3, 'pass')])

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


def moment(teams=('left', 'right')):
    """One rendered item: four players of the given teams around the centre, one moving, a referee, no ball."""
    spots = [(-8.0, 0.0), (8.0, 2.0), (-2.0, 9.0), (3.0, -7.0)]
    players = [dict(id=k, tag=f'P{k}', team=teams[k % len(teams)], role='player', position=xy,
                    velocity=(2.0, 0.0) if k == 1 else (0.0, 0.0), box=(100 * k, 300, 100 * k + 40, 400))
               for k, xy in enumerate(spots, 1)]
    players.append(dict(id=9, tag='P9', team=None, role='referee', position=(0.0, 0.0), velocity=None,
                        box=(600, 300, 640, 400)))
    frame = dict(frame=26, ball=None, ball_box=None, ground_map=True, notes=[], players=players)
    counts = dict(pressure=Counter(), free=Counter(), side=None, states=Counter())
    return dict(frame=frame, links=[], moving={1}, velocity={p['id']: p['velocity'] for p in players},
                moved={1: (20.0, 0.0)}, holder=None, holder_text=None, counts=counts)


class SpaceTests(unittest.TestCase):
    def setUp(self):
        self.setup = display_setup(ROOT / 'configs/clip.yaml')
        self.video, self.style = self.setup['video'], self.setup['style']
        self.off = dict(self.video, space=False)

    def frame(self, video, m=None):
        image = np.full((720, 1280, 3), 90, np.uint8)
        return render(image, m or moment(), layout(video), 20.0, (0.0, 0.0), self.style, video,
                      self.setup['settings'], 'clip', 25.0, 'credit', False)

    def test_setting_from_the_drawing_config(self):
        self.assertTrue(self.video['space'])
        box = layout(self.video)['map']
        self.assertEqual(map_room(box, self.off)[1] + 2 * int(1.2 * self.video['map_text']),
                         map_room(box, self.video)[1])
        self.assertEqual(map_room(box, self.off), map_room(box, {k: v for k, v in self.video.items() if k != 'space'}))

    def test_off_as_before_and_on_changes_only_the_map(self):
        before = {k: v for k, v in self.video.items() if k != 'space'}
        off = self.frame(self.off)
        self.assertTrue(np.array_equal(off, self.frame(before)))
        on = self.frame(self.video)
        x, y, w, h = layout(self.video)['map']
        ys, xs = np.nonzero((on != off).any(2))
        self.assertGreater(len(ys), 0)
        self.assertTrue(ys.min() >= y and ys.max() < y + h and xs.min() >= x and xs.max() < x + w)
        for key, tone in space_tones(self.style).items():
            self.assertGreater(int((on == tone).all(2).sum()), 20 * int((off == tone).all(2).sum()) + 500, key)

    def test_numbers_line_and_fewer_than_two_teams(self):
        box = layout(self.video)['map']
        canvas = np.full((1080, 1920, 3), 40, np.uint8)
        texts = [t for t, *_ in draw_map(canvas, moment(), box, 20.0, (0.0, 0.0), self.style, self.video,
                                         self.setup['settings'], False)]
        self.assertTrue(any(t.startswith('left ') and t.endswith('%') for t in texts))
        self.assertTrue(any(t.startswith('contested ') for t in texts))
        self.assertIn('(with movement; visible players only)', texts)
        alone = np.full((1080, 1920, 3), 40, np.uint8)
        texts = [t for t, *_ in draw_map(alone, moment(('left',)), box, 20.0, (0.0, 0.0), self.style, self.video,
                                         self.setup['settings'], False)]
        self.assertIn('space: not shown, fewer than two teams on the map', texts)
        self.assertFalse(any('%' in t for t in texts))
        self.assertTrue(all(int((alone == tone).all(2).sum()) < 200 for tone in space_tones(self.style).values()))


if __name__ == '__main__':
    unittest.main()
