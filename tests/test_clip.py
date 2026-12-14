from pathlib import Path
import math
import unittest

import numpy as np
import yaml

from sports_analyzer import ground
from sports_analyzer.clip import (best_ball, build_frame, clip_map, clip_picture, clip_slide, displacements,
                                  drawing_frame, holder_kinds, load_settings, map_view, move_key, overlay_map,
                                  track_roles, velocity_on_map, window_length, window_state)
from sports_analyzer.flow import CAMERA_COLUMNS, MOTION_COLUMNS
from sports_analyzer.picture import colour, draw_map, fit, space_of, space_tones, space_words
from sports_analyzer.suggestions import load_settings as suggestion_settings, suggest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/clip.yaml').read_text(encoding='utf-8'))
SETTINGS = load_settings(CONFIG, ROOT)
SHAPE = (1080, 1920)


def camera(first, last, cut=(), invalid=()):
    """Camera rows of pairs first+1..last: a shift of 5 pixels to the right per pair."""
    rows = []
    for f in range(first + 1, last + 1):
        row = dict.fromkeys(CAMERA_COLUMNS, 0.0)
        row.update(frame=f, m00=1, m11=1, m02=5, valid=int(f not in invalid), cut=int(f in cut))
        rows.append([row[k] for k in CAMERA_COLUMNS])
    return np.array(rows, np.float32)


def boxes(rows):
    """People in a row-fit layout: heights grow with the bottom row, as seen by a camera."""
    out = []
    for i, (u, bottom) in enumerate(rows):
        h = 0.1 * bottom + 20
        out.append((u - h / 5, bottom - h, u + h / 5, bottom))
    return out


LAYOUT = boxes([(300, 500), (600, 600), (900, 700), (1200, 800), (1500, 900), (400, 950), (1700, 650), (800, 450)])


def people(teams=('left', 'right') * 4):
    return [dict(id=10 + i, team=t, role='player', box=b) for i, (t, b) in enumerate(zip(teams, LAYOUT))]


class WindowTests(unittest.TestCase):
    def test_length_from_frame_rate(self):
        self.assertEqual(window_length(1.0, 25), (25, 1.0))
        self.assertEqual(window_length(1.0, 30)[0], 30)

    def test_usable_window(self):
        self.assertIsNone(window_state(camera(1, 60), 10, 35))

    def test_cut_and_invalid_and_start(self):
        self.assertIn('cut', window_state(camera(1, 60, cut={20}), 10, 35))
        self.assertIn('not found', window_state(camera(1, 60, invalid={20}), 10, 35))
        self.assertIn('not in the clip', window_state(camera(5, 60), 2, 27))

    def test_displacement_without_camera(self):
        tracks = np.array([[f, 7, 1, 100 + 6 * (f - 1), 100, 140 + 6 * (f - 1), 200, 0.9] for f in range(1, 31)] +
                          [[f, 8, 1, 500, 100, 540, 200, 0.9] for f in range(10, 31)], np.float32)
        motion = np.array([[f, t, 1, *[0.0] * 9] for f in range(2, 31) for t in (7, 8) if t == 7 or f > 10],
                          np.float32).reshape(-1, len(MOTION_COLUMNS))
        moved, reason = displacements(camera(1, 30), motion, tracks, 26, 25)
        self.assertIsNone(reason)
        self.assertEqual(set(moved), {7})
        # 150 pixels by the box, 125 by the camera.
        np.testing.assert_allclose(moved[7], (25.0, 0.0))

    def test_cut_gives_no_movement(self):
        tracks = np.array([[f, 7, 1, 100, 100, 140, 200, 0.9] for f in range(1, 31)], np.float32)
        motion = np.array([[f, 7, 1, *[0.0] * 9] for f in range(2, 31)], np.float32)
        moved, reason = displacements(camera(1, 30, cut={12}), motion, tracks, 26, 25)
        self.assertEqual(moved, {})
        self.assertIn('cut', reason)


class FrameTests(unittest.TestCase):
    def test_settings_frozen(self):
        self.assertEqual(SETTINGS['window_s'], 1.0)
        self.assertEqual(SETTINGS['radius'], 3.0)
        self.assertEqual(SETTINGS['limits'], [7, 15, 20, 25])

    def test_ids_tags_positions(self):
        frame = build_frame(26, people(), None, SHAPE, SETTINGS, {}, 1.0)
        self.assertTrue(frame['ground_map'])
        self.assertEqual([p['tag'] for p in frame['players']], [f'P{k}' for k in range(1, 9)])
        xs = [p['box'][0] for p in frame['players']]
        self.assertEqual(xs, sorted(xs))
        self.assertEqual({p['id'] for p in frame['players']}, set(range(10, 18)))
        self.assertTrue(all(p['position'] is not None and p['velocity'] is None for p in frame['players']))
        self.assertIn('no ball', frame['notes'])

    def test_velocity_through_map(self):
        frame = build_frame(26, people(), None, SHAPE, SETTINGS, {12: (40.0, 0.0)}, 1.0)
        mover = next(p for p in frame['players'] if p['id'] == 12)
        self.assertGreater(mover['velocity'][0], 0)
        self.assertAlmostEqual(mover['velocity'][1], 0, places=6)
        fit = ground.fit_frame(LAYOUT, SHAPE, SETTINGS['ground'])
        x, y = (LAYOUT[2][0] + LAYOUT[2][2]) / 2, LAYOUT[2][3]
        expected = np.subtract(ground.to_ground(fit, (x, y)), ground.to_ground(fit, (x - 40, y)))
        np.testing.assert_allclose(mover['velocity'], expected, atol=1e-9)
        self.assertTrue(any('no movement for' in n for n in frame['notes']))

    def test_half_second_window_doubles_speed(self):
        fit = ground.fit_frame(LAYOUT, SHAPE, SETTINGS['ground'])
        one = velocity_on_map(fit, (900, 700), (30, -10), 1.0)
        half = velocity_on_map(fit, (900, 700), (30, -10), 0.5)
        np.testing.assert_allclose(half, np.multiply(one, 2))
        self.assertIsNone(velocity_on_map(None, (900, 700), (30, -10), 1.0))

    def test_no_map_and_no_teams(self):
        frame = build_frame(26, people((None,) * 8)[:3], (1, 2, 3, 4), SHAPE, SETTINGS, {}, 1.0)
        self.assertTrue(frame['ground_mode'].startswith('few'))
        self.assertIn('no team split', frame['notes'])
        self.assertIn('fewer than 6 people (3)', frame['notes'])
        empty = build_frame(26, [], (1, 2, 3, 4), SHAPE, SETTINGS, {}, 1.0)
        self.assertFalse(empty['ground_map'])
        self.assertIn('ground map not usable', empty['notes'])
        self.assertIsNone(empty['ball'])

    def test_suggestions_tell_movement(self):
        moved = {p['id']: (60.0, 0.0) for p in people()}
        frame = build_frame(26, people(), None, SHAPE, SETTINGS, moved, 1.0)
        result = suggest(frame, suggestion_settings(ROOT))
        self.assertTrue(all('jogging' in t or 'running' in t or 'walking' in t or 'sprint' in t
                            for t in result['texts'].values()))
        self.assertEqual(set(result['texts']), set(range(10, 18)))


class RunTests(unittest.TestCase):
    def test_roles_from_most_frequent_class(self):
        tracks = np.array([[1, 1, 1, 0, 0, 1, 1, 1], [2, 1, 2, 0, 0, 1, 1, 1], [3, 1, 1, 0, 0, 1, 1, 1],
                           [1, 2, 2, 0, 0, 1, 1, 1], [1, 3, 0, 0, 0, 1, 1, 1]], np.float32)
        names = {'0': 'ball', '1': 'player', '2': 'referee'}
        self.assertEqual(track_roles(tracks, names, CONFIG['roles']), {1: 'player', 2: 'referee'})

    def test_best_ball(self):
        balls = np.array([[5, 1, 1, 3, 3, 0.3], [5, 10, 10, 12, 12, 0.8], [5, 20, 20, 22, 22, 0.1],
                          [6, 1, 1, 3, 3, 0.2]], np.float32)
        self.assertEqual(best_ball(balls, 5, 0.25), (10.0, 10.0, 12.0, 12.0))
        self.assertIsNone(best_ball(balls, 6, 0.25))


class DrawingTests(unittest.TestCase):
    def test_drawing_ids_are_tag_numbers(self):
        frame = build_frame(26, people(), None, SHAPE, SETTINGS, {}, 1.0)
        shown, texts, links = drawing_frame(frame, {10: 'a', 11: 'b'}, [(10, 11, 'press')])
        number = {p['id']: int(p['tag'][1:]) for p in frame['players']}
        self.assertEqual(texts, {number[10]: 'a', number[11]: 'b'})
        self.assertEqual(links, [(number[10], number[11], 'press')])
        self.assertEqual(sorted(p['id'] for p in shown['players']), list(range(1, 9)))

    def test_map_overlay(self):
        style = yaml.safe_load((ROOT / 'configs/picture.yaml').read_text(encoding='utf-8'))['drawing']
        frame = build_frame(26, people(), None, SHAPE, SETTINGS, {12: (200.0, 0.0)}, 1.0)
        to_px = map_view(frame, style, ROOT)
        inside = [to_px(p['position']) for p in frame['players']]
        self.assertTrue(all(0 <= x < style['map']['width'] and 0 <= y < style['map']['height'] for x, y in inside))
        canvas = np.zeros((style['map']['height'], style['map']['width'], 3), np.uint8)
        overlay_map(canvas, frame, style, CONFIG['drawing'], SETTINGS['limits'], SETTINGS['horizon'], ROOT)
        self.assertGreater(int(canvas.sum()), 0)
        still = np.zeros_like(canvas)
        overlay_map(still, build_frame(26, people(), None, SHAPE, SETTINGS, {}, 1.0), style, CONFIG['drawing'],
                    SETTINGS['limits'], SETTINGS['horizon'], ROOT)
        self.assertEqual(int(still.sum()), 0)
        self.assertTrue(math.isfinite(next(p for p in frame['players'] if p['id'] == 12)['velocity'][0]))


    def test_holder_and_kinds_in_drawing_ids(self):
        result = dict(holder=12, players={10: dict(kind='press'), 12: dict(kind='pass')})
        self.assertEqual(holder_kinds(result, {10: 3, 12: 5}), (5, {3: 'press', 5: 'pass'}))
        self.assertEqual(holder_kinds(dict(result, holder=None), {10: 3, 12: 5})[0], None)

    def test_arrow_colour_apart_from_the_others(self):
        style = yaml.safe_load((ROOT / 'configs/picture.yaml').read_text(encoding='utf-8'))['drawing']
        taken = [*style['colours'].values(), *style['links'].values(), CONFIG['drawing']['closes']]
        arrow = np.array(CONFIG['drawing']['arrow'])
        self.assertTrue(all(np.abs(arrow - np.array(c)).sum() >= 100 for c in taken))

    def test_key_map_and_slide_sizes(self):
        style = yaml.safe_load((ROOT / 'configs/picture.yaml').read_text(encoding='utf-8'))['drawing']
        extra = CONFIG['drawing']
        self.assertEqual(move_key(600, 20, 3, style, extra, ROOT).shape, (36, 600, 3))
        frame = dict(build_frame(26, people(), (950, 690, 960, 700), SHAPE, SETTINGS, {12: (200.0, 0.0)}, 1.0),
                     moved={12: (200.0, 0.0)}, shape=list(SHAPE))
        shown, texts, links = drawing_frame(frame, {p['id']: 'keep the shape' for p in frame['players']}, [])
        top = clip_map(frame, shown, links, style, extra, SETTINGS, ROOT, holder=1)
        self.assertEqual(top.shape, (style['map']['height'], style['map']['width'], 3))
        image = np.full(SHAPE + (3,), 90, np.uint8)
        slide = clip_slide(image, frame, shown, texts, links, style, extra, SETTINGS, {k: 'keep_shape' for k in texts},
                           1, 'title', 'credit', ROOT)
        self.assertEqual(slide.shape, (style['slide']['height'], style['slide']['width'], 3))


class SpaceTests(unittest.TestCase):
    def setUp(self):
        self.style = yaml.safe_load((ROOT / 'configs/picture.yaml').read_text(encoding='utf-8'))['drawing']
        self.extra = CONFIG['drawing']
        self.frame = dict(build_frame(26, people(), (950, 690, 960, 700), SHAPE, SETTINGS, {12: (200.0, 0.0)}, 1.0),
                          moved={12: (200.0, 0.0)}, shape=list(SHAPE))
        self.shown, self.texts, self.links = drawing_frame(self.frame, {p['id']: 'keep the shape'
                                                                        for p in self.frame['players']}, [])
        self.image = np.full(SHAPE + (3,), 90, np.uint8)

    def slide(self, style):
        return clip_slide(self.image, self.frame, self.shown, self.texts, self.links, style, self.extra, SETTINGS,
                          None, 1, 'title', 'credit', ROOT)

    def test_overlay_follows_the_map_with_the_space_line(self):
        to_px = map_view(self.shown, self.style, ROOT)
        drawn = draw_map(self.shown, [], self.style, ROOT, None, True)
        for p in self.shown['players']:
            x, y = to_px(p['position'])
            self.assertEqual(tuple(drawn[y, x]), colour(p, self.style['colours']), p['id'])

    def test_off_as_before_and_on_changes_only_the_map(self):
        before = {k: v for k, v in self.style.items() if not k.startswith('space')}
        off = self.slide(dict(self.style, space=False))
        self.assertTrue(np.array_equal(off, self.slide(before)))
        self.assertTrue(np.array_equal(
            clip_map(self.frame, self.shown, self.links, before, self.extra, SETTINGS, ROOT, 1),
            clip_map(self.frame, self.shown, self.links, dict(self.style, space=False), self.extra, SETTINGS, ROOT,
                     1)))
        on, slide = self.slide(self.style), self.style['slide']
        top = slide['margin'] + int(1.5 * slide['title_size'])
        bottom = slide['height'] - slide['margin'] - int(1.5 * slide['credit_size'])
        picture = fit(clip_picture(self.image, self.frame, self.shown, self.links, self.style, self.extra,
                                   SETTINGS['limits'], ROOT, 1),
                      int(slide['width'] * slide['left']) - slide['margin'], bottom - top)
        ys, xs = np.nonzero((on != off).any(2))
        self.assertGreater(len(ys), 0)
        self.assertTrue(ys.min() >= top and ys.max() < top + int((bottom - top) * slide['map_share']))
        self.assertGreaterEqual(xs.min(), 2 * slide['margin'] + picture.shape[1])
        self.assertGreater(int((on == space_tones(self.style)['right']).all(2).sum()), 1000)

    def test_clip_map_uses_the_velocities(self):
        found = space_of(self.shown, self.style, ROOT, True)
        self.assertTrue(found['moving'])
        self.assertIn('with movement', space_words(found)[-1][1])
        moved = next(p for p in self.shown['players'] if p['velocity'] is not None)
        still = dict(self.shown, players=[dict(p, velocity=None) if p is moved else p for p in self.shown['players']])
        self.assertFalse(np.array_equal(found['owner'], space_of(still, self.style, ROOT, True)['owner']))


if __name__ == '__main__':
    unittest.main()
