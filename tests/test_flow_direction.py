from pathlib import Path
from unittest import mock
import math
import tempfile
import unittest

import numpy as np
import yaml

from scripts.evaluate_flow_direction import (angles, direction_measures, evaluate_clip, frame_state, join, judged,
                                             map_settings, plain_velocity, position_errors, read_speeds, view_frame)
from sports_analyzer.flow import speed
from sports_analyzer.ground import variant, view_axes
from sports_analyzer.movement import ground_velocity
from tests.test_depth_speed import camera, project
from tests.test_ground import person_boxes

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/flow_direction.yaml').read_text(encoding='utf-8'))
GROUND = yaml.safe_load((ROOT / 'configs/ground.yaml').read_text(encoding='utf-8'))
SHAPE = (1080, 1920)
TRUTH = dict(ransac_px=5.0, min_points=6, max_residual_px=3.0)
PITCH = np.array([(x, y) for x in (-15.0, -6.0, 3.0, 12.0) for y in (-4.0, 4.0, 12.0)])


def exact():
    """Map settings with the true focal length of the test camera."""
    return dict(GROUND['map'], **variant('row_focal', 2000.0 / SHAPE[1]))


def points(pitch, mirror=1.0):
    """{track: (X, Y, u, v)} of pitch points seen by the test camera; mirror -1 flips the pitch x axis."""
    image, _ = project(pitch, camera())
    return {i: (mirror * p[0], p[1], *q) for i, (p, q) in enumerate(zip(pitch, image))}


def sample(index, track, start, end, rx, ry, height=80.0):
    return dict(index=index, dataset='d', clip='c', track=track, start=start, end=end, rx=rx, ry=ry, height=height)


class VectorTests(unittest.TestCase):
    def test_angles(self):
        found = angles([[1, 0], [1, 0], [1, 0], [0, 0], [1, 1]], [[0, 2], [3, 0], [-1, 0], [1, 0], [1, 0]])
        np.testing.assert_allclose(found[[0, 1, 2, 4]], [90, 0, 180, 45], atol=1e-9)
        self.assertTrue(math.isnan(found[3]))

    def test_plain_velocity_counts_up_the_image_as_away(self):
        side, away = plain_velocity(30.0, -10.0, 90.0, 1.0, 1.8, 3.0)
        self.assertAlmostEqual(side, 0.6)
        self.assertAlmostEqual(away, 0.6)
        self.assertAlmostEqual(math.hypot(side, away), speed([30.0, -10.0], 90.0, 1.0, 1.8, 3.0)[0])

    def test_direction_measures_skip_nan(self):
        found = direction_measures([5, 15, 30, 100, np.nan], [20, 45])
        self.assertEqual(found['n'], 4)
        self.assertAlmostEqual(found['median_deg'], 22.5)
        self.assertAlmostEqual(found['within_20'], 0.5)
        self.assertAlmostEqual(found['within_45'], 0.75)

    def test_position_errors(self):
        row = dict(later_side=2.0, later_away=0.0, ours_side=1.0, ours_away=0.0, plain_side=0.0, plain_away=0.0,
                   true_side=2.0, true_away=1.0)
        found = position_errors([row], 1.0)
        self.assertAlmostEqual(found['stays'][0], 2.0)
        self.assertAlmostEqual(found['ours'][0], 1.0)
        self.assertAlmostEqual(found['plain'][0], 2.0)
        self.assertAlmostEqual(found['true_window'][0], 1.0)


class ViewTests(unittest.TestCase):
    def test_side_axis_points_to_the_image_right_in_both_pitch_conventions(self):
        for mirror in (1.0, -1.0):
            known = points(PITCH, mirror)
            pitch = np.array([v[:2] for v in known.values()])
            _, depth = project(PITCH, camera())
            (side, away), sign, up = view_frame(pitch, [v[2:] for v in known.values()], view_axes(pitch, depth))
            np.testing.assert_allclose(side, [mirror, 0], atol=1e-6)
            np.testing.assert_allclose(away, [0, 1], atol=1e-6)
            self.assertEqual(sign, -mirror)
            self.assertEqual(up, 1)

    def test_map_velocity_of_a_moving_player_matches_the_truth(self):
        boxes = person_boxes(PITCH)
        rows = np.column_stack([np.ones(len(boxes)), np.arange(len(boxes)), np.zeros(len(boxes)), boxes])
        for mirror in (1.0, -1.0):
            state = frame_state(rows, SHAPE, points(PITCH, mirror), exact(), TRUTH)
            self.assertIsNotNone(state['fit'])
            self.assertEqual(state['view'], 'ok')
            side, away = state['axes']
            start, end = project(PITCH[[4]], camera())[0][0], project(PITCH[[4]] + [2.0, 1.0], camera())[0][0]
            ours = ground_velocity(state['fit'], start, end - start, 1.0)
            true = np.array([2.0 * mirror, 1.0])
            self.assertLess(angles([ours], [[true @ side, true @ away]])[0], 5.0)

    def test_frame_without_enough_truth(self):
        state = frame_state(np.empty((0, 7)), SHAPE, points(PITCH[:4]), exact(), TRUTH)
        self.assertIsNone(state['fit'])
        self.assertIsNone(state['axes'])
        self.assertEqual(state['view'], 'few_points')


class ClipTests(unittest.TestCase):
    def test_evaluate_clip_in_view_axes(self):
        boxes = person_boxes(PITCH)
        rows = np.column_stack([np.ones(len(boxes)), np.arange(len(boxes)), np.zeros(len(boxes)), boxes,
                                np.ones((len(boxes), 2))])
        moved = PITCH.copy()
        moved[4] += [2.0, 1.0]
        later = moved.copy()
        later[4] += [2.0, 1.0]
        known = {1: points(PITCH), 26: points(moved), 51: points(later)}
        del known[51][5]
        start, end = project(PITCH[[4]], camera())[0][0], project(moved[[4]], camera())[0][0]
        jobs = [sample(0, 4, 1, 26, *(end - start)), sample(1, 5, 1, 26, 0.0, 0.0), sample(2, 99, 1, 26, 1.0, 1.0)]
        with tempfile.TemporaryDirectory() as folder:
            npz = Path(folder) / 'c.npz'
            np.savez(npz, boxes=rows, frames=np.array([[1.0]]), shape=np.array(SHAPE))
            with mock.patch('scripts.evaluate_flow_direction.pitch_points', return_value=(25, known)):
                out = evaluate_clip(('d', 'c', str(npz), folder, jobs, exact(), TRUTH, 1.0, 1.8, 3.0))
        self.assertEqual((out['frames'], out['frames_fit'], out['frames_view'], out['left']), (1, 1, 1, 1))
        first, second, third = out['rows']
        np.testing.assert_allclose([first['true_side'], first['true_away']], [2.0, 1.0], atol=1e-6)
        np.testing.assert_allclose([first['later_side'], first['later_away']], [2.0, 1.0], atol=1e-6)
        self.assertLess(angles([[first['ours_side'], first['ours_away']]], [[2.0, 1.0]])[0], 5.0)
        self.assertEqual((second['later'], second['box']), (0, 1))
        self.assertTrue(math.isnan(second['later_side']))
        self.assertEqual(third['box'], 0)
        self.assertTrue(math.isnan(third['ours_side']))

    def test_no_row_fit_gives_no_map_velocity(self):
        boxes = person_boxes(PITCH[:3])
        rows = np.column_stack([np.ones(3), np.arange(3), np.zeros(3), boxes, np.ones((3, 2))])
        with tempfile.TemporaryDirectory() as folder:
            npz = Path(folder) / 'c.npz'
            np.savez(npz, boxes=rows, frames=np.array([[1.0]]), shape=np.array(SHAPE))
            with mock.patch('scripts.evaluate_flow_direction.pitch_points', return_value=(25, {1: points(PITCH)})):
                out = evaluate_clip(('d', 'c', str(npz), folder, [sample(0, 1, 1, 26, 5.0, 0.0)], exact(), TRUTH,
                                     1.0, 1.8, 3.0))
        self.assertEqual(out['frames_fit'], 0)
        self.assertEqual(out['rows'][0]['frame_fit'], 0)
        self.assertTrue(math.isnan(out['rows'][0]['ours_side']))
        self.assertTrue(math.isfinite(out['rows'][0]['plain_side']))


class InputTests(unittest.TestCase):
    def write(self, folder, header, line):
        path = Path(folder) / 'speeds.csv'
        path.write_text(','.join(header) + '\n' + ','.join(line) + '\n', encoding='utf-8')
        return path

    def header(self):
        names = ['dataset', 'clip', 'track', 'role', 'team', 'start', 'end', 'true', 'x', 'x', 'x', 'x', 'rx']
        names += ['x'] * 15 + ['V0', 'V1'] + ['x'] * 7 + ['common']
        return names

    def test_read_speeds_by_position(self):
        line = ['d', 'c', '4', 'player', 'left', '1', '26', '2.0'] + ['0'] * 4 + ['3.5'] + ['0'] * 15
        line += ['1.5', '1.25'] + ['0'] * 7 + ['1']
        with tempfile.TemporaryDirectory() as folder:
            found = read_speeds(self.write(folder, self.header(), line), CONFIG['inputs']['columns'], ['d'])
            self.assertEqual(found, {('d', 'c', 4, 1, 26): (1.5, 1.25, 1, 3.5)})
            wrong = self.header()
            wrong[28] = 'V2'
            with self.assertRaises(ValueError):
                read_speeds(self.write(folder, wrong, line), CONFIG['inputs']['columns'], ['d'])

    def test_join_refuses_a_different_displacement(self):
        rows = [dict(dataset='d', clip='c', track=4, start=1, end=26, rx=3.5)]
        self.assertEqual(join(rows, {('d', 'c', 4, 1, 26): (1.5, 1.25, 1, 3.5)})[0]['V1'], 1.25)
        with self.assertRaises(ValueError):
            join(rows, {('d', 'c', 4, 1, 26): (1.5, 1.25, 1, 3.6)})
        with self.assertRaises(ValueError):
            join(rows, {})


class ConfigTests(unittest.TestCase):
    def test_map_settings_skip_frames_without_the_row_fit(self):
        settings, truth = map_settings(CONFIG)
        self.assertEqual(settings['few'], 'none')
        self.assertEqual(settings['axis'], 'distance')
        self.assertEqual(truth, GROUND['truth'])

    def test_targets_fixed(self):
        self.assertEqual(CONFIG['targets']['A']['max_deg'], 20)
        self.assertEqual(CONFIG['targets']['A']['min_speed_ms'], 2.0)
        self.assertEqual(CONFIG['evaluation']['targets_on'], 'gsr_valid')

    def test_judged(self):
        summary = [dict(kind='direction', dataset='gsr_valid', min_speed_ms=2.0, method='ours', median_deg=12.0, n=9),
                   dict(kind='next', dataset='gsr_valid', method='ours', band='all', median=1.5, n=9),
                   dict(kind='next', dataset='gsr_valid', method='stays', band='all', median=1.4, n=9)]
        found = judged(summary, CONFIG, True)
        self.assertEqual((found['A']['status'], found['B']['status']), ('met', 'missed'))
        self.assertAlmostEqual(found['B']['values']['gap'], 0.1)
        found = judged(summary, CONFIG, False)
        self.assertEqual((found['A']['status'], found['B']['status']), ('not_measured', 'not_measured'))


if __name__ == '__main__':
    unittest.main()
