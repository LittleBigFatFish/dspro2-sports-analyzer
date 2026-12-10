from pathlib import Path
from unittest import mock
import json
import math
import sys
import tempfile
import types
import unittest

import numpy as np
import yaml

from scripts.evaluate_movement import band_rows, check_mode, clip_positions, evaluate_clip, read_speeds, target
from sports_analyzer.movement import (BANDS, band, band_agreement, band_name, closest_approach, closing_down,
                                      closing_speed, degrade, ground_velocity, movement_states, next_positions,
                                      predict, time_to_reach, track_velocities, velocity)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/movement.yaml').read_text(encoding='utf-8'))
LIMITS = CONFIG['bands']['limits_kmh']


def player(id, team, position, velocity=None, role='player'):
    return dict(id=id, team=team, role=role, position=position, velocity=velocity)


class BandTests(unittest.TestCase):
    def test_limits_from_config(self):
        self.assertEqual(LIMITS, [7, 15, 20, 25])
        self.assertEqual(CONFIG['bands']['names'], list(BANDS))

    def test_band_edges_in_kmh(self):
        speeds = np.array([0, 6.9, 7, 14.9, 15, 19.9, 20, 24.9, 25, 36]) / 3.6
        np.testing.assert_array_equal(band(speeds, LIMITS), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])

    def test_missing_speed(self):
        np.testing.assert_array_equal(band([np.nan, np.inf, 1.0], LIMITS), [-1, -1, 0])
        self.assertIsNone(band_name(None, LIMITS))
        self.assertIsNone(band_name(math.nan, LIMITS))
        self.assertEqual(band_name(5.0, LIMITS), 'running')

    def test_movement_states(self):
        frame = dict(frame=3, ball=None, players=[player(1, 'left', (0, 0), (3.0, 4.0)), player(2, 'right', (1, 1))])
        self.assertEqual(movement_states(frame, LIMITS), {1: 'running', 2: None})

    def test_agreement_and_table(self):
        true = np.array([1, 1, 3, 5, 8]) / 1.0
        found, table = band_agreement(true, np.array([1, 2.5, 3, 7.5, np.nan]), LIMITS)
        self.assertEqual(found['n'], 4)
        self.assertAlmostEqual(found['same'], 0.5)
        self.assertAlmostEqual(found['within_one'], 0.75)
        self.assertEqual(table.sum(), 4)
        self.assertEqual(table[0, 1], 1)
        self.assertEqual(table[2, 4], 1)

    def test_band_rows_majority_and_hits(self):
        values = np.array([[1, 1, 1], [1, 3, 1], [3, 3, 1]], float)
        rows, tables = band_rows(values, ['V0', 'V1'], LIMITS, list(BANDS))
        self.assertEqual(rows[0]['majority_band'], 'standing_walking')
        self.assertAlmostEqual(rows[0]['majority'], 2 / 3)
        self.assertAlmostEqual(rows[0]['standing_walking_hit'], 0.5)
        self.assertEqual(rows[0]['jogging_n'], 1)
        self.assertAlmostEqual(rows[1]['same'], 2 / 3)
        self.assertEqual(len(tables), 2 * len(BANDS))


class NextSecondTests(unittest.TestCase):
    def test_predict_and_velocity(self):
        np.testing.assert_allclose(predict((1, 2), (3, -1), 0.5), [2.5, 1.5])
        np.testing.assert_allclose(velocity([(0, 0), (1, 1)], [(2, 0), (1, 3)], 0.4), [[5, 0], [0, 5]])

    def test_closing_speed_and_time(self):
        self.assertAlmostEqual(float(closing_speed((0, 0), (2, 0), (10, 0), (-3, 0))), 5.0)
        self.assertAlmostEqual(float(time_to_reach((0, 0), (2, 0), (10, 0), (-3, 0))), 2.0)
        self.assertAlmostEqual(float(closing_speed((0, 0), (0, 0), (10, 0), (0, 4))), 0.0)
        self.assertEqual(float(time_to_reach((0, 0), (-1, 0), (10, 0), (1, 0))), math.inf)
        np.testing.assert_allclose(closing_speed([(0, 0), (0, 0)], [(1, 0), (0, 0)], [(3, 4), (0, 2)],
                                                 [(0, 0), (0, 1)]), [0.6, -1.0])

    def test_closest_approach(self):
        distance, when = closest_approach((0, 0), (0, 0), (10, 2), (-5, 0), 1.0)
        self.assertAlmostEqual(float(distance), math.hypot(5, 2))
        self.assertAlmostEqual(float(when), 1.0)
        distance, when = closest_approach((0, 0), (0, 0), (10, 2), (-5, 0), 4.0)
        self.assertAlmostEqual(float(distance), 2.0)
        self.assertAlmostEqual(float(when), 2.0)
        distance, when = closest_approach((0, 0), (1, 1), (3, 4), (1, 1), 1.0)
        self.assertAlmostEqual(float(distance), 5.0)
        self.assertAlmostEqual(float(when), 0.0)

    def test_closing_down_names_the_presser(self):
        frame = dict(frame=0, ball=None, players=[
            player(1, 'left', (0, 0), (0, 0)), player(2, 'right', (6, 0), (-5, 0)),
            player(3, 'left', (20, 0), (0, 0)), player(4, 'right', (0, 2), (0, 0)),
            player(5, 'right', (30, 0), (-1, 0)), player(6, None, (1, 0), (0, 0), 'referee'),
            player(7, 'right', (24, 0), None)])
        found = closing_down(frame, 1.0, 3.0)
        self.assertEqual([(f['presser'], f['target']) for f in found], [(2, 1)])
        self.assertAlmostEqual(found[0]['distance'], 6.0)
        self.assertAlmostEqual(found[0]['closest'], 1.0)
        self.assertAlmostEqual(found[0]['closing_speed'], 5.0)
        self.assertAlmostEqual(found[0]['time_to_reach'], 1.2)

    def test_closing_down_skips_teammates_and_pairs_inside(self):
        frame = dict(frame=0, ball=None, players=[player(1, 'left', (0, 0), (0, 0)),
                                                  player(2, 'left', (5, 0), (-5, 0))])
        self.assertEqual(closing_down(frame, 1.0, 3.0), [])

    def test_track_velocities_and_next_positions(self):
        earlier = dict(frame=0, ball=None, players=[player(1, 'left', (0, 0)), player(2, 'right', None)])
        frame = dict(frame=5, ball=None, players=[player(1, 'left', (1, 0.5)), player(2, 'right', (3, 3)),
                                                  player(3, 'right', (4, 4))])
        moved = track_velocities(earlier, frame, 0.2)
        self.assertEqual([p['velocity'] for p in moved['players']], [(5.0, 2.5), None, None])
        self.assertEqual(next_positions(moved, 1.0), {1: (6.0, 3.0)})
        self.assertIsNone(frame['players'][0]['velocity'])

    def test_degrade_is_seeded_and_keeps_direction(self):
        v = np.array([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]] * 2000)
        a, b = (degrade(v, np.random.default_rng(0), 0.8) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        moving = np.hypot(*v.T) > 0
        np.testing.assert_allclose(np.arctan2(a[moving, 1], a[moving, 0])[np.hypot(*a[moving].T) > 0],
                                   np.arctan2(v[moving, 1], v[moving, 0])[np.hypot(*a[moving].T) > 0], atol=1e-9)
        error = np.hypot(*a[moving].T) - np.hypot(*v[moving].T)
        self.assertAlmostEqual(float(np.std(error)), 0.8, delta=0.05)
        self.assertTrue((np.hypot(*a.T) >= 0).all())

    def test_degrade_turns_by_the_angle(self):
        v = np.array([[2.0, 0.0]] * 500)
        out = degrade(v, np.random.default_rng(1), 0.0, 45)
        np.testing.assert_allclose(np.abs(np.degrees(np.arctan2(out[:, 1], out[:, 0]))), 45)
        np.testing.assert_allclose(np.hypot(*out.T), 2.0)


class GroundVelocityTests(unittest.TestCase):
    def stand_in(self):
        module = types.ModuleType('sports_analyzer.ground')
        module.to_ground = lambda fit, point: (point[0] * fit, (1000 - point[1]) * fit * 2)
        return module

    def test_ground_velocity_through_to_ground(self):
        with mock.patch.dict(sys.modules, {'sports_analyzer.ground': self.stand_in()}):
            np.testing.assert_allclose(ground_velocity(0.01, (500, 800), (50, -10), 0.5), (1.0, 0.4))
            self.assertIsNone(ground_velocity(None, (500, 800), (50, -10), 0.5))


class ScriptTests(unittest.TestCase):
    def test_check_mode(self):
        self.assertIsNone(check_mode(CONFIG, ['gsr_train'], 'next', True))
        with self.assertRaises(ValueError):
            check_mode(CONFIG, ['gsr_valid'], 'next', True)
        with self.assertRaises(ValueError):
            check_mode(CONFIG, ['gsr_valid'], 'bands', True)
        self.assertIsNone(check_mode(CONFIG, ['gsr_valid'], 'bands', False))
        config = dict(CONFIG, chosen=dict(lookback_s=None))
        with self.assertRaises(ValueError):
            check_mode(config, ['gsr_valid'], 'next', False)
        self.assertEqual(check_mode(dict(CONFIG, chosen=dict(lookback_s=0.4)), ['gsr_valid'], 'next', False), 0.4)

    def test_read_speeds_by_position(self):
        header = ['dataset', 'true', 'V1', 'V0', 'V1', 'common']
        rows = [['gsr_valid', '1.0', '2.0', '3.0', '9.0', '1'], ['gsr_valid', '1.5', '', '3.5', '', '0'],
                ['gsr_test', '2.0', '2.5', '3.0', '9.0', '1']]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'speeds.csv'
            path.write_text('\n'.join(','.join(r) for r in [header, *rows]) + '\n', encoding='utf-8')
            found = read_speeds(path, dict(true=1, V0=3, V1=2, common=5), ['V0', 'V1'], ['gsr_valid', 'gsr_test'])
            np.testing.assert_allclose(found['gsr_valid'], [[1.0, 3.0, 2.0]])
            np.testing.assert_allclose(found['gsr_test'], [[2.0, 3.0, 2.5]])
            with self.assertRaises(ValueError):
                read_speeds(path, dict(true=1, V0=2, V1=3, common=5), ['V0', 'V1'], ['gsr_valid'])

    def test_target(self):
        rows = [dict(kind='position', dataset='gsr_valid', method='stays', band='all', median=2.0),
                dict(kind='position', dataset='gsr_valid', method='keep_0.4', band='all', median=1.0)]
        self.assertEqual(target(rows, 'gsr_valid', 0.4, True)['status'], 'met')
        rows[1]['median'] = 2.5
        self.assertEqual(target(rows, 'gsr_valid', 0.4, True)['status'], 'missed')
        self.assertEqual(target(rows, 'gsr_valid', 0.4, False)['status'], 'not_measured')


def labels(tracks, frames=60):
    """GSR labels: per track (role, team, start, velocity) a straight run from start; frame 1 has image id 1."""
    annotations = []
    for track, (role, team, start, step) in enumerate(tracks, 1):
        for f in range(1, frames + 1):
            x, y = start[0] + step[0] * (f - 1) / 25, start[1] + step[1] * (f - 1) / 25
            annotations.append(dict(id=f'{track}{f}', image_id=str(f), track_id=track, supercategory='object',
                                    attributes=dict(role=role, team=team),
                                    bbox_pitch_raw=dict(x_bottom_middle=x, y_bottom_middle=y)))
    return dict(info=dict(frame_rate=25), images=[dict(image_id=str(f), file_name=f'{f:06d}.jpg')
                                                  for f in range(1, frames + 1)], annotations=annotations)


class ClipTests(unittest.TestCase):
    settings = dict(frame_rate=25, step=5, lookbacks_s=[0.2, 1.0], near_m=10.0)

    def test_clip_positions_and_samples(self):
        tracks = [('player', 'left', (0, 0), (0, 0)), ('player', 'right', (14, 0), (-6, 0)),
                  ('referee', None, (1, 1), (0, 0)), ('goalkeeper', 'right', (0, 30), (1, 0))]
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'Labels-GameState.json').write_text(json.dumps(labels(tracks)), encoding='utf-8')
            rate, positions, roles, teams, duplicates = clip_positions(folder)
            self.assertEqual((rate, positions.shape, roles, teams, duplicates),
                             (25, (61, 3, 2), ['player', 'player', 'goalkeeper'], ['left', 'right', 'right'], 0))
            out = evaluate_clip(('gsr_x', 'c', folder, self.settings, 1.0, 3.0))
        origins = list(range(26, 60 - 25 + 1, 5))
        self.assertEqual(out['origins'], len(origins))
        self.assertEqual(len(out['now']), 3 * len(origins))
        np.testing.assert_allclose(out['velocity'][1], [[-6, 0], [-6, 0]])
        np.testing.assert_allclose(out['speed_now'][:3], [0, 6, 1])
        first = out['pairs'][0]
        self.assertEqual(tuple(first), (0, 1))
        self.assertTrue(out['within'][0])
        self.assertEqual(len(out['pairs']), len(out['gap']))
        self.assertFalse(((out['gap'] <= 3) | (out['gap'] > 10)).any())
