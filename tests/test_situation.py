from pathlib import Path
from types import SimpleNamespace
import json
import math
import tempfile
import unittest

import numpy as np
import yaml

from scripts.evaluate_situation import (agreement, agreement_summary, candidate_rows, clipped, ground_block, map_frame,
                                        noisy, read_frames, rigid, rule_block)
from sports_analyzer.situation import (RULE_KEYS, around_ball, attacking, compare, directions, kappa, label,
                                       open_space, player_situations, situation, team_shape, unmarked)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/situation.yaml').read_text(encoding='utf-8'))
RULE = dict(pressure_m=3.0, marked_m=7.0, space_steps_m=[1.0, 2.0, 3.0, 4.0, 5.0], directions=16, ball_m=10.0,
            holder_m=1.5, min_team=3)


def person(key, team, x, y, role='player', box=None):
    return dict(id=key, team=team, role=role, position=None if x is None else (x, y), box=box)


def frame_of(players, ball=None, number=0):
    return dict(frame=number, ball=ball, players=players)


def scene():
    """Left 1 pressed at 2 m by right 11, left 2 marked at 5 m by right 12, left 3 free, a referee next to left 3."""
    return frame_of([person(1, 'left', 0, 0), person(2, 'left', 20, 0), person(3, 'left', 40, 20),
                     person(11, 'right', 2, 0), person(12, 'right', 25, 0), person(13, 'right', 0, -30),
                     person(99, None, 40, 21, 'referee')], ball=(0.5, 0))


class LabelTests(unittest.TestCase):
    def test_thresholds_are_inclusive(self):
        self.assertEqual(label(3.0, 3.0, 7.0), 'under_pressure')
        self.assertEqual(label(3.01, 3.0, 7.0), 'marked')
        self.assertEqual(label(7.0, 3.0, 7.0), 'marked')
        self.assertEqual(label(7.01, 3.0, 7.0), 'free')
        self.assertEqual(label(None, 3.0, 7.0), 'free')

    def test_player_situations(self):
        found = player_situations(scene(), RULE)
        self.assertEqual(set(found), {1, 2, 3, 11, 12, 13})
        self.assertEqual((found[1]['label'], found[1]['nearest'], found[1]['distance'], found[1]['pressure']),
                         ('under_pressure', 11, 2.0, 1))
        self.assertEqual((found[2]['label'], found[2]['nearest'], found[2]['pressure']), ('marked', 12, 0))
        self.assertEqual(found[3]['label'], 'free')
        self.assertEqual(found[11]['nearest'], 1)

    def test_pressure_counts_every_opponent_in_the_radius(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'right', 1, 0), person(3, 'right', 0, 2.9),
                          person(4, 'right', 3.5, 0), person(5, 'left', 0.5, 0)])
        self.assertEqual(player_situations(frame, RULE)[1]['pressure'], 2)

    def test_no_opponent_and_missing_positions(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 5, 0), person(3, 'right', None, None),
                          person(4, None, 1, 0)])
        found = player_situations(frame, RULE)
        self.assertEqual(set(found), {1, 2})
        self.assertEqual((found[1]['nearest'], found[1]['distance'], found[1]['label'], found[1]['step']),
                         (None, None, 'free', 0.0))

    def test_unmarked_lists_free_players_with_their_nearest_defender(self):
        found = player_situations(scene(), RULE)
        self.assertEqual(unmarked(found, 'left'), [(3, 12, math.hypot(15, 20))])
        self.assertEqual([r[0] for r in unmarked(found)], [3, 13])


class SpaceTests(unittest.TestCase):
    def test_directions(self):
        unit = directions(4)
        np.testing.assert_allclose(unit, [[1, 0], [0, 1], [-1, 0], [0, -1]], atol=1e-12)

    def test_free_player_stays(self):
        self.assertEqual(open_space((0, 0), [(10, 0)], 7.0, [1, 2], 8), ((0.0, 0.0), 0.0))
        self.assertEqual(open_space((0, 0), [], 7.0, [1, 2], 8), ((0.0, 0.0), 0.0))

    def test_moves_away_from_the_opponent_on_the_first_open_ring(self):
        move, step = open_space((0, 0), [(5, 0)], 7.0, [1, 2, 3, 4], 8)
        self.assertEqual(step, 3)
        np.testing.assert_allclose(move, (-3, 0), atol=1e-9)

    def test_no_open_spot_within_the_rings(self):
        opponents = [(3 * math.cos(a), 3 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        self.assertEqual(open_space((0, 0), opponents, 7.0, [1, 2], 16), (None, None))


class FrameTests(unittest.TestCase):
    def test_attacking_team_from_the_holder(self):
        self.assertEqual(attacking(scene(), 1.5), 'left')
        self.assertIsNone(attacking(dict(scene(), ball=(10, 10)), 1.5))
        self.assertIsNone(attacking(dict(scene(), ball=None), 1.5))

    def test_around_ball(self):
        self.assertEqual(around_ball(scene(), 10.0), dict(left=1, right=1))
        self.assertEqual(around_ball(scene(), 31.0), dict(left=2, right=3))
        self.assertIsNone(around_ball(dict(scene(), ball=None), 10.0))

    def test_team_shape(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 4, 0), person(3, 'left', 0, 3),
                          person(4, 'left', 50, 50, 'goalkeeper'), person(5, 'right', 0, 0), person(6, 'right', 1, 1)])
        shape = team_shape(frame, 3)
        self.assertEqual(set(shape), {'left'})
        self.assertEqual((shape['left']['players'], shape['left']['width'], shape['left']['depth']), (3, 3.0, 4.0))
        self.assertAlmostEqual(shape['left']['spread'], (4 + 3 + 5) / 3)
        np.testing.assert_allclose(shape['left']['centroid'], (4 / 3, 1.0))

    def test_situation_keys(self):
        result = situation(scene(), RULE)
        self.assertEqual(set(result), {'frame', 'players', 'attacking', 'unmarked', 'around_ball', 'teams'})
        self.assertEqual(set(result['unmarked']), {'left', 'right'})
        self.assertEqual(set(result['teams']), {'left', 'right'})

    def test_rigid_moves_change_no_distance_output(self):
        angle, shift = 0.7, np.array([30.0, -12.0])
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        moved = dict(scene(), ball=tuple(np.array(scene()['ball']) @ rotation.T + shift),
                     players=[dict(p, position=tuple(np.array(p['position']) @ rotation.T + shift))
                              for p in scene()['players']])
        a, b = situation(scene(), RULE), situation(moved, RULE)
        counts, _, errors = compare(a, b)
        self.assertEqual(counts['label_same'], counts['players'])
        self.assertEqual(counts['nearest_same'], counts['nearest_n'])
        self.assertEqual(counts['ball_same'], counts['ball_n'])
        np.testing.assert_allclose(errors['spread'], 0, atol=1e-9)


class CompareTests(unittest.TestCase):
    def test_identical_outputs_agree_fully(self):
        result = situation(scene(), RULE)
        counts, confusion, errors = compare(result, result)
        self.assertEqual(counts['players'], 6)
        for key, base in (('label_same', 'players'), ('pressure_same', 'players'), ('space_same', 'players'),
                          ('nearest_same', 'nearest_n'), ('attacking_same', 'attacking_n'), ('ball_same', 'ball_n')):
            self.assertEqual(counts[key], counts[base], key)
        self.assertEqual(sum(confusion.values()), 6)
        self.assertEqual(errors['width'], [0.0, 0.0])
        self.assertAlmostEqual(kappa(confusion), 1.0)

    def test_changed_label_and_missing_player(self):
        a = situation(scene(), RULE)
        players = [p for p in scene()['players'] if p['id'] != 13]
        players[1] = person(2, 'left', 23, 0)
        counts, confusion, _ = compare(a, situation(frame_of(players, ball=(0.5, 0)), RULE))
        self.assertEqual(counts['players'], 5)
        self.assertEqual(counts['label_same'], 3)
        self.assertEqual(confusion['marked', 'under_pressure'], 2)

    def test_kappa(self):
        self.assertAlmostEqual(kappa({('free', 'free'): 5, ('marked', 'marked'): 5}), 1.0)
        self.assertAlmostEqual(kappa({('free', 'marked'): 5, ('marked', 'free'): 5}), -1.0)
        self.assertTrue(math.isnan(kappa({})))


class NoiseTests(unittest.TestCase):
    def test_noise_is_seeded_and_keeps_missing_positions(self):
        frame = scene()
        frame['players'].append(person(5, 'left', None, None))
        a = noisy(frame, 1.0, np.random.default_rng(3))
        b = noisy(frame, 1.0, np.random.default_rng(3))
        self.assertEqual(a, b)
        self.assertIsNone(a['players'][-1]['position'])
        self.assertNotEqual(a['players'][0]['position'], frame['players'][0]['position'])
        self.assertEqual(noisy(frame, 0.0, np.random.default_rng(0))['players'][0]['position'], (0.0, 0.0))

    def test_agreement_skips_frames_without_an_output(self):
        result = situation(scene(), RULE)
        counts, confusion, errors = agreement([result, result], [result, None])
        self.assertEqual(counts['players'], 6)
        runs = [dict(dataset='d', clip='c', source='s', noise_m=1.0, repeat=0, skipped=1, counts=counts,
                     confusion=confusion, errors=errors)]
        row = agreement_summary(runs, 'd', 's')
        self.assertEqual((row['label_same'], row['skipped'], row['players']), (1.0, 1, 6))
        self.assertAlmostEqual(row['most_frequent_share'], 2 / 6)
        self.assertEqual(json.loads(row['confusion'])['free>free'], 2)

    def test_candidate_rows_mark_nearly_empty_labels(self):
        players = [dict(dataset='d', distance=d) for d in [1.0] * 10 + [5.0] * 9 + [20.0]]
        rows = candidate_rows(players, ['d'], dict(pressure_m=[3.0], marked_m=[7.0]), 0.1)
        self.assertEqual(rows[0]['nearly_empty'], 'free')
        self.assertAlmostEqual(rows[0]['share_under_pressure'], 0.5)


class StandIn:
    """Ground map stand-in: x metres = (u - 960) / 20, y metres = (1080 - v) / 10; no fit with under three boxes."""
    @staticmethod
    def fit_frame(boxes, shape, settings):
        return None if len(boxes) < 3 else dict(shape=shape)

    @staticmethod
    def to_ground(fit, point):
        return (point[0] - 960) / 20, (1080 - point[1]) / 10


class MapTests(unittest.TestCase):
    def frame(self):
        players = []
        for key, team, (x, y) in ((1, 'left', (0, 10)), (2, 'left', (10, 30)), (3, 'right', (2, 10)),
                                  (4, 'right', (-20, 50))):
            u, v = 960 + 20 * x, 1080 - 10 * y
            players.append(person(key, team, -x + 5, y - 40, box=(u - 10, v - 80, u + 10, v)))
        return frame_of(players, ball=(4.0, -30.0)) | dict(ball_box=(1074, 970, 1086, 980))

    def test_map_positions_are_aligned_to_the_truth(self):
        frame = self.frame()
        mapped = map_frame(frame, (1080, 1920), StandIn, {})
        for a, b in zip(frame['players'], mapped['players']):
            np.testing.assert_allclose(b['position'], a['position'], atol=1e-9)
        np.testing.assert_allclose(mapped['ball'], (-1.0, -30.0), atol=1e-9)
        counts, _, _ = compare(situation(frame, RULE), situation(mapped, RULE))
        self.assertEqual(counts['label_same'], 4)

    def test_no_fit_or_missing_truth(self):
        frame = self.frame()
        self.assertIsNone(map_frame(frame_of(frame['players'][:2]) | dict(ball_box=None), (1080, 1920), StandIn, {}))
        frame['players'][3]['position'] = None
        mapped = map_frame(frame, (1080, 1920), StandIn, {})
        self.assertIsNone(mapped['players'][3]['position'])

    def test_clipped(self):
        self.assertEqual(clipped((-5, 10, 30, 1200), (1080, 1920)), (0, 10, 30, 1080))
        self.assertIsNone(clipped((2000, 10, 2100, 50), (1080, 1920)))
        self.assertIsNone(clipped(None, (1080, 1920)))

    def test_rigid_handles_reflection(self):
        points = np.array([[0, 0], [4, 1], [1, 5], [-2, 3]], float)
        mirrored = points * [1, -1] + [10, 2]
        rotation, shift = rigid(points, mirrored)
        np.testing.assert_allclose(points @ rotation + shift, mirrored, atol=1e-9)


class ConfigTests(unittest.TestCase):
    def test_tune_refuses_report_data_and_report_needs_chosen(self):
        with self.assertRaises(ValueError):
            rule_block(CONFIG, ['gsr_valid'], True)
        self.assertEqual(rule_block(CONFIG, ['gsr_train'], True), CONFIG['proposal'])
        with self.assertRaises(ValueError):
            rule_block(dict(CONFIG, chosen=dict(CONFIG['chosen'], marked_m=None)), ['gsr_valid'], False)

    def test_config_blocks_hold_every_rule(self):
        self.assertEqual(set(CONFIG['proposal']), set(RULE_KEYS))
        self.assertEqual(set(CONFIG['chosen']), set(RULE_KEYS))
        self.assertLess(CONFIG['chosen']['pressure_m'], CONFIG['chosen']['marked_m'])

    @unittest.skipUnless((ROOT / 'sports_analyzer/ground.py').is_file(), 'no ground map module')
    def test_ground_block(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ground.yaml'
            with self.assertRaises(ValueError):
                ground_block(path)
            path.write_text('map: {}\nchosen:\n  main: null\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                ground_block(path)


class ReadTests(unittest.TestCase):
    def test_read_frames(self):
        def obj(key, image, role, team=None, raw=(1.0, 2.0)):
            return dict(id=key, image_id=image, track_id=key, supercategory='object', attributes=dict(role=role,
                        team=team), bbox_image=dict(x=10, y=20, w=4, h=8),
                        bbox_pitch_raw=dict(x_bottom_middle=raw[0], y_bottom_middle=raw[1]))
        data = dict(info=dict(seq_length=7), images=[dict(image_id=i, file_name=f'{i:06d}.jpg', width=1920,
                                                          height=1080) for i in range(1, 8)],
                    annotations=[obj(1, 1, 'player', 'left'), obj(2, 1, 'ball'), obj(3, 1, 'referee', raw=(None, 1)),
                                 obj(4, 6, 'player', 'right'), obj(5, 2, 'player', 'left'),
                                 dict(id=6, image_id=1, supercategory='pitch')])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'Labels-GameState.json').write_text(json.dumps(data), encoding='utf-8')
            shape, balls, frames = read_frames(folder, 5)
        self.assertEqual(shape, (1080, 1920))
        self.assertEqual(balls, dict(ball_annotated=1, ball_position=1))
        self.assertEqual([f['frame'] for f in frames], [1, 6])
        first = frames[0]
        self.assertEqual((first['ball'], first['ball_box']), ((1.0, 2.0), (10, 20, 14, 28)))
        self.assertEqual([(p['id'], p['role'], p['position']) for p in first['players']],
                         [(1, 'player', (1.0, 2.0)), (3, 'referee', None)])
        self.assertEqual(first['players'][0]['box'], (10, 20, 14, 28))


if __name__ == '__main__':
    unittest.main()
