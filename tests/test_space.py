from pathlib import Path
import math
import sys
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sports_analyzer import space

SETTINGS = dict(reaction_s=0.5, max_speed=5.0, cell_m=1.0, margin_m=2.0, contested_s=0.3)


def player(id, team, x, y, velocity=None, role='player'):
    return dict(id=id, team=team, role=role, position=(x, y), velocity=velocity)


def frame(*players):
    return dict(frame=0, ball=None, players=list(players))


class SettingsTest(unittest.TestCase):
    def test_config_gives_every_key(self):
        config = yaml.safe_load((ROOT / 'configs/space.yaml').read_text(encoding='utf-8'))
        found = space.settings_from(config)
        self.assertEqual(set(found), set(space.KEYS))
        self.assertEqual(found['contested_s'], 0.3)

    def test_chosen_wins_over_rule(self):
        config = dict(rule=dict(SETTINGS), chosen=dict(reaction_s=1.0, max_speed=None))
        found = space.settings_from(config)
        self.assertEqual((found['reaction_s'], found['max_speed']), (1.0, 5.0))

    def test_missing_value_refused(self):
        with self.assertRaises(ValueError):
            space.settings_from(dict(rule=dict(reaction_s=0.5)))


class ReachTest(unittest.TestCase):
    def test_standing_player(self):
        times = space.reach_times([player(1, 'a', 0, 0)], [(10, 0), (0, 0)], SETTINGS)
        self.assertEqual(times.shape, (1, 2))
        np.testing.assert_allclose(times[0], [0.5 + 10 / 5, 0.5])

    def test_velocity_moves_the_start(self):
        p = player(1, 'a', 0, 0, velocity=(4.0, 0.0))
        moving = space.reach_times([p], [(10, 0)], SETTINGS)[0, 0]
        still = space.reach_times([p], [(10, 0)], SETTINGS, moving=False)[0, 0]
        self.assertAlmostEqual(moving, 0.5 + 8 / 5)
        self.assertAlmostEqual(still, 0.5 + 10 / 5)

    def test_no_players(self):
        self.assertEqual(space.reach_times([], [(0, 0)], SETTINGS).shape, (0, 1))


class ControlTest(unittest.TestCase):
    def test_nearer_team_owns_the_spot(self):
        f = frame(player(1, 'b', 0, 0), player(2, 'a', 10, 0))
        found = space.control_at(f, (2, 0), SETTINGS)
        self.assertEqual(found['team'], 'b')
        self.assertAlmostEqual(found['margin'], 6 / 5)
        self.assertEqual(set(found['times']), {'a', 'b'})

    def test_middle_is_contested(self):
        f = frame(player(1, 'a', 0, 0), player(2, 'b', 10, 0))
        found = space.control_at(f, (5, 0), SETTINGS)
        self.assertIsNone(found['team'])
        self.assertAlmostEqual(found['margin'], 0.0)

    def test_running_player_wins_ahead_of_him(self):
        f = frame(player(1, 'a', 0, 0, velocity=(10.0, 0.0)), player(2, 'b', 10, 0))
        self.assertEqual(space.control_at(f, (6, 0), SETTINGS)['team'], 'a')
        self.assertEqual(space.control_at(f, (6, 0), SETTINGS, moving=False)['team'], 'b')

    def test_referee_and_no_team_ignored(self):
        f = frame(player(1, 'a', 0, 0), player(2, 'b', 20, 0), player(3, None, 19, 0),
                  player(4, 'b', 1, 0, role='referee'))
        found = space.control_at(f, (2, 0), SETTINGS)
        self.assertEqual(found['team'], 'a')
        self.assertEqual(set(found['times']), {'a', 'b'})

    def test_one_team(self):
        found = space.control_at(frame(player(1, 'a', 0, 0)), (1, 0), SETTINGS)
        self.assertIsNone(found['team'])
        self.assertTrue(math.isnan(found['margin']))
        self.assertEqual(list(found['times']), ['a'])


class MapTest(unittest.TestCase):
    def test_grid_and_owners(self):
        f = frame(player(1, 'right', 0, 0), player(2, 'left', 10, 4))
        found = space.space_control(f, SETTINGS)
        self.assertEqual(found['teams'], ('left', 'right'))
        self.assertEqual(found['owner'].shape, (len(found['y']), len(found['x'])))
        self.assertEqual(found['owner'].dtype, np.int8)
        self.assertLessEqual(found['x'][0], -2 + 0.5 + 1e-9)
        self.assertGreaterEqual(found['x'][-1], 12 - 0.5 - 1e-9)
        self.assertTrue(np.allclose(np.diff(found['x']), 1.0))
        self.assertFalse(found['moving'])
        near = lambda x, y: found['owner'][np.abs(found['y'] - y).argmin(), np.abs(found['x'] - x).argmin()]
        self.assertEqual(near(0, 0), 1)
        self.assertEqual(near(10, 4), 0)
        total = sum(found['shares'].values()) + found['contested']
        self.assertAlmostEqual(total, 1.0)
        self.assertTrue(np.all(found['margin'] >= 0))

    def test_moving_follows_velocities(self):
        f = frame(player(1, 'a', 0, 0, velocity=(1.0, 0.0)), player(2, 'b', 10, 0))
        self.assertTrue(space.space_control(f, SETTINGS)['moving'])
        self.assertFalse(space.space_control(f, SETTINGS, moving=False)['moving'])

    def test_fewer_than_two_teams(self):
        found = space.space_control(frame(player(1, 'a', 0, 0), player(2, None, 3, 3)), SETTINGS)
        self.assertTrue(np.all(found['owner'] == space.NO_TEAMS))
        self.assertEqual(found['teams'], ('a',))

    def test_empty_frame(self):
        found = space.space_control(frame(), SETTINGS)
        self.assertEqual(found['owner'].shape, (0, 0))


class EvaluationTest(unittest.TestCase):
    def test_auc(self):
        from scripts.evaluate_space import auc
        self.assertEqual(auc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertEqual(auc([1, 2, 2, 3], [0, 1, 0, 1]), 0.875)
        self.assertTrue(math.isnan(auc([1, 2], [1, 1])))

    def test_room_of_the_target(self):
        from scripts.evaluate_space import room
        record = dict(team='a', target=2, players=[player(1, 'a', 0, 0), player(2, 'a', 10, 0),
                                                   player(3, 'b', 13, 4), player(4, 'b', 0, 1), player(5, None, 10, 1)])
        self.assertAlmostEqual(room(record), 5.0)

    def test_flight_time_is_capped(self):
        from scripts.evaluate_space import flight_time
        self.assertAlmostEqual(flight_time(15.0, 10.0, 3.0), 1.5)
        self.assertEqual(flight_time(60.0, 10.0, 3.0), 3.0)

    def test_ahead_spot_reads_the_path(self):
        from scripts.evaluate_space import ahead_spot
        path = {0: (0.0, 0.0), 15: (3.0, 1.0)}
        self.assertEqual(ahead_spot(path, 1.5, fps=10), (3.0, 1.0))
        self.assertIsNone(ahead_spot(path, 1.0, fps=10))

    def test_lead_spot(self):
        from scripts.evaluate_space import lead_spot
        self.assertEqual(lead_spot((1.0, 2.0), (2.0, -1.0), 1.5), (4.0, 0.5))
        self.assertEqual(lead_spot((1.0, 2.0), None, 1.5), (1.0, 2.0))

    def test_spots_of_a_record(self):
        from scripts.evaluate_space import add_spots
        record = dict(team='a', passer=1, target=2, reception=(9.0, 0.0), path={0: (10.0, 0.0), 10: (12.0, 0.0)},
                      players=[player(1, 'a', 0, 0), player(2, 'a', 10, 0, velocity=(2.0, 0.0)),
                               player(3, 'b', 10, 6)])
        add_spots([record], 10.0, 3.0)
        self.assertAlmostEqual(record['flight'], 1.0)
        self.assertEqual(record['spots'], dict(reception=(9.0, 0.0), target_now=(10, 0), target_ahead=(12.0, 0.0),
                                               target_lead=(12.0, 0.0)))
        self.assertAlmostEqual(record['room'], 6.0)

    def test_ball_speed_uses_completed_uncapped(self):
        from scripts.evaluate_space import ball_speed
        base = dict(players=[player(1, 'a', 0, 0)], passer=1, reception=(10.0, 0.0))
        records = [dict(base, completed=True, capped=False, elapsed=1.0),
                   dict(base, completed=True, capped=False, elapsed=0.5),
                   dict(base, completed=False, capped=False, elapsed=5.0),
                   dict(base, completed=True, capped=True, elapsed=3.0)]
        self.assertEqual(ball_speed(records), (15.0, 2))

    def test_band_of(self):
        from scripts.evaluate_space import band_of
        self.assertEqual(band_of(dict(capped=False, elapsed=0.4)), 'under_1s')
        self.assertEqual(band_of(dict(capped=False, elapsed=1.0)), '1_to_2s')
        self.assertEqual(band_of(dict(capped=False, elapsed=3.0)), '2_to_3s')
        self.assertEqual(band_of(dict(capped=True, elapsed=3.0)), 'capped')

    def test_judge_waits_for_limits(self):
        from scripts.evaluate_space import judge
        targets = dict(P1=dict(part='passes', spot='target_lead', value='auc_gap_v_d', kind='min', limit=None),
                       P2=dict(part='passes', spot='target_lead', value='auc_gap_v_d', kind='min', limit=0.01),
                       M1=dict(part='map', dataset='gsr_valid', mode='moving', value='same', kind='min', limit=0.7))
        manifest = dict(summary=[dict(spot='target_lead', auc_gap_v_d=0.02)])
        found = {r['target']: r['status'] for r in judge(targets, 'passes', manifest, False)}
        self.assertEqual(found, dict(P1='not_set', P2='met'))
        self.assertEqual(judge(targets, 'passes', manifest, True)[1]['status'], 'tune_not_judged')

    def test_compare(self):
        from scripts.evaluate_space import compare
        found = compare(np.array([0, 1, -1, 0], np.int8), np.array([0, 1, 1, -1], np.int8), ('left', 'right'))
        self.assertEqual((found['spots'], found['same'], found['decided'], found['same_decided']), (4, 2, 2, 2))
        self.assertAlmostEqual(found['share_diff_left'], 0.25)


if __name__ == '__main__':
    unittest.main()
