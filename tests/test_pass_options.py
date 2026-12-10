from pathlib import Path
import json
import math
import tempfile
import unittest

import numpy as np
import yaml

from scripts.evaluate_pass_options import (chosen_block, draws_of, gsr_frames, hits, interval, lane_row, methods,
                                           outcome, pass_rows, targets, view_record)
from sports_analyzer import gsr
from sports_analyzer.pass_options import chance, features, holder, lane, options, pass_options, room, score, top_chance

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/pass_options.yaml').read_text(encoding='utf-8'))
RULE = dict(distance_weight=0.2, cap=5.0, lane_open=2.0)
PITCH = dict(radius=1.5, max_z=None)


def player(id, team, x, y, role='player'):
    return dict(id=id, team=team, role=role, position=(x, y))


def frame(ball=(0.5, 0.0)):
    """Passer 1 at the origin with the ball; teammate 2 far and free, 3 near behind opponent 9, 4 near and free."""
    return dict(frame=0, period=1, ball=ball, players=[
        player(1, 'left', 0, 0), player(2, 'left', 30, 0), player(3, 'left', 10, 10), player(4, 'left', -6, 0),
        player(9, 'right', 5, 5.5), player(8, 'right', 30, 8), player(7, None, 2, 0),
        player(6, 'right', 1, 1, 'referee')])


class GeometryTests(unittest.TestCase):
    def test_lane_counts_only_points_between(self):
        self.assertAlmostEqual(lane((0, 0), (10, 0), [(5, 3), (12, 0.5), (-1, 0.1)]), 3.0)
        self.assertEqual(lane((0, 0), (10, 0), [(12, 0.5), (-1, 0.1)]), math.inf)
        self.assertAlmostEqual(lane((0, 0), (10, 0), [(0, 1), (10, -2)]), 1.0)
        self.assertEqual(lane((0, 0), (0, 0), [(0, 1)]), math.inf)

    def test_room(self):
        self.assertAlmostEqual(room((0, 0), [(3, 4), (6, 8)]), 5.0)
        self.assertEqual(room((0, 0), []), math.inf)

    def test_score_caps_lane_and_room(self):
        option = dict(distance=10.0, lane=math.inf, room=1.0)
        self.assertAlmostEqual(score(option, RULE), 5.0 + 1.0 - 2.0)


class OptionTests(unittest.TestCase):
    def test_features_use_known_teams_and_skip_referees(self):
        found = {o['id']: o for o in features(frame(), 1)}
        self.assertEqual(sorted(found), [2, 3, 4])
        self.assertAlmostEqual(found[3]['lane'], abs(5 * 10 - 5.5 * 10) / math.hypot(10, 10))
        self.assertEqual(found[4]['lane'], math.inf)
        self.assertAlmostEqual(found[2]['room'], 8.0)
        self.assertEqual(features(frame(), 99), [])

    def test_options_ranked_with_open_flag(self):
        ranked = options(frame(), 1, RULE)
        self.assertEqual([o['id'] for o in ranked], [4, 2, 3])
        self.assertEqual([o['open'] for o in ranked], [True, True, False])
        self.assertEqual(sorted(ranked, key=lambda o: -o['score']), ranked)

    def test_holder_reuses_the_analytics_rule(self):
        self.assertEqual(pass_options(frame(), RULE, PITCH)['holder'], 1)
        self.assertEqual(pass_options(frame((15, 15)), RULE, PITCH), dict(holder=None, options=[]))
        self.assertEqual(pass_options(frame(None), RULE, PITCH), dict(holder=None, options=[]))
        image = dict(frame=0, ball=(100, 400), players=[dict(id=5, role='player', position=(100, 450), height=150)])
        self.assertEqual(holder(image, dict(radius=0.5), 'image'), 5)
        self.assertIsNone(holder(image, dict(radius=0.2), 'image'))


class ChanceTests(unittest.TestCase):
    def test_top_chance_breaks_ties_evenly(self):
        self.assertEqual(top_chance([3, 2, 1], 0, 1), 1.0)
        self.assertEqual(top_chance([3, 2, 1], 2, 1), 0.0)
        self.assertAlmostEqual(top_chance([5, 1, 1, 1], 1, 3), 2 / 3)
        self.assertAlmostEqual(top_chance([1, 1, 1, 1], 0, 1), 0.25)
        self.assertEqual(top_chance([math.inf, math.inf, 0], 2, 3), 1.0)

    def test_all_tied_equals_chance(self):
        for n in range(1, 12):
            for k in (1, 3):
                self.assertAlmostEqual(top_chance([0.0] * n, 0, k), chance(n, k))
        self.assertIsNone(chance(0, 1))

    def test_hits_per_scorer(self):
        found, _ = view_record(frame(), dict(passer=1, target=3, attack=1.0))
        out = hits(found, methods(RULE, 0.5))
        self.assertEqual(out['nearest_top1'], 0.0)
        self.assertEqual(out['nearest_top3'], 1.0)
        self.assertEqual(out['forward_top1'], 0.0)
        self.assertAlmostEqual(out['chance_top1'], 1 / 3)


class BenchmarkTests(unittest.TestCase):
    def test_pass_rows_take_the_end_frame_of_the_possession(self):
        match = dict(home_team=dict(id=10), away_team=dict(id=20))
        base = dict(event_type='player_possession', period='1', team_id='10', start_type='pass_reception',
                    attacking_side='left_to_right', pass_outcome='successful', player_targeted_id='7.0')
        events = [dict(base, frame_start='5', frame_end='9', player_id='3', end_type='pass'),
                  dict(base, frame_start='12', frame_end='20', player_id='7', end_type='pass', player_targeted_id=''),
                  dict(base, frame_start='25', frame_end='30', player_id='7', end_type='shot'),
                  dict(base, frame_start='31', frame_end='33', player_id='4', end_type='pass', team_id='20',
                       start_type='throw_in_reception', attacking_side='right_to_left', pass_outcome='unsuccessful')]
        rows = pass_rows(events, match, {'throw_in_reception'})
        self.assertEqual([(r['frame'], r['passer'], r['target'], r['team']) for r in rows],
                         [(9, 3, 7, 'home'), (33, 4, 7, 'away')])
        self.assertEqual([(r['completed'], r['set_piece'], r['attack']) for r in rows],
                         [(True, False, 1.0), (False, True, -1.0)])

    def test_view_record(self):
        found, reason = view_record(frame(), dict(passer=1, target=2, attack=-1.0))
        self.assertIsNone(reason)
        self.assertEqual(found['options'][found['index']]['id'], 2)
        self.assertEqual(found['options'][found['index']]['forward'], -30.0)
        self.assertEqual(view_record(frame(), dict(passer=50, target=2, attack=1.0))[1], 'passer_missing')
        self.assertEqual(view_record(frame(), dict(passer=1, target=9, attack=1.0))[1], 'target_missing')

    def test_bootstrap_of_pooled_means(self):
        groups = {1: [dict(a=1, b=1), dict(a=0, b=1)], 2: [dict(a=1, b=0)]}
        sample = draws_of(groups, ['a', 'b'], 500, 0)
        self.assertEqual(sample['a'].shape, (500,))
        self.assertTrue(((sample['a'] >= 0.5) & (sample['a'] <= 1.0)).all())
        low, high = interval(sample['a'], 0.95)
        self.assertLessEqual(low, 2 / 3)
        self.assertGreaterEqual(high, 2 / 3)
        self.assertEqual(interval([math.nan], 0.95), (None, None))

    def test_lane_row_counts(self):
        records = []
        for i, (lane_m, done) in enumerate([(5.0, True), (math.inf, False), (1.0, False), (0.5, True)]):
            view = dict(options=[dict(lane=lane_m)], index=0)
            records.append(dict(match_id=i % 2, completed=done, views=dict(all=view)))
        row = lane_row(records, 'all', 'all', 2.0, dict(draws=50, seed=0, level=0.95), 'tune')
        self.assertEqual((row['open'], row['open_completed'], row['blocked'], row['blocked_completed']), (2, 1, 2, 1))
        self.assertEqual(row['gap'], 0.0)

    def test_targets_and_chosen_block(self):
        line = dict(top3_ratio=1.6, top3_ratio_low=1.4, top3_ratio_high=1.8, top1_gap=-0.01, top1_gap_low=-0.03,
                    top1_gap_high=0.01, rule_top1=0.3, nearest_top1=0.31)
        result = targets(line, CONFIG['targets'])
        self.assertEqual((result['top3']['status'], result['top1']['status']), ('met', 'missed'))
        with self.assertRaises(ValueError):
            chosen_block(dict(chosen=dict(distance_weight=0.1, cap=None, forward_weight=0.0)))
        self.assertEqual(chosen_block(dict(chosen=dict(distance_weight=0, cap=5, forward_weight=0)))['cap'], 5)

    def test_holder_outcomes(self):
        self.assertEqual([outcome(None, None), outcome(3, 3), outcome(3, None), outcome(None, 3), outcome(3, 4)],
                         ['both_none', 'same', 'image_only', 'pitch_only', 'different'])

    def test_gsr_frames(self):
        def item(id, image, track, role, box, raw):
            return dict(id=str(id), image_id=image, track_id=track, supercategory='object',
                        attributes=dict(role=role, team='left' if role == 'player' else None, jersey=None),
                        bbox_image=dict(zip('xywh', box)),
                        bbox_pitch_raw=raw and dict(x_bottom_middle=raw[0], y_bottom_middle=raw[1]))
        images = [dict(image_id='1', file_name='000001.jpg'), dict(image_id='2', file_name='000002.jpg')]
        labels = dict(info={}, images=images,
                      annotations=[item(1, '1', 1, 'player', (90, 300, 20, 100), (1.0, 2.0)),
                                   item(2, '1', 9, 'ball', (95, 395, 10, 10), (1.5, 2.0)),
                                   item(3, '1', 2, 'referee', (10, 10, 5, 5), (0.0, 0.0)),
                                   item(4, '2', 1, 'player', (90, 300, 20, 100), None),
                                   item(5, '2', 9, 'ball', (95, 395, 10, 10), None)])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / gsr.LABELS).write_text(json.dumps(labels), encoding='utf-8')
            found = gsr_frames(folder)
        self.assertEqual([f['frame'] for f in found], [1, 2])
        first, second = found
        self.assertEqual(first['image']['players'], [dict(id=1, team='left', role='player', position=(100, 400),
                                                          height=100)])
        self.assertEqual((first['image']['ball'], first['pitch']['ball']), ((100, 400), (1.5, 2.0)))
        self.assertEqual(holder(first['pitch'], PITCH), 1)
        self.assertEqual(holder(first['image'], dict(radius=0.5), 'image'), 1)
        self.assertIsNone(second['pitch']['ball'])
        self.assertIsNone(second['pitch']['players'][0]['position'])

    def test_config(self):
        self.assertEqual(set(CONFIG['chosen']), {'distance_weight', 'cap', 'forward_weight'})
        self.assertGreater(CONFIG['rule']['lane_open'], 0)
        self.assertEqual(len(CONFIG['gsr']['tune']['gsr_train']['clips']), 12)
        self.assertTrue(np.all(np.diff(CONFIG['grid']['cap']) > 0))


if __name__ == '__main__':
    unittest.main()
