from collections import Counter
from pathlib import Path
import math
import unittest

import numpy as np
import yaml

from scripts.evaluate_picture_chain import (HOLDERS, annotated, ball_outcome, best_option, box_frame, cached_ground,
                                            holder_outcome, holder_rows, keeper_split, kept, matched, naming, numbers,
                                            outlier_split, plain, position_parts, renamed, restricted, same_frame,
                                            side, step_rows, summary_row, with_truth)
from sports_analyzer.situation import situation

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/picture_chain.yaml').read_text(encoding='utf-8'))
TEAMS_CONFIG = yaml.safe_load((ROOT / 'configs/teams.yaml').read_text(encoding='utf-8'))
RULE = dict(pressure_m=3.0, marked_m=7.0, space_steps_m=[1.0, 2.0], directions=8, ball_m=10.0, holder_m=1.5,
            min_team=3)


class Ground:
    """Ground module stand-in: metres are pixels / 10, the depths it was given are kept."""
    def __init__(self):
        self.depths = 'unset'

    def fit_frame(self, boxes, shape, settings, depths=None):
        self.depths = depths
        return dict(mode='row') if len(boxes) else None

    @staticmethod
    def to_ground(fit, point):
        return point[0] / 10, point[1] / 10


def person(key, team, x, y, role='player', box=None):
    return dict(id=key, team=team, role=role, position=None if x is None else (x, y), box=box)


class HelperTests(unittest.TestCase):
    def test_plain_and_numbers_round_trip_nan(self):
        self.assertEqual(plain([1.5, math.nan]), [1.5, None])
        self.assertIsNone(plain(None))
        self.assertTrue(np.isnan(numbers([None, 2.0])[0]))
        self.assertIsNone(numbers(None))

    def test_cached_ground_hands_its_depths_to_the_fit(self):
        ground = Ground()
        stand_in = cached_ground(ground, np.array([3.0]))
        self.assertEqual(stand_in.fit_frame([(0, 0, 1, 1)], (10, 10), {}, None), dict(mode='row'))
        self.assertEqual(ground.depths.tolist(), [3.0])
        self.assertEqual(stand_in.to_ground(None, (10, 20)), (1.0, 2.0))

    def test_same_frame(self):
        a = dict(ball=(1.0, 2.0), players=[dict(id=1, team='left', role='player', position=(0.0, 0.0),
                                                box=[0, 0, 1, 1])])
        b = dict(a, players=[dict(a['players'][0], box=(0, 0, 1, 1))])
        self.assertTrue(same_frame(a, b))
        self.assertFalse(same_frame(a, dict(b, ball=None)))
        self.assertFalse(same_frame(a, dict(b, players=[dict(b['players'][0], team='right')])))

    def test_annotated_clips_and_drops_boxes_outside(self):
        truth = dict(players=[person(5, 'left', 0, 0, box=(-10, 10, 20, 50)), person(6, 'left', 0, 0, box=None),
                              person(7, 'right', 0, 0, box=(200, 10, 220, 50))])
        self.assertEqual(annotated(truth, (100, 100)), [(0, (0, 10, 20, 50))])

    def test_matched_is_one_to_one_at_the_threshold(self):
        people = [dict(id=1, box=(0, 0, 10, 20)), dict(id=2, box=(1, 0, 11, 20)), dict(id=3, box=(50, 50, 60, 70))]
        self.assertEqual(matched(people, [(0, 0, 10, 20), (52, 50, 62, 70)], 0.5), {1: 0, 3: 1})
        self.assertEqual(matched(people, [], 0.5), {})

    def test_naming_takes_the_better_one(self):
        self.assertEqual(naming([('left', 'right'), ('right', 'left'), ('left', 'left')]),
                         dict(left='right', right='left'))
        self.assertEqual(naming([('left', 'left'), ('right', 'left')]), dict(left='left', right='right'))
        self.assertEqual(naming([(None, 'left'), ('left', None)]), dict(left='left', right='right'))

    def test_renamed_and_with_truth(self):
        frame = dict(frame=0, ball=None, players=[person(1, 'left', 0, 0), person(2, 'right', 1, 0),
                                                  person(3, None, 2, 0, 'referee')])
        out = renamed(frame, {1: 40, 3: 41}, dict(left='right', right='left'))
        self.assertEqual([(p['id'], p['team']) for p in out['players']], [(40, 'right'), (-2, 'left'), (41, None)])
        truth = {40: person(40, 'left', 5, 5, 'goalkeeper'), 41: person(41, None, 0, 0, 'referee')}
        swapped = with_truth(out, truth)
        self.assertEqual([(p['team'], p['role'], p['position']) for p in swapped['players']],
                         [('left', 'goalkeeper', (0, 0)), ('left', 'player', (1, 0)), (None, 'referee', (2, 0))])

    def test_box_frame_places_annotated_boxes_and_ball(self):
        ground = Ground()
        truth = dict(frame=1, ball=(9.0, 9.0), ball_box=(40, 40, 44, 50),
                     players=[person(5, 'left', 0, 0, box=(0, 0, 20, 40)), person(6, 'right', 1, 1, box=None)])
        out = box_frame(truth, [(0, (0, 0, 20, 40))], (100, 100), {}, ground, np.array([2.0]))
        self.assertEqual([p['position'] for p in out['players']], [(1.0, 4.0), None])
        self.assertEqual(out['ball'], (4.2, 5.0))
        self.assertEqual(ground.depths.tolist(), [2.0])
        self.assertIsNone(box_frame(truth, [], (100, 100), {}, ground, None)['ball'])

    def test_outcomes(self):
        box = (100, 100, 110, 110)
        self.assertEqual(ball_outcome(box, (105, 100, 115, 110), 20), 'found')
        self.assertEqual(ball_outcome(box, (200, 100, 210, 110), 20), 'far')
        self.assertEqual(ball_outcome(None, box, 20), 'missed')
        self.assertEqual(ball_outcome(box, None, 20), 'false')
        self.assertEqual(ball_outcome(None, None, 20), 'none')
        self.assertEqual([side('left', t) for t in ('left', 'right', None)], ['right', 'wrong', 'none'])
        self.assertEqual([holder_outcome(*p) for p in ((None, None), (None, 3), (3, None), (3, 3), (3, 4))],
                         ['none', 'ours_only', 'truth_only', 'same', 'other'])

    def test_best_option_is_the_holder_pass_link(self):
        self.assertEqual(best_option(dict(holder=3, links=[(9, 3, 'press'), (3, 7, 'pass')])), 7)
        self.assertIsNone(best_option(dict(holder=None, links=[(9, 3, 'press')])))

    def test_restricted(self):
        result = dict(attacking='left', players={1: 'a', 2: 'b'})
        self.assertEqual(restricted(result, {2}), dict(attacking='left', players={2: 'b'}))


class TrialTests(unittest.TestCase):
    def test_kept_changes_the_ball_threshold_alone(self):
        settings = dict(roles=dict(player='player', referee='referee'), ball_label='ball', confidence=0.25,
                        ball_confidence=0.1)
        boxes = [('player', (0, 0, 1, 1), 0.2), ('ball', (0, 0, 1, 1), 0.12)]
        out, used = kept(boxes, settings, 0.15)
        self.assertEqual(out, boxes)
        self.assertEqual((used['confidence'], used['ball_confidence'], settings['ball_confidence']), (0.25, 0.15, 0.1))

    def test_outlier_split_takes_odd_shirts_out(self):
        image = np.full((400, 1200, 3), (40, 140, 40), np.uint8)
        kits = [(0, 220, 220)] + [(0, 0, 220)] * 4 + [(220, 0, 0)] * 4
        players = []
        for i, kit in enumerate(kits):
            x = 20 + 120 * i
            image[100:200, x:x + 40] = kit
            players.append(dict(id=i + 1, team='left' if i < 5 else 'right', role='player', position=(i, 0),
                                box=(float(x), 100.0, x + 40.0, 200.0)))
        players.append(dict(id=10, team=None, role='referee', position=None, box=(1150.0, 100.0, 1190.0, 200.0)))
        frame = dict(frame=0, ball=None, players=players, split=dict(split=True, warning=False, share=0.44))
        out = outlier_split(image, frame, dict(feature=TEAMS_CONFIG['feature']), TEAMS_CONFIG['outliers'])
        self.assertEqual([p['team'] for p in out['players']], [None] + ['left'] * 4 + ['right'] * 4 + [None])
        self.assertEqual([p['position'] for p in out['players']], [p['position'] for p in players])
        unsplit = dict(frame, split=dict(split=False, warning=False, share=None))
        self.assertIs(outlier_split(image, unsplit, dict(feature=TEAMS_CONFIG['feature']), TEAMS_CONFIG['outliers']),
                      unsplit)


class KeeperTests(unittest.TestCase):
    def scene(self, odd_x):
        """Red shirts on the left, blue on the right, one yellow shirt at odd_x; the plain split put him right."""
        image = np.full((400, 1400, 3), (40, 140, 40), np.uint8)
        spots = [(odd_x, (0, 220, 220), 'right')] + [(200 + 110 * k, (0, 0, 220), 'left') for k in range(4)] + \
            [(800 + 110 * k, (220, 0, 0), 'right') for k in range(4)]
        players = []
        for i, (x, kit, team) in enumerate(spots, 1):
            image[100:200, x:x + 40] = kit
            players.append(dict(id=i, team=team, role='player', position=(x, 0),
                                box=(float(x), 100.0, x + 40.0, 200.0)))
        return image, dict(frame=0, ball=None, players=players, split=dict(split=True, warning=False, share=0.44))

    def run_rule(self, odd_x, strict=False):
        image, frame = self.scene(odd_x)
        return keeper_split(image, frame, dict(feature=TEAMS_CONFIG['feature']), TEAMS_CONFIG['outliers'],
                            TEAMS_CONFIG['keeper'], strict)

    def test_keeper_at_the_end_takes_the_side_of_his_team(self):
        out = self.run_rule(20)
        self.assertEqual([p['team'] for p in out['players']], ['left'] * 5 + ['right'] * 4)
        self.assertEqual(out['keeper_candidates'], [(1, True)])

    def test_odd_shirt_in_the_middle_keeps_the_plain_split(self):
        for strict in (False, True):
            out = self.run_rule(650, strict)
            self.assertEqual(out['keeper_candidates'], [])
            self.assertEqual(out['players'][0]['team'], 'right')

    def test_no_split_no_candidates(self):
        image, frame = self.scene(20)
        frame = dict(frame, split=dict(split=False, warning=False, share=None))
        out = keeper_split(image, frame, dict(feature=TEAMS_CONFIG['feature']), TEAMS_CONFIG['outliers'],
                           TEAMS_CONFIG['keeper'])
        self.assertEqual((out['players'], out['keeper_candidates']), (frame['players'], []))


class PositionTests(unittest.TestCase):
    def test_pairs_and_nearest_over_people_placed_in_all_frames(self):
        truth = dict(players=[person(1, 'left', 0, 0), person(2, 'right', 3, 0), person(3, 'right', 10, 0),
                              person(4, 'left', 50, 50)])
        ours = dict(players=[person(1, 'left', 0, 0), person(2, 'left', 6, 0), person(3, 'left', 4, 0),
                             person(-1, 'left', 1, 1)])
        boxes = dict(players=[person(1, 'left', 0, 0), person(2, 'right', 3, 0), person(3, 'right', 10, 0),
                              person(4, 'left', None, None)])
        out = position_parts(ours, boxes, truth, [1, 2, 3, 4])
        self.assertEqual(out['people'], 3)
        self.assertEqual(out['true'].tolist(), [3.0, 10.0, 7.0])
        self.assertEqual(out['ours'].tolist(), [6.0, 4.0, 2.0])
        self.assertEqual((out['nearest_n'], out['nearest_ours'], out['nearest_boxes']), (3, 2, 3))
        self.assertEqual(position_parts(ours, boxes, truth, [1]), dict(people=1))


class SummaryTests(unittest.TestCase):
    def test_situation_steps_from_counts(self):
        truth = dict(frame=1, ball=None, players=[person(1, 'left', 0, 0), person(2, 'right', 2, 0),
                                                  person(3, 'left', 20, 0), person(4, 'right', 26, 0)])
        moved = dict(truth, players=[dict(p, position=(p['position'][0] * 2, 0)) for p in truth['players']])
        a, b = situation(truth, RULE), situation(moved, RULE)
        self.assertEqual([a['players'][k]['label'] for k in (1, 3)], ['under_pressure', 'marked'])
        self.assertEqual([b['players'][k]['label'] for k in (1, 3)], ['marked', 'free'])
        counts = Counter(frames=1, split=1, detected=4, field_annotated=4, field_matched=4, team_n=4, team_right=3,
                         team_wrong=1, ours_base=4, ours_players=3, ours_label_same=1, ours_nearest_n=3,
                         ours_nearest_same=3, ours_pressure_same=2, truth_base=4, truth_players=4, truth_label_same=4,
                         ball_found=1, ball_missed=1, ball_false=1, ball_none=1)
        confusion = dict(ours=Counter({('marked', 'marked'): 1, ('marked', 'free'): 2}),
                         truth=Counter({('marked', 'marked'): 4}))
        pairs = dict(true=np.array([10.0, 20.0]), ours=np.array([11.0, 30.0]), boxes=np.array([10.0, 20.0]))
        row = summary_row('gsr_valid', counts, confusion, pairs, 0.2)
        self.assertEqual((row['ball_annotated'], row['ball_found_share'], row['ball_false_share']), (2, 0.5, 0.5))
        self.assertEqual((row['team_right'], row['team_wrong']), (0.75, 0.25))
        self.assertAlmostEqual(row['ours_label_same'], 1 / 3)
        self.assertEqual(row['ours_label_same_all'], 0.25)
        self.assertEqual((row['ours_most_frequent'], row['ours_most_frequent_share']), ('marked', 1.0))
        self.assertEqual(row['truth_label_same'], 1.0)
        self.assertAlmostEqual(row['pairs_ours_rel'], 0.3)
        self.assertEqual(row['pairs_boxes_rel'], 0.0)
        self.assertNotIn('kind_n', row)
        self.assertEqual(holder_rows(row), [])
        steps = step_rows(row)
        self.assertEqual([s['step'] for s in steps], ['ours', 'true_teams', 'annotated_boxes', 'truth',
                                                      'annotated_boxes_all'])
        self.assertEqual(steps[0]['players'], 3)


    def test_holder_split(self):
        counts = Counter(frames=2, kind_n=5, kind_same=3, holder_same=1, holder_truth_only=1, kind_n_same=3,
                         kind_same_same=3, kind_n_truth_only=2, label_n_same=3, label_same_same=2, label_n_truth_only=2,
                         label_same_truth_only=2)
        row = summary_row('gsr_train', counts, dict(kind=Counter({('marked', 'marked'): 3})), {}, 0.2,
                          dict(ball_confidence=0.1, team_rule='split'))
        rows = {r['holder']: r for r in holder_rows(row)}
        self.assertEqual(list(rows), list(HOLDERS))
        self.assertEqual((rows['same']['kind_same'], rows['truth_only']['kind_same']), (1.0, 0.0))
        self.assertAlmostEqual(rows['same']['label_same'], 2 / 3)
        self.assertEqual((rows['truth_only']['frames'], rows['truth_only']['ball_confidence']), (1, 0.1))
        self.assertTrue(math.isnan(rows['none']['kind_same']))


class ConfigTests(unittest.TestCase):
    def test_frozen_sampling_and_report_sets(self):
        self.assertEqual(CONFIG['step'], 25)
        self.assertEqual(CONFIG['iou'], 0.5)
        self.assertEqual([n for n, d in CONFIG['datasets'].items() if d['use'] == 'report'], ['gsr_valid', 'gsr_test'])
        self.assertEqual(len(CONFIG['datasets']['gsr_train']['clips']), 12)
        for key in ('picture_config', 'situation_config', 'suggestions_config'):
            self.assertTrue((ROOT / CONFIG[key]).is_file())


if __name__ == '__main__':
    unittest.main()
