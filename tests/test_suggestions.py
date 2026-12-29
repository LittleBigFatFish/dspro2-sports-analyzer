from pathlib import Path
import unittest

import yaml

from scripts.evaluate_suggestions import best_option, holder_state, kappa
from sports_analyzer.suggestions import KINDS, across, blockers, load_settings, suggest, toward

ROOT = Path(__file__).resolve().parents[1]
WORDS = {'+x': 'to the right', '-x': 'to the left', '+y': 'away from the camera', '-y': 'towards the camera'}
SETTINGS = dict(situation=dict(pressure_m=3.0, marked_m=7.0, space_steps_m=[1.0, 2.0, 3.0, 4.0, 5.0], directions=16,
                               ball_m=10.0, holder_m=1.5, min_team=3),
                holder=dict(radius=1.5, max_z=None), axes='picture', words=WORDS,
                states={'standing_walking': 'standing or walking', 'sprint': 'sprinting'},
                pass_rule=dict(lane_open=2.0, distance_weight=0.7, cap=8.0),
                movement=dict(limits=[7, 15, 20, 25], horizon=1.0, radius=3.0,
                              names=['standing_walking', 'jogging', 'running', 'high_speed', 'sprint']))


def person(key, team, x, y, role='player', **extra):
    return dict(id=key, team=team, role=role, position=None if x is None else (x, y), **extra)


def frame_of(players, ball=None):
    return dict(frame=0, ball=ball, players=players)


def kinds(result):
    return {k: v['kind'] for k, v in result['players'].items()}


def attack(pressed=True):
    """Holder 1 at the origin (pressed by 11 at 2 m, or 11 at 5 m), 2 open at 10 m, 3 open farther, 4 marked by 13
    who blocks its lane, 5 free and far; 12, 14 and 15 defenders, 12 nearest to 5, 15 far from everyone."""
    return frame_of([person(1, 'left', 0, 0), person(2, 'left', 0, 10), person(3, 'left', -12, 20),
                     person(4, 'left', 20, 0), person(5, 'left', 40, -30),
                     person(11, 'right', 0, -2 if pressed else -5), person(12, 'right', 30, -30),
                     person(13, 'right', 15, 0.5), person(14, 'right', -40, 40),
                     person(15, 'right', 60, 60),
                     person(99, None, 5, 5, 'referee')], ball=(0.3, 0))


class SuggestTests(unittest.TestCase):
    def test_every_kind_is_known_and_every_player_has_one(self):
        result = suggest(attack(), SETTINGS)
        self.assertEqual(set(result['players']), {1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 99})
        self.assertTrue(set(kinds(result).values()) <= set(KINDS))
        self.assertEqual(result['texts'], {k: v['text'] for k, v in result['players'].items()})

    def test_holder_under_pressure_passes_to_the_best_open_option(self):
        result = suggest(attack(), SETTINGS)
        self.assertEqual(result['holder'], 1)
        found = kinds(result)
        self.assertEqual((found[1], found[2], found[3], found[4]), ('pass', 'show', 'available', 'open_lane'))
        self.assertEqual(result['texts'][1], 'pass to P2, 10 m, lane open (under pressure from P11 at 2 m)')
        self.assertIn((1, 2, 'pass'), result['links'])
        self.assertIn('blocked by P13', result['texts'][4])

    def test_holder_not_under_pressure_can_carry(self):
        result = suggest(attack(pressed=False), SETTINGS)
        self.assertEqual(result['players'][1]['kind'], 'carry_or_pass')
        self.assertEqual(result['texts'][1],
                         'room to carry (nearest opponent P11 at 5 m); or pass to P2, 10 m, lane open')

    def test_holder_under_pressure_without_open_option_protects(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 10, 0), person(11, 'right', 2, 0.5)],
                         ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        self.assertEqual(kinds(result), {1: 'protect', 2: 'open_lane', 11: 'press'})
        self.assertNotIn('pass', [k for _, _, k in result['links']])

    def test_holder_without_teammates(self):
        frame = frame_of([person(1, 'left', 0, 0), person(11, 'right', 2, 0)], ball=(0.3, 0))
        self.assertEqual(suggest(frame, SETTINGS)['texts'][1],
                         'protect the ball: under pressure from P11 at 2 m, no teammate to pass to')
        alone = suggest(frame_of([person(1, 'left', 0, 0), person(11, 'right', 20, 0)], ball=(0.3, 0)), SETTINGS)
        self.assertEqual(alone['players'][1]['kind'], 'carry_or_pass')
        self.assertIn('no teammate to pass to', alone['texts'][1])

    def test_defenders_press_mark_and_keep_shape(self):
        result = suggest(attack(), SETTINGS)
        found = kinds(result)
        self.assertEqual((found[11], found[12], found[13], found[14], found[15]),
                         ('press', 'mark', 'mark', 'mark', 'keep_shape'))
        self.assertIn((11, 1, 'press'), result['links'])
        self.assertIn((12, 5, 'mark'), result['links'])
        self.assertEqual(result['texts'][11], 'press P1, the ball holder, 2 m away')

    def test_each_defender_marks_one_player_nearest_pairs_first(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 0, 30), person(3, 'left', 0, 40),
                          person(11, 'right', 0, -2), person(12, 'right', 9, 33), person(13, 'right', 20, 30)],
                         ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        marks = sorted((a, b) for a, b, k in result['links'] if k == 'mark')
        self.assertEqual(marks, [(12, 2), (13, 3)])

    def test_hold_lane_when_the_best_option_is_blocked(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 10, 0), person(11, 'right', -2, -1),
                          person(12, 'right', 5, 1)], ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        self.assertEqual(kinds(result), {1: 'protect', 2: 'open_lane', 11: 'press', 12: 'hold_lane'})
        self.assertEqual(result['texts'][12], 'hold the lane from P1 to P2')

    def test_no_ball_gives_labels(self):
        result = suggest(dict(attack(), ball=None), SETTINGS)
        self.assertIsNone(result['holder'])
        self.assertEqual(result['notes'], ['no ball'])
        self.assertEqual(result['links'], [])
        self.assertTrue(set(kinds(result).values()) <= {'free', 'marked', 'under_pressure', 'none'})
        self.assertEqual(result['texts'][1], 'under pressure from P11, 2 m')
        self.assertEqual(result['texts'][2], 'free, nearest opponent P11 at 12 m')

    def test_ball_too_far_gives_labels_with_a_note(self):
        result = suggest(dict(attack(pressed=False), ball=(0, 4)), SETTINGS)
        self.assertIsNone(result['holder'])
        self.assertEqual(result['notes'], ['no ball holder: nearest player P1 at 4 m from the ball'])
        self.assertEqual(result['players'][11], dict(kind='marked', text='marked by P1, 5 m', partner=1))

    def test_label_texts(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 30, 0), person(11, 'right', 2, 0),
                          person(12, 'right', 2.5, 1), person(13, 'right', 30, 6)])
        texts = suggest(frame, SETTINGS)['texts']
        self.assertEqual(texts[1], 'under pressure from P11, 2 m, 2 opponents within 3 m')
        self.assertEqual(texts[2], 'marked by P13, 6 m')

    def test_referee_and_unknown_team_and_no_position(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, None, 1, 0), person(3, 'left', None, None),
                          person(4, 'right', 20, 0), person(9, None, 3, 3, 'referee')], ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        self.assertEqual({k: result['texts'][k] for k in (2, 3, 9)},
                         {2: 'team not known', 3: 'no position on the ground', 9: 'referee'})
        self.assertEqual({k: kinds(result)[k] for k in (2, 3, 9)}, {2: 'none', 3: 'none', 9: 'none'})

    def test_holder_without_team_gives_labels(self):
        frame = frame_of([person(1, None, 0, 0), person(2, 'left', 10, 0), person(11, 'right', 20, 0)], ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        self.assertIsNone(result['holder'])
        self.assertEqual(result['notes'], ['ball holder P1 has no known team'])
        self.assertEqual(kinds(result), {1: 'none', 2: 'free', 11: 'free'})

    def test_one_team_only(self):
        frame = frame_of([person(1, 'left', 0, 0), person(2, 'left', 10, 0), person(3, 'left', 0, 20)], ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        self.assertEqual(kinds(result), {1: 'carry_or_pass', 2: 'show', 3: 'available'})
        self.assertIn('no opponent seen', result['texts'][1])
        self.assertEqual(suggest(dict(frame, ball=None), SETTINGS)['texts'][2], 'free, no opponent seen')

    def test_video_withholds_pass_without_a_located_opponent(self):
        players = [person(1, 'left', 0, 0), person(2, 'left', 10, 0)]
        for extra in ([], [person(3, None, 5, 0)], [person(3, 'right', None, None)],
                      [person(3, None, 5, 0, role='referee')]):
            with self.subTest(extra=extra):
                frame = frame_of(players + extra, ball=(0.3, 0))
                result = suggest(frame, SETTINGS, require_opponents=True)
                self.assertEqual(result['holder'], 1)
                self.assertEqual(result['links'], [])
                self.assertEqual(set(kinds(result).values()), {'none'})
                self.assertIn('no opponent located on the map', result['notes'])
        self.assertEqual(suggest(attack(), SETTINGS, require_opponents=True), suggest(attack(), SETTINGS))

    def test_no_teams_at_all(self):
        frame = frame_of([person(1, None, 0, 0), person(2, None, 10, 0)], ball=(0.3, 0))
        result = suggest(frame, SETTINGS)
        self.assertEqual(kinds(result), {1: 'none', 2: 'none'})
        self.assertEqual(result['links'], [])

    def test_tags_name_the_players(self):
        frame = attack()
        for p in frame['players']:
            p['tag'] = f'#{p["id"]}'
        self.assertEqual(suggest(frame, SETTINGS)['texts'][1],
                         'pass to #2, 10 m, lane open (under pressure from #11 at 2 m)')

    def test_velocity_adds_state_and_closing_down_without_changing_kind(self):
        frame = frame_of([person(1, 'left', 0, 0, velocity=(0.0, 0.0)), person(2, 'left', 30, 30, velocity=None),
                          person(11, 'right', 8, 0, velocity=(-7.0, 0.0))])
        still = suggest(dict(frame, players=[dict(p, velocity=None) for p in frame['players']]), SETTINGS)
        moving = suggest(frame, SETTINGS)
        self.assertEqual(kinds(moving), kinds(still))
        self.assertEqual(moving['texts'][1],
                         'free, nearest opponent P11 at 8 m; standing or walking; P11 closes you down in 1.1 s')
        self.assertEqual(moving['texts'][11], still['texts'][11] + '; sprinting')
        self.assertEqual(moving['texts'][2], still['texts'][2])
        self.assertEqual((moving['players'][1]['closed_by'], moving['players'][1]['state']), ([11], 'standing_walking'))


class HelperTests(unittest.TestCase):
    def test_toward_words(self):
        self.assertEqual(toward((1, 0), WORDS), 'to the right')
        self.assertEqual(toward((0, -2), WORDS), 'towards the camera')
        self.assertEqual(toward((-1, 1), WORDS), 'to the left and away from the camera')
        self.assertEqual(toward((1, 0), None), 'into space')

    def test_blockers_and_across(self):
        rivals = [person(11, 'right', 5, 1), person(12, 'right', 5, -1.5), person(13, 'right', 15, 0)]
        self.assertEqual(blockers((0, 0), (10, 0), rivals, 2.0), [(1.0, 11), (1.5, 12)])
        self.assertEqual(across((0, 0), (10, 0), (5, 1), 2.0), (0.0, -2.0))

    def test_settings_from_the_configs(self):
        settings = load_settings(ROOT)
        self.assertEqual(settings['pass_rule']['lane_open'], 2.0)
        self.assertEqual(load_settings(ROOT, axes='pitch')['words'], None)
        raw = yaml.safe_load((ROOT / 'configs/suggestions.yaml').read_text(encoding='utf-8'))
        self.assertEqual(suggest(attack(), raw)['texts'], suggest(attack(), settings)['texts'])


class EvaluationTests(unittest.TestCase):
    def test_holder_state_and_best_option(self):
        a, b = dict(holder=1, links=[(1, 2, 'pass')]), dict(holder=None, links=[])
        self.assertEqual([holder_state(a, a), holder_state(a, b), holder_state(b, a), holder_state(b, None)],
                         ['both', 'truth_only', 'map_only', 'none'])
        self.assertEqual((best_option(a), best_option(b), best_option(None)), (2, None, None))

    def test_kappa(self):
        self.assertAlmostEqual(kappa({('pass', 'pass'): 5, ('mark', 'mark'): 5}), 1.0)
        self.assertAlmostEqual(kappa({('pass', 'pass'): 1, ('pass', 'mark'): 1, ('mark', 'pass'): 1,
                                      ('mark', 'mark'): 1}), 0.0)


if __name__ == '__main__':
    unittest.main()
