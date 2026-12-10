from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import csv
import json
import sys
import unittest

import cv2
import numpy as np
import yaml

from scripts import run_possession as script
from scripts.check_team_split_stills import COLOURS
from sports_analyzer import soccernet
from sports_analyzer.dataset_preparation import sha256
from sports_analyzer.possession import (CLIP_COLUMNS, COUNTS, active_teams, agreement, annotated_people, apply_rule,
                                        ball_counts, choose_ball, clip_measures, image_frames, inside, named_teams,
                                        not_judged, pass_compare, pass_measures, pass_summary, pooled, reference_ball,
                                        segment_rows, share_summary, split_tracks, target_status, team_share,
                                        track_people)

ROOT = Path(__file__).resolve().parents[1]
# At 10 fps the image block gives a hold of 3 frames and fills ball gaps of up to 5 frames.
FPS = 10
RULE = yaml.safe_load((ROOT / 'configs/analytics.yaml').read_text(encoding='utf-8'))['image']
TARGETS = dict(targets_on='sn_gsr_valid', variant='last_holder', tolerance=0.1, min_clips=0.7, constant=0.5,
               pass_tolerance=0.25, pass_min_clips=0.4, pass_within_one_min_clips=0.7, pass_constant=2)
CONFIG = dict(ball_margin_px=4, share_team='left', min_reference_frames=5, targets=TARGETS)
LABELLED = range(1, 21)


def box(x, height=100):
    """Person box whose feet point is (x, 500)."""
    return (x - 10, 500 - height, x + 10, 500)


def ball(x, y=480):
    return (x - 5, y - 5, x + 5, y + 5)


def track_rows(spec):
    """Track array rows from (track, class, {frame: x})."""
    rows = [(f, t, c, *box(x), 0.9) for t, c, xs in spec for f, x in xs.items()]
    return np.array(sorted(rows), np.float32).reshape(-1, 8)


def ball_rows(spec):
    return np.array([(f, *ball(x), s) for f, x, s in spec], np.float32).reshape(-1, 6)


def everywhere(x, frames=range(1, 21)):
    return {f: x for f in frames}


def ours_clip():
    """Left track 1 has the ball for frames 1-8, a referee is near it in 9-10, right track 2 has it from 11."""
    tracks = track_rows([(1, 1, everywhere(100)), (2, 1, everywhere(400)), (3, 2, everywhere(250))])
    spec = [(f, 100, 0.5) for f in range(1, 9)] + [(f, 250, 0.5) for f in (9, 10)]
    spec += [(f, 400, 0.5) for f in range(11, 21) if f not in (12, 15)]
    # Two boxes in frame 12 (the higher wins), one under the score limit in frame 15.
    spec += [(12, 100, 0.3), (12, 400, 0.6), (15, 400, 0.2)]
    chosen = choose_ball(ball_rows(spec), 0.25)
    people = track_people(tracks, split_tracks(tracks, {1}), {1: 'left', 2: 'right'})
    return chosen, apply_rule(image_frames(range(1, 21), people, chosen), RULE, FPS)


def reference_clip():
    """Annotated: the ball leaves left player 11 after frame 6 and reaches right player 12 in frame 9."""
    xs = {f: 100 if f <= 6 else 250 if f <= 8 else 400 for f in range(1, 21)}
    truth = {f: [(11, 'player', 'left', box(100)), (12, 'goalkeeper', 'right', box(400)),
                 (13, 'referee', 'none', box(250)), (14, 'ball', 'none', ball(xs[f]))] for f in range(1, 21)}
    people, balls = annotated_people(truth)
    return balls, apply_rule(image_frames(range(1, 21), people, reference_ball(people, balls)), RULE, FPS)


class BallTests(unittest.TestCase):
    def test_highest_score_at_the_limit_or_more(self):
        rows = ball_rows([(1, 100, 0.4), (1, 400, 0.6), (2, 100, 0.2), (3, 100, 0.25), (4, 100, 0.5), (4, 400, 0.5)])
        self.assertEqual(choose_ball(rows, 0.25), {1: ball(400), 3: ball(100), 4: ball(100)})
        self.assertEqual(choose_ball(rows, 0.1)[2], ball(100))
        self.assertEqual(choose_ball(np.empty((0, 6), np.float32), 0.25), {})

    def test_inside_the_grown_box(self):
        self.assertTrue(inside((109, 480), ball(100), 4))
        self.assertFalse(inside((110, 480), ball(100), 4))
        self.assertFalse(inside((100, 490), ball(100), 4))

    def test_short_gap_filled_long_gap_not(self):
        spec = [(f, 100, 0.5) for f in (1, 2, 3, 4, 5, 11, 12, 19, 20)] + [(10, 140, 0.5)]
        chosen = choose_ball(np.array([(f, *ball(x, 500), s) for f, x, s in spec], np.float32), 0.25)
        tracks = track_rows([(1, 1, everywhere(100))])
        frames = image_frames(range(1, 21), track_people(tracks, {1}, {1: 'left'}), chosen)
        result = apply_rule(frames, RULE, FPS)
        filled = result['frames']
        self.assertEqual([f['ball'] for f in filled[5:9]], [(108.0, 500.0), (116.0, 500.0), (124.0, 500.0),
                                                            (132.0, 500.0)])
        self.assertTrue(all(f['interpolated'] for f in filled[5:9]))
        self.assertTrue(all(f['ball'] is None for f in filled[12:18]))
        self.assertEqual([h for _, _, h in result['owners']], [1] * 12 + [None] * 6 + [1, 1])
        self.assertEqual(segment_rows(result), [dict(player=1, team='left', start=1, end=20)])
        self.assertEqual(result['shares'], dict(held={'left': 1.0}, last_holder={'left': 1.0}))
        counts = ball_counts({}, chosen, filled, 4)
        self.assertEqual((counts['ours_ball_frames'], counts['ours_ball_frames_filled']), (10, 14))

    def test_five_missing_frames_are_filled_six_are_not(self):
        # At 25 fps ball_gap 0.5 s is 12.5 frames, which rounds to 12.
        for fps, last, filled in ((FPS, 7, True), (FPS, 8, False), (25, 14, True), (25, 15, False)):
            frames = image_frames(range(1, last + 1), {}, {1: ball(100), last: ball(100)})
            out = apply_rule(frames, RULE, fps)['frames']
            self.assertEqual(all(f['ball'] is not None for f in out), filled)

    def test_ball_counts_against_every_annotated_ball(self):
        annotated = {1: [(14, ball(100))], 2: [(14, ball(100))], 3: [(14, ball(100)), (17, ball(300))], 5: []}
        chosen = {1: ball(109), 2: ball(110), 3: ball(300), 4: ball(100)}
        filled = image_frames(range(1, 6), {}, chosen)
        counts = ball_counts(annotated, chosen, [dict(f, interpolated=False) for f in filled], 4)
        self.assertEqual(counts, dict(annotated_ball_frames=3, annotated_multi_ball_frames=1, ours_ball_frames=4,
                                      ours_ball_frames_filled=4, ball_both_frames=3, ball_inside=2))


class PeopleTests(unittest.TestCase):
    def test_split_by_most_frequent_class(self):
        tracks = track_rows([(5, 1, {1: 100, 2: 100}), (6, 2, {1: 300, 2: 300}), (7, 1, {1: 500})])
        tracks[tracks[:, 1] == 6, 2] = [2, 1]
        tracks = np.vstack([tracks, [[3, 6, 2, *box(300), 0.9], [3, 5, 2, *box(100), 0.9]]]).astype(np.float32)
        self.assertEqual(split_tracks(tracks, {1}), {5, 7})

    def test_groups_to_annotated_names(self):
        self.assertEqual(named_teams({1: 0, 2: 1, 3: None}, 0), {1: 'left', 2: 'right'})
        self.assertEqual(named_teams({1: 0, 2: 1}, 1), {1: 'right', 2: 'left'})

    def test_track_people(self):
        tracks = track_rows([(1, 1, {1: 100}), (3, 2, {1: 250}), (4, 1, {2: 300})])
        people = track_people(tracks, {1, 4}, {1: 'left'})
        self.assertEqual(people, {1: [(1, 'left', 'player', box(100))], 2: [(4, None, 'player', box(300))]})
        frame = image_frames([1, 2, 3], people, {})[0]
        self.assertEqual(frame['players'][0], dict(id=1, team='left', role='player', position=(100, 500), height=100))
        # A box without height would divide by zero in analytics.nearest.
        flat = np.vstack([tracks, [[1, 4, 1, 290, 500, 310, 500, 0.9], [1, 4, 1, 300, 400, 300, 500, 0.9]]])
        self.assertEqual(track_people(flat, {1, 4}, {1: 'left'}), people)

    def test_annotated_people(self):
        truth = {1: [(11, 'player', 'left', box(100)), (12, 'goalkeeper', 'right', [390, 400, 410, 500]),
                     (13, 'referee', 'none', box(250)), (15, 'player', 'none', box(600)), (16, 'other', 'none', box(9)),
                     (14, 'ball', 'none', ball(100)), (17, 'ball', 'none', ball(300)), (18, 'player', 'left', None)],
                 2: [(11, 'player', 'left', box(100))]}
        people, balls = annotated_people(truth)
        self.assertEqual(people[1], [(11, 'left', 'player', box(100)), (12, 'right', 'goalkeeper', box(400)),
                                     (15, None, 'player', box(600))])
        self.assertEqual(balls, {1: [(14, ball(100)), (17, ball(300))]})

    def test_reference_ball_nearest_to_a_person_not_file_order(self):
        people = {1: [(11, 'left', 'player', box(100))], 2: [(11, 'left', 'player', box(100))]}
        for rows in ([(14, ball(100)), (17, ball(300))], [(17, ball(300)), (14, ball(100))]):
            self.assertEqual(reference_ball(people, {1: rows}), {1: ball(100)})
        tie = [(17, ball(110)), (14, ball(90))]
        self.assertEqual(reference_ball(people, {2: tie, 3: [(17, ball(100)), (14, ball(900))]}),
                         {2: ball(90), 3: ball(900)})
        untracked = {2: [(None, ball(90)), (17, ball(110))], 4: [(None, ball(100)), (17, ball(900))]}
        self.assertEqual(reference_ball(people, untracked), {2: ball(110), 4: ball(900)})
        keeper = {1: [(12, 'right', 'goalkeeper', box(600))]}
        self.assertEqual(reference_ball(keeper, {1: [(14, ball(100)), (17, ball(590))]}), {1: ball(590)})
        people, balls = annotated_people({1: [(13, 'referee', 'none', box(100)), (11, 'player', 'left', box(400)),
                                              (14, 'ball', 'none', ball(100)), (17, 'ball', 'none', ball(380))]})
        self.assertEqual(reference_ball(people, balls), {1: ball(380)})


class RuleTests(unittest.TestCase):
    def test_ball_changes_team(self):
        chosen, ours = ours_clip()
        self.assertEqual(chosen[12], ball(400))
        self.assertNotIn(15, chosen)
        self.assertEqual([h for _, _, h in ours['owners']], [1] * 8 + [None] * 2 + [2] * 10)
        self.assertEqual(segment_rows(ours), [dict(player=1, team='left', start=1, end=8),
                                              dict(player=2, team='right', start=11, end=20)])
        self.assertAlmostEqual(ours['shares']['held']['left'], 8 / 18)
        self.assertEqual(ours['shares']['last_holder'], {'left': 0.5, 'right': 0.5})
        self.assertEqual(ours['active'], {f: 'left' if f <= 10 else 'right' for f in range(1, 21)})

    def test_referee_track_next_to_the_ball_is_never_holder(self):
        _, ours = ours_clip()
        self.assertTrue(all(p['id'] != 3 for f in ours['frames'] for p in f['players']))
        self.assertEqual([h for f, _, h in ours['owners'] if f in (9, 10)], [None, None])
        _, reference = reference_clip()
        self.assertEqual([h for f, _, h in reference['owners'] if f in (7, 8)], [None, None])

    def test_track_without_team_as_nearest_player(self):
        tracks = track_rows([(1, 1, everywhere(100, range(1, 11))), (4, 1, everywhere(115, range(1, 11)))])
        chosen = choose_ball(ball_rows([(f, 110, 0.5) for f in range(1, 11)]), 0.25)
        ours = apply_rule(image_frames(range(1, 11), track_people(tracks, {1, 4}, {1: 'left'}), chosen), RULE, FPS)
        self.assertEqual({h for _, _, h in ours['owners']}, {4})
        self.assertEqual(segment_rows(ours), [dict(player=4, team=None, start=1, end=10)])
        self.assertEqual(ours['shares'], dict(held={}, last_holder={}))
        self.assertEqual(set(ours['active'].values()), {None})
        _, reference = reference_clip()
        row = clip_measures(ours, reference, chosen, {}, LABELLED, CONFIG)
        self.assertEqual((row['ours_possessions'], row['ours_team_possessions']), (1, 0))
        self.assertFalse(row['judged'])
        self.assertEqual(row['not_judged_reason'], 'no possession of a known team in ours')
        self.assertIsNone(row['ours_last_holder_share'])
        self.assertIsNone(row['last_holder_difference'])

    def test_a_possession_needs_the_hold(self):
        tracks = track_rows([(1, 1, everywhere(100, range(1, 7)))])
        for near, segments in ((2, []), (3, [dict(player=1, team='left', start=1, end=3)])):
            chosen = {f: ball(100 if f <= near else 300) for f in range(1, 7)}
            result = apply_rule(image_frames(range(1, 7), track_people(tracks, {1}, {1: 'left'}), chosen), RULE, FPS)
            self.assertEqual(segment_rows(result), segments)

    def test_active_teams_match_last_holder_shares(self):
        for result in (ours_clip()[1], reference_clip()[1]):
            counts = Counter(t for t in result['active'].values() if t is not None)
            total = sum(counts.values())
            self.assertEqual({k: v / total for k, v in counts.items()}, result['shares']['last_holder'])

    def test_active_teams_reset_with_the_period(self):
        segments = [dict(player=1, period=1, start=1, end=2)]
        owners = [(1, 1, 1), (2, 1, 1), (3, 1, None), (4, 2, None), (5, None, None)]
        self.assertEqual(active_teams(owners, segments, {1: 'left'}), {1: 'left', 2: 'left', 3: 'left', 4: None,
                                                                         5: None})


class MeasureTests(unittest.TestCase):
    def test_clip_against_reference(self):
        chosen, ours = ours_clip()
        balls, reference = reference_clip()
        self.assertEqual(segment_rows(reference), [dict(player=11, team='left', start=1, end=6),
                                                   dict(player=12, team='right', start=9, end=20)])
        row = clip_measures(ours, reference, chosen, balls, LABELLED, CONFIG)
        self.assertEqual(list(row), list(CLIP_COLUMNS))
        self.assertEqual({k: row[k] for k in ('frames', 'annotated_frames', 'annotated_ball_frames', 'ours_ball_frames',
                                              'ours_ball_frames_filled', 'ball_both_frames', 'ball_inside')},
                         dict(frames=20, annotated_frames=20, annotated_ball_frames=20, ours_ball_frames=19,
                              ours_ball_frames_filled=20, ball_both_frames=19, ball_inside=15))
        self.assertAlmostEqual(row['ball_share_inside'], 15 / 19)
        self.assertEqual({k: row[k] for k in ('reference_active_frames', 'ours_active_frames', 'both_active_frames',
                                              'same_team_frames', 'frame_agreement', 'coverage')},
                         dict(reference_active_frames=20, ours_active_frames=20, both_active_frames=20,
                              same_team_frames=18, frame_agreement=0.9, coverage=1.0))
        self.assertAlmostEqual(row['reference_held_share'], 6 / 18)
        self.assertAlmostEqual(row['ours_held_share'], 8 / 18)
        self.assertAlmostEqual(row['held_difference'], 2 / 18)
        self.assertAlmostEqual(row['constant_held_difference'], 1 / 6)
        self.assertAlmostEqual(row['reference_last_holder_share'], 0.4)
        self.assertEqual(row['ours_last_holder_share'], 0.5)
        self.assertAlmostEqual(row['last_holder_difference'], 0.1)
        self.assertAlmostEqual(row['constant_last_holder_difference'], 0.1)
        self.assertEqual((row['reference_possessions'], row['ours_possessions'], row['ours_team_possessions']),
                         (2, 2, 2))
        self.assertTrue(row['judged'])
        self.assertEqual(row['not_judged_reason'], '')
        # One turnover each, no pass in the reference.
        keys = ('reference_passes', 'ours_passes', 'reference_turnovers', 'ours_turnovers', 'pass_difference',
                'pass_relative_difference', 'pass_judged')
        self.assertEqual({k: row[k] for k in keys},
                         dict(reference_passes=0, ours_passes=0, reference_turnovers=1, ours_turnovers=1,
                              pass_difference=0, pass_relative_difference=None, pass_judged=False))
        self.assertEqual(row['pass_not_judged_reason'], 'no pass in the reference')

    def test_too_few_reference_frames(self):
        chosen, ours = ours_clip()
        balls, reference = reference_clip()
        measures = lambda **settings: clip_measures(ours, reference, chosen, balls, LABELLED, dict(CONFIG, **settings))
        row = measures(min_reference_frames=125)
        self.assertFalse(row['judged'])
        self.assertEqual(row['not_judged_reason'], 'reference active in 20 frames, fewer than 125')
        self.assertTrue(measures(min_reference_frames=20)['judged'])
        self.assertFalse(measures(min_reference_frames=21)['judged'])
        self.assertTrue(not_judged(dict(frames=1, annotated_frames=1, reference_active_frames=0,
                                        ours_team_possessions=1), 0))

    def test_frames_without_annotations_not_judged(self):
        chosen, ours = ours_clip()
        balls, reference = reference_clip()
        row = clip_measures(ours, reference, chosen, balls, [f for f in LABELLED if f not in (4, 9)], CONFIG)
        self.assertEqual((row['frames'], row['annotated_frames'], row['judged']), (20, 18, False))
        self.assertEqual(row['not_judged_reason'], 'annotations missing in 2 of 20 frames')

    def test_share_team_and_constant_from_the_config(self):
        chosen, ours = ours_clip()
        balls, reference = reference_clip()
        row = clip_measures(ours, reference, chosen, balls, LABELLED,
                            dict(CONFIG, share_team='right', targets=dict(TARGETS, constant=0.3)))
        self.assertAlmostEqual(row['reference_last_holder_share'], 0.6)
        self.assertEqual(row['ours_last_holder_share'], 0.5)
        self.assertAlmostEqual(row['constant_last_holder_difference'], 0.3)

    def test_share_of_a_team_without_possession(self):
        self.assertEqual(team_share({'right': 1.0}, 'left'), 0.0)
        self.assertIsNone(team_share({}, 'left'))

    def test_agreement_only_where_both_are_active(self):
        ours = {1: 'left', 2: 'left', 3: None, 4: 'right', 5: 'right'}
        reference = {1: 'left', 2: 'right', 3: 'right', 4: 'right', 5: None}
        self.assertEqual(agreement(ours, reference), dict(reference_active_frames=4, ours_active_frames=4,
                                                          both_active_frames=3, same_team_frames=2))

    def test_passes_per_team(self):
        # Ball: left 1, left 5, right 2, track 4 without a team, then right 2 again 5.7 s later (over max_gap).
        xs = {1: 100, 5: 160, 2: 400, 4: 600}
        tracks = track_rows([(t, 1, everywhere(x, range(1, 90))) for t, x in xs.items()])
        holder = [1] * 6 + [None] + [5] * 6 + [None] + [2] * 6 + [None] + [4] * 6 + [None] * 56 + [2] * 6
        chosen = {f: ball(xs[t]) for f, t in enumerate(holder, 1) if t is not None}
        people = track_people(tracks, set(xs), {1: 'left', 5: 'left', 2: 'right'})
        result = apply_rule(image_frames(range(1, 90), people, chosen), dict(RULE, ball_gap=0.0), FPS)
        self.assertEqual([(t['passer'], t['receiver'], t['kind']) for t in result['passes']],
                         [(1, 5, 'pass'), (5, 2, 'turnover'), (2, 4, 'transfer')])
        self.assertEqual(pass_measures(result, 'ours'), dict(ours_passes=1, ours_turnovers=1, ours_left_passes=1,
                                                             ours_right_passes=0))
        row = dict(ours_passes=5, reference_passes=4, not_judged_reason='')
        self.assertEqual(pass_compare(row), dict(pass_difference=1, pass_relative_difference=0.25, pass_judged=True,
                                                 pass_not_judged_reason=''))
        self.assertEqual(pass_compare(dict(row, not_judged_reason='x'))['pass_not_judged_reason'], 'x')
        self.assertEqual(pass_compare(dict(row, ours_passes=0, reference_passes=0))['pass_judged'], False)

    def test_pass_summary(self):
        pairs = [(4, 4), (4, 5), (8, 10), (2, 3), (3, 2)]
        rows = [dict(pass_judged=True, pass_relative_difference=abs(o - r) / r, reference_passes=r, ours_passes=o)
                for r, o in pairs]
        rows += [dict(pass_judged=False, pass_relative_difference=None, reference_passes=0, ours_passes=3)]
        out = pass_summary(rows, TARGETS)
        keys = ('clips', 'judged', 'not_judged', 'within', 'within_one', 'constant_within', 'constant_within_one',
                'reference_passes', 'ours_passes')
        self.assertEqual({k: out[k] for k in keys},
                         dict(clips=6, judged=5, not_judged=1, within=3, within_one=4, constant_within=1,
                              constant_within_one=2, reference_passes=21, ours_passes=24))
        self.assertEqual((out['share_within'], out['share_within_all'], out['share_within_one']), (0.6, 0.5, 0.8))
        self.assertEqual((out['constant_share_within'], out['constant_share_within_one']), (0.2, 0.4))
        self.assertEqual(out['median_relative_difference'], 0.25)
        self.assertAlmostEqual(out['mean_relative_difference'], 0.8 / 3)
        status = lambda key, share='share_within', **t: target_status(out, dict(TARGETS, **t), True, 'report', key,
                                                                      share)
        self.assertEqual(status('pass_min_clips'), 'met')
        self.assertEqual(status('pass_min_clips', pass_min_clips=0.7), 'missed')
        self.assertEqual(status('pass_min_clips', pass_min_clips=None), 'not_measured')
        self.assertEqual(status('pass_within_one_min_clips', 'share_within_one'), 'met')
        self.assertEqual(status('pass_within_one_min_clips', 'share_within_one', pass_within_one_min_clips=0.9),
                         'missed')
        self.assertEqual(target_status(out, TARGETS, True, 'tuning', 'pass_min_clips'), 'not_measured')
        self.assertEqual(pass_summary([], TARGETS)['share_within_one'], None)

    def test_pooled_from_sums(self):
        a = dict.fromkeys(COUNTS, 0) | dict(frames=10, ball_both_frames=4, ball_inside=1,
                                                         reference_active_frames=8, both_active_frames=4,
                                                         same_team_frames=4)
        b = dict(a, frames=30, ball_both_frames=6, ball_inside=6, reference_active_frames=2, both_active_frames=1,
                 same_team_frames=0)
        out = pooled([a, b])
        self.assertEqual((out['frames'], out['ball_share_inside'], out['frame_agreement'], out['coverage']),
                         (40, 0.7, 0.8, 0.5))
        self.assertIsNone(pooled([dict(a, frames=0)])['ours_ball_share'])


class TargetTests(unittest.TestCase):
    def rows(self):
        gaps = [0.0, 0.05, 0.1, 0.02, 0.08, 0.09, 0.03, 0.2, 0.3, 0.15]
        shares = [0.5, 0.55, 0.62, 0.45, 0.7, 0.3, 0.6, 0.5, 0.41, 0.8]
        rows = [dict(judged=True, last_holder_difference=g, constant_last_holder_difference=abs(0.5 - s))
                for g, s in zip(gaps, shares)]
        return rows + [dict(judged=False, last_holder_difference=None, constant_last_holder_difference=None)] * 2

    def test_summary(self):
        out = share_summary(self.rows(), TARGETS)
        self.assertEqual({k: out[k] for k in ('clips', 'judged', 'not_judged', 'within', 'constant_within')},
                         dict(clips=12, judged=10, not_judged=2, within=7, constant_within=6))
        self.assertAlmostEqual(out['share_not_judged'], 2 / 12)
        self.assertEqual((out['share_within'], out['constant_share_within']), (0.7, 0.6))
        self.assertAlmostEqual(out['mean_difference'], 0.102)
        self.assertAlmostEqual(out['median_difference'], 0.085)
        # 0.8 - 0.7 is a little above 0.1 in floats and still counts as within.
        row = dict(judged=True, last_holder_difference=abs(0.8 - 0.7), constant_last_holder_difference=abs(0.5 - 0.6))
        self.assertEqual((share_summary([row], TARGETS)['within'], share_summary([row], TARGETS)['constant_within']),
                         (1, 1))

    def test_status(self):
        rows = self.rows()
        self.assertEqual(target_status(share_summary(rows, TARGETS), TARGETS, True, 'report'), 'met')
        self.assertEqual(target_status(share_summary(rows[1:], TARGETS), TARGETS, True, 'report'), 'missed')
        self.assertEqual(target_status(share_summary(rows, TARGETS), TARGETS, False, 'report'), 'not_measured')
        self.assertEqual(target_status(share_summary(rows, TARGETS), TARGETS, True, 'tuning'), 'not_measured')
        none = share_summary(rows[-2:], TARGETS)
        self.assertEqual((none['share_within'], none['mean_difference']), (None, None))
        self.assertEqual(target_status(none, TARGETS, True, 'report'), 'missed')

    def test_config(self):
        config = yaml.safe_load((ROOT / 'configs/possession.yaml').read_text(encoding='utf-8'))
        # Start values to be tuned: only their range here; the targets are fixed.
        self.assertTrue(0 < config['ball_min_score'] <= 1)
        self.assertGreaterEqual(config['ball_margin_px'], 0)
        self.assertIsInstance(config['min_reference_frames'], int)
        self.assertGreaterEqual(config['min_reference_frames'], 1)
        self.assertEqual(config['targets'], TARGETS)
        image = yaml.safe_load((ROOT / config['analytics_config']).read_text(encoding='utf-8'))['image']
        self.assertEqual({k: image[k] for k in ('radius', 'hold', 'ball_gap', 'max_gap')},
                         dict(radius=0.5, hold=0.3, ball_gap=0.5, max_gap=5.0))
        tracking = yaml.safe_load((ROOT / config['tracking_config']).read_text(encoding='utf-8'))
        teams = yaml.safe_load((ROOT / tracking['teams_config']).read_text(encoding='utf-8'))
        self.assertEqual(teams['datasets'][TARGETS['targets_on']]['use'], 'report')


# Annotated track: (role, our track, feet x, BGR shirt); our track 1 is a right player, so group 0 is right, flip 1.
PEOPLE = {1: ('player team left', 2, 40, (0, 0, 220)), 2: ('player team left', 3, 100, (0, 0, 220)),
          3: ('player team right', 1, 200, (220, 60, 0)), 4: ('goalkeepers team right', 4, 280, (220, 60, 0)),
          6: ('referee', 5, 150, (10, 10, 10))}
LENGTH = 30
# Start values of configs/possession.yaml pinned here, so tuning them does not break these tests.
PINNED = dict(ball_min_score=0.25, ball_margin_px=4, min_reference_frames=125)


def ball_x(frame):
    """Annotated ball: at left player 1 until frame 14, on the referee in 15-16, at right player 3 from 17."""
    return 45 if frame <= 14 else 150 if frame <= 16 else 205


def frame_image():
    image = np.full((180, 320, 3), (40, 160, 40), np.uint8)
    for _, _, x, shirt in PEOPLE.values():
        image[90:150, x - 10:x + 10] = shirt
    return image


def write_clip(folder, name='SNMOT-900', fps=25, second_ball=()):
    """SoccerNet Tracking clip of LENGTH frames: four players, a referee and the ball; in the frames of `second_ball`
    also ball 0 far from everyone, first in gt.txt."""
    clip = folder / name
    (clip / 'img1').mkdir(parents=True)
    (clip / 'gt').mkdir()
    tracklets = ''.join(f'trackletID_{t}= {role};{t}\n' for t, (role, *_) in PEOPLE.items())
    tracklets += 'trackletID_0= ball;\n' if second_ball else ''
    (clip / 'gameinfo.ini').write_text(f'[Sequence]\nname={name}\ngameID=1\n{tracklets}trackletID_7= ball;\n',
                                       encoding='utf-8')
    (clip / 'seqinfo.ini').write_text(f'[Sequence]\nname={name}\nimDir=img1\nframeRate={fps}\nseqLength={LENGTH}\n'
                                      'imWidth=320\nimHeight=180\nimExt=.jpg\n', encoding='utf-8')
    lines = []
    for f in range(1, LENGTH + 1):
        lines += [f'{f},0,302,2,6,6,1,-1,-1,-1'] if f in second_ball else []
        lines += [f'{f},{t},{x - 10},90,20,60,1,-1,-1,-1' for t, (_, _, x, _) in PEOPLE.items()]
        lines.append(f'{f},7,{ball_x(f) - 3},137,6,6,1,-1,-1,-1')
        cv2.imwrite(str(clip / 'img1' / f'{f:06d}.jpg'), frame_image())
    (clip / 'gt' / 'gt.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return clip


def write_gsr_clip(folder, name='SNGS-900', unlabelled=10):
    """SoccerNet GSR clip with the people and ball of write_clip; frame `unlabelled` has no labels."""
    clip = folder / name
    (clip / 'img1').mkdir(parents=True)
    ids = dict(player=1, goalkeeper=2, referee=3, ball=4)
    labels = dict(info=dict(game_id='2', seq_length=LENGTH, im_dir='img1', frame_rate=25), images=[], annotations=[],
                  categories=[dict(id=i, name=n) for n, i in ids.items()])
    for f in range(1, LENGTH + 1):
        cv2.imwrite(str(clip / 'img1' / f'{f:06d}.jpg'), frame_image())
        labels['images'].append(dict(image_id=f'2{f:06d}', file_name=f'{f:06d}.jpg', width=320, height=180,
                                     is_labeled=f != unlabelled, has_labeled_person=f != unlabelled))
        if f == unlabelled:
            continue
        rows = [(t, *soccernet.role_parts(role), x - 10, 90, 20, 60) for t, (role, _, x, _) in PEOPLE.items()]
        for track, kind, team, x, y, w, h in rows + [(7, 'ball', 'none', ball_x(f) - 3, 137, 6, 6)]:
            labels['annotations'].append(dict(
                id=f'{f}-{track}', image_id=f'2{f:06d}', track_id=track, supercategory='object', category_id=ids[kind],
                attributes=dict(role=kind, team=None if team == 'none' else team, jersey=None),
                bbox_image=dict(x=x, y=y, w=w, h=h)))
    (clip / 'Labels-GameState.json').write_text(json.dumps(labels), encoding='utf-8')
    return clip


def write_tracks(path, balls=True, missing=(15, 16), extra=((5, 280, 0.2), (20, 40, 0.4))):
    """Our tracks on the annotated boxes (the referee as class 2), ball boxes except in `missing`, plus `extra`."""
    tracks = [(f, ours, 2 if role == 'referee' else 1, x - 10, 90, x + 10, 150, 0.9)
              for f in range(1, LENGTH + 1) for role, ours, x, _ in PEOPLE.values()]
    spec = [(f, ball_x(f), 0.6) for f in range(1, LENGTH + 1) if f not in missing] + list(extra)
    arrays = dict(tracks=np.array(tracks, np.float32), detections=np.empty((0, 7), np.float32),
                  shape=np.array([180, 320]))
    if balls:
        arrays['balls'] = np.array([(f, x - 3, 137, x + 3, 143, s) for f, x, s in spec], np.float32)
    np.savez_compressed(path, **arrays)
    path = Path(path)
    return dict(dataset=path.parent.name, clip=path.stem, file=f'{path.parent.name}/{path.name}', sha256=sha256(path))


def main(*args):
    with mock.patch.object(sys, 'argv', ['run_possession.py', *map(str, args)]), redirect_stdout(StringIO()):
        script.main()


def read_csv(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.clip = write_clip(self.root / 'data')
        (self.root / 'run' / 'demo').mkdir(parents=True)
        self.record = write_tracks(self.root / 'run' / 'demo' / 'SNMOT-900.npz')
        (self.root / 'out').mkdir()
        tracking = yaml.safe_load((ROOT / 'configs/tracking.yaml').read_text(encoding='utf-8'))
        self.scoring = tracking['scoring']
        self.teams = yaml.safe_load((ROOT / tracking['teams_config']).read_text(encoding='utf-8'))
        self.config = yaml.safe_load((ROOT / 'configs/possession.yaml').read_text(encoding='utf-8'))

    def tearDown(self):
        self.folder.cleanup()

    def job(self, overlay=False, record=None, form='tracking', clip=None, **settings):
        record = record or self.record
        return (record, form, str(clip or self.clip), str(self.root / 'run' / record['file']), self.scoring,
                self.teams, [1], RULE, dict(self.config, **dict(PINNED, **settings)), str(self.root / 'out'), overlay)

    def test_clip_ours_against_reference(self):
        row = script.process_clip(self.job(min_reference_frames=20))
        self.assertEqual(list(row), script.IDENTITY + list(CLIP_COLUMNS))
        self.assertEqual({k: row[k] for k in ('game', 'fps', 'flip', 'team_player_right', 'team_player_wrong')},
                         dict(game='1', fps=25.0, flip=1, team_player_right=90, team_player_wrong=0))
        self.assertEqual({k: row[k] for k in COUNTS}, dict(
            frames=30, annotated_frames=30, annotated_ball_frames=30, annotated_multi_ball_frames=0,
            ours_ball_frames=28, ours_ball_frames_filled=30, ball_both_frames=28, ball_inside=28,
            reference_active_frames=30, ours_active_frames=30, both_active_frames=30, same_team_frames=30,
            reference_possessions=2, ours_possessions=2, ours_team_possessions=2, reference_passes=0, ours_passes=0,
            reference_turnovers=1, ours_turnovers=1))
        self.assertEqual((row['frame_agreement'], row['coverage']), (1.0, 1.0))
        self.assertAlmostEqual(row['reference_last_holder_share'], 16 / 30)
        self.assertAlmostEqual(row['ours_last_holder_share'], 16 / 30)
        self.assertEqual((row['reference_held_share'], row['ours_held_share']), (0.5, 0.5))
        self.assertTrue(row['judged'])
        detail = json.loads((self.root / 'out' / 'demo' / 'SNMOT-900.json').read_text(encoding='utf-8'))
        self.assertEqual(detail['groups'], {'0': 'right', '1': 'left'})
        self.assertEqual(detail['rule_frames'], dict(hold=8, ball_gap=12))
        self.assertEqual(detail['ours']['segments'], [dict(player=2, team='left', start=1, end=14),
                                                      dict(player=1, team='right', start=17, end=30)])
        self.assertEqual(detail['reference']['segments'], [dict(player=1, team='left', start=1, end=14),
                                                           dict(player=3, team='right', start=17, end=30)])
        self.assertIn('not a possession label', detail['reference_kind'])
        self.assertEqual([(t['passer'], t['receiver'], t['kind']) for t in detail['ours']['passes']],
                         [(2, 1, 'turnover')])
        self.assertEqual([(t['passer'], t['receiver'], t['kind']) for t in detail['reference']['passes']],
                         [(1, 3, 'turnover')])
        self.assertFalse((self.root / 'out' / 'demo' / 'SNMOT-900.mp4').exists())

    def test_reference_ball_of_two_annotated_balls(self):
        clip = write_clip(self.root / 'two', second_ball=range(5, 13))
        row = script.process_clip(self.job(clip=clip, min_reference_frames=20))
        self.assertEqual({k: row[k] for k in ('annotated_multi_ball_frames', 'ball_inside', 'reference_active_frames')},
                         dict(annotated_multi_ball_frames=8, ball_inside=28, reference_active_frames=30))
        self.assertAlmostEqual(row['reference_last_holder_share'], 16 / 30)
        detail = json.loads((self.root / 'out' / 'demo' / 'SNMOT-900.json').read_text(encoding='utf-8'))
        self.assertEqual(detail['reference']['segments'], [dict(player=1, team='left', start=1, end=14),
                                                           dict(player=3, team='right', start=17, end=30)])

    def test_short_clip_not_judged(self):
        row = script.process_clip(self.job(min_reference_frames=125))
        self.assertFalse(row['judged'])
        self.assertEqual(row['not_judged_reason'], 'reference active in 30 frames, fewer than 125')

    def test_ball_min_score_reaches_the_clip(self):
        # One box of 0.4 in frame 15, where we have no true ball.
        self.record = write_tracks(self.root / 'run' / 'demo' / 'SNMOT-900.npz', extra=[(15, 280, 0.4)])
        for score, found, inside_box in ((0.3, 29, 28), (0.5, 28, 28), (0.7, 0, 0)):
            row = script.process_clip(self.job(ball_min_score=score, min_reference_frames=20))
            self.assertEqual((row['ours_ball_frames'], row['ball_inside']), (found, inside_box))
        self.assertEqual(row['not_judged_reason'], 'no possession of a known team in ours')

    def test_frame_rate_of_the_clip(self):
        # At 50 fps the hold is 15 frames, longer than both holds of the clip.
        clip = write_clip(self.root / 'fast', fps=50)
        row = script.process_clip(self.job(clip=clip, min_reference_frames=1))
        self.assertEqual((row['fps'], row['ours_possessions'], row['reference_possessions']), (50.0, 0, 0))
        detail = json.loads((self.root / 'out' / 'demo' / 'SNMOT-900.json').read_text(encoding='utf-8'))
        self.assertEqual(detail['rule_frames'], dict(hold=15, ball_gap=25))

    def test_gsr_clip(self):
        record = write_tracks(self.root / 'run' / 'demo' / 'SNGS-900.npz')
        gsr_job = lambda folder, unlabelled: self.job(record=record, form='gsr', min_reference_frames=20,
                                                      clip=write_gsr_clip(self.root / folder, unlabelled=unlabelled))
        row = script.process_clip(gsr_job('gsr', 10))
        self.assertEqual({k: row[k] for k in ('game', 'clip', 'fps', 'flip', 'team_player_right', 'team_player_wrong')},
                         dict(game='2', clip='SNGS-900', fps=25.0, flip=1, team_player_right=87, team_player_wrong=0))
        self.assertEqual({k: row[k] for k in ('frames', 'annotated_frames', 'annotated_ball_frames', 'ball_both_frames',
                                              'ball_inside', 'both_active_frames', 'same_team_frames')},
                         dict(frames=30, annotated_frames=29, annotated_ball_frames=29, ball_both_frames=27,
                              ball_inside=27, both_active_frames=30, same_team_frames=30))
        self.assertAlmostEqual(row['reference_last_holder_share'], 16 / 30)
        self.assertAlmostEqual(row['ours_last_holder_share'], 16 / 30)
        self.assertEqual((row['judged'], row['not_judged_reason']), (False, 'annotations missing in 1 of 30 frames'))
        detail = json.loads((self.root / 'out' / 'demo' / 'SNGS-900.json').read_text(encoding='utf-8'))
        self.assertEqual(detail['reference']['segments'], [dict(player=1, team='left', start=1, end=14),
                                                           dict(player=3, team='right', start=17, end=30)])
        row = script.process_clip(gsr_job('full', None))
        self.assertEqual((row['annotated_frames'], row['annotated_ball_frames'], row['judged']), (30, 30, True))

    def test_overlay_video(self):
        with mock.patch.object(script, 'draw_overlay', wraps=script.draw_overlay) as draw:
            script.process_clip(self.job(overlay=True))
        calls = {c.args[-1]: c.args for c in draw.call_args_list}
        self.assertEqual(sorted(calls), list(range(1, LENGTH + 1)))
        self.assertEqual({t for c in calls.values() for t, _ in c[1]}, {1, 2, 3, 4})
        self.assertEqual([calls[f][3] for f in (1, 14, 15, 16, 17, 30)], [2, 2, 2, 2, 1, 1])
        self.assertEqual((calls[1][4], calls[1][5], calls[15][4], calls[16][4]), ((45, 140), None, None, None))
        self.assertEqual([tuple(round(v, 2) for v in calls[f][5]) for f in (15, 16)], [(98.33, 140), (151.67, 140)])
        video = cv2.VideoCapture(str(self.root / 'out' / 'demo' / 'SNMOT-900.mp4'))
        frames = []
        while True:
            ok, image = video.read()
            if not ok:
                break
            frames.append(image)
        video.release()
        self.assertEqual(len(frames), LENGTH)
        # Legend band of 26 rows, share bar of 8 rows, then the frame.
        self.assertEqual(frames[0].shape, (26 + 8 + 180, 320, 3))
        # Frame 30: group 0 (right) 14 of 30 frames, magenta up to x 149, yellow after it.
        self.assertLess(np.abs(frames[-1][30, 140].astype(int) - (255, 0, 255)).max(), 60)
        self.assertLess(np.abs(frames[-1][30, 160].astype(int) - (0, 255, 255)).max(), 60)

    def test_draw_overlay(self):
        rows = [(1, (20, 20, 60, 100)), (2, (100, 20, 140, 100)), (3, (20, 120, 60, 180))]
        drawn = script.draw_overlay(np.zeros((200, 200, 3), np.uint8), rows, {1: 0, 2: 1}, 1, (170, 150), None,
                                    Counter({0: 3, 1: 1}), {0: 'right', 1: 'left'}, 7)
        image, bar = drawn[-200:], drawn[-208:-200]
        pixel = lambda y, x: tuple(int(v) for v in image[y, x])
        self.assertEqual([pixel(60, 20), pixel(60, 100), pixel(150, 20)], [COLOURS[0], COLOURS[1], COLOURS[None]])
        self.assertEqual((pixel(60, 22), pixel(60, 102)), (COLOURS[0], (0, 0, 0)))
        self.assertGreater(image[150, 160, 2], 150)
        self.assertLess(image[150, 160, :2].max(), 60)
        self.assertEqual(pixel(150, 170), (0, 0, 0))
        # Group 0 holds three of four frames: its colour up to x 149.
        self.assertEqual((tuple(bar[4, 140].tolist()), tuple(bar[4, 160].tolist())), (COLOURS[0], COLOURS[1]))
        drawn = script.draw_overlay(np.zeros((200, 200, 3), np.uint8), rows, {1: 0, 2: 1}, None, None, (170, 150),
                                    Counter({1: 2}), {0: 'right', 1: 'left'}, 8)
        image, bar = drawn[-200:], drawn[-208:-200]
        self.assertEqual({tuple(v) for v in bar[4].tolist()}, {COLOURS[1]})
        self.assertEqual(pixel(60, 22), (0, 0, 0))
        self.assertEqual((image[150, 160, 2] > 150, image[150, 159, 2] < 100), (True, True))

    def test_run_without_balls_refused(self):
        with self.assertRaisesRegex(ValueError, 'no balls array'):
            script.check_balls(Path('run'), dict(settings=dict(ball_class=None, columns=dict(tracks=[]))))
        with self.assertRaisesRegex(ValueError, 'no balls array'):
            script.check_balls(Path('run'), dict(settings=dict(ball_class='ball', columns=dict(tracks=[]))))
        script.check_balls(Path('run'), dict(settings=dict(ball_class='ball', columns=dict(balls=[]))))
        record = write_tracks(self.root / 'run' / 'demo' / 'SNMOT-901.npz', balls=False)
        with self.assertRaisesRegex(ValueError, 'no balls array'):
            script.load_tracks(self.root / 'run' / record['file'], record)
        with self.assertRaisesRegex(ValueError, 'differ from the tracking run record'):
            script.load_tracks(self.root / 'run' / record['file'], dict(record, sha256='0' * 64))

    def test_clips_of_a_run_still_being_written(self):
        run = self.root / 'run'
        (run / 'demo' / 'SNMOT-900.json').write_text(json.dumps(self.record), encoding='utf-8')
        (run / 'demo' / 'SNMOT-902.json').write_text(json.dumps(dict(self.record, clip='SNMOT-902',
                                                                     file='demo/SNMOT-902.npz')), encoding='utf-8')
        self.assertEqual(script.run_clips(run, dict(settings={})), [self.record])
        self.assertEqual(script.run_clips(run, dict(clips=[])), [])

    def test_target_not_measured_on_part_of_a_dataset(self):
        write_clip(self.root / 'data', 'SNMOT-901')
        targets = dict(TARGETS, targets_on='demo')
        specs = dict(demo=dict(format='tracking', path='data', use='report'))
        row = dict(dataset='demo', judged=True, last_holder_difference=0.05, constant_last_holder_difference=0.2,
                   pass_judged=True, pass_relative_difference=0.2, reference_passes=5, ours_passes=4)
        one, both = [dict(row, clip='SNMOT-900')], [dict(row, clip=c) for c in ('SNMOT-900', 'SNMOT-901')]
        part = script.target_block(one, targets, specs, self.root)
        self.assertEqual((part['complete'], part['status'], part['clips']), (False, 'not_measured', 1))
        other = dict(row, dataset='other', clip='SNMOT-900', last_holder_difference=0.5)
        block = script.target_block(both + [other] * 3, targets, specs, self.root)
        self.assertEqual((block['status'], block['clips'], block['summary']['within']), ('met', 2, 2))
        self.assertEqual((block['pass_status'], block['pass_summary']['within']), ('met', 2))
        self.assertEqual(block['pass_within_one_status'], 'met')
        block = script.target_block(both, dict(targets, pass_min_clips=None), specs, self.root)
        self.assertEqual((block['pass_status'], block['pass_within_one_status']), ('not_measured', 'met'))
        tuning = dict(demo=dict(specs['demo'], use='tuning'))
        self.assertEqual(script.target_block(both, targets, tuning, self.root)['status'], 'not_measured')
        absent = dict(demo=dict(specs['demo'], path='missing'))
        self.assertEqual(script.target_block([], targets, absent, self.root)['status'], 'not_measured')
        block = script.target_block(both, targets, specs, self.root, configured=False)
        self.assertEqual((block['status'], block['ball_min_score_from_config']), ('not_measured', False))

    def test_main(self):
        run, out = self.root / 'run', self.root / 'possession'
        write_clip(self.root / 'tuning', 'SNMOT-901')
        (run / 'other').mkdir()
        # Our ball only from frame 7 in the tuning clip, so the two holding variants differ there.
        records = [self.record, write_tracks(run / 'other' / 'SNMOT-901.npz', missing=(*range(1, 7), 15, 16))]
        spec = dict(format='tracking', path=str(self.root / 'data'), use='report', title='demo')
        datasets = dict(demo=spec, other=dict(spec, path=str(self.root / 'tuning'), use='tuning'),
                        extra=dict(spec, use='tuning'))
        (self.root / 'teams.yaml').write_text(yaml.safe_dump(dict(self.teams, datasets=datasets)), encoding='utf-8')
        tracking = yaml.safe_load((ROOT / 'configs/tracking.yaml').read_text(encoding='utf-8'))
        tracking['teams_config'] = str(self.root / 'teams.yaml')
        (self.root / 'tracking.yaml').write_text(yaml.safe_dump(tracking), encoding='utf-8')
        config = dict(self.config, **dict(PINNED, min_reference_frames=20), output=str(out),
                      tracking_config=str(self.root / 'tracking.yaml'), targets=dict(TARGETS, targets_on='demo'))
        config_path = self.root / 'possession.yaml'
        config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
        settings = dict(model_names={'0': 'ball', '1': 'player', '2': 'referee'}, ball_class='ball',
                        columns=dict(tracks=[], balls=[]))
        manifest = dict(complete=True, settings=settings, sources=dict(demo={}, other={}), credit={}, clips=records)
        write_manifest = lambda m: (run / 'manifest.json').write_text(json.dumps(m), encoding='utf-8')
        folders = lambda: sorted(out.iterdir()) if out.exists() else []
        write_manifest(manifest)
        main('--run', run, '--config', config_path, '--workers', 1, '--overlay', 'SNMOT-900')
        first = folders()[-1]
        written = json.loads((first / 'manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(written['complete'])
        self.assertNotIn('error', written)
        self.assertEqual((written['targets']['status'], written['targets']['clips']), ('met', 1))
        # No pass in the reference of either clip, so both pass targets are missed.
        self.assertEqual((written['targets']['pass_status'], written['targets']['pass_within_one_status'],
                          written['targets']['pass_summary']['judged']), ('missed', 'missed', 0))
        self.assertIn('before any report run', written['definitions']['pass_within_one'])
        summary = read_csv(first / 'summary.csv')
        self.assertEqual([(s['dataset'], s['use'], s['target_status'], s['pass_target_status'],
                           s['pass_within_one_target_status']) for s in summary],
                         [('demo', 'report', 'met', 'missed', 'missed'), ('other', 'tuning', '', '', ''),
                          ('all', 'report tuning', '', '', '')])
        keys = ('reference_turnovers', 'ours_turnovers', 'pass_judged', 'turnover_count_ratio', 'pass_count_ratio')
        self.assertEqual(tuple(summary[2][k] for k in keys), ('2', '2', '0', '1.0', ''))
        # Held: 0.5 against 8 of 22 frames; last holder: 16 of 30 against 10 of 24.
        self.assertEqual((summary[1]['held_mean_difference'], summary[1]['last_holder_mean_difference']),
                         ('0.136364', '0.116667'))
        self.assertEqual([c['judged'] for c in read_csv(first / 'clips.csv')], ['1', '1'])
        self.assertTrue((first / 'demo' / 'SNMOT-900.mp4').is_file())
        self.assertFalse((first / 'other' / 'SNMOT-901.mp4').exists())
        main('--run', run, '--config', config_path, '--workers', 1, '--datasets', 'demo', '--ball-min-score', 0.5)
        written = json.loads((folders()[-1] / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual((written['settings']['ball_min_score'], written['targets']['status']), (0.5, 'not_measured'))
        count = len(folders())
        for args, error in ((('--datasets', 'demo', 'extra'), 'not in the tracking run'),
                            (('--limit', 0), 'at least 1'), (('--clips', 'SNMOT-900', 'SNMOT-999'), 'SNMOT-999'),
                            (('--datasets', 'demo', '--overlay', 'SNMOT-901'), 'Overlay clip')):
            with self.assertRaisesRegex(ValueError, error):
                main('--run', run, '--config', config_path, *args)
        write_manifest(dict(manifest, clips=[]))
        with self.assertRaisesRegex(ValueError, 'No finished clips'):
            main('--run', run, '--config', config_path)
        write_manifest(dict(manifest, settings=dict(settings, ball_class=None)))
        with self.assertRaisesRegex(ValueError, 'no balls array'):
            main('--run', run, '--config', config_path)
        self.assertEqual(len(folders()), count)
        write_manifest(dict(manifest, clips=[records[0], dict(records[1], sha256='0' * 64)]))
        with self.assertRaisesRegex(ValueError, 'differ from the tracking run record'):
            main('--run', run, '--config', config_path, '--workers', 1)
        written = json.loads((folders()[-1] / 'manifest.json').read_text(encoding='utf-8'))
        self.assertFalse(written['complete'])
        self.assertIn('differ from the tracking run record', written['error'])

    def test_selected_and_rounded(self):
        records = [dict(dataset=d, clip=c) for d, c in (('b', 'x2'), ('a', 'x3'), ('b', 'x1'), ('a', 'x1'))]
        self.assertEqual(script.selected(records, ['b', 'a'], None, 1), [records[2], records[3]])
        self.assertEqual(script.selected(records, ['a'], ['x3'], None), [records[1]])
        out = script.rounded(dict(a=1 / 3, b=True, c=None, d='x'))
        self.assertEqual((out, type(out['b'])), (dict(a=0.333333, b=1, c=None, d='x'), int))


if __name__ == '__main__':
    unittest.main()
