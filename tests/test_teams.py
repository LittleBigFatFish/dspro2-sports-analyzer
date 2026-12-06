import unittest

import numpy as np

from sports_analyzer.teams import (assign_nearest, frame_positions, grass_hue, keeper_team, mark_outliers,
                                   outsider_teams, score_split, shared_kit, shirt_feature, small_group, split_teams,
                                   track_features)

SETTINGS = dict(top=0.15, bottom=0.5, left=0.25, right=0.75, hue_bins=16, min_saturation=60, min_value=50,
                value_bins=4, min_pixels=20, grass=dict(saturation=60, hue_window=4, scale=4))
KEEPER = dict(min_players=4, min_side=0.5, height=[0.55, 1.1], shared_kit=0.5)
# BGR colours: OpenCV hue 0 (red), 60 (green), 35 (grass), 120 (blue); white and black have no hue.
RED, KIT_GREEN, GRASS, BLUE, WHITE, BLACK = (0, 0, 200), (0, 160, 0), (40, 140, 123), (200, 0, 0), \
    (240, 240, 240), (20, 20, 20)


def pitch(width=200, height=120):
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = GRASS
    return image


def player(image, x, y, shirt, w=20, h=60):
    image[y:y+h, x:x+w] = shirt
    image[y+h//2:y+h, x:x+w] = BLACK
    return (x, y, x+w, y+h)


def histogram(*shares):
    values = np.zeros(6)
    for index, share in shares:
        values[index] = share
    return values


def scene(extra, frames=10):
    """Group 0 (tracks 1-5) left of group 1 (tracks 6-10), plus extra tracks at fixed (x, height)."""
    boxes = []
    for frame in range(frames):
        for track in range(1, 11):
            x = 100 + 60 * (track - 1) + 5 * frame
            boxes.append((frame, track, (x - 10, 300, x + 10, 360)))
        for track, (x, height) in extra.items():
            boxes.append((frame, track, (x - 10, 360 - height, x + 10, 360)))
    return frame_positions(boxes), {t: int(t > 5) for t in range(1, 11)}


class TeamTests(unittest.TestCase):
    def test_grass_hue(self):
        image = pitch()
        player(image, 10, 10, RED)
        self.assertEqual(grass_hue(image, SETTINGS), 35)
        self.assertIsNone(grass_hue(np.full((40, 40, 3), 128, np.uint8), SETTINGS))

    def test_shirt_feature(self):
        image = pitch()
        red = shirt_feature(image, player(image, 10, 10, RED), SETTINGS)
        white = shirt_feature(image, player(image, 50, 10, WHITE), SETTINGS)
        self.assertEqual(red.shape, (20,))
        self.assertAlmostEqual(red.sum(), 1.0)
        self.assertEqual((red.argmax(), red[0]), (0, 1.0))
        self.assertEqual((white.argmax(), white[19]), (19, 1.0))

    def test_grass_mask_keeps_a_green_kit(self):
        image = pitch()
        grass = grass_hue(image, SETTINGS)
        green = shirt_feature(image, player(image, 10, 10, KIT_GREEN), SETTINGS, grass)
        self.assertEqual(green.argmax(), 5)
        self.assertIsNone(shirt_feature(image, (100, 10, 120, 70), SETTINGS, grass))
        self.assertIsNotNone(shirt_feature(image, (100, 10, 120, 70), SETTINGS))
        self.assertIsNotNone(shirt_feature(image, (100, 10, 120, 70), dict(SETTINGS, grass=None), grass))

    def test_small_or_outside_crop(self):
        image = pitch()
        self.assertIsNone(shirt_feature(image, player(image, 10, 10, RED, w=4, h=12), SETTINGS))
        self.assertIsNone(shirt_feature(image, (-40, -80, -10, -20), SETTINGS))
        player(image, 180, 70, RED, w=20, h=50)
        partly_outside = shirt_feature(image, (175, 70, 215, 130), SETTINGS)
        self.assertAlmostEqual(partly_outside[0] + partly_outside[16], 1.0)

    def test_track_features(self):
        a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        means = track_features([(2, a), (1, b), (2, b), (3, None)])
        self.assertEqual(list(means), [1, 2])
        np.testing.assert_allclose(means[2], [0.5, 0.5])

    def test_split_teams(self):
        image = pitch(400, 120)
        samples = []
        for track, shirt in enumerate([BLUE, RED, RED, BLUE, RED, BLUE, WHITE], 1):
            xyxy = player(image, 10 + 50 * (track-1), 10, shirt)
            samples.append((track, shirt_feature(image, xyxy, SETTINGS)))
        features = track_features(samples[:6])
        assignment = split_teams(features)
        self.assertEqual(assignment, {1: 0, 2: 1, 3: 1, 4: 0, 5: 1, 6: 0})
        self.assertEqual(split_teams(dict(reversed(list(features.items())))), assignment)
        self.assertEqual(assign_nearest(features, assignment, {9: features[2]}), {9: 1})
        self.assertEqual(split_teams({4: features[1]}), {4: 0})
        self.assertEqual(split_teams({}), {})
        same = split_teams({1: features[1], 2: features[1]})
        self.assertEqual(same, {1: 0, 2: 0})

    def test_small_group(self):
        self.assertEqual(small_group({1: 0, 2: 1, 3: 0, 4: 1}, 0.2), (0.5, False))
        share, warning = small_group({t: int(t == 9) for t in range(10)}, 0.2)
        self.assertEqual((round(share, 3), warning), (0.1, True))

    def test_score_split(self):
        truth, weights = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}, {1: 10, 2: 5, 3: 8, 4: 2, 5: 3}
        result = score_split({1: 0, 2: 0, 3: 1, 4: 0}, truth, weights)
        self.assertEqual({k: result[k] for k in ('boxes', 'right', 'tracks', 'tracks_wrong', 'tracks_unassigned',
                                                 'flip')}, dict(boxes=28, right=23, tracks=5, tracks_wrong=1,
                                                                tracks_unassigned=1, flip=1))
        fixed = score_split({1: 0, 2: 0, 3: 1, 4: 0}, truth, weights, flip=0)
        self.assertEqual((fixed['right'], fixed['tracks_wrong']), (2, 3))

    def test_mark_outliers(self):
        red, blue = histogram((0, 0.8), (1, 0.2)), histogram((2, 0.8), (3, 0.2))
        features = {t: red if t <= 5 else blue for t in range(1, 11)}
        features[3] = histogram((0, 0.7), (1, 0.3))
        features.update({11: histogram((4, 1.0)), 12: histogram((5, 0.9), (0, 0.1))})
        assignment, outliers = mark_outliers(features, 0.7)
        self.assertEqual(outliers, [11, 12])
        self.assertEqual(assignment, {t: int(t > 5) for t in range(1, 11)})
        self.assertEqual(mark_outliers({t: features[t] for t in (1, 2, 6)}, 0.7), ({1: 0, 2: 0, 6: 1}, []))
        self.assertEqual(mark_outliers({}, 0.7), ({}, []))
        # never fewer than min_tracks left in the split
        self.assertEqual(mark_outliers({1: red, 2: blue, 3: features[11]}, 0.1)[1], [])

    def test_mark_outliers_when_referees_form_the_first_group(self):
        close = {t: histogram((0, 0.6), (1, 0.4)) if t <= 6 else histogram((0, 0.3), (1, 0.7)) for t in range(1, 13)}
        close.update({13: histogram((4, 1.0)), 14: histogram((4, 0.9), (3, 0.1)), 15: histogram((4, 1.0)),
                      16: histogram((5, 1.0))})
        self.assertEqual(split_teams(close)[13], 1)
        self.assertEqual(sum(split_teams(close).values()), 4)
        self.assertEqual(mark_outliers(close, 0.7), ({t: int(t > 6) for t in range(1, 13)}, [13, 14, 15, 16]))

    def test_frame_positions(self):
        self.assertEqual(frame_positions([(1, 7, (10, 20, 30, 80)), (2, 7, (0, 0, 4, 10))]),
                         {1: {7: (20.0, 60)}, 2: {7: (2.0, 10)}})

    def test_shared_kit(self):
        white = histogram((4, 1.0))
        features = {21: white, 22: histogram((4, 0.9), (5, 0.1)), 23: histogram((5, 1.0)), 24: white}
        positions = {0: {21: (0, 1), 22: (5, 1), 23: (9, 1)}, 1: {24: (3, 1), 23: (9, 1)}}
        self.assertEqual(shared_kit(features, [21, 22, 23, 24], positions, 0.5), [21, 22])
        self.assertEqual(shared_kit(features, [21, 23], positions, 0.5), [])

    def test_keeper_team(self):
        positions, assignment = scene({21: (40, 55), 22: (800, 60), 23: (370, 60), 24: (40, 90), 25: (40, 25)})
        self.assertEqual(keeper_team(21, positions, assignment, KEEPER), 0)
        self.assertEqual(keeper_team(22, positions, assignment, KEEPER), 1)
        # in the middle of the players, much taller or much smaller than them
        for track in (23, 24, 25):
            self.assertIsNone(keeper_team(track, positions, assignment, KEEPER))
        self.assertIsNone(keeper_team(99, positions, assignment, KEEPER))
        self.assertIsNone(keeper_team(21, positions, assignment, dict(KEEPER, min_players=11)))
        swapped = {f: {t: ((1000 - p[0]) if t <= 10 else p[0], p[1]) for t, p in boxes.items()}
                   for f, boxes in positions.items()}
        self.assertEqual(keeper_team(21, swapped, assignment, KEEPER), 1)
        # group 0 is nearer to him, but over the whole clip it stands to the right of group 1: no team
        away, _ = scene({}, frames=20)
        away = {f + 10: {t + 5 if t <= 5 else t - 5: p for t, p in boxes.items()} for f, boxes in away.items()}
        mixed = {**scene({21: (40, 55)})[0], **away}
        self.assertIsNone(keeper_team(21, mixed, assignment, KEEPER))

    def test_outsider_teams(self):
        positions, assignment = scene({21: (40, 55), 22: (800, 60), 23: (810, 60)})
        white = histogram((4, 1.0))
        features = {21: histogram((5, 1.0)), 22: white, 23: white}
        self.assertEqual(outsider_teams(features, assignment, [21, 22, 23], positions, KEEPER),
                         {21: 0, 22: None, 23: None})
        self.assertEqual(outsider_teams(features, assignment, [21, 22], positions, KEEPER), {21: 0, 22: 1})


if __name__ == '__main__':
    unittest.main()
