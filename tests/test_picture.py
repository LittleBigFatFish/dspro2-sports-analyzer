from pathlib import Path
import math
import unittest

import numpy as np
import yaml

from sports_analyzer.picture import (ball_holder, bar_length, basic_texts, connect, coverage_row, dashes, draw_map,
                                     draw_picture, draw_slide, draw_table, fit, ink, link_kinds, map_points,
                                     nearest_opponent, overlap, picture_frame, place_tags, sort_boxes, space_layer,
                                     space_of, space_tones, space_words, split_people, table_groups, table_rows, wrap)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/picture.yaml').read_text(encoding='utf-8'))
FEATURE = yaml.safe_load((ROOT / 'configs/teams.yaml').read_text(encoding='utf-8'))['feature']
ROLES = CONFIG['roles']
SETTINGS = dict(roles=ROLES, ball_label='ball', confidence=0.25, feature=FEATURE, min_boxes=6, warning_share=0.2,
                min_people=6, ground={}, depth_region=(0.25, 0.75, 0.5, 0.9))
GRASS, RED, BLUE, BLACK = (40, 140, 40), (0, 0, 220), (220, 0, 0), (20, 20, 20)


class Ground:
    """Stand-in for the ground map: 100 pixels per metre, y grows up the image; no fit under `need` boxes."""
    def __init__(self, need=2):
        self.need, self.calls = need, []

    def fit_frame(self, boxes, shape, settings, depths=None):
        self.calls.append((list(boxes), shape, depths))
        return dict(height=shape[0], mode='row') if len(boxes) >= self.need else None

    def to_ground(self, fit, point):
        return point[0] / 100, (fit['height'] - point[1]) / 100


def scene(reds=4, blues=4, referee=True, ball=True, shape=(600, 1200)):
    """Grass picture with red shirts on the left, blue on the right; detector style boxes."""
    image = np.full((*shape, 3), GRASS, np.uint8)
    boxes = []
    for i, (kit, x) in enumerate([(RED, 60 + 110 * k) for k in range(reds)] +
                                 [(BLUE, 700 + 110 * k) for k in range(blues)]):
        y = 200 + 30 * (i % 3)
        image[y:y + 100, x:x + 40] = kit
        boxes.append(('player', (x, y, x + 40, y + 100), 0.9))
    if referee:
        image[150:250, 560:600] = BLACK
        boxes.append(('referee', (560, 150, 600, 250), 0.8))
    if ball:
        boxes += [('ball', (500, 290, 510, 300), 0.6), ('ball', (900, 100, 910, 110), 0.3)]
    return image, boxes + [('player', (0, 0, 40, 100), 0.1)]


class BoxTests(unittest.TestCase):
    def test_sort_keeps_confident_boxes_left_to_right_and_best_ball(self):
        people, ball = sort_boxes([('player', (50, 0, 60, 10), 0.9), ('referee', (10, 0, 20, 10), 0.5),
                                   ('player', (0, 0, 5, 5), 0.2), ('ball', (1, 1, 2, 2), 0.4),
                                   ('ball', (3, 3, 4, 4), 0.7), ('ball', (5, 5, 6, 6), 0.1)], ROLES, 'ball', 0.25)
        self.assertEqual(people, [('referee', (10, 0, 20, 10)), ('player', (50, 0, 60, 10))])
        self.assertEqual(ball, (3, 3, 4, 4))
        self.assertEqual(sort_boxes([], ROLES, 'ball', 0.25), ([], None))

    def test_ball_confidence_keeps_weaker_balls_only(self):
        boxes = [('player', (0, 0, 5, 5), 0.2), ('ball', (1, 1, 2, 2), 0.15), ('ball', (3, 3, 4, 4), 0.05)]
        self.assertEqual(sort_boxes(boxes, ROLES, 'ball', 0.25, 0.1), ([], (1, 1, 2, 2)))
        self.assertEqual(sort_boxes(boxes, ROLES, 'ball', 0.25), ([], None))


class SplitTests(unittest.TestCase):
    def test_two_kits_split_and_named_by_side(self):
        image, boxes = scene()
        people, _ = sort_boxes(boxes, ROLES, 'ball', 0.25)
        teams, split = split_people(image, people, FEATURE, 6, 0.2)
        self.assertEqual(teams, ['left'] * 4 + [None] + ['right'] * 4)
        self.assertEqual(split, dict(split=True, warning=False, share=0.5))

    def test_no_split_under_min_boxes_and_uneven_warning(self):
        image, boxes = scene(reds=2, blues=3)
        people, _ = sort_boxes(boxes, ROLES, 'ball', 0.25)
        self.assertEqual(split_people(image, people, FEATURE, 6, 0.2), ([None] * 6, dict(split=False, warning=False,
                                                                                           share=None)))
        image, boxes = scene(reds=1, blues=6)
        teams, split = split_people(image, sort_boxes(boxes, ROLES, 'ball', 0.25)[0], FEATURE, 6, 0.2)
        self.assertTrue(split['split'] and split['warning'])
        self.assertEqual(teams.count('left'), 1)

    def test_player_without_feature_gets_no_team(self):
        image, boxes = scene()
        image[200:300, 60:100] = GRASS
        teams, split = split_people(image, sort_boxes(boxes, ROLES, 'ball', 0.25)[0], FEATURE, 6, 0.2)
        self.assertIsNone(teams[0])
        self.assertEqual(teams[1:4], ['left'] * 3)


class FrameTests(unittest.TestCase):
    def test_full_frame(self):
        image, boxes = scene()
        ground = Ground()
        frame = picture_frame(image, boxes, SETTINGS, ground)
        self.assertEqual([p['id'] for p in frame['players']], list(range(1, 10)))
        self.assertEqual(frame['notes'], [])
        self.assertEqual(len(ground.calls[0][0]), 9)
        self.assertEqual(ground.calls[0][1], (600, 1200))
        first = frame['players'][0]
        self.assertEqual((first['team'], first['role'], first['box']), ('left', 'player', (60.0, 200.0, 100.0, 300.0)))
        self.assertEqual(first['position'], (0.8, 3.0))
        self.assertEqual(frame['players'][4]['role'], 'referee')
        self.assertEqual(frame['ball'], (5.05, 3.0))
        self.assertEqual(frame['ball_box'], (500.0, 290.0, 510.0, 300.0))
        self.assertTrue(frame['ground_map'])

    def test_ball_confidence_from_the_settings(self):
        image, boxes = scene(ball=False)
        boxes.append(('ball', (500, 290, 510, 300), 0.15))
        self.assertIsNone(picture_frame(image, boxes, SETTINGS, Ground())['ball_box'])
        frame = picture_frame(image, boxes, dict(SETTINGS, ball_confidence=0.1), Ground())
        self.assertEqual(frame['ball_box'], (500.0, 290.0, 510.0, 300.0))
        self.assertEqual(len(frame['players']), 9)

    def test_notes_name_what_is_missing(self):
        image, boxes = scene(reds=2, blues=2, referee=False, ball=False)
        frame = picture_frame(image, boxes, SETTINGS, Ground(need=10))
        self.assertEqual(frame['notes'], ['fewer than 6 people (4)', 'no team split', 'no ball',
                                          'ground map not usable'])
        self.assertTrue(all(p['position'] is None and p['team'] is None for p in frame['players']))
        self.assertIsNone(frame['ball'])

    def test_empty_picture_does_not_fit(self):
        ground = Ground()
        frame = picture_frame(np.full((50, 80, 3), GRASS, np.uint8), [], SETTINGS, ground)
        self.assertEqual(ground.calls, [])
        self.assertEqual(frame['players'], [])
        self.assertFalse(frame['ground_map'])

    def test_depth_map_gives_box_medians_to_the_fit(self):
        image, boxes = scene(ball=False)
        depth = np.tile(np.arange(1200, dtype=float)[None], (600, 1))
        ground = Ground()
        frame = picture_frame(image, boxes, SETTINGS, ground, depth)
        np.testing.assert_allclose(ground.calls[0][2][:2], [79.5, 189.5])
        self.assertEqual(frame['ground_mode'], 'row')
        picture_frame(image, boxes, SETTINGS, ground)
        self.assertIsNone(ground.calls[1][2])

    def test_point_the_map_cannot_place_is_none(self):
        class Far(Ground):
            def to_ground(self, fit, point):
                return (math.inf, 0.0) if point[1] < 260 else super().to_ground(fit, point)
        image, boxes = scene(ball=False)
        frame = picture_frame(image, boxes, SETTINGS, Far())
        self.assertIsNone(frame['players'][4]['position'])
        self.assertIsNotNone(frame['players'][0]['position'])


def frame_of(players, ball=None):
    return dict(frame=0, ball=ball, ball_box=None if ball is None else (0, 0, 1, 1), ground_map=True,
                split=dict(split=True, warning=False, share=0.5), notes=[],
                players=[dict(id=i, team=t, role=r, position=p, box=(10 * i, 10, 10 * i + 8, 30))
                         for i, (t, r, p) in enumerate(players, 1)])


class TextTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame_of([('left', 'player', (0.0, 0.0)), ('left', 'player', (10.0, 0.0)),
                               ('right', 'player', (3.0, 4.0)), ('right', 'player', (0.0, 20.0)),
                               (None, 'referee', (1.0, 1.0)), (None, 'player', (2.0, 2.0)),
                               ('left', 'player', None)], ball=(0.5, 0.5))

    def test_nearest_opponent_skips_referees_and_unplaced(self):
        self.assertEqual(nearest_opponent(self.frame, self.frame['players'][0]), (3, 5.0))
        self.assertIsNone(nearest_opponent(self.frame, self.frame['players'][5]))
        self.assertIsNone(nearest_opponent(self.frame, self.frame['players'][6]))

    def test_basic_texts(self):
        result = basic_texts(self.frame, 1.5)
        texts = result['texts']
        self.assertEqual(texts[1], 'team left, has the ball, nearest opponent P3 at 5.0 m')
        self.assertEqual(texts[3], 'team right, nearest opponent P1 at 5.0 m')
        self.assertEqual(texts[5], 'referee')
        self.assertEqual(texts[6], 'team unknown')
        self.assertEqual(texts[7], 'team left, not on the map')
        self.assertEqual(result['links'], [(1, 3, 'nearest'), (2, 3, 'nearest'), (4, 1, 'nearest')])
        self.assertNotIn('has the ball', basic_texts(dict(self.frame, ball=None), 1.5)['texts'][1])

    def test_coverage_row(self):
        row = coverage_row(self.frame, 1.5, 6)
        self.assertEqual(row, dict(people=7, enough_people=1, ground_map=1, teams=1, teams_uneven=0, ball=1,
                                   ball_on_map=1, holder=1, holder_id=1))
        row = coverage_row(dict(self.frame, ball=None, ball_box=None, ground_map=False,
                                split=dict(split=True, warning=True, share=0.1)), 1.5, 8)
        self.assertEqual((row['enough_people'], row['ground_map'], row['teams'], row['teams_uneven'], row['ball'],
                          row['holder'], row['holder_id']), (0, 0, 0, 1, 0, 0, ''))

    def test_table_rows(self):
        rows = table_rows(self.frame, {1: 'a'})
        self.assertEqual(rows[0], dict(tag='P1', team='left', role='player', text='a'))
        self.assertEqual(rows[4], dict(tag='P5', team='', role='referee', text=''))


class DrawingTests(unittest.TestCase):
    def setUp(self):
        self.style = CONFIG['drawing']
        image, boxes = scene()
        self.image = image
        self.frame = picture_frame(image, boxes, SETTINGS, Ground())
        self.result = basic_texts(self.frame, 1.5)

    def test_picture_is_enlarged_with_team_colours_and_legend(self):
        drawn = draw_picture(self.image, self.frame, self.result['links'], self.style, ROOT)
        factor = 2
        self.assertEqual(drawn.shape[1], 1200 * factor)
        self.assertGreater(drawn.shape[0], 600 * factor)
        colours = self.style['colours']
        left = drawn[200 * factor + 50, 60 * factor]
        right = drawn[230 * factor + 50, 700 * factor]
        self.assertEqual(tuple(left), tuple(colours['left']))
        self.assertEqual(tuple(right), tuple(colours['right']))
        self.assertTrue((drawn[600 * factor:] == colours['background']).all(2).any())

    def test_map_and_table(self):
        drawn = draw_map(self.frame, self.result['links'], self.style, ROOT)
        self.assertEqual(drawn.shape, (self.style['map']['height'], self.style['map']['width'], 3))
        for key in ('left', 'right', 'ball'):
            self.assertTrue((drawn == self.style['colours'][key]).all(2).any(), key)
        empty = draw_map(dict(self.frame, ball=None, players=[]), [], self.style, ROOT)
        self.assertFalse((empty == self.style['colours']['left']).all(2).any())
        table = draw_table(self.frame, self.result['texts'], self.style, ROOT)
        self.assertEqual(table.shape[1], self.style['table']['width'])
        self.assertGreater(table.shape[0], 9 * 20)

    def test_view_is_set_by_players_and_ball(self):
        frame = frame_of([('left', 'player', (0.0, 0.0)), ('right', 'player', (5.0, 5.0)),
                          (None, 'referee', (2.0, 3.0)), (None, 'referee', (400.0, 900.0))], ball=(1.0, 1.0))
        points, every = map_points(frame)
        self.assertEqual(sorted(points), [1, 2, 3, 4])
        self.assertEqual(every, [(0.0, 0.0), (5.0, 5.0), (1.0, 1.0)])
        self.assertEqual(map_points(frame_of([(None, 'referee', (2.0, 3.0))]))[1], [(2.0, 3.0)])
        drawn = draw_map(frame, [(1, 4, 'nearest')], self.style, ROOT)
        self.assertEqual(int((drawn == self.style['colours']['referee']).all(2).sum() > 0), 1)

    def test_helpers(self):
        self.assertEqual([bar_length(s) for s in (2, 8, 30, 100, 1000)], [1, 2, 5, 20, 50])
        self.assertEqual(ink((0, 230, 255)), (0, 0, 0))
        self.assertEqual(ink((255, 80, 0)), (255, 255, 255))
        font = ROOT / self.style['font']
        lines = wrap('one two three four five six', 20, 80, font)
        self.assertGreater(len(lines), 1)
        self.assertEqual(' '.join(lines), 'one two three four five six')
        self.assertEqual(wrap('', 20, 80, font), [''])


class SlideTests(unittest.TestCase):
    def setUp(self):
        self.style = CONFIG['drawing']
        self.image, boxes = scene()
        self.frame = picture_frame(self.image, boxes, SETTINGS, Ground())
        self.links = [(1, 2, 'pass'), (6, 1, 'press'), (7, 3, 'mark')]
        self.kinds = {1: 'carry_or_pass', 2: 'show', 3: 'free', 4: 'free', 5: 'none', 6: 'press', 7: 'mark',
                      8: 'keep_shape', 9: 'keep_shape'}
        self.texts = {i: f'text of P{i}' for i in range(1, 10)}

    def has(self, drawn, bgr):
        return bool((drawn == bgr).all(2).any())

    def test_holder_from_kinds_then_links(self):
        self.assertEqual(ball_holder(self.links, self.kinds), 1)
        self.assertEqual(ball_holder([(4, 2, 'mark'), (6, 3, 'press')]), 3)
        self.assertEqual(ball_holder([(2, 5, 'pass')], {1: 'show'}), 2)
        self.assertIsNone(ball_holder([(1, 2, 'nearest')]))

    def test_link_kinds_follow_the_legend_order(self):
        self.assertEqual(link_kinds([(1, 2, 'mark'), (3, 4, 'other'), (5, 6, 'pass'), (1, 3, 'mark')], self.style),
                         ['pass', 'mark', 'other'])

    def test_link_styles_differ(self):
        colours = self.style['links']
        self.assertEqual(len({tuple(colours[k]) for k in ('pass', 'press', 'mark')}), 3)
        for kind in ('pass', 'press', 'mark'):
            for team in ('left', 'right', 'ball'):
                self.assertGreater(sum(abs(a - b) for a, b in zip(colours[kind], self.style['colours'][team])), 150)
        canvas = np.full((60, 400, 3), GRASS, np.uint8)
        connect(canvas, (10, 30), (390, 30), 'mark', self.style, 6)
        row = (canvas[30] == colours['mark']).all(1)
        self.assertTrue(row.any() and not row[20:380].all())
        solid = np.full((60, 400, 3), GRASS, np.uint8)
        connect(solid, (10, 30), (390, 30), 'press', self.style, 6)
        self.assertTrue((solid[30, 20:300] == colours['press']).all())
        self.assertGreater((solid != GRASS).any(2).sum(), (canvas != GRASS).any(2).sum())
        self.assertEqual(dashes((0, 0), (0, 0), 5), [])
        self.assertEqual(dashes((0, 0), (16, 0), 5), [((0, 0), (5, 0)), ((8, 0), (13, 0))])

    def test_tags_do_not_overlap(self):
        anchors = [(100, 100, 120, 150), (118, 100, 138, 150), (136, 102, 156, 152), (300, 0, 320, 40)]
        found = place_tags(anchors, [(40, 20)] * 4, (0, 0, 400, 300), first=2)
        rects = [r for r, _ in found]
        for i, a in enumerate(rects):
            self.assertTrue(0 <= a[0] and 0 <= a[1] and a[2] <= 400 and a[3] <= 300)
            for b in rects[i + 1:]:
                self.assertEqual(overlap(a, b), 0)
        self.assertEqual(found[3][0][1], 42)
        self.assertEqual(found[2][1], 0)

    def test_groups_put_the_holder_and_its_team_first(self):
        titles = [(t, [p['id'] for p in ps]) for t, ps in table_groups(self.frame, 7)]
        self.assertEqual(titles, [('team right, with the ball', [7, 6, 8, 9]), ('team left, without the ball',
                                                                                [1, 2, 3, 4]), ('referees', [5])])
        self.assertEqual([t for t, _ in table_groups(self.frame)], ['team left', 'team right', 'referees'])

    def test_holder_is_marked_on_picture_and_map(self):
        ball = self.style['colours']['ball']
        plain = draw_picture(self.image, self.frame, [], self.style, ROOT)
        marked = draw_picture(self.image, self.frame, self.links, self.style, ROOT, holder=1)
        self.assertGreater((marked[:1200] == ball).all(2).sum(), (plain[:1200] == ball).all(2).sum())
        for kind in ('pass', 'press', 'mark'):
            self.assertTrue(self.has(marked, self.style['links'][kind]), kind)
        self.assertGreater(marked.shape[0], plain.shape[0])
        drawn = draw_map(self.frame, self.links, self.style, ROOT, holder=1)
        self.assertTrue(self.has(drawn, ball))

    def test_slide_is_16_9_with_chips_only_with_kinds(self):
        slide = self.style['slide']
        drawn = draw_slide(self.image, self.frame, self.texts, self.links, self.style, self.kinds, 'title', 'credit',
                           ROOT)
        self.assertEqual(drawn.shape, (slide['height'], slide['width'], 3))
        self.assertEqual(slide['width'] * 9, slide['height'] * 16)
        self.assertGreaterEqual(slide['width'], 1920)
        chip = self.style['chips']['mark']
        self.assertTrue(self.has(drawn, chip))
        bare = draw_slide(self.image, self.frame, self.texts, [], self.style, root=ROOT)
        self.assertFalse(self.has(bare, chip))

    def test_table_counts_rows_that_do_not_fit(self):
        many = dict(self.frame, players=self.frame['players'] * 6)
        table = draw_table(many, self.texts, self.style, ROOT, self.kinds, 1, (600, 300))
        self.assertEqual(table.shape, (300, 600, 3))
        full = draw_table(self.frame, self.texts, self.style, ROOT, self.kinds, 1)
        self.assertEqual(full.shape[1], self.style['table']['width'])


def without_space(style):
    """The drawing style as it was before the space setting."""
    return {k: v for k, v in style.items() if not k.startswith('space')}


class SpaceTests(unittest.TestCase):
    def setUp(self):
        self.style = CONFIG['drawing']
        self.image, boxes = scene()
        self.frame = picture_frame(self.image, boxes, SETTINGS, Ground())
        self.links = [(1, 2, 'pass'), (6, 1, 'press'), (7, 3, 'mark')]
        self.texts = {i: f'text of P{i}' for i in range(1, 10)}

    def has(self, drawn, bgr):
        return bool((drawn == bgr).all(2).any())

    def area(self, drawn, bgr):
        """Pixels in exactly this colour; edges of text and dots make a few of any grey."""
        return int((drawn == bgr).all(2).sum())

    def test_setting_is_on_with_its_config(self):
        self.assertTrue(self.style['space'])
        self.assertTrue((ROOT / self.style['space_config']).is_file())
        self.assertLess(self.style['space_share'], 0.5)

    def test_off_draws_as_before(self):
        off = dict(self.style, space=False)
        before = without_space(self.style)
        self.assertTrue(np.array_equal(draw_map(self.frame, self.links, off, ROOT, 1),
                                       draw_map(self.frame, self.links, before, ROOT, 1)))
        self.assertTrue(np.array_equal(draw_slide(self.image, self.frame, self.texts, self.links, off, None, 't', 'c',
                                                  ROOT),
                                       draw_slide(self.image, self.frame, self.texts, self.links, before, None, 't',
                                                  'c', ROOT)))
        self.assertIsNone(space_of(self.frame, off, ROOT, False))

    def test_on_changes_only_the_map_of_the_slide(self):
        slide = self.style['slide']
        on = draw_slide(self.image, self.frame, self.texts, self.links, self.style, None, 't', 'c', ROOT)
        off = draw_slide(self.image, self.frame, self.texts, self.links, dict(self.style, space=False), None, 't',
                         'c', ROOT)
        top = slide['margin'] + int(1.5 * slide['title_size'])
        bottom = slide['height'] - slide['margin'] - int(1.5 * slide['credit_size'])
        picture = fit(draw_picture(self.image, self.frame, self.links, self.style, ROOT, 1),
                      int(slide['width'] * slide['left']) - slide['margin'], bottom - top)
        x0, high = 2 * slide['margin'] + picture.shape[1], int((bottom - top) * slide['map_share'])
        ys, xs = np.nonzero((on != off).any(2))
        self.assertGreater(len(ys), 0)
        self.assertTrue(ys.min() >= top and ys.max() < top + high and xs.min() >= x0)
        for key, tone in space_tones(self.style).items():
            self.assertGreater(self.area(on, tone), 20 * self.area(off, tone) + 1000, key)

    def test_map_tones_dots_stay_and_distance_only(self):
        found = space_of(self.frame, self.style, ROOT, False)
        self.assertEqual(found['teams'], ('left', 'right'))
        self.assertFalse(found['moving'])
        self.assertAlmostEqual(sum(found['shares'].values()) + found['contested'], 1.0)
        drawn = draw_map(self.frame, self.links, self.style, ROOT, 1)
        for key in ('left', 'right', 'ball'):
            self.assertTrue(self.has(drawn, self.style['colours'][key]), key)
        self.assertGreater(self.area(drawn, space_tones(self.style)['left']), 10000)

    def test_numbers_line(self):
        found = dict(teams=('left', 'right'), shares=dict(left=0.54, right=0.38), contested=0.08, moving=False)
        self.assertEqual(space_words(found), [(None, 'space, first there:'), ('left', 'left 54%'),
                                              ('right', 'right 38%'), ('contested', 'contested 8%'),
                                              (None, '(by distance only; visible players only)')])
        self.assertIn('with movement', space_words(dict(found, moving=True))[-1][1])
        self.assertEqual(space_words(None), [(None, 'space: not shown, fewer than two teams on the map')])

    def test_fewer_than_two_teams_no_background(self):
        one = dict(self.frame, players=[dict(p, team='left' if p['team'] else None) for p in self.frame['players']])
        self.assertIsNone(space_of(one, self.style, ROOT, False))
        drawn = draw_map(one, [], self.style, ROOT)
        self.assertTrue(all(self.area(drawn, tone) < 200 for tone in space_tones(self.style).values()))
        self.assertFalse(np.array_equal(drawn, draw_map(one, [], dict(self.style, space=False), ROOT)))

    def test_layer_far_side_up(self):
        canvas = np.zeros((100, 100, 3), np.uint8)
        found = dict(x=np.array([0.5, 1.5]), y=np.array([0.5, 1.5]), cell=1.0, teams=('left', 'right'),
                     owner=np.array([[0, 0], [1, -1]], np.int8))
        space_layer(canvas, found, lambda p: (int(40 * p[0] + 10), int(90 - 40 * p[1])), (0, 0, 100, 100),
                    self.style)
        tones = space_tones(self.style)
        self.assertEqual(tuple(canvas[80, 20]), tones['left'])
        self.assertEqual(tuple(canvas[20, 20]), tones['right'])
        self.assertEqual(tuple(canvas[20, 80]), tones['contested'])
        self.assertEqual(tuple(canvas[95, 50]), (0, 0, 0))


class ConfigTests(unittest.TestCase):
    def test_referenced_configs_exist(self):
        for key in ('tracking_config', 'scoring_config', 'teams_config', 'teams_stills_config', 'analytics_config'):
            self.assertTrue((ROOT / CONFIG[key]).is_file(), key)
        datasets = yaml.safe_load((ROOT / CONFIG['coverage']['dataset_config']).read_text(encoding='utf-8'))
        self.assertTrue(set(CONFIG['coverage']['datasets']) <= set(datasets['datasets']))
        self.assertEqual(set(CONFIG['roles'].values()) - {'player', 'goalkeeper', 'referee'}, set())


if __name__ == '__main__':
    unittest.main()
