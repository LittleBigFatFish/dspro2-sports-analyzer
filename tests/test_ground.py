from pathlib import Path
import math
import unittest

import numpy as np
import yaml

from scripts.evaluate_ground import check_mode, served, tune_variants
from sports_analyzer.ground import (axis_base, depth_heights, feet, fit_frame, nearest_opponents, oracle_factor,
                                    pair_distances, pair_measures, place, row_line, settings_from, to_ground, variant,
                                    view_axes)
from tests.test_depth_speed import camera

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/ground.yaml').read_text(encoding='utf-8'))
SHAPE = (1080, 1920)
PITCH = np.array([(x, y) for x in (-15.0, -6.0, 3.0, 12.0) for y in (-4.0, 4.0, 12.0)])


def settings(**changes):
    return dict(CONFIG['map'], **dict(variant('row_focal', 2000.0 / SHAPE[1], 0.7), **changes))


def project(points, cam):
    k, rotation, translation = cam
    image = (np.asarray(points, float) @ rotation.T + translation) @ k.T
    return image[:, :2] / image[:, 2:]


def person_boxes(pitch, cam=None, tall=1.8):
    """xyxy boxes of upright people of height `tall` standing on pitch points."""
    cam = cam or camera()
    pitch = np.asarray(pitch, float)
    foot = project(np.column_stack([pitch, np.zeros(len(pitch))]), cam)
    head = project(np.column_stack([pitch, np.full(len(pitch), tall)]), cam)
    h = foot[:, 1] - head[:, 1]
    return np.column_stack([foot[:, 0] - 0.15 * h, head[:, 1], foot[:, 0] + 0.15 * h, foot[:, 1]])


class FitTests(unittest.TestCase):
    def test_boxes_are_inside_the_image(self):
        boxes = person_boxes(PITCH)
        self.assertTrue((boxes[:, :2] > 0).all() and (boxes[:, 2] < SHAPE[1]).all() and (boxes[:, 3] < SHAPE[0]).all())

    def test_map_distances_follow_the_pitch_with_the_true_focal_length(self):
        fit = fit_frame(person_boxes(PITCH), SHAPE, settings())
        self.assertEqual(fit['mode'], 'row')
        rel = np.abs(pair_distances(place(fit)) - pair_distances(PITCH)) / pair_distances(PITCH)
        self.assertLess(np.median(rel), 0.08)

    def test_to_ground_matches_place_on_the_feet_points(self):
        boxes = person_boxes(PITCH)
        fit = fit_frame(boxes, SHAPE, settings())
        mapped = np.array([to_ground(fit, p) for p in feet(boxes)])
        np.testing.assert_allclose(mapped, place(fit))

    def test_depth_axis_scales_with_the_factor_only(self):
        boxes = person_boxes(PITCH)
        one, two = (place(fit_frame(boxes, SHAPE, settings(factor=f))) for f in (1.0, 2.0))
        np.testing.assert_allclose(two[:, 0], one[:, 0])
        np.testing.assert_allclose(two[:, 1], 2 * one[:, 1])

    def test_few_boxes(self):
        boxes = person_boxes(PITCH[:5])
        self.assertIsNone(row_line(boxes, SHAPE))
        self.assertIsNone(fit_frame(boxes, SHAPE, settings()))
        self.assertIsNone(fit_frame(np.empty((0, 4)), SHAPE, settings()))
        own = fit_frame(boxes, SHAPE, settings(few='own', few_axis='distance', few_factor=40.0))
        self.assertEqual(own['mode'], 'few_own')
        self.assertAlmostEqual(np.median(place(own)[:, 1]), 40.0)
        self.assertEqual(to_ground(own, (960, 0))[1], to_ground(own, (960, 1000))[1])
        with self.assertRaises(ValueError):
            fit_frame(boxes, SHAPE, settings(few='own', few_axis='angle'))

    def test_few_depth_uses_the_model_ratios(self):
        boxes = person_boxes(PITCH[:4])
        h = boxes[:, 3] - boxes[:, 1]
        fit = fit_frame(boxes, SHAPE, settings(few='depth', few_axis='distance', few_factor=1.0, alpha=1.0),
                        depths=100.0 / h)
        np.testing.assert_allclose(fit['heights'], h)

    def test_depth_ratios_fall_back_to_the_row_fit_without_depth(self):
        boxes = person_boxes(PITCH)
        row = fit_frame(boxes, SHAPE, settings())
        depth = fit_frame(boxes, SHAPE, settings(ratios='depth'), depths=np.full(len(boxes), np.nan))
        np.testing.assert_allclose(place(depth), place(row))

    def test_upward_slope_is_not_a_row_fit(self):
        boxes = person_boxes(PITCH)
        boxes[:, 1] = boxes[:, 3] - (2000 - boxes[:, 3]) / 10
        self.assertIsNone(row_line(boxes, SHAPE))


class PartTests(unittest.TestCase):
    def test_axis_base(self):
        h, fitted = np.array([50.0, 100.0, 150.0]), (0.2, -40.0)
        self.assertEqual(axis_base('distance', h, None, SHAPE), 100.0)
        self.assertEqual(axis_base('focal', h, None, SHAPE), 1.8 * 1920)
        self.assertAlmostEqual(axis_base('angle', h, fitted, SHAPE), 1.8 * 100 / 0.2)
        self.assertAlmostEqual(axis_base('tilt', h, fitted, SHAPE), 1.8 * (540 - 200))
        self.assertTrue(math.isnan(axis_base('tilt', h, None, SHAPE)))
        with self.assertRaises(ValueError):
            axis_base('zoom', h, fitted, SHAPE)

    def test_depth_heights_fitted_and_fixed(self):
        boxes = np.array([[0, 100 - h, 10, 100] for h in (20.0, 40.0, 60.0, 80.0, 100.0, 120.0)])
        h = boxes[:, 3] - boxes[:, 1]
        use = np.ones(6, bool)
        np.testing.assert_allclose(depth_heights(boxes, 5.0 / h ** 2, use), h)
        np.testing.assert_allclose(depth_heights(boxes, 5.0 / h ** 2, use, alpha=0.5), h)
        self.assertTrue(np.isnan(depth_heights(boxes, 1.0 / h, use[:3].tolist() + [False] * 3)).all())

    def test_view_axes_and_oracle(self):
        pitch = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
        side, away = view_axes(pitch, 3 + 0.2 * pitch[:, 1])
        np.testing.assert_allclose(away, [0, 1], atol=1e-9)
        self.assertAlmostEqual(abs(side[0]), 1.0)
        self.assertIsNone(view_axes(pitch, np.ones(4)))
        self.assertAlmostEqual(oracle_factor([1.0, 2.0, 4.0], [7.0, 10.0, 16.0]), 3.0)
        self.assertTrue(math.isnan(oracle_factor([1.0], [2.0])))

    def test_nearest_opponents(self):
        positions = [(0, 0), (1, 0), (5, 0), (0, 3), (0.5, 0)]
        index, distance = nearest_opponents(positions, ['left', 'left', 'right', 'right', None])
        np.testing.assert_array_equal(index, [3, 3, 1, 0, -1])
        np.testing.assert_allclose(distance[:4], [3, math.sqrt(10), 4, 3])
        self.assertTrue(math.isnan(distance[4]))

    def test_pair_measures(self):
        found = pair_measures([11.0, 8.0, 5.0, 1.0], [10.0, 10.0, 0.0, 2.0])
        self.assertEqual(found['n'], 3)
        self.assertAlmostEqual(found['abs'], 1.0)
        self.assertAlmostEqual(found['rel'], 0.2)
        self.assertAlmostEqual(found['within'], 2 / 3)
        self.assertEqual(pair_measures([], [])['n'], 0)


class ConfigTests(unittest.TestCase):
    def test_variant_names(self):
        self.assertEqual(variant('depth_tilt', 3.0)['ratios'], 'depth')
        few = variant('few_own_focal', 2.0)
        self.assertEqual((few['few'], few['few_axis'], few['few_factor']), ('own', 'focal', 2.0))
        names = [n for n, _, _ in tune_variants([0.5, 1.0])]
        self.assertIn('few_depth0.5_distance', names)
        self.assertEqual(len(names), len(set(names)))

    def test_settings_from_the_chosen_block(self):
        out = settings_from(CONFIG)
        chosen = CONFIG['chosen']
        self.assertEqual(out['factor'], chosen['factors'][chosen['main']])
        with self.assertRaises(ValueError):
            settings_from(dict(CONFIG, chosen=dict(main=None, factors=None)))

    def test_modes(self):
        with self.assertRaises(ValueError):
            check_mode(CONFIG, ['gsr_valid'], True)
        self.assertIsNone(check_mode(CONFIG, ['gsr_train'], True))
        with self.assertRaises(ValueError):
            check_mode(dict(CONFIG, chosen=dict(CONFIG['chosen'], alpha=None)), ['gsr_valid'], False)

    def test_served_picks_the_variant_by_row_fit(self):
        chosen = dict(main='row_distance', few='few_own_distance', factors=dict(row_distance=2.0, few_own_distance=3.0))
        row = dict(info=dict(row_fit=1), variants=dict(row_distance=np.ones((2, 2))))
        few = dict(info=dict(row_fit=0), variants=dict(few_own_distance=np.zeros((2, 2))))
        both = served([row, few, dict(info=dict(row_fit=0), variants={})], chosen)
        self.assertEqual([f['variants']['factor'] for f in both], [2.0, 3.0])


if __name__ == '__main__':
    unittest.main()
