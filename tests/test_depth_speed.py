from pathlib import Path
import math
import unittest

import numpy as np
import yaml

from scripts.evaluate_depth_speed import check_flow, check_mode, targets, verdict
from scripts.evaluate_flow import window_speeds
from sports_analyzer.depth_speed import (alpha, batches, box_depths, change, clip_rows, flow_speed, frame_grid,
                                         frame_measures, log_heights, person_ids, radial_speed, region_median,
                                         row_heights, sample, speed_measures, status, touches_border, truth_depth,
                                         yolo_rows)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'configs/depth_speed.yaml').read_text(encoding='utf-8'))
SHAPE = (1080, 1920)


def camera(focal=2000.0, height=15.0, tilt=0.35):
    """Pinhole camera behind the touchline looking at the pitch: matrix K, rotation and translation."""
    k = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1]])
    c, s = math.cos(tilt), math.sin(tilt)
    rotation = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]])
    return k, rotation, -rotation @ np.array([0, -45.0, height])


def project(points, cam):
    """Image points and camera depths of pitch points (X, Y, 0)."""
    k, rotation, translation = cam
    world = np.column_stack([points, np.zeros(len(points))])
    local = world @ rotation.T + translation
    image = local @ k.T
    return image[:, :2] / image[:, 2:], local[:, 2]


def boxes_from(bottoms, heights, x=500.0, width=30.0):
    bottoms, heights = np.asarray(bottoms, float), np.asarray(heights, float)
    return np.column_stack([np.full(len(bottoms), x), bottoms - heights, np.full(len(bottoms), x + width), bottoms])


class RegionTests(unittest.TestCase):
    def test_median_skips_nan_and_non_positive(self):
        depth = np.full((10, 10), 9.0)
        depth[4:6, 2:8], depth[6:8, 2:8] = 0.0, 2.0
        depth[4, 2], depth[6, 3] = -1.0, np.nan
        self.assertEqual(region_median(depth, (0, 0, 10, 10), (0.2, 0.8, 0.4, 0.8)), 2.0)

    def test_empty_or_invalid_region_is_nan(self):
        depth = np.full((10, 10), np.nan)
        depth[0, 0] = 3.0
        self.assertTrue(math.isnan(region_median(depth, (2, 2, 8, 8), (0.0, 1.0, 0.0, 1.0))))
        self.assertTrue(math.isnan(region_median(np.ones((10, 10)), (4, 4, 5, 5), (0.5, 0.5, 0.5, 0.5))))
        self.assertTrue(math.isnan(region_median(np.ones((10, 10)), (20, 20, 30, 30), (0.0, 1.0, 0.0, 1.0))))

    def test_box_depths_in_region_order(self):
        depth = np.tile(np.arange(10, dtype=float)[:, None] + 1, (1, 10))
        values = box_depths(depth, [(0, 0, 10, 10)], [(0, 1, 0.5, 0.9), (0, 1, 0.0, 0.2)])
        np.testing.assert_allclose(values, [[7.5, 1.5]])
        self.assertEqual(box_depths(depth, np.empty((0, 4)), [(0, 1, 0, 1)]).shape, (0, 1))


class GridTests(unittest.TestCase):
    def test_frame_grid(self):
        self.assertEqual(frame_grid(1, 26, 5), [1, 6, 11, 16, 21, 26])
        self.assertEqual(frame_grid(1, 750, 5)[-1], 746)
        self.assertEqual(len(frame_grid(1, 750, 5)), 150)

    def test_sample_is_sorted_seeded_and_complete_when_small(self):
        items = [f'c{i:02d}' for i in range(50)]
        self.assertEqual(sample(items, 10, 0), sample(list(reversed(items)), 10, 0))
        self.assertEqual(sample(items, 10, 0), sorted(sample(items, 10, 0)))
        self.assertEqual(len(set(sample(items, 10, 0))), 10)
        self.assertEqual(sample(items[:5], 10, 0), items[:5])
        self.assertEqual(sample(items[:5], None, 0), items[:5])

    def test_batches(self):
        self.assertEqual(list(batches(range(5), 2)), [[0, 1], [2, 3], [4]])

    def test_label_boxes(self):
        self.assertEqual(person_ids({0: 'Player', 1: 'Ball', 2: 'Referee'}), [0, 2])
        self.assertEqual(person_ids(['ball', 'player', 'goalkeeper']), [1, 2])
        rows = yolo_rows(['1 0.5 0.5 0.1 0.2', '0 0.5 0.5 0.1 0.1', '1 0.99 0.5 0.1 0.2'], 200, 100, [1])
        np.testing.assert_allclose(rows, [[0, 1, 90, 40, 110, 60], [1, 1, 188, 40, 200, 60]])
        np.testing.assert_allclose(clip_rows([[3, 1, -5, 10, 20, 30], [4, 1, 300, 10, 320, 30]], (100, 200)),
                                   [[3, 1, 0, 10, 20, 30]])


class TruthTests(unittest.TestCase):
    def test_pinhole_depth_up_to_one_factor(self):
        rng = np.random.default_rng(0)
        pitch = np.column_stack([rng.uniform(-30, 30, 15), rng.uniform(-30, 20, 15)])
        image, depth = project(pitch, camera())
        found, reason, residual = truth_depth(pitch, image)
        self.assertEqual(reason, 'ok')
        self.assertLess(residual, 1e-3)
        ratio = found / depth
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-5)

    def test_too_few_points_and_large_residual(self):
        pitch = np.column_stack([np.arange(5.0), np.arange(5.0) ** 2])
        image, _ = project(pitch, camera())
        self.assertEqual(truth_depth(pitch, image)[:2], (None, 'few_points'))
        rng = np.random.default_rng(1)
        pitch = np.column_stack([rng.uniform(-30, 30, 12), rng.uniform(-30, 20, 12)])
        image, _ = project(pitch, camera())
        noisy = image + rng.normal(0, 20, image.shape)
        self.assertEqual(truth_depth(pitch, noisy, threshold=1.0)[1], 'residual')


class FitTests(unittest.TestCase):
    def test_row_fit_recovers_the_line(self):
        bottoms = np.linspace(300, 1000, 10)
        boxes = boxes_from(bottoms, 0.2 * bottoms + 10)
        np.testing.assert_allclose(row_heights(boxes, np.ones(10, bool)), 0.2 * bottoms + 10)

    def test_leave_one_out_ignores_the_box_itself(self):
        bottoms = np.linspace(300, 1000, 10)
        clean = 0.2 * bottoms + 10
        wrong = clean.copy()
        wrong[4] = 400.0
        predicted = row_heights(boxes_from(bottoms, wrong), np.ones(10, bool))
        self.assertAlmostEqual(predicted[4], clean[4])
        np.testing.assert_allclose(predicted, clean, rtol=1e-9)

    def test_depth_fit_recovers_alpha(self):
        depth = np.linspace(10, 60, 9)
        heights = 3000 * depth ** -0.8
        boxes = boxes_from(np.linspace(300, 1000, 9), heights)
        self.assertAlmostEqual(alpha(boxes, depth, np.ones(9, bool)), 0.8)
        np.testing.assert_allclose(log_heights(boxes, depth, np.ones(9, bool)), heights, rtol=1e-9)

    def test_too_few_fitted_boxes_give_nan(self):
        boxes = boxes_from(np.linspace(300, 1000, 6), np.linspace(70, 210, 6))
        fitted = np.array([True] * 5 + [False])
        self.assertTrue(np.isnan(row_heights(boxes, fitted)).all())
        self.assertTrue(math.isnan(alpha(boxes, np.arange(1.0, 7.0), fitted)))

    def test_border_boxes_are_predicted_but_not_fitted(self):
        bottoms = np.linspace(300, 1000, 8)
        heights = 0.2 * bottoms + 10
        boxes = boxes_from(bottoms, heights)
        boxes[0, 0], heights[0], boxes[0, 1] = 1.0, 30.0, bottoms[0] - 30.0
        np.testing.assert_array_equal(touches_border(boxes, SHAPE), [True] + [False] * 7)
        depths = np.column_stack([1000 / (0.2 * bottoms + 10)])
        measures, row, fits = frame_measures(boxes, depths, SHAPE)
        self.assertEqual(measures[0]['fitted'], 7)
        self.assertAlmostEqual(row[0], 0.2 * bottoms[0] + 10)
        np.testing.assert_allclose(row[1:], heights[1:])
        self.assertAlmostEqual(measures[0]['spread_row'], 0.0)
        self.assertAlmostEqual(measures[0]['spread_depth'], 0.0)
        self.assertAlmostEqual(measures[0]['order_row'], 1.0)
        self.assertTrue(math.isnan(measures[0]['order_true']))
        self.assertEqual(len(fits), 1)

    def test_frame_without_boxes(self):
        measures, row, fits = frame_measures(np.empty((0, 4)), np.empty((0, 2)), SHAPE, np.empty(0))
        self.assertEqual((len(measures), len(row), len(fits[1])), (2, 0, 0))
        self.assertEqual(measures[0]['boxes'], 0)
        self.assertTrue(math.isnan(measures[0]['spread_depth']))

    def test_order_against_truth(self):
        bottoms = np.linspace(300, 1000, 8)
        boxes = boxes_from(bottoms, 0.2 * bottoms + 10)
        true = 2000 / bottoms
        depths = np.column_stack([true * 3, true[::-1]])
        measures, _, _ = frame_measures(boxes, depths, SHAPE, true)
        self.assertAlmostEqual(measures[0]['order_true'], 1.0)
        self.assertAlmostEqual(measures[1]['order_true'], -1.0)
        self.assertAlmostEqual(measures[0]['true_row'], 1.0)


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.start = {t: math.log(10.0 + t) for t in range(1, 8)}
        self.end = dict(self.start)
        self.end[1] += 0.1

    def test_relative_and_raw(self):
        raw, relative = change(self.start, self.end, 'raw'), change(self.start, self.end, 'relative')
        self.assertAlmostEqual(raw[1], 0.1)
        self.assertAlmostEqual(relative[1], 0.1)
        self.assertAlmostEqual(relative[2], 0.0)

    def test_common_factor_changes_nothing_relative(self):
        scaled = {t: v + math.log(1.7) for t, v in self.end.items()}
        before, after = change(self.start, self.end, 'relative'), change(self.start, scaled, 'relative')
        for track in before:
            self.assertAlmostEqual(before[track], after[track])
        self.assertAlmostEqual(change(self.start, scaled, 'raw')[2], math.log(1.7))

    def test_missing_ends_and_too_few_others(self):
        end = {**self.end, 2: math.nan}
        del end[3]
        found = change(self.start, end, 'relative')
        self.assertEqual(sorted(found), [1, 4, 5, 6, 7])
        self.assertTrue(math.isnan(found[1]))
        self.assertEqual(sorted(change(self.start, end, 'raw')), [1, 4, 5, 6, 7])


class SpeedTests(unittest.TestCase):
    def test_v0_equals_the_flow_speed(self):
        rows = np.zeros((25, 12))
        rows[:, 9] = np.linspace(100, 124, 25)
        settings = dict(player_height_m=1.8, vertical_gain=3.0)
        found = window_speeds(rows, (100, 200, 130, 300), (140, 210, 170, 312), np.eye(3)[:2], 1.0, settings)
        value = flow_speed([found['rx']], [found['ry']], [found['height']], 1.0, 1.8, 3.0)[0]
        self.assertAlmostEqual(value, found['comp'])
        self.assertAlmostEqual(value, 1.8 * math.hypot(40, 36) / found['height'])

    def test_v3_with_known_radial_movement(self):
        focal, depth, step = 2000.0, 40.0, 0.4
        height = focal * 1.8 / depth
        start = {t: math.log(30.0 + 3 * t) for t in range(2, 9)}
        start[1] = math.log(depth)
        end = {**start, 1: math.log(depth + step)}
        moved = change(start, end, 'relative')[1]
        self.assertAlmostEqual(radial_speed([0.0], [moved], focal, [height], 1.0, 1.8)[0], step, delta=0.003)
        self.assertAlmostEqual(radial_speed([30.0], [0.0], focal, [height], 1.0, 1.8)[0], 1.8 * 30 / height)

    def test_join_refuses_a_comp_mismatch(self):
        samples = [dict(dataset='gsr_train', clip='SNGS-060', track=1, start=1, estimated=1, comp=0.5),
                   dict(dataset='gsr_train', clip='SNGS-060', track=2, start=1, estimated=0, comp=math.nan)]
        check_flow(samples, [0.50005, math.nan])
        with self.assertRaises(ValueError):
            check_flow(samples, [0.5002, math.nan])

    def test_speed_groups(self):
        true, dx = np.array([3.0, 3.0, 1.0, 4.0]), np.array([3.0, 0.5, 1.0, -2.0])
        found = speed_measures(true * 1.5, true, dx)
        self.assertEqual((found['n'], found['sideways_n'], found['towards_n']), (4, 2, 1))
        self.assertAlmostEqual(found['towards_ratio'], 1.5)
        self.assertAlmostEqual(found['sideways_rmse'], math.sqrt((1.5 ** 2 + 2 ** 2) / 2))


class ModeTests(unittest.TestCase):
    def test_tune_refuses_a_report_dataset(self):
        self.assertIsNone(check_mode(CONFIG, ['gsr_train', 'football_train', 'soccana_train'], True))
        for name in ('gsr_valid', 'gsr_test', 'football_val', 'sportsaction_val'):
            with self.assertRaises(ValueError):
                check_mode(CONFIG, ['gsr_train', name], True)

    def test_report_run_needs_the_chosen_block(self):
        with self.assertRaises(ValueError):
            check_mode(dict(CONFIG, chosen=None), ['gsr_valid'], False)
        with self.assertRaises(ValueError):
            check_mode(dict(CONFIG, chosen=dict(region='lower', best_depth_variant=None)), ['gsr_valid'], False)
        picks = dict(region='lower', best_depth_variant='V3', V3=dict(k=1000, reference='relative'),
                     V4=dict(k=500, reference='raw'), V5=dict(k=2000, reference='relative'))
        self.assertEqual(check_mode(dict(CONFIG, chosen=picks), ['gsr_valid'], False), picks)
        with self.assertRaises(ValueError):
            check_mode(dict(CONFIG, chosen=dict(picks, region='feet')), ['gsr_valid'], False)


class TargetTests(unittest.TestCase):
    def values(self, **changes):
        base = dict(order_true_median=0.85, spread_depth_median=0.09, spread_row_median=0.1, spread_gap=-0.01,
                    standing_model_relative=0.04, rmse_best=0.7, rmse_V0=0.9, rmse_V1=0.8, rmse_V4=0.75,
                    rmse_ratio_v0=0.7 / 0.9, rmse_gap_v1=-0.1, rmse_gap_v4=-0.05, towards_n=10,
                    **{f'towards_rmse_V{i}': 1.0 for i in range(6)})
        return dict(base, **changes)

    def test_met_missed_and_not_measured(self):
        result = targets(self.values(), CONFIG['targets'])
        self.assertEqual([result[k]['status'] for k in 'ABCDE'], ['met', 'met', 'met', 'met', 'reported'])
        self.assertEqual(verdict(result), dict(usable_on_broadcasts='met', improves_the_speed='met'))
        result = targets(self.values(order_true_median=0.79, rmse_gap_v4=0.0), CONFIG['targets'])
        self.assertEqual((result['A']['status'], result['D']['status']), ('missed', 'missed'))
        self.assertEqual(verdict(result), dict(usable_on_broadcasts='missed', improves_the_speed='missed'))
        result = targets(self.values(standing_model_relative=None, rmse_ratio_v0=None), CONFIG['targets'])
        self.assertEqual((result['C']['status'], result['D']['status']), ('not_measured', 'not_measured'))
        self.assertEqual(verdict(result)['usable_on_broadcasts'], 'not_measured')

    def test_status_kinds(self):
        self.assertEqual(status([(0.8, 0.8, 'min'), (0.05, 0.05, 'max')]), 'met')
        self.assertEqual(status([(0.0, 0.0, 'below')]), 'missed')
        self.assertEqual(status([(math.nan, 0.8, 'min'), (0.9, 0.8, 'min')]), 'not_measured')
        self.assertEqual(status([(None, 0.8, 'min'), (0.7, 0.8, 'min')]), 'missed')


if __name__ == '__main__':
    unittest.main()
