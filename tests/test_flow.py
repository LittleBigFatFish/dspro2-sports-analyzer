from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import csv
import json
import math
import sys
import unittest

import cv2
import numpy as np
import yaml

from scripts import evaluate_flow, run_flow
from sports_analyzer.flow import (CAMERA_COLUMNS, IDENTITY, MOTION_COLUMNS, apply, background_mask, by_frame,
                                  camera_motion, camera_part, camera_row, chain, clip_flow, corner_error, dense_flow,
                                  dense_motion, displacement, histogram_correlation, is_cut, mae, motion_rows, pearson,
                                  random_warp, ranks, rmse, spearman, speed, to_full, window_matrix, window_samples,
                                  windows)

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/flow.yaml').read_text(encoding='utf-8'))
# The values the tests probe are pinned, so tuning configs/flow.yaml does not break them.
SETTINGS = dict(CONFIG['camera'], scale=0.5, min_points=30, min_inlier_share=0.25,
                cut=dict(bins=64, min_correlation=0.5, inlier_share=0.25, grey_diff=20))
DENSE = dict(CONFIG['dense'], preset='medium', core_x=[0.25, 0.75], core_y=[0.2, 0.8], min_pixels=20)
SHAPE = (540, 960)


def texture(seed, shape=SHAPE, blobs=400, lines=60):
    """Grey scene of random filled circles, rectangles and lines, lightly blurred."""
    rng = np.random.default_rng(seed)
    height, width = shape
    image = np.full(shape, 110, np.uint8)
    for _ in range(blobs):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        colour = int(rng.integers(0, 256))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), int(rng.integers(3, 15)), colour, -1)
        else:
            cv2.rectangle(image, (x, y), (x + int(rng.integers(4, 25)), y + int(rng.integers(4, 25))), colour, -1)
    for _ in range(lines):
        ends = [(int(rng.integers(0, width)), int(rng.integers(0, height))) for _ in range(2)]
        cv2.line(image, *ends, int(rng.integers(0, 256)), int(rng.integers(1, 4)))
    return cv2.GaussianBlur(image, (3, 3), 0)


def warp(image, matrix):
    return cv2.warpAffine(image, matrix, image.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def known():
    matrix = cv2.getRotationMatrix2D((479.5, 269.5), 0.3, 1.01)
    matrix[:, 2] += (7.3, -4.6)
    return matrix


class CameraTest(unittest.TestCase):
    def test_recovers_shift_rotation_zoom(self):
        image = texture(0)
        matrix, stats = camera_motion(image, warp(image, known()), [], [], SETTINGS)
        self.assertEqual((stats['valid'], stats['cut']), (1, 0))
        self.assertGreaterEqual(stats['tracked'], 100)
        self.assertLess(stats['residual_px'], 0.5)
        self.assertLess(corner_error(known(), matrix, SHAPE), 0.5)

    def test_bgr_input(self):
        image = texture(1)
        moved = warp(image, known())
        matrix, _ = camera_motion(cv2.merge([image] * 3), cv2.merge([moved] * 3), [], [], SETTINGS)
        self.assertLess(corner_error(known(), matrix, SHAPE), 0.5)

    def test_masked_box_is_ignored(self):
        camera = np.array([[1, 0, 3], [0, 1, 2]], float)
        previous, current = texture(2), warp(texture(2), camera)
        # a dense checkerboard player that moves 15 px right, against 3 px for the background
        board = np.kron((np.indices((30, 36)).sum(0) % 2 * 200 + 30).astype(np.uint8), np.ones((10, 10), np.uint8))
        before, after = (300, 120, 660, 420), (315, 122, 675, 422)
        previous[120:420, 300:660] = board
        current[122:422, 315:675] = board
        free, _ = camera_motion(previous, current, [], [], SETTINGS)
        masked, stats = camera_motion(previous, current, [before], [after], SETTINGS)
        self.assertEqual(stats['valid'], 1)
        self.assertLess(corner_error(camera, masked, SHAPE), 0.5)
        self.assertGreater(corner_error(camera, free, SHAPE), corner_error(camera, masked, SHAPE))

    def test_too_few_points_gives_identity(self):
        image = np.full(SHAPE, 120, np.uint8)
        for x in (200, 500, 800):
            cv2.rectangle(image, (x, 200), (x + 40, 240), 30, -1)
        matrix, stats = camera_motion(image, np.roll(image, 4, axis=1), [], [], SETTINGS)
        self.assertLess(stats['tracked'], SETTINGS['min_points'])
        self.assertEqual((stats['valid'], stats['cut']), (0, 0))
        np.testing.assert_array_equal(matrix, IDENTITY)

    def test_unrelated_images_are_a_cut(self):
        bright = cv2.add(texture(3), 100)
        dark = cv2.multiply(texture(4), 0.3)
        matrix, stats = camera_motion(bright, dark, [], [], SETTINGS)
        self.assertEqual((stats['cut'], stats['valid']), (1, 0))
        np.testing.assert_array_equal(matrix, IDENTITY)
        _, same = camera_motion(bright, bright, [], [], SETTINGS)
        self.assertEqual((same['cut'], same['valid']), (0, 1))

    def test_unrelated_scenes_with_alike_histograms_are_a_cut(self):
        # few points survive the round trip, and RANSAC fits most of them, so the inlier share alone says nothing
        matrix, stats = camera_motion(texture(5), texture(6), [], [], SETTINGS)
        self.assertGreater(stats['hist_corr'], 0.9)
        self.assertLess(stats['tracked'], SETTINGS['min_points'])
        self.assertGreaterEqual(stats['inlier_share'], 0.25)
        self.assertEqual((stats['cut'], stats['valid']), (1, 0))
        np.testing.assert_array_equal(matrix, IDENTITY)

    def test_cut_rule(self):
        settings = dict(min_points=30, cut=dict(min_correlation=0.5, inlier_share=0.25, grey_diff=20))
        stats = lambda corr, tracked, share, grey: dict(hist_corr=corr, tracked=tracked, inlier_share=share,
                                                        grey_diff=grey)
        self.assertTrue(is_cut(stats(0.4, 100, 0.9, 0), settings))
        self.assertTrue(is_cut(stats(0.9, 100, 0.1, 30), settings))
        self.assertFalse(is_cut(stats(0.9, 100, 0.1, 10), settings))
        self.assertFalse(is_cut(stats(0.9, 100, 0.5, 30), settings))
        # two kept points fit exactly; like no points at all, they are a cut with a large grey change
        self.assertTrue(is_cut(stats(0.9, 2, 1.0, 30), settings))
        self.assertTrue(is_cut(stats(0.9, 0, 0.0, 30), settings))
        self.assertFalse(is_cut(stats(0.9, 2, 1.0, 10), settings))

    def test_cut_pair_is_not_valid(self):
        image = texture(0)
        matrix, stats = camera_motion(image, warp(image, known()), [], [], dict(SETTINGS, cut=dict(
            SETTINGS['cut'], min_correlation=1.5)))
        self.assertGreaterEqual(stats['tracked'], 100)
        self.assertEqual((stats['cut'], stats['valid']), (1, 0))
        np.testing.assert_array_equal(matrix, IDENTITY)

    def test_histogram_bins_from_the_settings(self):
        a, b = np.full(SHAPE, 9, np.uint8), np.full(SHAPE, 10, np.uint8)
        self.assertAlmostEqual(histogram_correlation(a, b, 64), 1)
        self.assertLess(histogram_correlation(a, b, 256), 0)
        coarse = camera_motion(a, b, [], [], SETTINGS)[1]
        fine = camera_motion(a, b, [], [], dict(SETTINGS, cut=dict(SETTINGS['cut'], bins=256)))[1]
        self.assertAlmostEqual(coarse['hist_corr'], 1)
        self.assertLess(fine['hist_corr'], 0)

    def test_boxes_of_both_frames_are_masked(self):
        image = texture(0)
        moved = warp(image, known())
        settings = dict(SETTINGS, corners=dict(SETTINGS['corners'], max_corners=5000))
        box = [(0, 0, 480, 540)]
        free, earlier, later = (camera_motion(image, moved, p, c, settings)[1]['corners']
                                for p, c in (([], []), (box, []), ([], box)))
        self.assertEqual(earlier, later)
        self.assertLess(later, 0.7 * free)

    def test_round_trip_and_status_checks(self):
        image = texture(0)
        moved = warp(image, known())
        stats = camera_motion(image, moved, [], [], dict(SETTINGS, lk=dict(SETTINGS['lk'], round_trip=-1)))[1]
        self.assertEqual(stats['tracked'], 0)
        self.assertGreater(stats['corners'], 100)
        real = cv2.calcOpticalFlowPyrLK
        for lost in (1, 2):
            calls = []

            def flow(*args, **kwargs):
                points, status, error = real(*args, **kwargs)
                calls.append(1)
                return points, status * 0 if len(calls) == lost else status, error
            with mock.patch('sports_analyzer.flow.cv2.calcOpticalFlowPyrLK', flow):
                stats = camera_motion(image, moved, [], [], SETTINGS)[1]
            self.assertEqual((len(calls), stats['tracked'], stats['valid']), (2, 0, 0))

    def test_residual_and_inlier_share_from_known_points(self):
        # 100 points move 5 px right with 0.2 px up or down, 40 more move 30 px; 200 corners were found
        xs, ys = np.meshgrid(np.linspace(40, 440, 10), np.linspace(30, 240, 10))
        good = np.column_stack([xs.ravel(), ys.ravel()])
        noise = np.where(np.indices((10, 10)).sum(0).ravel() % 2, 0.2, -0.2)
        bad = good[:40] + (3, 3)
        start = np.vstack([good, bad]).astype(np.float32)
        end = np.vstack([good + np.column_stack([np.full(100, 5), noise]), bad + (30, 0)]).astype(np.float32)
        image = texture(0)
        with mock.patch('sports_analyzer.flow.follow', return_value=(200, start, end)):
            matrix, stats = camera_motion(image, image, [], [], SETTINGS)
            strict, strict_stats = camera_motion(image, image, [], [], dict(SETTINGS, min_inlier_share=0.8))
        self.assertEqual((stats['corners'], stats['tracked'], stats['inliers']), (200, 140, 100))
        self.assertAlmostEqual(stats['inlier_share'], 100 / 140)
        # 0.2 px at half size is 0.4 full-resolution px
        self.assertAlmostEqual(stats['residual_px'], 0.4, delta=0.02)
        self.assertEqual(stats['valid'], 1)
        np.testing.assert_allclose(matrix, [[1, 0, 10], [0, 1, 0]], atol=0.02)
        # enough points, but an inlier share under min_inlier_share
        self.assertEqual((strict_stats['valid'], strict_stats['cut']), (0, 0))
        np.testing.assert_array_equal(strict, IDENTITY)

    def test_scale_to_full_resolution(self):
        np.testing.assert_allclose(to_full([[1.01, 0.02, 3], [-0.02, 1.01, -2]], 0.5),
                                   [[1.01, 0.02, 6], [-0.02, 1.01, -4]])
        image = texture(5)
        moved = warp(image, known())
        half, _ = camera_motion(image, moved, [], [], dict(SETTINGS, scale=0.5))
        full, _ = camera_motion(image, moved, [], [], dict(SETTINGS, scale=1.0))
        self.assertLess(corner_error(known(), half, SHAPE), 0.5)
        self.assertLess(corner_error(known(), full, SHAPE), 0.5)
        self.assertLess(corner_error(half, full, SHAPE), 0.5)

    def test_background_mask(self):
        mask = background_mask((100, 200), [(100, 100, 200, 140)], 0.5, dict(grow=0.1, border=0.02))
        self.assertEqual(mask.shape, (100, 200))
        # border of 2 px at the top and bottom, 4 px at the sides
        self.assertTrue((mask[:2] == 0).all() and (mask[:, :4] == 0).all() and (mask[:, -4:] == 0).all())
        self.assertEqual(mask[2, 4], 255)
        # box 50..100 x 50..70 at half size, grown by 5 and 2 px
        self.assertTrue((mask[48:72, 45:105] == 0).all())
        self.assertEqual(mask[47, 60], 255)
        self.assertEqual(mask[60, 106], 255)

    def test_camera_row(self):
        row = camera_row(7, known(), dict(corners=1, tracked=2, inliers=3, inlier_share=0.5, residual_px=0.1,
                                          hist_corr=0.9, grey_diff=4, cut=0, valid=1))
        self.assertEqual(len(row), len(CAMERA_COLUMNS))
        self.assertEqual(row[0], 7)
        np.testing.assert_allclose(row[1:7].reshape(2, 3), known(), rtol=1e-6)


class MotionTest(unittest.TestCase):
    def test_chain_order(self):
        first, zoom, last = [[1, 0, 5], [0, 1, 0]], [[1.1, 0, 0], [0, 1.1, 0]], [[1, 0, 0], [0, 1, 3]]
        matrix = chain([first, zoom, last])
        np.testing.assert_allclose(apply(matrix, (10, 20)), [[16.5, 25]])
        np.testing.assert_allclose(apply(chain([last, zoom, first]), (10, 20)), [[16, 25.3]])
        np.testing.assert_allclose(chain([]), IDENTITY)

    def test_camera_part(self):
        matrix = [[1.1, 0, 2], [0, 1.1, -1]]
        np.testing.assert_allclose(camera_part(matrix, [(100, 50), (0, 0)]), [[12, 4], [2, -1]])

    def test_camera_only_movement_is_zero(self):
        matrix = known()
        box = np.array([400, 200, 440, 290], float)
        corners = apply(matrix, [box[:2], (box[2], box[3])])
        feet = apply(matrix, [((box[0] + box[2]) / 2, box[3])])[0]
        height = corners[1, 1] - corners[0, 1]
        moved = [feet[0] - 20, feet[1] - height, feet[0] + 20, feet[1]]
        rows = motion_rows(5, [[3, 1, *box]], [[3, 2, *moved], [4, 1, 0, 0, 1, 1]], matrix, 0)
        self.assertEqual(rows.shape, (1, len(MOTION_COLUMNS)))
        row = dict(zip(MOTION_COLUMNS, rows[0]))
        self.assertEqual((row['frame'], row['track'], row['cls'], row['shot']), (5, 3, 2, 0))
        self.assertAlmostEqual(row['dx_box'] - row['dx_cam'], 0, places=3)
        self.assertAlmostEqual(row['dy_box'] - row['dy_cam'], 0, places=3)
        self.assertNotAlmostEqual(row['dx_box'], 0, places=1)
        self.assertTrue(np.isnan(row['dx_dense']))
        self.assertAlmostEqual(row['height'], height, places=3)
        self.assertAlmostEqual(row['feet_y'], feet[1], places=3)
        self.assertEqual(motion_rows(5, [[3, 1, *box]], [], matrix, 0).shape, (0, len(MOTION_COLUMNS)))

    def test_dense_motion(self):
        image = texture(6)
        camera = np.array([[1, 0, 6], [0, 1, 0]], float)
        previous, current = image.copy(), warp(image, camera)
        # the player box moves 10 px more than the background
        patch = texture(7, (120, 80), blobs=60, lines=5)
        previous[200:320, 400:480] = patch
        current[200:320, 416:496] = patch
        flow = dense_flow(previous, current, 0.5, DENSE['preset'])
        vectors = dense_motion(flow, [(400, 200, 480, 320), (0, 0, 4, 4)], camera, 0.5, DENSE)
        np.testing.assert_allclose(vectors[0], [10, 0], atol=1.0)
        self.assertTrue(np.isnan(vectors[1]).all())
        rows = motion_rows(2, [[1, 0, 400, 200, 480, 320]], [[1, 0, 416, 200, 496, 320]], camera, 0, flow, 0.5, DENSE)
        np.testing.assert_allclose(rows[0, 7:9], vectors[0], rtol=1e-5)

    def test_dense_median_over_the_box_core(self):
        # box 400..480 x 200..320 is 200..240 x 100..160 at half size; its core 210..230 x 112..148 is 30% of it
        flow = np.zeros((270, 480, 2), np.float32)
        flow[100:160, 200:240] = (10, 0)
        flow[112:148, 210:230] = (2, 1)
        vectors = dense_motion(flow, [(400, 200, 480, 320)], IDENTITY, 0.5, DENSE)
        np.testing.assert_allclose(vectors, [[4, 2]])
        # the camera part is taken out at half size: 6 px full resolution is 3 px there
        vectors = dense_motion(flow, [(400, 200, 480, 320)], [[1, 0, 6], [0, 1, 0]], 0.5, DENSE)
        np.testing.assert_allclose(vectors, [[-2, 2]])


def camera_rows(n, invalid=(), cut=(), shift=(2, 0)):
    """Camera rows for pairs ending at frames 2..n+1 with a fixed shift."""
    rows = []
    for frame in range(2, n + 2):
        rows.append([frame, 1, 0, shift[0], 0, 1, shift[1], 100, 90, 80, 0.9, 0.2, 0.99, 3,
                     int(frame in cut), int(frame not in invalid and frame not in cut)])
    return np.array(rows, np.float32)


def track_motion(track, frames):
    return np.array([[f, track, 0, 3, 0, 2, 0, np.nan, np.nan, 100, 0, 500] for f in frames], np.float32)


class WindowTest(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(windows(1, 75, 25), [(1, 26), (26, 51)])
        self.assertEqual(windows(1, 76, 25), [(1, 26), (26, 51), (51, 76)])
        self.assertEqual(windows(1, 20, 25), [])

    def test_samples_skip_cuts_and_invalid_pairs(self):
        camera = camera_rows(75, invalid={30}, cut={70})
        motion = np.concatenate([track_motion(1, range(2, 77)), track_motion(2, [f for f in range(2, 77) if f != 10])])
        samples = window_samples(camera, motion, 25, 1, 76)
        self.assertEqual(sorted(samples), [(1, 1)])
        self.assertEqual(samples[1, 1][:, 0].tolist(), list(range(2, 27)))
        clean = window_samples(camera_rows(75), motion, 25, 1, 76)
        self.assertEqual(sorted(clean), [(1, 1), (1, 26), (1, 51), (2, 26), (2, 51)])

    def test_window_matrix_and_displacement(self):
        rows = by_frame(camera_rows(50))
        matrix = window_matrix(rows, 1, 26)
        np.testing.assert_allclose(matrix, [[1, 0, 50], [0, 1, 0]])
        # a player who moved 75 px while the camera moved 50 px
        np.testing.assert_allclose(displacement([(100, 300)], [(175, 300)], matrix), [[25, 0]])
        np.testing.assert_allclose(displacement([(100, 300)], [(175, 300)]), [[75, 0]])

    def test_speed(self):
        # 50 px at a mean height of 100 px is 0.5 player heights, 0.9 m, in one second
        self.assertAlmostEqual(speed([(30, 40)], 100, 1.0, 1.8, 1.0)[0], 0.9)
        self.assertAlmostEqual(speed([(30, 80)], 100, 1.0, 1.8, 0.5)[0], 0.9)
        np.testing.assert_allclose(speed([(30, 40), (0, 0)], [100, 50], 2.0, 1.8, 1.0), [0.45, 0])


class MeasureTest(unittest.TestCase):
    def test_ranks_with_ties(self):
        self.assertEqual(ranks([3, 1, 2, 2]).tolist(), [4, 1, 2.5, 2.5])
        self.assertEqual(ranks([5, 5, 5]).tolist(), [2, 2, 2])

    def test_spearman_hand_example(self):
        # ranks (1, 2.5, 2.5, 4) and (1, 3, 2, 4): covariance sum 4.5, squares 4.5 and 5
        self.assertAlmostEqual(spearman([1, 2, 2, 3], [10, 30, 20, 40]), 4.5 / np.sqrt(4.5 * 5))
        self.assertAlmostEqual(spearman([1, 2, 3], [9, 4, 1]), -1)
        self.assertTrue(np.isnan(spearman([1], [2])))
        self.assertTrue(np.isnan(pearson([1, 1, 1], [1, 2, 3])))

    def test_errors(self):
        self.assertAlmostEqual(rmse([1, 2, 3], [1, 0, 7]), np.sqrt(20 / 3))
        self.assertAlmostEqual(mae([1, 2, 3], [1, 0, 7]), 2)
        self.assertTrue(np.isnan(rmse([], [])))

    def test_random_warp_and_corner_error(self):
        rng = np.random.default_rng(0)
        matrices = [random_warp(rng, SHAPE, 20, 0.5, (0.98, 1.02)) for _ in range(50)]
        for matrix in matrices:
            zoom = np.hypot(*matrix[0, :2])
            self.assertTrue(0.98 <= zoom <= 1.02)
            self.assertLessEqual(abs(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))), 0.5 + 1e-9)
        self.assertEqual(corner_error(IDENTITY, IDENTITY, SHAPE), 0)
        self.assertAlmostEqual(corner_error(IDENTITY, [[1, 0, 3], [0, 1, 4]], SHAPE), 5)
        # a 1% zoom about the origin moves the far corner most
        self.assertAlmostEqual(corner_error(IDENTITY, [[1.01, 0, 0], [0, 1.01, 0]], SHAPE), 0.01 * np.hypot(959, 539))

    def test_synthetic_check(self):
        rng = np.random.default_rng(1)
        image = texture(8)
        errors = []
        for _ in range(3):
            matrix = random_warp(rng, SHAPE, 20, 0.5, (0.98, 1.02))
            estimate, _ = camera_motion(image, warp(image, matrix), [], [], SETTINGS)
            errors.append(corner_error(matrix, estimate, SHAPE))
        self.assertLess(np.median(errors), 0.5)


def clip_images(count=8, cut=7, shape=(360, 640)):
    """Frames from 1 and the player box per frame: the background pans 3 px per frame and a textured player 11 px;
    from frame `cut` on a brighter, different scene."""
    player = texture(12, (80, 40), blobs=40, lines=4)
    images, boxes = {}, {}
    for frame in range(1, count + 1):
        k = frame - 1 if frame < cut else frame - cut
        base = texture(10, shape) if frame < cut else cv2.add(texture(11, shape), 100)
        image = warp(base, np.array([[1, 0, 3 * k], [0, 1, 0]], float))
        x = 200 + 11 * k
        image[150:230, x:x + 40] = player
        images[frame], boxes[frame] = image, (x, 150, x + 40, 230)
    return images, boxes


def labelled(boxes):
    """Rows track, cls, box per frame: player 5 on every frame, referee 9 standing on frames 1 to 4."""
    rows = {f: np.array([[5, 0, *b]], float) for f, b in boxes.items()}
    return {f: np.vstack([r, [9, 2, 500, 40, 520, 90]]) if f <= 4 else r for f, r in rows.items()}


def gsr_clip(folder, images, rows, name='SNGS-999'):
    """GSR clip folder with PNG frames and a label file; a ball (track 1) is on every frame. Pitch x of every person is
    a tenth of the frame number, the player is in team left."""
    clip = Path(folder) / name
    (clip / 'img1').mkdir(parents=True)
    roles = {0: (1, 'player'), 2: (3, 'referee')}
    labels = dict(info=dict(game_id='0', seq_length=len(images), im_dir='img1', frame_rate=25), images=[],
                  annotations=[], categories=[dict(id=1, name='player'), dict(id=3, name='referee'),
                                              dict(id=4, name='ball')])
    for frame, image in images.items():
        cv2.imwrite(str(clip / 'img1' / f'{frame:06d}.png'), image)
        labels['images'].append(dict(image_id=str(frame), file_name=f'{frame:06d}.png', width=image.shape[1],
                                     height=image.shape[0], is_labeled=True, has_labeled_person=True))
        people = [(t, *roles[c], b) for t, c, *b in rows[frame].tolist()] + [(1, 4, 'ball', (300, 300, 310, 310))]
        for track, category, role, (x1, y1, x2, y2) in people:
            labels['annotations'].append(dict(
                id=f'{frame}-{track}', image_id=str(frame), track_id=int(track), supercategory='object',
                category_id=category, attributes=dict(role=role, team='left' if role == 'player' else None,
                                                      jersey=None),
                bbox_image=dict(x=x1, y=y1, w=x2 - x1, h=y2 - y1),
                bbox_pitch=dict(x_bottom_middle=frame / 10, y_bottom_middle=0.0)))
    (clip / 'Labels-GameState.json').write_text(json.dumps(labels), encoding='utf-8')
    return clip


class ClipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.boxes = clip_images()
        cls.rows = labelled(cls.boxes)
        masks = {f: r[:, 2:] for f, r in cls.rows.items()}
        cls.camera, cls.motion, cls.shape = clip_flow(sorted(cls.images.items()), masks, cls.rows, SETTINGS)

    def test_pairs_from_frame_two_and_the_cut(self):
        column = lambda name: self.camera[:, CAMERA_COLUMNS.index(name)].tolist()
        self.assertEqual(self.camera.shape, (7, len(CAMERA_COLUMNS)))
        self.assertEqual(self.shape, (360, 640))
        self.assertEqual(column('frame'), list(range(2, 9)))
        self.assertEqual(column('cut'), [0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(column('valid'), [1, 1, 1, 1, 1, 0, 1])
        for row in self.camera[[0, 1, 2, 3, 4, 6]]:
            self.assertLess(corner_error([[1, 0, 3], [0, 1, 0]], row[1:7].reshape(2, 3), self.shape), 0.5)
        np.testing.assert_array_equal(self.camera[5, 1:7], IDENTITY.ravel())

    def test_motion_per_track(self):
        self.assertEqual(self.motion.shape, (10, len(MOTION_COLUMNS)))
        rows = {name: self.motion[self.motion[:, 1] == t] for name, t in (('player', 5), ('referee', 9))}
        self.assertEqual(rows['player'][:, 0].tolist(), list(range(2, 9)))
        self.assertEqual(rows['referee'][:, 0].tolist(), [2, 3, 4])
        self.assertEqual(rows['referee'][:, 2].tolist(), [2, 2, 2])
        player = dict(zip(MOTION_COLUMNS, rows['player'][:5].T))
        self.assertEqual(rows['player'][:, MOTION_COLUMNS.index('shot')].tolist(), [0, 0, 0, 0, 0, 1, 1])
        np.testing.assert_allclose(player['dx_box'], 11, atol=1e-4)
        np.testing.assert_allclose(player['dx_box'] - player['dx_cam'], 8, atol=0.2)
        np.testing.assert_allclose(player['dy_box'] - player['dy_cam'], 0, atol=0.2)
        np.testing.assert_allclose(player['height'], 80)
        np.testing.assert_allclose(player['feet_y'], 230)
        self.assertTrue(np.isnan(player['dx_dense']).all())

    def test_frame_gap_and_no_frames(self):
        image = self.images[1]
        with self.assertRaises(ValueError):
            clip_flow([(1, image), (3, image)], {}, {}, SETTINGS)
        with self.assertRaises(ValueError):
            clip_flow([], {}, {}, SETTINGS)
        with self.assertRaises(ValueError):
            clip_flow([(1, image), (2, image[:300])], {}, {}, SETTINGS)

    def test_run_clip_annotated_and_tracks(self):
        off = dict(DENSE, enabled=False)
        with TemporaryDirectory() as folder:
            clip = gsr_clip(folder, self.images, self.rows)
            target = Path(folder) / 'run'
            target.mkdir()
            record = run_flow.run_clip(('gsr_train', clip.name, 'gsr', str(clip), None, SETTINGS, off, target))
            self.assertEqual({k: record[k] for k in ('dataset', 'clip', 'frames', 'pairs', 'valid_pairs', 'cuts',
                                                     'tracks', 'file')},
                             dict(dataset='gsr_train', clip='SNGS-999', frames=8, pairs=7, valid_pairs=6, cuts=1,
                                  tracks=2, file='gsr_train/SNGS-999.npz'))
            with np.load(target / record['file']) as data:
                np.testing.assert_array_equal(data['camera'], self.camera)
                np.testing.assert_array_equal(data['motion'], self.motion)
                self.assertEqual(data['shape'].tolist(), [360, 640])
            stored = json.loads((target / 'gsr_train/SNGS-999.json').read_text(encoding='utf-8'))
            self.assertEqual(stored, json.loads(json.dumps(record)))
            # the same boxes as a tracking run: detections masked, tracks measured under their own ids
            tracks = np.array([[f, t + 100, 1, *b, 0.9] for f, r in self.rows.items() for t, _, *b in r.tolist()],
                              np.float32)
            npz = Path(folder) / 'tracks.npz'
            np.savez(npz, tracks=tracks, detections=tracks[:, [0, 2, 3, 4, 5, 6, 7]], shape=np.array([360, 640]))
            record = run_flow.run_clip(('sn', clip.name, 'gsr', str(clip), str(npz), SETTINGS, off, target))
            with np.load(target / record['file']) as data:
                np.testing.assert_array_equal(data['camera'], self.camera)
                self.assertEqual(np.unique(data['motion'][:, 1]).tolist(), [105, 109])
                np.testing.assert_allclose(data['motion'][:, 3:7], self.motion[:, 3:7])
            # detections, not tracks, are masked: one more detection covers the left half
            wide = np.vstack([tracks[:, [0, 2, 3, 4, 5, 6, 7]], [[f, 1, 0, 0, 320, 360, 0.9] for f in self.images]])
            np.savez(npz, tracks=tracks, detections=wide.astype(np.float32), shape=np.array([360, 640]))
            record = run_flow.run_clip(('sn', clip.name, 'gsr', str(clip), str(npz), SETTINGS, off, target))
            with np.load(target / record['file']) as data:
                corners = CAMERA_COLUMNS.index('corners')
                self.assertTrue((data['camera'][:, corners] < self.camera[:, corners]).all())
                np.testing.assert_array_equal(data['motion'][:, 3:5], self.motion[:, 3:5])
            np.savez(npz, tracks=tracks, detections=tracks[:, [0, 2, 3, 4, 5, 6, 7]], shape=np.array([720, 1280]))
            with self.assertRaises(ValueError):
                run_flow.run_clip(('sn', clip.name, 'gsr', str(clip), str(npz), SETTINGS, off, target))

    def test_dense_columns(self):
        dense = dict(DENSE, enabled=True)
        masks = {f: r[:, 2:] for f, r in self.rows.items()}
        _, motion, _ = clip_flow(sorted(self.images.items()), masks, self.rows, SETTINGS, dense)
        player = motion[motion[:, 1] == 5]
        np.testing.assert_array_equal(np.delete(motion, [7, 8], 1), np.delete(self.motion, [7, 8], 1))
        np.testing.assert_allclose(player[:5, 7:9], [[8, 0]] * 5, atol=1.5)


EVALUATION = dict(CONFIG['evaluation'], window=25, player_height_m=1.8, vertical_gain=1.0, standing=0.5, too_fast=12.0,
                  direction_speed=2.0, image_x_sign=1, team_min_samples=5, team_gap=0.5)


def walk(start, step, frame):
    """Box 40 x 100 px whose feet start at x = start and move `step` px per frame."""
    x = start + step * (frame - 1)
    return (x - 20, 300, x + 20, 400)


def labels():
    """Frames 1 to 51 of a clip at one second per window: a runner, a player standing still, a keeper without a pitch
    position at frame 51 and a referee."""
    frames = {}
    for f in range(1, 52):
        frames[f] = {1: ('player', 'left', walk(100, 3, f), (0.02 * (f - 1), 0.0)),
                     2: ('player', 'right', walk(500, 2, f), (10.0, 5.0)),
                     3: ('goalkeeper', None, walk(800, 4, f), (-40.0, 0.04 * (f - 1)) if f < 51 else None),
                     9: ('referee', None, walk(1000, 2, f), (0.0, 0.0))}
    return frames


def sample(true, comp, uncomp, rx, true_dx, estimated=1, **extra):
    return dict(dict(dataset='gsr_valid', clip='c', track=1, team='left', start=1, true=true, true_dx=true_dx,
                     estimated=estimated, comp=comp, uncomp=uncomp, rx=rx), **extra)


class EvaluateTest(unittest.TestCase):
    def test_truth_and_coverage_with_a_window_lost_to_an_invalid_pair(self):
        frames = labels()
        samples = evaluate_flow.truth(frames, 1, 51, 25, 1.0)
        self.assertEqual([(s['track'], s['start'], s['end']) for s in samples],
                         [(1, 1, 26), (2, 1, 26), (3, 1, 26), (1, 26, 51), (2, 26, 51)])
        self.assertAlmostEqual(samples[0]['true'], 0.5)
        self.assertAlmostEqual(samples[0]['true_dx'], 0.5)
        self.assertEqual((samples[1]['true'], samples[1]['team'], samples[2]['team']), (0, 'right', 'none'))
        self.assertAlmostEqual(samples[2]['true'], 1.0)
        # the camera pans 2 px per pair; the pair ending at frame 30 is invalid, so the second window is lost
        camera = camera_rows(50, invalid={30})
        motion = np.concatenate([track_motion(t, range(2, 52)) for t in (1, 2, 3, 9)])
        motion[motion[:, 1] == 1, 7:9] = (1, 0)
        boxes = {f: {t: v[2] for t, v in rows.items()} for f, rows in frames.items()}
        links = {(s['track'], s['start']): s['track'] for s in samples}
        evaluate_flow.add_estimates(samples, camera, motion, boxes, links, 1.0, 1, 51, EVALUATION)
        self.assertEqual([s['estimated'] for s in samples], [1, 1, 1, 0, 0])
        runner, still, keeper = samples[:3]
        # runner: 75 px in the image, 50 px of it camera; 25 px at 100 px height is 0.45 m in one second
        self.assertAlmostEqual(runner['comp'], 0.45)
        self.assertAlmostEqual(runner['uncomp'], 1.35)
        self.assertAlmostEqual(runner['dense'], 0.45)
        self.assertEqual((runner['rx'], runner['ry'], runner['height']), (25, 0, 100))
        self.assertAlmostEqual(still['comp'], 0)
        self.assertAlmostEqual(still['uncomp'], 0.9)
        self.assertTrue(np.isnan(still['dense']))
        self.assertAlmostEqual(keeper['comp'], 0.9)
        row = evaluate_flow.measures(samples, 0.5, EVALUATION)
        self.assertEqual((row['coverage_num'], row['coverage_den']), (3, 5))
        self.assertAlmostEqual(row['coverage'], 0.6)
        self.assertEqual((row['standing_n'], row['standing_median']), (1, 0))
        dense = evaluate_flow.dense_measures(samples)
        self.assertEqual(dense['dense_n'], 1)
        self.assertAlmostEqual(dense['dense_ratio'], 1)
        # own tracks: only the runner is linked, to predicted track 101 with the same boxes and rows
        own = motion[motion[:, 1] == 1].copy()
        own[:, 1] = 101
        predicted = {f: {101: b[1]} for f, b in boxes.items()}
        evaluate_flow.add_estimates(samples, camera, own, predicted, {(1, 1): 101, (1, 26): 101}, 1.0, 1, 51,
                                    EVALUATION, 'own_')
        self.assertEqual([s['own_estimated'] for s in samples], [1, 0, 0, 0, 0])
        self.assertEqual(runner['own_track'], 101)
        self.assertAlmostEqual(runner['own_comp'], 0.45)
        own_row = evaluate_flow.measures(samples, 0.5, EVALUATION, 'own_')
        self.assertEqual((own_row['coverage_num'], own_row['coverage_den']), (1, 5))

    def test_measures_by_hand(self):
        samples = [sample(0.2, 0.4, 1.0, 5, 0.1), sample(3.0, 2.0, 1.5, 20, 2.5), sample(5.0, 13.0, 2.0, -30, 4.0),
                   sample(1.0, 1.0, 3.0, 10, -2.0), sample(4.0, None, None, None, 3.0, estimated=0)]
        row = evaluate_flow.measures(samples, 1.0, EVALUATION)
        self.assertEqual((row['coverage_num'], row['coverage_den'], row['spearman_n']), (4, 5, 4))
        # true ranks (1, 3, 4, 2); compensated ranks the same; uncompensated (1, 2, 3, 4): 1 - 6 * 6 / 60
        self.assertAlmostEqual(row['spearman_comp'], 1)
        self.assertAlmostEqual(row['spearman_uncomp'], 0.4)
        self.assertAlmostEqual(row['spearman_gain'], 0.6)
        self.assertEqual((row['standing_n'], row['standing_median']), (1, 0.4))
        self.assertAlmostEqual(row['rmse_comp'], np.sqrt(65.04 / 4))
        self.assertAlmostEqual(row['rmse_uncomp'], np.sqrt(15.89 / 4))
        self.assertAlmostEqual(row['rmse_const'], np.sqrt(20.64 / 4))
        self.assertAlmostEqual(row['mae_comp'], 2.3)
        self.assertAlmostEqual(row['mae_const'], 1.7)
        self.assertAlmostEqual(row['rmse_ratio'], np.sqrt(65.04 / 20.64))
        self.assertEqual((row['too_fast_num'], row['too_fast_den']), (1, 4))

    def test_direction_both_signs(self):
        samples = [sample(3.0, 2.0, 1.5, 20, 2.5), sample(5.0, 13.0, 2.0, -30, 4.0), sample(1.0, 1.0, 3.0, 10, -2.0),
                   sample(2.0, 1.0, 3.0, 0, -3.0), sample(1.0, 1.0, 1.0, 50, 1.9)]
        # |true x| >= 2 m/s on the first four; a zero rx is wrong under both signs
        plus = evaluate_flow.measures(samples, 1.0, EVALUATION)
        self.assertEqual((plus['direction_den'], plus['direction_num_plus'], plus['direction_num_minus']), (4, 1, 2))
        self.assertAlmostEqual(plus['direction_share'], 0.25)
        self.assertAlmostEqual(plus['direction_share_minus'], 0.5)
        minus = evaluate_flow.measures(samples, 1.0, dict(EVALUATION, image_x_sign=-1))
        self.assertEqual((minus['direction_num'], minus['direction_den']), (2, 4))
        self.assertAlmostEqual(minus['direction_share'], 0.5)

    def test_constant_from_the_tuning_dataset_only(self):
        tuning = [dict(dataset='gsr_train', true=t) for t in (1.0, 2.0, 3.0, 10.0)]
        report = [sample(100.0, 90.0, 90.0, 1, 0), sample(200.0, 190.0, 190.0, 1, 0)]
        constant = evaluate_flow.constant_speed([*tuning, *report], 'gsr_train')
        self.assertEqual(constant, 2.5)
        row = evaluate_flow.measures(report, constant, EVALUATION)
        self.assertAlmostEqual(row['rmse_const'], np.sqrt((97.5 ** 2 + 197.5 ** 2) / 2))
        self.assertAlmostEqual(row['mae_const'], 147.5)
        self.assertTrue(np.isnan(evaluate_flow.constant_speed(report, 'gsr_train')))

    def test_team_means(self):
        def team(start, name, comps, trues, **extra):
            return [sample(t, c, c, 1, 0, start=start, team=name, **extra) for c, t in zip(comps, trues)]
        samples = [*team(1, 'left', [1, 2, 3, 4, 5], [2, 3, 4, 5, 6]), *team(1, 'right', [9] * 4, [9] * 4),
                   *team(26, 'left', [2] * 5, [1] * 5), *team(26, 'right', [3] * 5, [3] * 5),
                   *team(26, 'right', [50], [0], estimated=0), *team(26, 'none', [50], [0]),
                   *team(51, 'left', [4] * 5, [2] * 5), *team(51, 'right', [3] * 5, [2.3] * 5),
                   *team(76, 'left', [1] * 5, [3] * 5), *team(76, 'right', [2] * 5, [1] * 5)]
        points = evaluate_flow.team_points(samples, 5)
        self.assertEqual([(p['start'], p['team'], p['samples_total'], p['samples'], p['counted']) for p in points],
                         [(1, 'left', 5, 5, 1), (1, 'right', 4, 4, 0), (26, 'left', 5, 5, 1), (26, 'right', 6, 5, 1),
                          (51, 'left', 5, 5, 1), (51, 'right', 5, 5, 1), (76, 'left', 5, 5, 1), (76, 'right', 5, 5, 1)])
        self.assertEqual((points[0]['estimate'], points[0]['true']), (3, 4))
        row = evaluate_flow.team_measures(points, 0.5)
        # window 51 differs by 0.3 m/s only; 26 is named right, 76 wrong
        self.assertEqual((row['team_points'], row['team_share_num'], row['team_share_den']), (7, 1, 2))
        estimate, true = [3, 2, 3, 4, 3, 1, 2], [4, 1, 3, 2, 2.3, 3, 1]
        self.assertAlmostEqual(row['team_pearson'], np.corrcoef(estimate, true)[0, 1])
        # a gap of exactly team_gap counts; a team without an estimate stays a point with its ground truth
        edge = [*team(1, 'left', [1] * 5, [2] * 5), *team(1, 'right', [2] * 5, [2.5] * 5),
                *team(26, 'left', [1], [1], estimated=0)]
        points = evaluate_flow.team_points(edge, 5)
        self.assertEqual((points[-1]['samples_total'], points[-1]['samples'], points[-1]['counted']), (1, 0, 0))
        self.assertTrue(math.isnan(points[-1]['estimate']))
        self.assertEqual(evaluate_flow.team_measures(points, 0.5)['team_share_den'], 1)

    def test_own_links(self):
        frames = {1: {7: ('player', 'left', (100, 100, 140, 200), None), 8: ('player', 'right', (300, 100, 340, 200),
                                                                              None)},
                  26: {7: ('player', 'left', (110, 100, 150, 200), None), 8: ('player', 'right', (300, 100, 340, 200),
                                                                               None)}}
        tracks = np.array([[1, 50, 0, 101, 100, 141, 200, 0.9], [1, 60, 0, 300, 101, 340, 200, 0.9],
                           [26, 50, 0, 111, 100, 150, 201, 0.9], [26, 61, 0, 300, 100, 340, 199, 0.9],
                           [26, 62, 0, 600, 100, 640, 200, 0.9]], np.float32)
        samples = [dict(track=7, start=1, end=26), dict(track=8, start=1, end=26)]
        self.assertEqual(evaluate_flow.own_links(samples, frames, tracks, 0.5), {(7, 1): 50})

    def test_status_and_targets(self):
        status = evaluate_flow.status
        self.assertEqual(status([(0.95, 0.9, 'min')]), 'met')
        self.assertEqual(status([(0.9, 0.9, 'min'), (1.25, 1.25, 'max')]), 'met')
        self.assertEqual(status([(0.8, 0.9, 'min')]), 'missed')
        self.assertEqual(status([(1.3, 1.25, 'max')]), 'missed')
        self.assertEqual(status([(None, 0.9, 'min')]), 'not_measured')
        self.assertEqual(status([(0.95, 0.9, 'min'), (float('nan'), 0.2, 'min')]), 'not_measured')
        self.assertEqual(status([(0.5, 0.9, 'min'), (None, 0.2, 'min')]), 'missed')
        row = dict(coverage=0.95, spearman_comp=0.7, spearman_gain=0.1, standing_median=0.3, rmse_comp=1.0,
                   rmse_ratio=0.5, team_pearson=0.8, team_share=0.75, direction_share=0.95)
        cuts = dict(cut_false_alarms=0, splice_recall=1.0)
        result = evaluate_flow.targets(row, cuts, None, CONFIG['targets'])
        self.assertEqual({k: v['status'] for k, v in result.items()},
                         dict(A='met', B='missed', C='met', D='met', E='not_measured', F='met', G='met',
                              H='not_measured', I='not_measured'))
        self.assertEqual(evaluate_flow.verdict(result), dict(usable='missed', tactics='missed', dense='not_measured'))
        result = evaluate_flow.targets(dict(row, dense_ratio=0.95, spearman_gain=0.3), cuts,
                                       dict(synthetic_median_px=0.1), CONFIG['targets'])
        self.assertEqual((result['E']['status'], result['I']['status']), ('missed', 'met'))
        self.assertEqual(result['B']['values'], dict(spearman_comp=0.7, spearman_gain=0.3))
        self.assertEqual(evaluate_flow.verdict(result), dict(usable='met', tactics='met', dense='does not add'))
        result = evaluate_flow.targets(None, dict(cut_false_alarms=None, splice_recall=None), None, CONFIG['targets'])
        self.assertEqual({v['status'] for v in result.values()}, {'not_measured'})
        self.assertEqual(evaluate_flow.verdict(result), dict(usable='not_measured', tactics='not_measured',
                                                             dense='not_measured'))

    def test_target_rows_from_whole_report_datasets_only(self):
        config = dict(CONFIG, evaluation=dict(CONFIG['evaluation'], targets_on='valid', false_alarms_on='test',
                                              cuts=dict(splices=200, seed=0)),
                      targets=dict(CONFIG['targets'], H=dict(CONFIG['targets']['H'], min_pairs=1000)))
        row = lambda name, use='report', coverage=0.5, **extra: dict(dataset=name, variant='annotated', use=use,
                                                                     partial=0, coverage=coverage, **extra)
        summary = [row('train', 'tuning', coverage=1.0), row('valid', splices=200, splice_recall=0.9),
                   row('test', cut_false_alarms=2, cut_pairs_checked=1000), row('overall', 'report+tuning'),
                   dict(row('valid'), variant='own_tracks', coverage=0.1)]
        main, cuts, still = evaluate_flow.target_rows(summary, dict(use='tuning'), config)
        self.assertIs(main, summary[1])
        self.assertEqual((cuts, still), (dict(cut_false_alarms=2, splice_recall=0.9), None))
        # a partial report set, too few pairs or splices, or targets named on a tuning set are not measured
        short = [dict(summary[1], partial=1, splices=199), dict(summary[2], cut_pairs_checked=999)]
        self.assertEqual(evaluate_flow.target_rows(short, dict(use='report'), config)[0:2],
                         (None, dict(cut_false_alarms=None, splice_recall=None)))
        self.assertEqual(evaluate_flow.target_rows(summary, dict(use='report'), config)[2], dict(use='report'))
        tuned = dict(config, evaluation=dict(config['evaluation'], targets_on='train'))
        self.assertIsNone(evaluate_flow.target_rows(summary, None, tuned)[0])

    def test_window_speeds_heights_and_settings(self):
        # heights 90 at the start box and 100, 110, 120 on the three pairs; feet move 30 px right and 40 px down
        rows = track_motion(1, [2, 3, 4])
        rows[:, MOTION_COLUMNS.index('height')] = (100, 110, 120)
        rows[:, 7:9] = (1, 2)
        start, end = (80, 210, 120, 300), (110, 220, 150, 340)
        speeds = evaluate_flow.window_speeds(rows, start, end, IDENTITY, 2.0, dict(player_height_m=2.0,
                                                                                   vertical_gain=0.5))
        self.assertAlmostEqual(speeds['height'], 105)
        self.assertAlmostEqual(speeds['comp'], np.hypot(30, 20) / 105 * 2.0 / 2.0)
        self.assertAlmostEqual(speeds['uncomp'], speeds['comp'])
        self.assertAlmostEqual(speeds['dense'], np.hypot(3, 3) / 105 * 2.0 / 2.0)
        self.assertEqual((speeds['rx'], speeds['ry']), (30, 40))

    def test_tidy(self):
        self.assertEqual(evaluate_flow.tidy(dict(a=[np.float32(0.25), math.nan, np.int64(3)], b=math.inf)),
                         dict(a=[0.25, None, 3], b=None))

    def test_splice_pairs_and_camera_summary(self):
        pairs = evaluate_flow.splice_pairs(['a', 'b', 'c'], 200, np.random.default_rng(0))
        self.assertEqual(sorted(pairs), [('a', 'b'), ('a', 'c'), ('b', 'a'), ('b', 'c'), ('c', 'a'), ('c', 'b')])
        self.assertEqual(len(set(evaluate_flow.splice_pairs(['a', 'b', 'c'], 4, np.random.default_rng(0)))), 4)
        self.assertEqual(evaluate_flow.splice_pairs(['a'], 200, np.random.default_rng(0)), [])
        summary = evaluate_flow.camera_summary([camera_rows(9, invalid={3}, cut={5}), camera_rows(10)])
        self.assertEqual((summary['pairs'], summary['valid_pairs'], summary['cut_pairs']), (19, 17, 1))
        self.assertAlmostEqual(summary['residual_median'], 0.2, places=6)

    def test_synthetic_check(self):
        with TemporaryDirectory() as folder:
            for i in range(3):
                cv2.imwrite(str(Path(folder) / f'{i}.png'), texture(20 + i))
            rows, summary = evaluate_flow.synthetic(folder, 2, CONFIG['evaluation']['synthetic'], SETTINGS)
        self.assertEqual((len(rows), summary['synthetic_n'], summary['synthetic_valid']), (2, 2, 2))
        self.assertLess(summary['synthetic_median_px'], 0.5)
        self.assertEqual((rows[0]['height'], rows[0]['width']), SHAPE)


def flow_config(folder, report_clips):
    """Config for the script tests: a tuning set of one synthetic GSR clip and a report set of `report_clips`."""
    folder = Path(folder)
    images, boxes = clip_images()
    rows = labelled(boxes)
    for name, count in (('tune', 1), ('report', report_clips)):
        for i in range(count):
            gsr_clip(folder / name, images, rows, f'SNGS-{990 + i}')
    (folder / 'source.json').write_text('{}', encoding='utf-8')
    spec = lambda name, use: dict(title=name, format='gsr', path=str(folder / name),
                                  source_json=str(folder / 'source.json'), split=name, use=use)
    config = dict(CONFIG, output=str(folder / 'flow'), datasets=dict(syn_tune=spec('tune', 'tuning'),
                                                                     syn_report=spec('report', 'report')),
                  evaluation=dict(CONFIG['evaluation'], output=str(folder / 'eval'), window=3,
                                  constant_from='syn_tune', targets_on='syn_report', false_alarms_on='syn_report'))
    path = folder / 'flow.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return path


def annotated_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [r for r in csv.DictReader(stream) if r['variant'] == 'annotated']


def main(module, *args):
    with mock.patch.object(sys, 'argv', ['script', *map(str, args)]), redirect_stdout(StringIO()):
        module.main()


class ScriptTest(unittest.TestCase):
    def test_flow_then_evaluation_on_a_partial_report_set(self):
        with TemporaryDirectory() as folder:
            config = flow_config(folder, 2)
            main(run_flow, '--config', config, '--limit', 1, '--workers', 1)
            run = next((Path(folder) / 'flow').iterdir())
            manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['complete'])
            self.assertEqual([(c['dataset'], c['clip'], c['pairs'], c['cuts']) for c in manifest['clips']],
                             [('syn_tune', 'SNGS-990', 7, 1), ('syn_report', 'SNGS-990', 7, 1)])
            main(evaluate_flow, '--run', run, '--config', config, '--cuts', '--workers', 1)
            report = next((Path(folder) / 'eval').iterdir())
            manifest = json.loads((report / 'manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['complete'])
            self.assertEqual(manifest['constant']['use'], 'tuning')
            rows = {r['dataset']: r for r in annotated_rows(report / 'summary.csv')}
            self.assertEqual((rows['syn_report']['clips'], rows['syn_report']['clips_total'],
                              rows['syn_report']['partial']), ('1', '2', '1'))
            # windows [1, 4] and [4, 7] of the player; the pair ending at frame 7 is a cut, so the second is lost
            self.assertEqual((rows['syn_tune']['coverage_num'], rows['syn_tune']['coverage_den']), ('1', '2'))
            self.assertEqual({v['status'] for k, v in manifest['targets'].items() if k in 'ABCDEFGHI'},
                             {'not_measured'})
            self.assertIsNone(manifest['targets']['judged_on']['targets'])
            self.assertEqual(set(manifest['files']), {'summary.csv', 'samples.csv', 'teams.csv'})

    def test_argument_checks(self):
        with TemporaryDirectory() as folder:
            config = flow_config(folder, 1)
            missing = Path(folder) / 'no_run'
            bad = Path(folder) / 'bad.yaml'
            spec = yaml.safe_load(config.read_text(encoding='utf-8'))
            spec['evaluation']['constant_from'] = 'syn_report'
            bad.write_text(yaml.safe_dump(spec), encoding='utf-8')
            for module, args in ((run_flow, ['--config', config, '--source', 'tracks', '--run', missing]),
                                 (run_flow, ['--config', config, '--workers', 0]),
                                 (evaluate_flow, ['--config', config, '--run', missing]),
                                 (evaluate_flow, ['--config', config, '--run', folder, '--workers', 0]),
                                 (evaluate_flow, ['--config', bad, '--run', folder]),
                                 (evaluate_flow, ['--config', config, '--run', folder, '--synthetic', 'nope'])):
                (Path(folder) / 'manifest.json').write_text('{}', encoding='utf-8')
                with self.assertRaises(SystemExit), mock.patch('sys.stderr', StringIO()):
                    main(module, *args)
            self.assertFalse((Path(folder) / 'flow').exists() or (Path(folder) / 'eval').exists())


class ConfigTest(unittest.TestCase):
    def test_targets_and_datasets(self):
        evaluation, datasets = CONFIG['evaluation'], CONFIG['datasets']
        self.assertEqual(sorted(CONFIG['targets']), list('ABCDEFGHI'))
        self.assertEqual({k: v['use'] for k, v in datasets.items()},
                         dict(gsr_train='tuning', gsr_valid='report', gsr_test='report'))
        self.assertEqual(datasets[evaluation['constant_from']]['use'], 'tuning')
        self.assertEqual(datasets[evaluation['targets_on']]['use'], 'report')
        self.assertEqual(datasets[evaluation['false_alarms_on']]['use'], 'report')
        self.assertEqual({v['use'] for v in evaluation['synthetic']['stills'].values()}, {'tuning', 'report'})


if __name__ == '__main__':
    unittest.main()
