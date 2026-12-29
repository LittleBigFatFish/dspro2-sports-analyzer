from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import unittest

import numpy as np
from PIL import Image

from scripts.analyze_picture import suggester
from sports_analyzer.annotations.yolo import Box
from sports_analyzer.picture_pipeline import (Pipeline, PipelineError, analyse_picture, checked, distance_views,
                                              fixed_settings, load_pipeline, player_rows, read_settings, rows_csv, slide_png, to_bgr)

ROOT = Path(__file__).resolve().parents[1]
GRASS, RED, BLUE = (40, 140, 40), (0, 0, 220), (220, 0, 0)


class FakeDetector:
    def __init__(self, boxes):
        self.boxes, self.calls = boxes, []

    def predict_image(self, image, imgsz, confidence):
        self.calls.append((image.mode, image.size, imgsz, confidence))
        return [Box(*b) for b in self.boxes if b[2] >= confidence], {'predict_call_ms': 1.0}


def scene():
    """Grass picture with four red and four blue shirts, players lower in the picture taller, and a ball."""
    image = np.full((720, 1280, 3), GRASS, np.uint8)
    boxes = []
    for i, kit in enumerate([RED, BLUE] * 4):
        x, y, h = 100 + 140 * i, 200 + 50 * (i % 4), 80 + 12 * (i % 4)
        image[y:y + h, x:x + h // 2] = kit
        boxes.append(('player', (x, y, x + h // 2, y + h), 0.9))
    return image, boxes + [('ball', (300, 420, 310, 430), 0.15), ('player', (0, 0, 40, 100), 0.05)]


def pipeline(detector):
    config, settings, loaded = read_settings(ROOT)
    return Pipeline(detector, None, loaded['depth_config'], 'cpu', settings, loaded['tracking_config']['detector'],
                    *suggester(config), loaded['analytics_config']['pitch']['radius'], config['drawing'], ROOT)


def frame(players, ball=None):
    return dict(players=[dict(id=i, team=t, role=r, position=(i, 0.0), box=(0, 0, 1, 1)) for i, t, r in players],
                ball=ball, ball_box=None, notes=[])


class RowTests(unittest.TestCase):
    def test_rows_follow_the_table_groups_with_holder_first(self):
        players = frame([(1, 'left', 'player'), (2, 'right', 'player'), (3, 'right', 'player'),
                         (4, None, 'goalkeeper'), (5, None, 'referee')])
        texts = {i: f'text {i}' for i in range(1, 6)}
        rows = player_rows(players, texts, {3: 'pass', 2: 'show'}, holder=3)
        self.assertEqual([r['tag'] for r in rows], ['P3', 'P2', 'P1', 'P4', 'P5'])
        self.assertEqual(rows[0], dict(tag='P3', team='right', role='player', kind='pass', text='text 3'))
        self.assertEqual((rows[3]['team'], rows[4]['kind']), ('', ''))
        self.assertEqual([r['tag'] for r in player_rows(players, texts)], ['P1', 'P2', 'P3', 'P4', 'P5'])

    def test_csv_and_png(self):
        rows = [dict(tag='P1', team='left', role='player', kind='free', text='free, nearest opponent P2 at 8 m')]
        self.assertEqual(rows_csv(rows).decode(), 'tag,team,role,kind,text\nP1,left,player,free,'
                                                  '"free, nearest opponent P2 at 8 m"\n')
        slide = np.zeros((4, 6, 3), np.uint8)
        slide[..., 2] = 255
        png = slide_png(slide)
        self.assertTrue(png.startswith(b'\x89PNG'))
        self.assertEqual(to_bgr(Image.new('RGB', (6, 4), 'red')).tolist(), slide.tolist())


class SettingsTests(unittest.TestCase):
    def test_fixed_settings_come_from_the_configs(self):
        _, settings, loaded = read_settings(ROOT)
        self.assertEqual(fixed_settings(ROOT), dict(imgsz=loaded['tracking_config']['detector']['imgsz'],
                                                    person_confidence=settings['confidence'],
                                                    ball_confidence=settings['ball_confidence']))


class WeightTests(unittest.TestCase):
    def test_missing_and_changed_weights_give_a_plain_error(self):
        with TemporaryDirectory() as folder:
            weights, manifest = Path(folder) / 'best.pt', Path(folder) / 'manifest.json'
            with self.assertRaisesRegex(PipelineError, 'Missing file: .*best.pt'):
                checked(weights, manifest)
            weights.write_bytes(b'weights')
            with self.assertRaisesRegex(PipelineError, 'Missing file: .*manifest.json'):
                checked(weights, manifest)
            manifest.write_text(json.dumps(dict(files=[dict(file='best.pt', sha256='0' * 64)])), encoding='utf-8')
            with self.assertRaisesRegex(PipelineError, 'does not match its manifest'):
                checked(weights, manifest)
            digest = sha256(b'weights').hexdigest()
            manifest.write_text(json.dumps(dict(files=[dict(file='best.pt', sha256=digest)])), encoding='utf-8')
            self.assertEqual(checked(weights, manifest), digest)

    def test_load_without_weights_stops_before_any_model(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / 'configs').mkdir()
            shutil.copy(ROOT / 'configs/picture.yaml', Path(folder) / 'configs/picture.yaml')
            with self.assertRaisesRegex(PipelineError, 'Missing file: .*best.pt'):
                load_pipeline(folder)
            with self.assertRaisesRegex(PipelineError, 'Missing config'):
                load_pipeline(Path(folder) / 'none')


class DistanceTests(unittest.TestCase):
    def test_distances_use_ground_metres_and_exclude_referees_and_unplaced_players(self):
        from unittest.mock import patch
        scene_frame = frame([(1, 'left', 'player'), (2, 'right', 'player'), (3, None, 'referee'),
                             (4, None, 'player'), (5, 'right', 'player')])
        for p, xy in zip(scene_frame['players'], [(0, 0), (3, 4), (0, 0), (0.1, 0), None]):
            p['position'] = xy
        style = {'space': True}
        canvas = np.zeros((4, 6, 3), np.uint8)
        with patch('sports_analyzer.picture_pipeline.draw_picture', return_value=canvas) as photo, \
                patch('sports_analyzer.picture_pipeline.draw_map', return_value=canvas) as ground:
            view = distance_views(canvas, scene_frame, style, ROOT)
        rows = view['rows']
        self.assertEqual([row['Player'] for row in rows], ['P1', 'P2', 'P4', 'P5'])
        self.assertEqual([row['Nearest opponent'] for row in rows], ['P2', 'P1', None, None])
        self.assertEqual([row['Estimated distance (m)'] for row in rows], [5.0, 5.0, None, None])
        self.assertEqual(photo.call_args.args[2], [(1, 2, 'nearest')])
        self.assertEqual(ground.call_args.args[1], photo.call_args.args[2])
        self.assertFalse(ground.call_args.args[2]['space'])
        self.assertTrue(style['space'])

    def test_no_usable_player(self):
        self.assertIsNone(distance_views(None, frame([]), {}, ROOT))
        self.assertIsNone(distance_views(None, frame([(1, None, 'referee')]), {}, ROOT))


class AnalyseTests(unittest.TestCase):
    def test_one_picture_to_rows_slide_settings_and_seconds(self):
        image, boxes = scene()
        detector = FakeDetector(boxes)
        result = analyse_picture(pipeline(detector), image, 'upload.jpg')
        settings = fixed_settings(ROOT)
        self.assertEqual(detector.calls, [('RGB', (1280, 720), settings['imgsz'],
                                           min(settings['person_confidence'], settings['ball_confidence']))])
        self.assertEqual(result['settings'], settings)
        for key in ('photo', 'ground'):
            self.assertTrue(result['distances'][key].startswith(b'\x89PNG'))
        self.assertEqual(len(result['distances']['rows']), 8)
        self.assertEqual(len(result['rows']), 8)
        self.assertEqual({r['team'] for r in result['rows']}, {'left', 'right'})
        self.assertEqual(sorted(r['tag'] for r in result['rows']), sorted(f'P{i}' for i in range(1, 9)))
        self.assertTrue(all(r['text'] and r['kind'] for r in result['rows']))
        self.assertEqual(result['notes'], result['frame']['notes'])
        self.assertEqual(result['slide'].shape, (1080, 1920, 3))
        self.assertEqual(set(result['seconds']), {'detector', 'depth', 'rules_and_drawing', 'total'})
        self.assertEqual(result['frame']['ball_box'], (300.0, 420.0, 310.0, 430.0))
        self.assertEqual(set(result['texts']), set(range(1, 9)))

    def test_space_setting_changes_only_the_map_of_the_slide(self):
        image, boxes = scene()
        p = pipeline(FakeDetector(boxes))
        before = {k: v for k, v in p.style.items() if not k.startswith('space')}
        off = analyse_picture(replace(p, style=dict(p.style, space=False)), image, 'upload.jpg')['slide']
        self.assertTrue(np.array_equal(off, analyse_picture(replace(p, style=before), image, 'upload.jpg')['slide']))
        on = analyse_picture(p, image, 'upload.jpg')['slide']
        ys, xs = np.nonzero((on != off).any(2))
        self.assertGreater(len(ys), 0)
        self.assertGreater(xs.min(), p.style['slide']['width'] * p.style['slide']['left'])
        self.assertLess(ys.max(), p.style['slide']['height'] * (p.style['slide']['map_share'] + 0.1))


if __name__ == '__main__':
    unittest.main()
