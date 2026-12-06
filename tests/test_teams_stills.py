from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from scripts.check_team_split_stills import (draw_sheet, load_run, read_boxes, sample_images, split_image, summarise,
                                             COLOURS)
from sports_analyzer.dataset_preparation import sha256

RED, BLUE = np.array([1.0, 0, 0, 0]), np.array([0, 0, 1.0, 0])
SHEET = dict(line_per_1000=2.5, min_line=3, min_width=200, jpeg_quality=90)


def record(image, boxes, source='s'):
    return dict(image=image, source=source, boxes=[dict(label=l, xyxy=list(x), score=s) for l, x, s in boxes])


def row(image, split, warning=0, footage='', boxes=8):
    return dict(image=image, split=split, warning=warning if split else '', footage=footage, person_boxes=boxes,
                boxes_with_feature=boxes)


class StillsTests(unittest.TestCase):
    def test_read_boxes(self):
        records = [record('a.jpg', [('person', (0, 0, 10, 20), 0.9), ('person', (1, 1, 5, 5), 0.2),
                                    ('sports ball', (2, 2, 3, 3), 0.9), ('referee', (5, 5, 9, 9), 0.25)]),
                   record('b.jpg', [])]
        boxes = read_boxes(records, ['person', 'referee'], 0.25)
        self.assertEqual(boxes, {'a.jpg': [(0, 0, 10, 20), (5, 5, 9, 9)], 'b.jpg': []})

    def test_load_run_checks_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'predictions.json').write_text(json.dumps({'images': [record('a.jpg', [])]}), encoding='utf-8')
            manifest = dict(predictions_sha256=sha256(folder / 'predictions.json'), dataset=dict(images=1))
            (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            self.assertEqual(len(load_run(folder)[1]), 1)
            (folder / 'manifest.json').write_text(json.dumps(dict(manifest, predictions_sha256='0')), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_run(folder)

    def test_split_image_per_box(self):
        features = [RED, RED + 0.01, None, BLUE, BLUE, RED, BLUE]
        groups, stats = split_image(features, 6, 0.2)
        self.assertIsNone(groups[2])
        self.assertEqual(groups[0], 0)
        self.assertEqual([groups[i] for i in (1, 5)], [0, 0])
        self.assertEqual([groups[i] for i in (3, 4, 6)], [1, 1, 1])
        self.assertEqual((stats['person_boxes'], stats['boxes_with_feature'], stats['split']), (7, 6, 1))
        self.assertEqual((stats['group_0'], stats['group_1'], stats['warning']), (3, 3, 0))

    def test_split_image_small_group_warns(self):
        _, stats = split_image([RED] * 9 + [BLUE], 6, 0.2)
        self.assertEqual((stats['smaller_group_share'], stats['warning']), (0.1, 1))

    def test_few_boxes_not_split(self):
        groups, stats = split_image([RED, BLUE, None], 6, 0.2)
        self.assertEqual(groups, [None, None, None])
        self.assertEqual((stats['split'], stats['boxes_with_feature'], stats['warning']), (0, 2, ''))

    def test_sample_images(self):
        rows = [row(f'{i:02d}.jpg', i % 3 != 0) for i in range(30)]
        first = sample_images(rows, 5, 7)
        self.assertEqual(first, sample_images(list(reversed(rows)), 5, 7))
        self.assertEqual(first, sorted(first))
        self.assertTrue(all(int(Path(p).stem) % 3 for p in first))
        self.assertEqual(len(sample_images(rows, 50, 7)), 20)

    def test_summarise_footage(self):
        rows = [row('a', 1, 1, 'real'), row('b', 0, footage='real', boxes=3), row('c', 1, 0, 'video_game')]
        summary = {r['group']: r for r in summarise('football', rows)}
        self.assertEqual(set(summary), {'all', 'footage=real', 'footage=video_game'})
        self.assertEqual((summary['all']['images'], summary['all']['images_split'], summary['all']['warnings']),
                         (3, 2, 1))
        self.assertEqual((summary['footage=real']['share_split'], summary['footage=real']['share_warning']), (0.5, 1.0))
        self.assertEqual([r['group'] for r in summarise('soccana', [dict(r, footage='') for r in rows])], ['all'])

    def test_draw_sheet(self):
        image = np.zeros((50, 100, 3), np.uint8)
        drawn, factor = draw_sheet(image, [(20, 10, 40, 40), (60, 10, 80, 40)], [0, None], SHEET, 'x')
        self.assertEqual(factor, 2)
        self.assertEqual(drawn.shape[1], 200)
        self.assertGreater(drawn.shape[0], 100)
        self.assertEqual(tuple(drawn[18, 60]), COLOURS[0])
        self.assertEqual(tuple(drawn[18, 140]), COLOURS[None])
        self.assertEqual(tuple(drawn[50, 60]), (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
