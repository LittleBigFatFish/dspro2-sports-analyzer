from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import sys

from sports_analyzer.annotations.yolo import Box
from sports_analyzer.comparison import audit_fingerprint, model_entries, view_digest
from sports_analyzer.evaluation import PRED_MAPPING, remap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
scoring = import_module('score_comparison')
review = import_module('review_ball_errors')


class EvaluationProtocolTests(TestCase):
    def test_external_checkpoint_and_missing_checkpoint(self):
        with TemporaryDirectory() as base, TemporaryDirectory() as external:
            path = Path(external) / 'best.pt'
            path.touch()
            self.assertEqual(list(model_entries({'combined': path}, Path(base))), [('combined', path)])
            with self.assertRaisesRegex(FileNotFoundError, 'broken'):
                list(model_entries({'broken': 'missing.pt'}, Path(base)))

    def test_taxonomy_merge_keeps_duplicate_and_absent_class_counts(self):
        xyxy = (0, 0, 10, 10)
        truth = {'a': [Box('referee', xyxy), Box('ball', (12, 12, 15, 15))]}
        raw = [Box('player', xyxy, .9), Box('referee', xyxy, .8)]
        settings = dict(report_confidence=.25, match_iou=.5, ball_centre_margin=4,
                        ap_iou=[.5], grid_iou=[.5], grid_confidence=[.25], ball_size_edges=[8, 16])
        specific = {label: label for label in ('ball', 'player', 'referee')}
        for labels, gt_map, pred_map in [
            (('ball', 'person'), scoring.GT_MAPPING, PRED_MAPPING),
            (tuple(specific), specific, specific),
        ]:
            scores = scoring.score_images(truth, {'a': remap(raw, pred_map, False)}, {'a': (32, 32)},
                                          {}, 32, [.5], .5, [8, 16], 4, labels, gt_map)
            rows = {r['metric']: r['value'] for r in scoring.group_metrics(scores, ['a'], settings | {'labels': labels})}
            self.assertEqual((rows['micro_TP'], rows['micro_FP'], rows['micro_FN']), (1, 1, 1))
            self.assertEqual(rows['micro_F1'], .5)
            self.assertEqual(rows['ball_AP50'], 0)
            if 'player' in labels:
                self.assertIsNone(rows['player_AP50'])
                self.assertEqual(rows['player_FP'], 1)

    def test_ball_error_partition(self):
        truth = [Box('ball', (0, 0, 10, 10)), Box('ball', (20, 20, 30, 30)), Box('ball', (40, 40, 50, 50))]
        pred = [Box('ball', truth[0].xyxy, .9), Box('ball', truth[0].xyxy, .8),
                Box('ball', (27, 27, 37, 37), .6), Box('ball', (60, 60, 70, 70), .5)]
        self.assertEqual([status for status, _, _ in review.ball_errors(truth, pred, .25, .5)],
                         ['true_positive', 'duplicate', 'localization_fp', 'background_fp', 'localization_fn', 'missed'])

    def test_protocol_rejects_duplicate_models_and_mixed_settings(self):
        base = dict(model='combined', dataset={'name': 'shared', 'view_sha256': 'hash'},
                    imgsz=1280, confidence=.001, device='0')
        other = base | {'model': 'pretrained'}
        scoring.validate_protocol_runs([(None, base), (None, other)])
        with self.assertRaisesRegex(ValueError, 'one run per model'):
            scoring.validate_protocol_runs([(None, base), (None, base)])
        with self.assertRaisesRegex(ValueError, 'same dataset view'):
            scoring.validate_protocol_runs([(None, base), (None, other | {'imgsz': 640})])

    def test_view_and_audit_fingerprint(self):
        records = [{'image': 'a', 'image_sha256': 'x'}, {'image': 'b', 'image_sha256': 'y'}]
        self.assertEqual(view_digest(records), view_digest(records[::-1]))
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'images.csv').write_text('images')
            with self.assertRaises(FileNotFoundError):
                audit_fingerprint(path)
            boxes = path/'boxes.csv'
            boxes.write_text('boxes')
            baseline = audit_fingerprint(path)
            boxes.write_text('changed')
            self.assertNotEqual(baseline, audit_fingerprint(path))
