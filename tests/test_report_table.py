from pathlib import Path
import importlib.util
import unittest

spec = importlib.util.spec_from_file_location('report_table', Path(__file__).resolve().parents[1] / 'scripts/report_table.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

SETTINGS = {'report_confidence': .25, 'match_iou': .5, 'ball_centre_margin': 4}


def row(metric, value, group='all', dataset='shared_validation', imgsz='1280', variant='default', n=''):
    return {'run_id': 'r', 'dataset': dataset, 'model': 'combined', 'variant': variant, 'imgsz': imgsz,
            'group': group, 'metric': metric, 'value': value, 'n': n}


class ReportTableTests(unittest.TestCase):
    def test_one_row_per_group_with_wanted_metrics_only(self):
        rows = [row('ball_AP50', '0.5'), row('ball_recall_c0.25_iou0.5', '0.4', n='10'), row('ball_recall', '0.3'),
                row('ball_precision', '0.6'), row('ball_centre_recall_c0.25_m4px', '0.45'), row('images', '7'),
                row('referee_AP50', '0.2'), row('ball_AP50', '0.9', group='data_source=football'),
                row('ball_AP50', '0.1', group='split=train', dataset='football'),
                row('ball_AP50', '0.1', imgsz='1920'), row('ball_AP50', '0.1', variant='nms_free')]
        table = report.table(rows, 'football', SETTINGS, [640, 1280])
        self.assertEqual([(r['group'], r['imgsz']) for r in table], [('all', 1280), ('data_source=football', 1280)])
        first = table[0]
        self.assertEqual((first['ball_AP50'], first['ball_recall'], first['ball_n'], first['ball_precision']),
                         ('0.5', '0.4', '10', '0.6'))
        self.assertEqual((first['ball_centre_recall'], first['images'], first['referee_AP50']), ('0.45', '7', '0.2'))
        self.assertEqual(first['classes'], 'football')


if __name__ == '__main__':
    unittest.main()
