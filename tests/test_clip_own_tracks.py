import math
import unittest

import numpy as np

from scripts.evaluate_clip import flag_rows, matched_ids, out_of_set, own_rows, truth_set

SETTINGS = dict(radius=3.0, near_m=10.0)
# Track 1 left, 2 right, 3 right, 4 left; frame 10 now, frame 35 one second later.
POINTS = {10: {1: (0.0, 0.0), 2: (5.0, 0.0), 3: (20.0, 0.0), 4: (0.0, 4.0), 5: (6.0, 0.0)},
          35: {1: (0.0, 0.0), 2: (2.0, 0.0), 3: (20.0, 0.0), 4: (0.0, 4.0)}}
PEOPLE = {1: ('player', 'left'), 2: ('player', 'right'), 3: ('goalkeeper', 'right'), 4: ('player', 'left'),
          5: ('player', 'right'), 6: ('referee', None)}


class OwnTracksTests(unittest.TestCase):
    def test_truth_set(self):
        field = {k: t for k, (r, t) in PEOPLE.items() if t is not None}
        truth = truth_set(field, POINTS, 10, 25, 3.0, 10.0)
        self.assertEqual(set(truth), {frozenset((1, 2)), frozenset((2, 4))})
        self.assertEqual(truth[frozenset((1, 2))], dict(a=1, b=2, gap=5.0, positive=1))
        self.assertEqual(truth[frozenset((2, 4))]['positive'], 0)

    def test_out_of_set_reasons(self):
        reason = lambda a, b: out_of_set(a, b, PEOPLE, POINTS, 10, 25, 3.0, 10.0)
        self.assertEqual(reason(None, 2), 'no_match')
        self.assertEqual(reason(1, 6), 'not_field')
        self.assertEqual(reason(1, 4), 'teammates')
        self.assertEqual(reason(1, 3), 'distance')
        self.assertEqual(reason(1, 5), 'no_future')
        self.assertIsNone(reason(1, 2))
        self.assertEqual(out_of_set(1, 7, {**PEOPLE, 7: ('player', 'right')}, POINTS, 10, 25, 3.0, 10.0),
                         'no_position')

    def test_matched_ids_one_to_one(self):
        players = [dict(id=40, box=(0, 0, 10, 20)), dict(id=41, box=(1, 0, 11, 20)), dict(id=42, box=(50, 50, 60, 70))]
        rows = np.array([[10, 7, 0, 0, 0, 10, 20], [10, 8, 0, 100, 100, 110, 120]], float)
        self.assertEqual(matched_ids(players, rows, 0.5), {40: 7})
        self.assertEqual(matched_ids([], rows, 0.5), {})

    def test_flag_rows_and_summary(self):
        field = {k: t for k, (r, t) in PEOPLE.items() if t is not None}
        truth = truth_set(field, POINTS, 10, 25, 3.0, 10.0)
        mapping = {40: 1, 41: 2, 42: 4}.get
        flags = flag_rows({frozenset((40, 41)), frozenset((40, 42)), frozenset((40, 99))}, mapping, PEOPLE, truth,
                          POINTS, 10, 25, SETTINGS)
        self.assertEqual(sorted(f['reason'] for f in flags), ['in_set', 'no_match', 'teammates'])
        pairs = [dict(end=10, **truth[frozenset((1, 2))], matched=1, velocity=1, opponents=1, own=1,
                      annotated_velocity=1, annotated=0),
                 dict(end=10, **truth[frozenset((2, 4))], matched=1, velocity=0, opponents=0, own=0,
                      annotated_velocity=1, annotated=1)]
        row = own_rows(pairs, [dict(method='own', **f) for f in flags], 'own')
        self.assertEqual((row['pairs'], row['positives'], row['flagged'], row['flagged_in_set'], row['hits']),
                         (2, 1, 3, 1, 1))
        self.assertEqual((row['precision_in_set'], row['recall_all'], row['recall_covered']), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(row['precision_all'], 1 / 3)
        self.assertEqual((row['out_no_match'], row['out_teammates'], row['velocity_pairs']), (1, 1, 1))
        other = own_rows(pairs, [], 'annotated')
        self.assertEqual((other['hits'], other['flagged_in_set'], other['flagged']), (0, 1, 0))
        self.assertTrue(math.isnan(other['precision_all']))


if __name__ == '__main__':
    unittest.main()
