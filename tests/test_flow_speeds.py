from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

from scripts.compare_flow_speeds import (frame_checks, histogram, quantile_row, read_samples, series_rows,
                                         window_speeds)

SPANS = {1: (10, 40), 2: (50, 70)}


def positions(period, **players):
    """One frame: period and {player: (x, y, detected)} from keyword lists like p7=(0, 0, True)."""
    return period, {int(k[1:]): v for k, v in players.items()}


class WindowTests(unittest.TestCase):
    def test_windows_from_each_period_start(self):
        frames = {10: positions(1, p7=(0.0, 0.0, True)), 20: positions(1, p7=(3.0, 4.0, True)),
                  30: positions(1, p7=(3.0, 4.0, False)), 40: positions(1, p7=(3.0, 5.0, True)),
                  50: positions(2, p7=(0.0, 0.0, True)), 60: positions(2, p7=(0.0, 6.0, True))}
        samples = window_speeds(frames, SPANS, 10, 1.0)
        self.assertEqual([(s[0], s[1]) for s in samples], [(1, 10), (1, 20), (1, 30), (2, 50)])
        self.assertEqual([s[3] for s in samples], [5.0, 0.0, 1.0, 6.0])
        self.assertEqual([s[4] for s in samples], [1, 0, 0, 1])

    def test_speed_over_window_seconds(self):
        frames = {10: positions(1, p7=(0.0, 0.0, True)), 20: positions(1, p7=(2.0, 0.0, True))}
        self.assertEqual(window_speeds(frames, {1: (10, 20)}, 10, 2.0)[0][3], 1.0)

    def test_missing_end_frame_or_player_gives_no_sample(self):
        frames = {10: positions(1, p7=(0.0, 0.0, True), p8=(1.0, 1.0, True)), 20: positions(1, p8=(1.0, 2.0, True)),
                  40: positions(1, p7=(9.0, 9.0, True))}
        samples = window_speeds(frames, SPANS, 10, 1.0)
        self.assertEqual([(s[1], s[2]) for s in samples], [(10, 8)])

    def test_end_frame_of_another_period_gives_no_sample(self):
        frames = {10: positions(1, p7=(0.0, 0.0, True)), 20: positions(2, p7=(1.0, 0.0, True))}
        self.assertEqual(window_speeds(frames, SPANS, 10, 1.0), [])

    def test_frame_checks(self):
        numbers = {n: 1 for n in range(10, 41) if n != 25}
        numbers.update({n: 2 for n in range(50, 71)})
        numbers.update({0: None, 45: None, 46: 1})
        checks = frame_checks(numbers, SPANS)
        self.assertEqual(checks['periods']['1'], dict(first=10, last=40, expected=31, present=30, missing=1,
                                                      largest_step=2, other_period=0))
        self.assertEqual(checks['periods']['2']['missing'], 0)
        self.assertEqual((checks['outside_periods'], checks['outside_with_period']), (3, 1))


class SummaryTests(unittest.TestCase):
    def test_quantile_row(self):
        row = quantile_row([0.0, 0.4, 1.0, 2.0, 8.0, 13.0], 0.5, 12.0)
        self.assertEqual(row['n'], 6)
        self.assertAlmostEqual(row['mean'], 24.4 / 6)
        self.assertAlmostEqual(row['median'], 1.5)
        self.assertAlmostEqual(row['p10'], 0.2)
        self.assertEqual((row['standing_share'], row['over_7_share'], row['too_fast_share']), (2 / 6, 2 / 6, 1 / 6))

    def test_quantile_row_without_values(self):
        row = quantile_row([], 0.5, 12.0)
        self.assertEqual(row['n'], 0)
        self.assertIsNone(row['median'])

    def test_histogram_bins_and_open_last_bin(self):
        bins = histogram([0.0, 0.1, 0.25, 0.3, 11.9, 30.0])
        self.assertEqual(len(bins), 48)
        self.assertEqual((bins[0]['low'], bins[0]['high'], bins[0]['count']), (0.0, 0.25, 2))
        self.assertEqual(bins[1]['count'], 2)
        self.assertEqual((bins[-1]['low'], bins[-1]['high'], bins[-1]['count']), (11.75, None, 2))
        self.assertAlmostEqual(sum(b['share'] for b in bins), 1.0)

    def test_histogram_without_values(self):
        bins = histogram([])
        self.assertEqual(sum(b['count'] for b in bins), 0)
        self.assertIsNone(bins[0]['share'])

    def test_series_rows(self):
        quantiles, bins = series_rows({('gsr', 'a', 'true'): [1.0, 3.0]}, 0.5, 12.0)
        self.assertEqual((quantiles[0]['series'], quantiles[0]['median']), ('true', 2.0))
        self.assertEqual(len(bins), 48)
        self.assertEqual(bins[4]['count'] + bins[12]['count'], 2)

    def test_read_samples_keeps_estimates_on_their_rows(self):
        columns = ['dataset', 'start', 'end', 'true', 'estimated', 'comp', 'uncomp']
        rows = [dict(dataset='gsr_valid', start=1, end=26, true=1.0, estimated=1, comp=1.5, uncomp=2.0),
                dict(dataset='gsr_valid', start=1, end=26, true=3.0, estimated=0, comp='', uncomp=''),
                dict(dataset='gsr_test', start=1, end=26, true=9.0, estimated=1, comp=9.5, uncomp=9.9)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'samples.csv'
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            part = read_samples(path, ['gsr_valid'])
        self.assertEqual(list(part), ['gsr_valid'])
        valid = part['gsr_valid']
        self.assertEqual((valid['true'], valid['true_estimated'], valid['comp'], valid['uncomp']),
                         ([1.0, 3.0], [1.0], [1.5], [2.0]))
        self.assertEqual(valid['windows'], {25})


if __name__ == '__main__':
    unittest.main()
