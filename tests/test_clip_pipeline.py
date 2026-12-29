import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from scripts.render_clip import display_setup
from sports_analyzer import clip_pipeline as cp
from sports_analyzer.clip import load_settings, read_yaml
from sports_analyzer.movement import BANDS

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = load_settings(read_yaml(ROOT / 'configs/clip.yaml'), ROOT)


class Tensor:
    def __init__(self, data):
        self.data = data

    def cpu(self):
        return self

    def numpy(self):
        return self.data


class Model:
    """Detector that finds nothing."""

    def predict(self, source, **kwargs):
        return [SimpleNamespace(boxes=SimpleNamespace(data=Tensor(np.empty((0, 6), np.float32)))) for _ in source]


class Tracker:
    def reset(self):
        pass

    def update(self, boxes, image):
        return np.empty((0, 8), np.float32)


def fake_pipeline():
    return cp.ClipPipeline(Model(), Tracker, dict(device='cpu', imgsz=64, confidence=0.1, nms=None, batch=4), [1, 2],
                           0, {'0': 'ball', '1': 'player', '2': 'referee'}, 'configs/bytetrack.yaml', {},
                           dict(settings=dict(roles={'player': 'player', 'referee': 'referee'})),
                           dict(render_every=1), 'cpu', ROOT)


def write_video(path, frames, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i % 255, np.uint8))
    writer.release()


def fake_root(folder, digest=None):
    """Root with clip.yaml, tracking.yaml, a weights file and its training manifest."""
    root = Path(folder)
    (root / 'configs').mkdir()
    (root / 'w').mkdir()
    (root / 'w/best.pt').write_bytes(b'weights')
    real = hashlib.sha256(b'weights').hexdigest()
    (root / 'w/manifest.json').write_text(json.dumps(dict(files=[dict(file='best.pt', sha256=digest or real)])))
    (root / 'configs/clip.yaml').write_text('tracking_config: configs/tracking.yaml\nupload: {max_seconds: 20}\n')
    (root / 'configs/tracking.yaml').write_text('weights: w/best.pt\nweights_manifest: w/manifest.json\n')
    return root


def item(n, closing=(), velocity=(2.0, 0.0)):
    players = [dict(id=7, tag='P1', team='left', role='player', velocity=velocity),
               dict(id=9, tag='P2', team='right', role='player', velocity=None)]
    return dict(frame=dict(frame=n, players=players, notes=['few people']),
                result=dict(players={7: dict(kind='carry_or_pass'), 9: dict(kind='free')}, texts={7: 'pass to P2'},
                            holder=7, notes=['few people', 'no ball']),
                closing=[dict(presser=a, target=b, time_to_reach=1.5) for a, b in closing])


class ClipPipelineTests(unittest.TestCase):
    def test_possession_uses_source_frames_and_clip_team_labels(self):
        stored = dict(tracks=np.array([[i, 7, 1, 0, 0, 20, 50, .9] for i in range(1, 11)]),
                      balls=np.array([[i, 9, 49, 11, 51, .9] for i in range(1, 7)]), shape=(100, 200))
        for team, key in [('left', 'team_1'), ('right', 'team_2')]:
            result = cp.clip_possession(stored, {7: 'player'}, {7: team}, 10, 10, 0, ROOT)
            self.assertEqual(result['coverage'], .6)
            self.assertEqual(result['team_shares'][key], 1)
        unknown = cp.clip_possession(stored, {7: 'player'}, {}, 10, 10, 0, ROOT)
        self.assertEqual(unknown['coverage'], 0)
        self.assertEqual(unknown['team_shares'], dict(team_1=None, team_2=None))
        self.assertIsNone(cp.clip_possession(stored, {7: 'player'}, {}, 10, 10, 1, ROOT))

    def test_clip_warnings_count_only_the_affected_frames(self):
        good, partial = item(1), item(2)
        partial['frame']['ground_mode'] = 'few_height'
        partial['frame']['players'][0]['team'] = None
        partial['both_teams'] = False
        notes = cp.clip_warnings([good, partial])
        for reason in ('No perspective fit', 'Players without a team', 'Fewer than two teams on the map'):
            self.assertIn(f'{reason} in 1 of 2 rendered frames', notes)

    def test_video_map_follows_the_space_setting(self):
        self.assertTrue(display_setup(ROOT / cp.CONFIG, ROOT)['video']['space'])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT / 'configs', root / 'configs')
            picture = read_yaml(ROOT / 'configs/picture.yaml')
            picture['drawing']['space'] = False
            (root / 'configs/picture.yaml').write_text(json.dumps(picture), encoding='utf-8')
            self.assertFalse(display_setup(root / cp.CONFIG, root)['video']['space'])

    def test_limits_from_config(self):
        self.assertEqual(cp.clip_limits(), dict(max_seconds=20, default_seconds=10, max_mib=50,
                                                formats=['mp4', 'mov', 'avi']))

    def test_missing_and_changed_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = fake_root(folder)
            (root / 'w/best.pt').unlink()
            with self.assertRaisesRegex(cp.ClipError, 'Missing file'):
                cp.load_clip_pipeline(root)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(cp.ClipError, 'does not match'):
                cp.load_clip_pipeline(fake_root(folder, '0' * 64))

    def test_missing_lap(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(cp, 'find_spec', return_value=None):
            with self.assertRaisesRegex(cp.ClipError, 'requirements-video.txt'):
                cp.load_clip_pipeline(fake_root(folder))

    def test_window(self):
        limits = dict(max_seconds=20)
        self.assertEqual(cp.window(25.0, 0.0, None, limits), (1, 500))
        self.assertEqual(cp.window(25.0, 2.0, 10, limits), (51, 250))
        self.assertEqual(cp.window(25.0, 0.0, 60, limits), (1, 500))
        with self.assertRaises(cp.ClipError):
            cp.window(25.0, -1.0, None, limits)

    def test_cut_numbers_from_one(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'v.mp4'
            write_video(path, 20, 10.0)
            self.assertEqual([n for n, _ in cp.cut(path, 5, 4)], [1, 2, 3, 4])

    def test_unreadable_short_and_empty_clips(self):
        with tempfile.TemporaryDirectory() as folder:
            bad, short, empty = (Path(folder) / f'{n}.mp4' for n in ('bad', 'short', 'empty'))
            bad.write_bytes(b'not a video')
            write_video(short, 10, 10.0)
            write_video(empty, 30, 10.0)
            with mock.patch('sports_analyzer.tracking.as_results', lambda boxes, shape: boxes):
                with self.assertRaisesRegex(cp.ClipError, 'could not be read'):
                    cp.analyse_clip(fake_pipeline(), bad)
                with self.assertRaisesRegex(cp.ClipError, 'shorter than 2 seconds'):
                    cp.analyse_clip(fake_pipeline(), short)
                with self.assertRaisesRegex(cp.ClipError, 'No players'):
                    cp.analyse_clip(fake_pipeline(), empty)

    def test_second_items(self):
        items = [item(n) for n in range(1, 60, 2)]
        self.assertEqual([items[i]['frame']['frame'] for i in cp.second_items(items, 25.0)], [1, 27, 51])

    def test_moment(self):
        m = cp.moment_of(item(26, closing=[(9, 7)]), 25.0, SETTINGS)
        self.assertEqual((m['time'], m['holder'], m['people']), (1.0, 'P1', 2))
        self.assertEqual(m['rows'][0], dict(tag='P1', team='left', role='player', kind='carry_or_pass',
                                            text='pass to P2', state='jogging'))
        self.assertEqual(m['rows'][1]['state'], '')
        self.assertEqual(m['closing'], [dict(by='P2', on='P1', seconds=1.5)])
        self.assertEqual(m['notes'], ['few people', 'no ball'])

    def test_closing_events_merge_short_gaps(self):
        pair = [(7, 9)]
        items = [item(1, pair), item(2, pair), item(3), item(4, pair), item(5), item(6), item(7), item(8, pair)]
        events = cp.closing_events(items, 25.0, 2)
        self.assertEqual([(e['time'], e['by'], e['on'], e['held_seconds']) for e in events],
                         [(0.0, 'P1', 'P2', 0.16), (0.28, 'P1', 'P2', 0.04)])

    def test_player_summary(self):
        items = [item(1, [(7, 9)]), item(2, velocity=(8.0, 0.0)), item(3, velocity=None)]
        rows = cp.player_summary(items, cp.closing_events(items, 25.0, 2), 25.0, SETTINGS)
        first, second = rows
        self.assertEqual((first['tag'], first['seconds_seen'], first['closes_down']), ('P1', 0.12, 1))
        self.assertEqual(sum(first[b] for b in BANDS), 1.0)
        self.assertEqual(first['jogging'], 0.5)
        self.assertEqual((second['top_state'], second['closed_down'], second['sprint']), (None, 1, 0.0))


if __name__ == '__main__':
    unittest.main()
