from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import csv
import json
import random
import sys
import unittest

import cv2
import numpy as np
import yaml

from scripts import show_flow as script
from sports_analyzer.dataset_preparation import sha256
from sports_analyzer.flow import CAMERA_COLUMNS, by_frame, speed

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(window=4, player_height_m=1.8, vertical_gain=2.0)
SHAPE = (192, 320)


def camera(last, cuts=(), invalid=(), shift=(0.0, 0.0), stats=None):
    """Camera rows of frames 2..last: the camera moves by `shift` px per pair; cut and invalid pairs get the identity.
    `stats` maps a frame to its hist_corr and grey_diff."""
    rows = []
    for f in range(2, last + 1):
        bad = f in cuts or f in invalid
        dx, dy = (0.0, 0.0) if bad else shift
        hist, grey = (stats or {}).get(f, (0.99, 2.0))
        rows.append([f, 1, 0, dx, 0, 1, dy, 500, 400, 380, 0.95, 0.3, hist, grey, int(f in cuts), int(not bad)])
    return np.array(rows, np.float32).reshape(-1, len(CAMERA_COLUMNS))


def frames(count, shape=SHAPE, seed=0):
    rng = np.random.default_rng(seed)
    return {f: cv2.GaussianBlur(rng.integers(0, 256, (*shape, 3), np.uint8), (5, 5), 0) for f in range(1, count + 1)}


def write_video(path, images, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, SHAPE[::-1])
    for _, image in sorted(images.items()):
        writer.write(image)
    writer.release()


def read_back(path):
    capture, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        out.append(image)
    capture.release()
    return out


def gsr_clip(folder, images, boxes):
    """GSR clip folder with PNG frames and player boxes {frame: {track: xyxy}}."""
    clip = Path(folder)
    (clip / 'img1').mkdir(parents=True)
    labels = dict(info=dict(game_id='0', seq_length=len(images), im_dir='img1', frame_rate=25), images=[],
                  annotations=[], categories=[dict(id=1, name='player')])
    for frame, image in images.items():
        cv2.imwrite(str(clip / 'img1' / f'{frame:06d}.png'), image)
        labels['images'].append(dict(image_id=str(frame), file_name=f'{frame:06d}.png', width=image.shape[1],
                                     height=image.shape[0], is_labeled=True, has_labeled_person=True))
        for track, (x1, y1, x2, y2) in boxes.get(frame, {}).items():
            labels['annotations'].append(dict(
                id=f'{frame}-{track}', image_id=str(frame), track_id=track, supercategory='object', category_id=1,
                attributes=dict(role='player', team='left', jersey=None),
                bbox_image=dict(x=x1, y=y1, w=x2 - x1, h=y2 - y1),
                bbox_pitch=dict(x_bottom_middle=0.0, y_bottom_middle=0.0)))
    (clip / 'Labels-GameState.json').write_text(json.dumps(labels), encoding='utf-8')
    return clip


def flow_file(run, dataset, clip, rows):
    path = run / dataset / f'{clip}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, camera=rows, motion=np.empty((0, 12), np.float32), shape=np.array(SHAPE))
    return dict(dataset=dataset, clip=clip, file=f'{dataset}/{clip}.npz', sha256=sha256(path))


def annotated_run(root, clips, complete=True):
    """Flow run of source annotated over GSR clips {name: (images, boxes, camera rows)} of dataset demo."""
    data, run = root / 'data', root / 'flow'
    records = []
    for name, (images, boxes, rows) in clips.items():
        gsr_clip(data / name, images, boxes)
        records.append(flow_file(run, 'demo', name, rows))
    manifest = dict(complete=complete, settings=dict(source='annotated'), sources=dict(demo=dict(path=str(data))),
                    clips=records)
    (run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return run


def video_run(root, images, tracks, rows, fps=10):
    """Flow run of source tracks over one video clip vid_a of dataset clips, with its tracking run."""
    tracking, run = root / 'tracking', root / 'flow'
    (tracking / 'clips').mkdir(parents=True)
    write_video(root / 'vid_a.mp4', images, fps)
    np.savez(tracking / 'clips' / 'vid_a.npz', tracks=np.array(tracks, np.float32),
             detections=np.empty((0, 7), np.float32), shape=np.array(SHAPE))
    (root / 'teams.yaml').write_text(yaml.safe_dump(dict(datasets=dict(clips=dict(format='video')))), encoding='utf-8')
    (tracking / 'manifest.json').write_text(json.dumps(dict(
        complete=True, teams_config=str(root / 'teams.yaml'), sources=dict(clips=dict(path=str(root))),
        clips=[dict(dataset='clips', clip='vid_a', video=str(root / 'vid_a.mp4'), file='clips/vid_a.npz')])),
        encoding='utf-8')
    record = flow_file(run, 'clips', 'vid_a', rows)
    (run / 'manifest.json').write_text(json.dumps(dict(
        complete=True, settings=dict(source='tracks'), tracking_run=str(tracking), sources=dict(clips={}),
        clips=[record])), encoding='utf-8')
    return run


def config(root, window=4):
    path = root / 'flow.yaml'
    path.write_text(yaml.safe_dump(dict(evaluation=dict(SETTINGS, window=window))), encoding='utf-8')
    return path


def main(*args):
    with mock.patch.object(sys, 'argv', ['show_flow.py', *map(str, args)]), redirect_stdout(StringIO()):
        script.main()


def only_run(output):
    runs = list(Path(output).iterdir())
    if len(runs) != 1:
        raise AssertionError(f'{len(runs)} run folders in {output}')
    return runs[0]


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def pair(clip, frame, cut=0, hist=0.99, grey=2.0):
    return dict(dataset='demo', clip=clip, frame=frame, cut=cut, hist_corr=hist, grey_diff=grey, tracked=400,
                inlier_share=0.95)


class CutTest(unittest.TestCase):
    def test_flagged_sample_in_order_and_numbered(self):
        pairs = [pair('b', 7, 1), pair('a', 9, 1), pair('a', 3, 1), pair('a', 4), pair('b', 2, 1), pair('c', 5, 1)]
        everything = script.flagged_sample(pairs, 200, 0)
        self.assertEqual([(p['number'], p['clip'], p['frame']) for p in everything],
                         [(1, 'a', 3), (2, 'a', 9), (3, 'b', 2), (4, 'b', 7), (5, 'c', 5)])
        flagged = sorted((p for p in pairs if p['cut']), key=script.order)
        expected = sorted(random.Random(3).sample(flagged, 2), key=script.order)
        drawn = script.flagged_sample(list(reversed(pairs)), 2, 3)
        self.assertEqual([(p['clip'], p['frame']) for p in drawn], [(p['clip'], p['frame']) for p in expected])
        self.assertEqual([p['number'] for p in drawn], [1, 2])
        self.assertEqual(drawn, script.flagged_sample(pairs, 2, 3))

    def test_sheet_names(self):
        pairs = script.flagged_sample([pair('a', f, 1) for f in range(2, 2 + script.PER_SHEET + 1)], 200, 0)
        self.assertEqual({p['sheet'] for p in pairs[:script.PER_SHEET]}, {'sheets/flagged_001.jpg'})
        self.assertEqual(pairs[-1]['sheet'], 'sheets/flagged_002.jpg')

    def test_candidates_lowest_correlation_and_highest_change(self):
        pairs = [pair('a', 2, hist=0.2, grey=1), pair('a', 3, cut=1, hist=0.1, grey=90),
                 pair('a', 4, hist=0.5, grey=40), pair('b', 2, hist=0.9, grey=30), pair('b', 3, hist=0.95, grey=1),
                 pair('b', 4, hist=0.4, grey=2)]
        found = script.candidates(pairs, 2)
        self.assertEqual([(p['number'], p['clip'], p['frame'], p['why']) for p in found],
                         [(1, 'a', 2, 'hist_corr'), (2, 'a', 4, 'grey_diff'), (3, 'b', 2, 'grey_diff'),
                          (4, 'b', 4, 'hist_corr')])
        found = script.candidates(pairs, 3)
        self.assertEqual([p['why'] for p in found], ['hist_corr', 'both', 'grey_diff', 'both'])
        self.assertEqual(found[-1]['sheet'], 'sheets/candidates_001.jpg')
        self.assertEqual(script.candidates(pairs, 0), [])

    def test_pair_rows(self):
        rows = script.pair_rows(dict(dataset='demo', clip='a'), camera(4, cuts=(3,), stats={3: (0.12345, 55.554)}))
        self.assertEqual(rows[1], dict(dataset='demo', clip='a', frame=3, cut=1, hist_corr=0.1235, grey_diff=55.55,
                                       tracked=400, inlier_share=0.95))
        self.assertEqual([r['frame'] for r in rows], [2, 3, 4])

    def test_tile_and_sheet(self):
        before = script.fit(np.zeros((90, 100, 3), np.uint8))
        self.assertEqual(before.shape, (script.TILE[1], script.TILE[0], 3))
        made = script.tile(before, before, ['one', 'two'])
        self.assertEqual(made.shape, (script.TILE[1] + 58, 2 * script.TILE[0] + 4, 3))
        # white text on the dark band
        self.assertEqual(made[script.TILE[1]:].max(), 255)
        # two rows of two tiles, the last one blank, with 10 px gaps
        self.assertEqual(script.sheet([made] * 3).shape, (2 * made.shape[0] + 10, 2 * made.shape[1] + 10, 3))


class LabelTest(unittest.TestCase):
    def write(self, folder, labels, name='cuts.csv'):
        path = Path(folder) / name
        rows = [dict(number=i, dataset='demo', clip='a', frame=i + 1, label=label) for i, label in enumerate(labels, 1)]
        script.write_rows(path, rows, ['number', 'dataset', 'clip', 'frame', 'label'])
        return path

    def test_summary(self):
        with TemporaryDirectory() as folder:
            rows = script.read_labels(self.write(folder, ['cut', ' Transition', 'none', 'cut', 'cut']))
            near = script.read_labels(self.write(folder, ['none', 'transition', 'none'], 'candidates.csv'))
        result = script.label_summary(rows, near)
        self.assertEqual(result['counts'], dict(cut=3, transition=1, none=1))
        self.assertEqual((result['labelled'], result['real'], result['share_real'], result['share_hard_cuts']),
                         (5, 4, 0.8, 0.6))
        self.assertEqual(result['candidates'], dict(labelled=3, counts=dict(cut=0, transition=1, none=2), missed=1,
                                                    missed_hard_cuts=0))
        self.assertNotIn('candidates', script.label_summary(rows))

    def test_refuses_missing_and_unknown_labels(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, r'rows 2, 4 have no label'):
                script.read_labels(self.write(folder, ['cut', '', 'none', 'fade']))
            with self.assertRaises(ValueError):
                script.read_labels(self.write(folder, []))


class MovementTest(unittest.TestCase):
    def test_estimates_without_the_camera(self):
        # The camera pans 2 px per pair, track 1 moves 3 px per frame in the image, track 2 only from frame 3.
        rows = by_frame(camera(12, shift=(2.0, 0.0)))
        boxes = {f: {1: (100 + 3 * f, 50, 120 + 3 * f, 50 + 40 + f), **({2: (10, 10, 20, 50)} if f >= 3 else {})}
                 for f in range(1, 13)}
        found = script.estimates(rows, boxes, 6, SETTINGS, 0.4)
        self.assertEqual(sorted(found), [1])
        vector, metres = found[1]
        np.testing.assert_allclose(vector, [12 - 8, 4], atol=1e-5)
        height = np.mean([40 + f for f in range(2, 7)])
        self.assertAlmostEqual(metres, float(speed(vector, height, 0.4, 1.8, 2.0)[0]), places=5)
        self.assertEqual(sorted(script.estimates(rows, boxes, 7, SETTINGS, 0.4)), [1, 2])
        self.assertEqual(script.estimates(rows, boxes, 4, SETTINGS, 0.4), {})

    def test_no_estimate_over_a_cut_or_an_invalid_pair(self):
        boxes = {f: {1: (10, 10, 20, 50)} for f in range(1, 13)}
        rows = by_frame(camera(12, cuts=(8,), invalid=(4,)))
        self.assertEqual([f for f in range(5, 13) if script.estimates(rows, boxes, f, SETTINGS, 0.4)], [12])

    def test_shots(self):
        self.assertEqual(script.shots(camera(6, cuts=(3, 5))), {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2})

    def test_frame_items(self):
        rows = by_frame(camera(4, cuts=(3,), invalid=(4,), shift=(2.5, -1.0)))
        self.assertEqual(script.frame_items(1, rows, 0, SHAPE, 0.4)[0][0], 'f1  shot 0  first frame')
        self.assertEqual(script.frame_items(2, rows, 0, SHAPE, 0.4)[0][0], 'f2  shot 0  camera +2.5 -1.0 px')
        self.assertEqual(script.frame_items(3, rows, 1, SHAPE, 0.4)[1][0], 'CUT')
        self.assertEqual(script.frame_items(4, rows, 1, SHAPE, 0.4)[1][0], 'no estimate')

    def test_draw_movement(self):
        image = np.full((*SHAPE, 3), (40, 140, 40), np.uint8)
        drawn = script.draw_movement(image, {1: (100, 50, 120, 100), 2: (200, 50, 220, 100)},
                                     {1: (np.array([-40.0, 0.0]), 3.0)}, [('f9', script.WHITE)])
        band = drawn.shape[0] - SHAPE[0]
        self.assertGreater(band, 0)
        canvas = drawn[band:]
        # the arrow runs left of the feet point (110, 100), the dot sits on (210, 100)
        self.assertGreater(canvas[100, 90].min(), 200)
        self.assertGreater(canvas[100, 210].min(), 200)
        self.assertEqual(canvas[100, 160].tolist(), [40, 140, 40])


class MainTest(unittest.TestCase):
    def test_cuts_on_image_clips(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            stats = {4: (0.3, 50.0), 6: (0.8, 30.0)}
            run = annotated_run(root, {'SNGS-001': (frames(6), {}, camera(6, cuts=(4,), stats=stats)),
                                       'SNGS-002': (frames(5, seed=1), {}, camera(5, stats={3: (0.6, 3.0)}))})
            main('--run', run, '--config', config(root), '--output', root / 'out', '--cuts', '--candidates', 1)
            out = only_run(root / 'out')
            cuts, near = read_csv(out / 'cuts.csv'), read_csv(out / 'candidates.csv')
            self.assertEqual([(r['number'], r['clip'], r['frame'], r['hist_corr'], r['sheet'], r['label'])
                              for r in cuts], [('1', 'SNGS-001', '4', '0.3', 'sheets/flagged_001.jpg', '')])
            self.assertEqual([(r['clip'], r['frame'], r['why']) for r in near],
                             [('SNGS-001', '6', 'grey_diff'), ('SNGS-002', '3', 'hist_corr')])
            self.assertEqual(list(cuts[0]), script.CUT_COLUMNS)
            self.assertEqual(list(near[0]), script.CANDIDATE_COLUMNS)
            for name in ('flagged_001.jpg', 'candidates_001.jpg'):
                self.assertEqual(cv2.imread(str(out / 'sheets' / name)).shape[1], 2 * (2 * script.TILE[0] + 4) + 10)
            manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['complete'])
            self.assertEqual({k: manifest['cuts'][k] for k in ('clips', 'pairs', 'flagged', 'sampled', 'candidates')},
                             dict(clips=2, pairs=9, flagged=1, sampled=1, candidates=2))
            self.assertEqual(sorted(manifest['files']), ['candidates.csv', 'cuts.csv', 'sheets/candidates_001.jpg',
                                                         'sheets/flagged_001.jpg'])
            self.assertEqual(manifest['flow_run']['manifest_sha256'], sha256(run / 'manifest.json'))
            self.assertEqual(sorted(manifest['code_sha256']), ['scripts/show_flow.py', 'sports_analyzer/flow.py'])
            self.assertEqual(manifest['definitions']['labels'], script.LABELS)
            for name in ('manifest.json', 'cuts.csv', 'candidates.csv'):
                self.assertNotIn(b'\r', (out / name).read_bytes())

    def test_labels_without_frames(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = annotated_run(root, {'SNGS-001': (frames(3), {}, camera(3, cuts=(2, 3)))})
            labels = root / 'cuts.csv'
            script.write_rows(labels, [dict(number=1, dataset='demo', clip='SNGS-001', frame=2, label='cut'),
                                       dict(number=2, dataset='demo', clip='SNGS-001', frame=3, label='none')],
                              script.CUT_COLUMNS)
            with mock.patch.object(script, 'frame_source', side_effect=AssertionError('frames read')):
                main('--run', run, '--config', config(root), '--output', root / 'out', '--labels', labels)
            out = only_run(root / 'out')
            result = json.loads((out / 'cut_check.json').read_text(encoding='utf-8'))
            self.assertEqual((result['real'], result['share_real'], result['share_hard_cuts']), (1, 0.5, 0.5))
            manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['labels']['sha256'], sha256(labels))
            self.assertEqual(sorted(manifest['files']), ['cut_check.json'])
            script.write_rows(labels, [dict(number=1, dataset='demo', clip='SNGS-777', frame=2, label='cut')],
                              script.CUT_COLUMNS)
            with self.assertRaises(ValueError):
                main('--run', run, '--config', config(root), '--output', root / 'out2', '--labels', labels)
            self.assertFalse((root / 'out2').exists())

    def test_overlay_and_cuts_on_a_video(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            # track 1 on every frame walks 2 px right per frame, track 2 only on frames 1 to 6
            tracks = [(f, 1, 0, 100 + 2 * f, 60, 120 + 2 * f, 120, 0.9) for f in range(1, 13)]
            tracks += [(f, 2, 0, 200, 60, 220, 120, 0.9) for f in range(1, 7)]
            run = video_run(root, frames(12), tracks, camera(12, cuts=(9,)))
            main('--run', run, '--config', config(root), '--output', root / 'out', '--overlay', '--clips', 'vid_a',
                 '--cuts')
            out = only_run(root / 'out')
            manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            # windows of 4 pairs end at frames 5 to 8 before the cut: 4 arrows of track 1, 2 of track 2
            self.assertEqual({k: manifest['videos'][0][k] for k in ('frames', 'fps', 'arrows', 'file')},
                             dict(frames=12, fps=10, arrows=6, file='videos/clips/vid_a.mp4'))
            video = read_back(out / 'videos/clips/vid_a.mp4')
            self.assertEqual(len(video), 12)
            self.assertEqual(video[0].shape, (26 + SHAPE[0], SHAPE[1], 3))
            self.assertEqual([(r['frame'], r['sheet']) for r in read_csv(out / 'cuts.csv')],
                             [('9', 'sheets/flagged_001.jpg')])
            self.assertTrue((out / 'sheets/flagged_001.jpg').is_file())
            self.assertEqual(manifest['flow_run']['source'], 'tracks')

    def test_videos_drawn_with_the_seed(self):
        jobs = [dict(dataset=d, clip=c) for d in ('x', 'y') for c in ('a', 'b', 'c', 'd')]
        chosen = script.overlay_jobs(jobs, 2, 5)
        self.assertEqual(len(chosen), 4)
        self.assertEqual([j['clip'] for j in chosen if j['dataset'] == 'x'],
                         sorted(random.Random(5).sample(['a', 'b', 'c', 'd'], 2)))
        self.assertEqual(script.overlay_jobs(jobs, None, 5), jobs)

    def test_argument_checks_before_the_run_folder(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = annotated_run(root, {'SNGS-001': (frames(3), {}, camera(3))})
            out = root / 'out'
            calls = [['--run', run], ['--run', run, '--overlay'], ['--run', run, '--cuts', '--clips', 'SNGS-404'],
                     ['--run', run, '--cuts', '--datasets', 'other'], ['--run', run, '--cuts', '--sample', 0],
                     ['--run', run, '--candidate-labels', root / 'x.csv'], ['--run', run, '--labels', root / 'x.csv']]
            for args in calls:
                with self.subTest(args=args), mock.patch('sys.stderr', StringIO()), self.assertRaises(SystemExit):
                    main(*args, '--config', config(root), '--output', out)
            self.assertFalse(out.exists())
            manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
            (run / 'manifest.json').write_text(json.dumps(dict(manifest, complete=False)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'not complete'):
                main('--run', run, '--config', config(root), '--output', out, '--cuts')
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
