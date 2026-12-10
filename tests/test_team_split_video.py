from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import pickle
import unittest

import cv2
import numpy as np
import yaml

from scripts import check_team_split_video as video, run_tracking
from sports_analyzer.tracking import read_video

ROOT = Path(__file__).resolve().parents[1]
TEAMS = yaml.safe_load((ROOT / 'configs/teams.yaml').read_text(encoding='utf-8'))
SHEET = dict(line_per_1000=2.5, min_line=3, min_width=64, jpeg_quality=92, label_scale=0.4)
# BGR shirt colours: two teams and a black referee.
SHIRTS = {'red': (0, 0, 200), 'blue': (200, 0, 0), 'black': (10, 10, 10)}


def rows(frames, tracks):
    """Track rows frame, track, class 0, box, score for (track, xyxy) pairs on every given frame."""
    return np.array([[f, t, 0, *xyxy, 0.9] for f in frames for t, xyxy in tracks], np.float32)


def pitch(people, size=(240, 400)):
    """Green frame with a shirt-coloured box per (xyxy, colour name)."""
    image = np.zeros((*size, 3), np.uint8)
    image[:] = (40, 160, 40)
    for (x1, y1, x2, y2), colour in people:
        image[int(y1):int(y2), int(x1):int(x2)] = SHIRTS[colour]
    return image


class VideoReadTest(unittest.TestCase):
    def test_read_video_in_order_from_frame_one(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'clip.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (32, 24))
            for value in (20, 60, 100, 140, 180):
                writer.write(np.full((24, 32, 3), value, np.uint8))
            writer.release()
            read = list(read_video(path, ahead=2))
            self.assertEqual([f for f, _ in read], [1, 2, 3, 4, 5])
            self.assertEqual(read[0][1].shape, (24, 32, 3))
            np.testing.assert_allclose([image.mean() for _, image in read], [20, 60, 100, 140, 180], atol=4)
            with self.assertRaises(FileNotFoundError):
                list(read_video(Path(folder) / 'missing.mp4'))

    def test_counted_keeps_frame_sizes(self):
        seen = []
        frames = [(1, np.zeros((4, 6, 3))), (2, np.zeros((4, 6, 3)))]
        self.assertEqual([f for f, _ in run_tracking.counted(iter(frames), seen)], [1, 2])
        self.assertEqual(seen, [(1, (4, 6)), (2, (4, 6))])

    def test_video_files_of_one_split_and_sport(self):
        gt = dict(train_videos=[['football/v_t_c001']], nframes={'football/v_b_c002': 75, 'football/v_a_c001': 120},
                  test_videos=[['football/v_b_c002', 'basketball/v_x_c001', 'football/v_a_c001']])
        spec = dict(annotations='gt.pkl', path='videos', sport='football', videos='val', format='video')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'gt.pkl').write_bytes(pickle.dumps(gt))
            (root / 'videos/football').mkdir(parents=True)
            (root / 'videos/football/v_a_c001.mp4').write_bytes(b'')
            with mock.patch.object(run_tracking, 'ROOT', root):
                with self.assertRaisesRegex(FileNotFoundError, '1 videos missing'):
                    run_tracking.video_files(spec)
                (root / 'videos/football/v_b_c002.mp4').write_bytes(b'')
                files = run_tracking.video_files(spec)
                self.assertEqual([(p.name, n) for p, n in files], [('v_a_c001.mp4', 120), ('v_b_c002.mp4', 75)])
                self.assertEqual(run_tracking.annotation_record(spec)['videos'], 'val')
        self.assertEqual(run_tracking.annotation_record(dict(format='tracking', path='x')), {})


class ClipTest(unittest.TestCase):
    def test_possession_joins_by_frame_and_uses_clip_local_team_labels(self):
        players = [(1, (5, 10, 15, 30)), (2, (75, 10, 85, 30))]
        tracks = rows(range(1, 7), players)
        balls = np.array([[1, 8, 28, 12, 32, 0.9], [2, 8, 28, 12, 32, 0.9],
                          [4, 39, 28, 43, 32, 0.9], [5, 78, 28, 82, 32, 0.9],
                          [6, 78, 28, 82, 32, 0.9]], np.float32)
        settings = dict(radius=0.5, hold=0.2, ball_confidence=0.25, ball_max_step_fraction=0.08)
        result = video.possession_result(6, tracks, {1, 2}, {1: 0, 2: 1},
                                         balls, (60, 100), 10, {'settings': settings})
        self.assertEqual(result['team_tracks'], {'1': 'team_1', '2': 'team_2'})
        self.assertEqual(result['frames_with_accepted_ball'], 4)
        self.assertEqual([row['state'] for row in result['intervals']],
                         ['team_1', 'unknown', 'team_2'])
        self.assertEqual(result['coverage'], 4 / 6)

    def test_split_tracks_by_main_class(self):
        tracks = np.array([[1, 1, 0, 0, 0, 1, 1, 1], [2, 1, 0, 0, 0, 1, 1, 1], [3, 1, 2, 0, 0, 1, 1, 1],
                           [1, 2, 2, 0, 0, 1, 1, 1], [2, 2, 2, 0, 0, 1, 1, 1]], np.float32)
        self.assertEqual(video.split_tracks(tracks, [0]), {1})
        self.assertEqual(video.split_tracks(tracks, [0, 2]), {1, 2})

    def test_feature_frames_every_step_from_one(self):
        tracks = rows(range(1, 60), [(1, (0, 0, 1, 1))])
        self.assertEqual(video.feature_frames(tracks, 25), {1, 26, 51})
        self.assertEqual(video.feature_frames(rows([3, 26], [(1, (0, 0, 1, 1))]), 25), {26})

    def test_track_labels(self):
        labels = video.track_labels([1, 2, 3, 4, 5], {1, 2, 3, 4}, {1: 0, 2: 0, 3: 0}, {1: 0, 2: 1})
        self.assertEqual(labels, {1: 0, 2: 1, 3: 'neither', 4: None, 5: None})

    def test_clip_counts(self):
        # track 1: 4 boxes group 0, track 2: 2 boxes group 1, track 3: 1 box neither, track 4: 1 box no feature
        tracks = np.concatenate([rows(range(1, 5), [(1, (0, 0, 1, 1))]), rows([1, 2], [(2, (0, 0, 1, 1))]),
                                 rows([1], [(3, (0, 0, 1, 1)), (4, (0, 0, 1, 1))])])
        labels = {1: 0, 2: 1, 3: 'neither', 4: None}
        row = video.clip_counts(tracks, labels, {1: 0, 2: 1, 5: 0, 6: 0, 7: 0}, 0.25)
        self.assertEqual((row['pred_tracks'], row['track_boxes']), (4, 8))
        self.assertEqual([row[f'{k}_tracks'] for k in ('group_0', 'group_1', 'neither', 'no_feature')], [1, 1, 1, 1])
        self.assertEqual([row[f'share_boxes_{k}'] for k in ('group_0', 'group_1', 'neither', 'no_feature')],
                         [0.5, 0.25, 0.125, 0.125])
        self.assertEqual((row['smaller_group_share'], row['warning']), (0.2, 1))
        self.assertEqual(video.clip_counts(tracks, labels, {1: 0, 2: 1}, 0.25)['warning'], 0)
        self.assertEqual(video.clip_counts(tracks, {}, {}, 0.25)['warning'], 1)

    def test_sheet_frames(self):
        self.assertEqual(video.sheet_frames(set(range(1, 101)), 100, [0.05, 0.5, 0.95]), [6, 50, 95])
        self.assertEqual(video.sheet_frames({10, 40, 90}, 100, [0.05, 0.5, 0.95]), [10, 40, 90])
        self.assertEqual(video.sheet_frames(set(), 3, [0, 1]), [1, 3])

    def test_sample_clips_seeded_and_sorted(self):
        names = [f'c{i:03d}' for i in range(50)]
        first = video.sample_clips(names, 5, 0)
        self.assertEqual(first, video.sample_clips(list(reversed(names)), 5, 0))
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(set(first)), 5)
        self.assertEqual(video.sample_clips(names[:3], 5, 0), names[:3])

    def test_summarise_weights_by_boxes(self):
        clip = lambda boxes, neither, tracks, warning: dict(
            frames=10, pred_tracks=tracks, featured_tracks=tracks - 1, track_boxes=boxes, warning=warning,
            share_boxes_group_0=0.5 - neither, share_boxes_group_1=0.5, share_boxes_neither=neither,
            share_boxes_no_feature=0.0, smaller_group_share=0.4)
        summary = video.summarise('d', [clip(300, 0.1, 10, 0), clip(100, 0.3, 20, 1), clip(100, 0.1, 31, 0)])
        self.assertEqual((summary['clips'], summary['warnings'], summary['share_warning']), (3, 1, 0.3333))
        self.assertEqual(summary['share_boxes_neither'], 0.14)
        self.assertEqual(summary['share_boxes_teams'], 0.86)
        self.assertEqual((summary['median_tracks'], summary['median_featured_tracks']), (20, 19))


class SplitTest(unittest.TestCase):
    def test_two_shirt_colours_and_a_referee(self):
        # red and blue players spread over the pitch, the referee in the middle
        people = [(1, (20, 60, 50, 140), 'red'), (2, (80, 60, 110, 140), 'blue'), (3, (140, 60, 170, 140), 'red'),
                  (4, (230, 60, 260, 140), 'blue'), (5, (290, 60, 320, 140), 'red'),
                  (6, (350, 60, 380, 140), 'blue'), (7, (190, 60, 220, 140), 'black')]
        frames = [1, 2, 26, 27]
        tracks = rows(frames, [(t, xyxy) for t, xyxy, _ in people])
        images = {f: pitch([(xyxy, c) for _, xyxy, c in people]) for f in (1, 26)}
        features, assignment, marked, teams = video.video_split(tracks, set(range(1, 8)), images, 25, TEAMS)
        self.assertEqual(sorted(features), list(range(1, 8)))
        self.assertEqual(marked, [7])
        self.assertNotIn(7, teams)
        self.assertEqual({assignment[t] for t in (1, 3, 5)}, {0})
        self.assertEqual({assignment[t] for t in (2, 4, 6)}, {1})
        labels = video.track_labels(list(range(1, 8)), set(range(1, 8)), features, teams)
        self.assertEqual(labels[7], 'neither')

    def test_feature_frames_must_be_decoded(self):
        tracks = rows([1], [(1, (20, 60, 50, 140))])
        with self.assertRaises(KeyError):
            video.video_split(tracks, {1}, {}, 25, TEAMS)


class SheetTest(unittest.TestCase):
    def test_track_keeps_its_colour_on_every_frame(self):
        tracks = np.concatenate([rows([1, 5, 9], [(1, (20, 60, 50, 140)), (2, (100, 60, 130, 140))]),
                                 rows([5], [(3, (200, 60, 230, 140))])])
        images = {f: pitch([]) for f in (1, 5, 9)}
        labels = {1: 0, 2: 1, 3: 'neither'}
        sheet = video.clip_sheet(images, tracks, labels, SHEET, 'test')
        frame, band = 240, int(48 * 0.55)
        self.assertEqual(sheet.shape, (3 * (frame + band) + 2 * 8, 400, 3))
        for top in (0, frame + band + 8, 2 * (frame + band + 8)):
            # the left edge of each box, inside the line
            self.assertEqual(tuple(sheet[top + 100, 19]), video.COLOURS[0])
            self.assertEqual(tuple(sheet[top + 100, 99]), video.COLOURS[1])
        self.assertEqual(tuple(sheet[frame + band + 8 + 100, 199]), video.COLOURS[None])
        self.assertEqual(tuple(sheet[100, 199]), (40, 160, 40))


if __name__ == '__main__':
    unittest.main()
