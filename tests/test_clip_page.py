"""Clip page UI state with a fake clip pipeline module; the real pipeline is tested separately."""
from io import BytesIO
from pathlib import Path
from types import ModuleType
import sys
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

PAGE = Path(__file__).resolve().parents[1] / 'app/pages/video.py'
NAME = 'sports_analyzer.clip_pipeline'


class ClipError(ValueError):
    pass


def result():
    row = dict(tag='P2', team='left', role='player', kind='show', text='show for the ball', state='jogging')
    moment = lambda t: dict(time=t, frame=int(25 * t), people=12, moving=5, holder='P1' if t else None, rows=[row],
                            closing=[dict(by='P4', on='P2', seconds=0.8)] if t else [], notes=['no ball'] * (not t))
    player = lambda tag, team: dict(tag=tag, team=team, role='player', seconds_seen=4.0, standing_walking=0.5,
                                    jogging=0.25, running=0.25, high_speed=0.0, sprint=0.0,
                                    top_state='standing_walking', closes_down=1, closed_down=0)
    return dict(video=b'\x00\x00\x00\x18ftypmp42', codec='avc1', fps=25.0, frames=100, seconds_rendered=4.0, shots=1,
                moments=[moment(0.0), moment(1.0)], players=[player('P10', 'right'), player('P2', 'left'),
                                                            player('P1', 'right')],
                events=[dict(time=1.0, by='P4', on='P2', seconds_to_reach=0.8, held_seconds=1.5)],
                notes=['team split uneven'], seconds=dict(track=40.0, teams=2.0, flow=30.0, rules_and_render=8.0,
                                                          total=80.0),
                settings=dict(imgsz=1280, every=4))


class FakePipeline:
    def __init__(self, load_error=None):
        self.module, self.calls, self.loads = ModuleType('sports_analyzer.clip_pipeline'), [], 0
        self.load_error = load_error
        self.module.ClipError = ClipError
        self.module.clip_limits = lambda root=None: dict(max_seconds=20, default_seconds=10, max_mib=50,
                                                         formats=['mp4', 'mov', 'avi'])
        self.module.load_clip_pipeline = self.load
        self.module.analyse_clip = self.analyse

    def load(self, root=None, device='cpu'):
        self.loads += 1
        if self.load_error:
            raise self.load_error
        return 'pipeline'

    def analyse(self, pipeline, video_path, start=0.0, seconds=None, progress=None):
        path = Path(video_path)
        self.calls.append(dict(pipeline=pipeline, path=path, data=path.read_bytes(), start=start, seconds=seconds))
        progress(0.5, 'halfway')
        return result()


def upload(data=b'clip one', name='match.mp4'):
    buffer = BytesIO(data)
    buffer.name = name
    return buffer


class ClipPageTests(unittest.TestCase):
    def setUp(self):
        # The cached pipeline of an earlier test would be reused otherwise.
        st.cache_resource.clear()
        self.real = sys.modules.pop(NAME, None)

    def tearDown(self):
        # patch.dict on sys.modules would also drop modules first imported by the page, such as numpy.
        sys.modules.pop(NAME, None)
        if self.real is not None:
            sys.modules[NAME] = self.real

    def page(self, fake, uploaded):
        sys.modules[NAME] = fake.module
        with patch('streamlit.file_uploader', return_value=uploaded):
            return AppTest.from_file(str(PAGE)).run()

    def rerun(self, app, fake, uploaded, click=False):
        sys.modules[NAME] = fake.module
        with patch('streamlit.file_uploader', return_value=uploaded):
            return app.button[0].click().run() if click else app.run()

    def click(self, app, fake, uploaded):
        return self.rerun(app, fake, uploaded, click=True)

    def test_nothing_before_an_upload(self):
        app = self.page(FakePipeline(), None)
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, 'Sports Analyzer')
        self.assertFalse(app.button)
        self.assertIn('Choose a clip', app.info[0].value)

    def test_analysis_shows_video_tables_and_notes_and_deletes_the_file(self):
        fake, clip = FakePipeline(), upload()
        app = self.page(fake, clip)
        self.assertEqual(app.slider[0].value, 10)
        self.assertTrue(any('Fine-tuned YOLO26n' in c.value for c in app.caption))
        app.number_input[0].set_value(3.0)
        self.click(app, fake, clip)
        self.assertFalse(app.exception)
        call = fake.calls[0]
        self.assertEqual((call['pipeline'], call['data'], call['start'], call['seconds']),
                         ('pipeline', b'clip one', 3.0, 10))
        self.assertEqual(call['path'].suffix, '.mp4')
        self.assertFalse(call['path'].exists())
        self.assertEqual(len(app.get('video')), 1)
        self.assertEqual([s.value for s in app.subheader],
                         ['Video analysis', 'Movement per player', 'Closing down', 'Moment by moment'])
        players, events, rows = (d.value for d in app.dataframe)
        self.assertEqual(list(players['Tag']), ['P2', 'P1', 'P10'])
        self.assertEqual(list(players['Standing walking']), [50, 50, 50])
        self.assertEqual(list(events['Who']), ['P4'])
        self.assertEqual(list(rows['Movement state']), ['jogging'])
        self.assertEqual(app.metric[3].value, 'none found')
        self.assertTrue(any(m.value == 'Notes: team split uneven' for m in app.markdown))
        self.assertEqual([m.value for m in app.metric[6:]], ['40 s', '2 s', '30 s', '8 s'])
        self.assertEqual([e.label for e in app.expander], ['Analysis details', 'How to read it', 'Limits'])
        app.select_slider[0].set_value(1.0)
        self.rerun(app, fake, clip)
        self.assertEqual(app.metric[3].value, 'P1')
        self.assertTrue(any('P4 closes down P2 in 0.8 s' in m.value for m in app.markdown))
        self.assertEqual(fake.loads, 1)

    def test_zero_coverage_and_skipped_possession_are_distinct(self):
        zero = dict(coverage=0.0, team_shares=dict(team_1=None, team_2=None),
                    seconds=dict(team_1=0, team_2=0, free=1, unknown=3), intervals=[])
        for report, expected in [(zero, 'No sustained control'), (None, 'Camera cut detected')]:
            with self.subTest(expected=expected):
                fake, clip = FakePipeline(), upload()
                fake.module.analyse_clip = lambda *args, **kwargs: dict(
                    result(), possession=report, warnings=['No perspective fit in 1 of 100 rendered frames'])
                app = self.click(self.page(fake, clip), fake, clip)
                self.assertFalse(app.exception)
                self.assertTrue(any(expected in item.value for item in app.info))
                self.assertTrue(any('No perspective fit' in w.value for w in app.warning))
                metrics = {m.label: m.value for m in app.metric}
                if report is None:
                    self.assertNotIn('Coverage', metrics)
                else:
                    self.assertEqual(metrics['Coverage'], '0.0%')
                    self.assertEqual(metrics['Left team'], 'N/A')
                    self.assertEqual(metrics['Right team'], 'N/A')

    def test_no_events_gives_one_sentence(self):
        fake, clip = FakePipeline(), upload()
        empty = dict(result(), events=[])
        fake.module.analyse_clip = lambda *args, **kwargs: empty
        app = self.click(self.page(fake, clip), fake, clip)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 2)
        self.assertTrue(any('No player was found closing down' in m.value for m in app.markdown))

    def test_new_upload_clears_the_result(self):
        fake, clip = FakePipeline(), upload()
        app = self.click(self.page(fake, clip), fake, clip)
        self.assertIn('clip_result', app.session_state)
        self.rerun(app, fake, upload(b'clip two'))
        self.assertFalse(app.exception)
        self.assertNotIn('clip_result', app.session_state)
        self.assertFalse(app.get('video'))
        self.rerun(app, fake, None)
        self.assertNotIn('clip_upload_id', app.session_state)

    def test_clip_error_shows_the_plain_message(self):
        fake, clip = FakePipeline(ClipError('Tracking needs the package lap (requirements-video.txt).')), upload()
        app = self.click(self.page(fake, clip), fake, clip)
        self.assertFalse(app.exception)
        self.assertEqual(app.error[0].value, 'Tracking needs the package lap (requirements-video.txt).')
        self.assertNotIn('clip_result', app.session_state)
        self.assertEqual(fake.calls, [])

    def test_failed_analysis_deletes_the_file(self):
        fake, clip, paths = FakePipeline(), upload(name='match.mov'), []

        def broken(pipeline, video_path, **kwargs):
            paths.append(Path(video_path))
            raise RuntimeError('decoder')

        fake.module.analyse_clip = broken
        with self.assertLogs(level='ERROR'):
            app = self.click(self.page(fake, clip), fake, clip)
        self.assertFalse(app.exception)
        self.assertIn('Clip analysis failed', app.error[0].value)
        self.assertEqual(paths[0].suffix, '.mov')
        self.assertFalse(paths[0].exists())


if __name__ == '__main__':
    unittest.main()
