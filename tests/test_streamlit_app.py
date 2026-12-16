"""UI state tests use a fake detector; real inference is tested separately."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import streamlit as st
from streamlit.testing.v1 import AppTest

from sports_analyzer.annotations.yolo import Box
from sports_analyzer.picture_pipeline import PipelineError

APP = Path(__file__).resolve().parents[1] / 'app/streamlit_app.py'


_REAL_IS_FILE = Path.is_file


def weights_file(self, exists):
    return exists if self.suffix == '.pt' else _REAL_IS_FILE(self)


class FakeDetector:
    def __init__(self, boxes):
        self.model = SimpleNamespace(names={0: 'ball', 1: 'player', 2: 'referee'})
        self.boxes = boxes
        self.calls = 0

    def predict_image(self, image, imgsz, confidence):
        self.calls += 1
        return self.boxes, {'predict_call_ms': 12.0}


class StreamlitAppTests(unittest.TestCase):
    def upload(self):
        buffer = BytesIO()
        Image.new('RGB', (200, 100), 'green').save(buffer, format='PNG')
        return buffer

    def test_initial_page(self):
        with patch('streamlit.file_uploader', return_value=None):
            app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, 'Sports Analyzer')
        self.assertEqual(app.selectbox[0].value, 'combined · fine-tuned YOLO26n')
        self.assertFalse(app.button)

    def test_analysis_rerun_and_settings_invalidation(self):
        detector = FakeDetector([Box('person', (20, 30, 50, 80), .9)])
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                patch('sports_analyzer.inference.Detector', return_value=detector):
            app = AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, '1')
            self.assertTrue(app.session_state['result']['png'].startswith(b'\x89PNG'))
            app.run()
            self.assertEqual(detector.calls, 1)
            app.slider[0].set_value(.5).run()
            self.assertNotIn('result', app.session_state)
            self.assertEqual(detector.calls, 1)

    def test_invalid_upload_and_missing_model(self):
        with patch('streamlit.file_uploader', return_value=BytesIO(b'invalid')):
            app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertIn('readable', app.error[0].value)
        app = AppTest.from_file(str(APP))
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, False)):
            app.run()
        self.assertFalse(app.exception)
        self.assertIn('Combined checkpoint is missing', app.error[0].value)

    def test_empty_result_and_removing_upload(self):
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                patch('sports_analyzer.inference.Detector', return_value=FakeDetector([])):
            app = AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, '0')
            self.assertIn('result', app.session_state)
        with patch('streamlit.file_uploader', return_value=None):
            app.run()
        self.assertNotIn('result', app.session_state)
        self.assertNotIn('image', app.session_state)


    def test_select_combined_and_invalidate_pretrained_result(self):
        pretrained = FakeDetector([Box('person', (5, 5, 10, 20), .9)])
        combined = FakeDetector([Box('player', (5, 5, 10, 20), .9)])
        combined.model = SimpleNamespace(names={0: 'ball', 1: 'player', 2: 'referee'})
        checkpoint = APP.parent / 'local' / 'combined.pt'
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                patch.dict('os.environ', FOOTBALL_COMBINED_CHECKPOINT=str(checkpoint)), \
                patch('sports_analyzer.inference.Detector', side_effect=[pretrained, combined]) as factory:
            app = AppTest.from_file(str(APP)).run()
            app.selectbox[0].select('YOLO26n · pretrained').run()
            app.button[0].click().run()
            app.selectbox[0].select('combined · fine-tuned YOLO26n').run()
            self.assertNotIn('result', app.session_state)
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(factory.call_args.args, (checkpoint,))
        self.assertEqual(factory.call_args.kwargs, {'device': 'cpu', 'nms': False})
        self.assertIn('combined', app.session_state['result']['model_label'])
        self.assertEqual((pretrained.calls, combined.calls), (1, 1))

    def test_missing_and_wrong_schema_for_combined(self):
        checkpoint = APP.parent / 'missing' / 'best.pt'
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch.dict('os.environ', FOOTBALL_COMBINED_CHECKPOINT=str(checkpoint)):
            app = AppTest.from_file(str(APP)).run()
            app.selectbox[0].select('combined · fine-tuned YOLO26n').run()
            self.assertIn(f'Combined checkpoint is missing at {checkpoint}', app.error[0].value)
            wrong = FakeDetector([])
            wrong.model = SimpleNamespace(names={0: 'person'})
            with patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                    patch('sports_analyzer.inference.Detector', return_value=wrong):
                app.run()
                app.button[0].click().run()
            self.assertIn('Expected classes 0=ball, 1=player, 2=referee', app.error[0].value)
            self.assertEqual(wrong.calls, 0)

    def suggestions(self):
        rows = [{'tag': 'P1', 'team': 'left', 'role': 'player', 'kind': 'free', 'text': 'free'}]
        return {'slide': np.zeros((90, 160, 3), np.uint8), 'rows': rows, 'notes': ['no ball'],
                'distances': None,
                'seconds': {'detector': 1.2, 'depth': .3, 'rules_and_drawing': .2, 'total': 1.7}}

    def suggest_button(self, app):
        return next(button for button in app.button if button.label == 'Analyse space and pressure')

    def test_suggestions_shown_kept_and_cleared_with_new_picture(self):
        # The cached pipeline of an earlier test would be reused otherwise.
        st.cache_resource.clear()
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                patch('sports_analyzer.picture_pipeline.load_pipeline', return_value='pipeline') as load, \
                patch('sports_analyzer.picture_pipeline.analyse_picture', return_value=self.suggestions()) as run:
            app = AppTest.from_file(str(APP)).run()
            self.assertTrue(any('ball confidence 0.1' in c.value for c in app.caption))
            self.suggest_button(app).click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.session_state['suggestions']['png'].startswith(b'\x89PNG'))
            self.assertEqual(app.session_state['suggestions']['csv'].decode(),
                             'tag,team,role,kind,text\nP1,left,player,free,free\n')
            self.assertEqual(len(app.dataframe), 1)
            self.assertEqual([m.value for m in app.metric], ['1.2 s', '0.3 s', '0.2 s'])
            self.assertEqual(app.expander[0].label, 'Limits')
            self.assertTrue(any(m.value == 'Notes: no ball' for m in app.markdown))
            app.run()
            self.assertIn('suggestions', app.session_state)
            self.suggest_button(app).click().run()
            self.assertEqual((load.call_count, run.call_count), (1, 2))
            self.assertEqual(run.call_args.args[0], 'pipeline')
            red = BytesIO()
            Image.new('RGB', (200, 100), 'red').save(red, format='PNG')
            with patch('streamlit.file_uploader', return_value=red):
                app.run()
        self.assertFalse(app.exception)
        self.assertNotIn('suggestions', app.session_state)
        self.assertEqual(len(app.dataframe), 0)

    def test_distance_view_reuses_analysis(self):
        st.cache_resource.clear()
        result = self.suggestions()
        png = self.upload().getvalue()
        result['distances'] = dict(photo=png, ground=png, rows=[
            {'Player': 'P1', 'Nearest opponent': 'P2', 'Estimated distance (m)': 5.0}])
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                patch('sports_analyzer.picture_pipeline.load_pipeline', return_value='pipeline'), \
                patch('sports_analyzer.picture_pipeline.analyse_picture', return_value=result) as run:
            app = AppTest.from_file(str(APP)).run()
            self.suggest_button(app).click().run()
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual([tab.label for tab in app.tabs], ['Tactical overview', 'Player distances'])
            self.assertEqual(len(app.dataframe), 2)
            self.assertEqual(run.call_count, 1)

    def test_suggestions_missing_weights(self):
        st.cache_resource.clear()
        error = PipelineError('Missing file: outputs/training/run/weights/best.pt.')
        with patch('streamlit.file_uploader', return_value=self.upload()), \
                patch('pathlib.Path.is_file', lambda path: weights_file(path, True)), \
                patch('sports_analyzer.picture_pipeline.load_pipeline', side_effect=error), \
                patch('sports_analyzer.picture_pipeline.analyse_picture') as run:
            app = AppTest.from_file(str(APP)).run()
            self.suggest_button(app).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.error[0].value, 'Missing file: outputs/training/run/weights/best.pt.')
        self.assertNotIn('suggestions', app.session_state)
        self.assertEqual(run.call_count, 0)


if __name__ == '__main__':
    unittest.main()
