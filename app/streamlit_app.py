"""Local football image analysis. Launch with scripts/setup.py app."""
from collections import Counter
import hashlib
import logging
import os
from pathlib import Path
import sys

import streamlit as st
import yaml

# Streamlit executes this file as a script, so expose the repository package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sports_analyzer.image_io import decode_image, encode_png
from sports_analyzer.inference import Detector
from sports_analyzer.picture_pipeline import (PipelineError, analyse_picture, fixed_settings,
                                              load_pipeline, rows_csv, slide_png, to_bgr)
from sports_analyzer.visualization import draw_detections

LOGGER = logging.getLogger(__name__)
MODEL_PATH = ROOT / 'models/yolo26n.pt'
COMBINED_LABEL = 'combined · fine-tuned YOLO26n'
PRETRAINED_LABEL = 'YOLO26n · pretrained'
COMBINED_CLASSES = {0: 'ball', 1: 'player', 2: 'referee'}
SUGGESTION_LIMITS = (
    'Only the players in the picture count; "free" means free among the visible players.',
    'There is no pitch position: no zones, no offside line, no direction of attack.',
    'Striped shirts and goalkeepers can land in the wrong team; then the sentences are wrong.',
    'Without a ball found, every player only gets free, marked or under pressure.',
    'The definitions of pressure, marking and an open lane are ours.',
    'The coloured space only counts visible players; in one picture it is by distance only.',
)


class CombinedModelError(ValueError):
    pass


def combined_path():
    configured = os.environ.get('FOOTBALL_COMBINED_CHECKPOINT')
    if configured:
        return ROOT / Path(configured).expanduser()
    tracking = yaml.safe_load((ROOT / 'configs/tracking.yaml').read_text(encoding='utf-8'))
    trained = ROOT / tracking['weights']
    legacy = ROOT / 'models/combined.pt'
    return legacy if not trained.is_file() and legacy.is_file() else trained


def load_detector(path, combined):
    if not combined:
        return Detector(path, device='cpu')
    detector = Detector(path, device='cpu', nms=False)
    if detector.model.names != COMBINED_CLASSES:
        raise CombinedModelError('Invalid combined checkpoint. Expected classes '
                                 '0=ball, 1=player, 2=referee.')
    return detector


@st.cache_resource(scope='session', show_spinner=False)
def suggestion_pipeline():
    # One fine-tuned detector and depth model per browser session, as for the detector above.
    return load_pipeline(ROOT, device='cpu')


def show_distances(view):
    st.caption('The same player IDs appear in both views. Lines connect each player to their nearest '
               'visible opponent. The table shows who is nearest to whom.')
    if view is None:
        st.info('No player could be placed on the ground map. Try a wider view with more players.')
        return

    photo, ground = st.columns(2)
    for column, title, key in ((photo, 'Match photo', 'photo'), (ground, 'Local ground map', 'ground')):
        with column:
            st.write(f'**{title}**')
            st.image(view[key], width='stretch')
            st.download_button(f'Download {title.lower()} as PNG', data=view[key],
                               file_name=f'football-{key}-distances.png', mime='image/png', on_click='ignore')

    st.caption('Distances are estimates from one camera. The map shows relative positions, '
               'without pitch coordinates. Missing positions or team assignments leave gaps in the table.')
    if any(row['Nearest opponent'] is not None for row in view['rows']):
        st.dataframe(view['rows'], hide_index=True)
    else:
        st.info('No opposing pair could be placed. Check the team split and the visible players.')
    with st.expander('How accurate are these estimates?'):
        st.write('On 1,470 sampled SoccerNet GSR test frames, our photo pipeline had a median relative '
                 'distance error of 9.3% on matched pairs. The nearest opponent agreed with the reference '
                 'in 81.8% of the comparisons.')
        st.caption('These are benchmark results across many photos. They cannot tell us the error in this photo.')


def show_suggestions(image, name):
    st.subheader('Tactical analysis')
    settings = fixed_settings(ROOT)
    st.caption(f"Fine-tuned YOLO26n from our training run with fixed settings: "
               f"input size {settings['imgsz']}, person confidence {settings['person_confidence']}, "
               f"ball confidence {settings['ball_confidence']}. Takes some seconds on the CPU.")
    st.caption('Analyse space and pressure to compare the photo and the ground map under Player distances.')
    if st.button('Analyse space and pressure'):
        st.session_state.pop('suggestions', None)
        try:
            with st.spinner('Analysing player positions …'):
                result = analyse_picture(suggestion_pipeline(), to_bgr(image), name)
                st.session_state.suggestions = {
                    'png': slide_png(result['slide']), 'rows': result['rows'],
                    'csv': rows_csv(result['rows']), 'notes': result['notes'],
                    'seconds': result['seconds'], 'distances': result['distances'],
                }
        except PipelineError as exc:
            st.error(str(exc))
            return
        except Exception:
            LOGGER.exception('Player suggestions failed')
            st.error('Player suggestions failed. See the terminal for details.')
            return

    suggestions = st.session_state.get('suggestions')
    if suggestions is None:
        return
    overview, distances = st.tabs(['Tactical overview', 'Player distances'])
    with distances:
        show_distances(suggestions['distances'])
    with overview:
        st.image(suggestions['png'], width='stretch')
        st.download_button('Download slide as PNG', data=suggestions['png'],
                           file_name='football-suggestions.png', mime='image/png', on_click='ignore')
        st.dataframe(suggestions['rows'], hide_index=True)
        st.download_button('Download table as CSV', data=suggestions['csv'],
                           file_name='football-suggestions.csv', mime='text/csv', on_click='ignore')
    st.write(f"Notes: {'; '.join(suggestions['notes']) or 'nothing missing'}")
    seconds = suggestions['seconds']
    detector_column, depth_column, rules_column = st.columns(3)
    detector_column.metric('Detector', f"{seconds['detector']:.1f} s")
    depth_column.metric('Depth model', f"{seconds['depth']:.1f} s")
    rules_column.metric('Rules and drawing', f"{seconds['rules_and_drawing']:.1f} s")
    with st.expander('Limits'):
        st.markdown('\n'.join(f'- {line}' for line in SUGGESTION_LIMITS))


def photo():
    st.title('Sports Analyzer')
    st.subheader('Photo analysis')
    st.write('Detect players, referees and the ball, then explore distances, pressure and passing options.')

    with st.sidebar:
        st.header('Object detection')
        model_label = st.selectbox('Detector', [COMBINED_LABEL, PRETRAINED_LABEL])
        combined = model_label == COMBINED_LABEL
        model_path = combined_path() if combined else MODEL_PATH
        imgsz = st.selectbox('Model input size', [640, 1280], index=int(combined),
                             key=f'input_size_{combined}')
        confidence = st.slider('Minimum confidence', 0.05, 0.95, 0.25, 0.05)
        st.caption('CPU inference')
        st.caption('Detects ball, player and referee.' if combined else
                   'Detects people and sports balls.')

    uploaded = st.file_uploader('Choose a photo', type=['jpg', 'jpeg', 'png'],
                                max_upload_size=10)
    st.caption('JPEG or PNG · up to 10 MiB and 20 megapixels')
    if uploaded is None:
        for key in ('upload_id', 'image', 'result', 'suggestions'):
            st.session_state.pop(key, None)
        st.info('Choose a photo to start the analysis.')
        return

    data = uploaded.getvalue()
    upload_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get('upload_id') != upload_id:
        st.session_state.pop('result', None)
        st.session_state.pop('suggestions', None)
        st.session_state.pop('image', None)
        st.session_state.pop('upload_id', None)
        try:
            st.session_state.image = decode_image(data)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state.upload_id = upload_id

    image = st.session_state.image
    model_key = (model_label, model_path)
    request_key = (upload_id, model_key, imgsz, confidence)
    previous = st.session_state.get('result')
    if previous is not None and previous['key'] != request_key:
        st.session_state.pop('result', None)

    original_column, result_column = st.columns(2)
    with original_column:
        st.subheader('Original')
        st.image(image, width='stretch')
        st.caption(f'{image.width} × {image.height} pixels')

    if not model_path.is_file():
        st.session_state.pop('result', None)
        if combined:
            st.error(f'Combined checkpoint is missing at {model_path}. '
                     'Set FOOTBALL_COMBINED_CHECKPOINT to the local combined best.pt and restart the app.')
        else:
            st.error('Model weights are missing. Run '
                     '`py -3.12 scripts/setup.py` from the project root, then reload this page.')
        show_suggestions(image, getattr(uploaded, 'name', 'picture'))
        return

    if st.button('Analyse photo', type='primary'):
        st.session_state.pop('result', None)
        try:
            with st.spinner('Detecting objects …'):
                # One model per browser session; no shared mutable predictor.
                if st.session_state.get('detector_key') != model_key:
                    st.session_state.detector = load_detector(model_path, combined)
                    st.session_state.detector_key = model_key
                boxes, timings = st.session_state.detector.predict_image(
                    image, imgsz=imgsz, confidence=confidence
                )
                annotated = draw_detections(image, boxes)
                st.session_state.result = {
                    'key': request_key, 'png': encode_png(annotated),
                    'boxes': boxes, 'timings': timings, 'model_label': model_label,
                }
        except CombinedModelError as exc:
            st.error(str(exc))
            return
        except Exception:
            LOGGER.exception('Image analysis failed')
            st.session_state.pop('detector', None)
            st.session_state.pop('detector_key', None)
            st.error('Analysis failed. See the terminal for details. '
                     'Check the model and environment, then try again.')
            return

    result = st.session_state.get('result')
    with result_column:
        st.subheader('Detections')
        if result is None:
            st.info('Click “Analyse photo” to see the result.')
        else:
            st.caption(f"Detector: {result['model_label']} · CPU")
            st.image(result['png'], width='stretch')
            st.download_button('Download annotated image', data=result['png'],
                               file_name='football-annotated.png', mime='image/png',
                               on_click='ignore')

    if result is not None:
        boxes = result['boxes']
        count_column, time_column = st.columns(2)
        count_column.metric('Detected objects', len(boxes))
        time_column.metric('Prediction time', f"{result['timings']['predict_call_ms']:.0f} ms")
        st.caption('Prediction time includes preprocessing and postprocessing; excludes model loading, '
                   'drawing and download. Single measurement, not a benchmark.')
        if not boxes:
            st.info('No objects detected above the selected confidence threshold.')
        else:
            counts = Counter(box.label for box in boxes)
            st.write(' · '.join(f'{label}: {count}' for label, count in sorted(counts.items())))
            with st.expander('Detection details'):
                st.dataframe([
                    {'Class': box.label, 'Score': round(box.score, 3),
                     'x_min': round(box.xyxy[0], 1), 'y_min': round(box.xyxy[1], 1),
                     'x_max': round(box.xyxy[2], 1), 'y_max': round(box.xyxy[3], 1)}
                    for box in boxes
                ], hide_index=True)

    show_suggestions(image, getattr(uploaded, 'name', 'picture'))


if __name__ == '__main__':
    page = st.navigation([
        st.Page(photo, title='Photo', default=True),
        st.Page('pages/video.py', title='Video', url_path='Video'),
    ], position='sidebar')
    st.set_page_config(page_title='Sports Analyzer', page_icon='⚽', layout='wide',
                       initial_sidebar_state='expanded')
    page.run()
