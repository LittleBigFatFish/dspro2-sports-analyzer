"""One picture in memory to the player suggestions on the CPU: configs, weights checks and steps of
scripts/analyze_picture.py, without a run folder. Settings are fixed by the configs."""
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import csv
import time

import cv2
import numpy as np
from PIL import Image

from scripts.analyze_picture import (CREDIT, ROOT, depth_of, detector_confidence, load_settings, read_yaml,
                                     suggester, texts_for, title_for)
from scripts.run_box_depth import load_model
from scripts.run_tracking import checked_weights, shown
from sports_analyzer.image_io import encode_png
from sports_analyzer.picture import (ball_holder, draw_map, draw_picture, draw_slide, nearest_opponent,
                                     picture_frame, table_groups)

CONFIG = 'configs/picture.yaml'
COLUMNS = ('tag', 'team', 'role', 'kind', 'text')


class PipelineError(RuntimeError):
    pass


@dataclass
class Pipeline:
    detector: object
    depth_model: object
    depth: dict
    device: str
    settings: dict
    detector_settings: dict
    suggest: object
    suggest_settings: dict
    radius: float
    style: dict
    root: Path


def read_settings(root=ROOT):
    """picture.yaml under root, the frame settings and the configs it names, read as by scripts/analyze_picture.py."""
    path = Path(root) / CONFIG
    if not path.is_file():
        raise PipelineError(f'Missing config: {shown(path)}.')
    config = read_yaml(path)
    try:
        settings, loaded, _ = load_settings(config)
    except FileNotFoundError as exc:
        raise PipelineError(str(exc)) from exc
    return config, settings, loaded


def used_settings(settings, detector_settings):
    return dict(imgsz=detector_settings['imgsz'], person_confidence=settings['confidence'],
                ball_confidence=settings['ball_confidence'])


def fixed_settings(root=ROOT):
    """Input size, person and ball confidence of the pipeline, from the configs alone."""
    _, settings, loaded = read_settings(root)
    return used_settings(settings, loaded['tracking_config']['detector'])


def checked(path, manifest):
    """sha256 of a weights file listed in its manifest; PipelineError with a plain message when missing or different."""
    for file in (path, manifest):
        if not file.is_file():
            raise PipelineError(f'Missing file: {shown(file)}. The player suggestions need the fine-tuned detector '
                                'weights with their training manifest and the depth model (see the README).')
    try:
        return checked_weights(path, manifest)
    except (ValueError, KeyError) as exc:
        raise PipelineError(f'{shown(path)} does not match its manifest {shown(manifest)}: wrong or changed weights '
                            'file.') from exc


def load_pipeline(root=ROOT, device='cpu'):
    """Fine-tuned detector of the tracking config and the depth model with use_depth, each checked against its
    manifest, with the settings of scripts/analyze_picture.py. Weights and font under root."""
    root = Path(root)
    config, settings, loaded = read_settings(root)
    tracking, depth = loaded['tracking_config'], loaded['depth_config']
    weights = root / tracking['weights']
    checked(weights, root / tracking['weights_manifest'])
    if config['use_depth']:
        checked(root / depth['model'], root / depth['models_manifest'])
    suggest, suggest_settings = suggester(config)
    from sports_analyzer.inference import Detector
    detector = Detector(weights, device, tracking['detector']['nms'])
    depth_model = load_model(root / depth['model']) if config['use_depth'] else None
    return Pipeline(detector, depth_model, depth, device, settings, tracking['detector'], suggest, suggest_settings,
                    loaded['analytics_config']['pitch']['radius'], config['drawing'], root)


def to_bgr(image):
    """BGR array of a PIL image."""
    return cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2BGR)


def detect_image(detector, image, imgsz, confidence):
    """picture.detect for a BGR array instead of a file: (label, xyxy, score) of every box."""
    boxes, _ = detector.predict_image(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), imgsz, confidence)
    return [(b.label, tuple(b.xyxy), b.score) for b in boxes]


def player_rows(frame, texts, kinds=None, holder=None):
    """One row per player in the order of the slide table: tag, team, role, kind and text."""
    kinds = kinds or {}
    people = [p for _, group in table_groups(frame, holder) for p in group]
    return [dict(tag=f'P{p["id"]}', team=p['team'] or '', role=p['role'], kind=kinds.get(p['id'], ''),
                 text=texts.get(p['id'], '')) for p in people]


def rows_csv(rows):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8')


def slide_png(slide):
    return encode_png(Image.fromarray(cv2.cvtColor(slide, cv2.COLOR_BGR2RGB)))


def distance_views(image, frame, style, root):
    """Use the same player IDs and ground positions as the tactical slide."""
    players = [p for p in frame['players'] if p['role'] != 'referee']
    if not any(p['position'] is not None for p in players):
        return None

    rows, pairs = [], set()
    for player in players:
        near = nearest_opponent(frame, player)
        i = player['id']
        if near is not None:
            pairs.add(tuple(sorted((i, near[0]))))
        rows.append({'Player': f'P{i}', 'Team': player['team'] or 'Unknown',
                     'Nearest opponent': f'P{near[0]}' if near is not None else None,
                     'Estimated distance (m)': round(near[1], 1) if near is not None else None})

    # Keep one line per pair, even when the two players are each other's nearest opponent.
    links = [(a, b, 'nearest') for a, b in sorted(pairs)]
    plain = dict(style, space=False)
    return dict(photo=slide_png(draw_picture(image, frame, links, plain, root)),
                ground=slide_png(draw_map(frame, links, plain, root)), rows=rows)


def analyse_picture(pipeline, image, name='picture'):
    """Frame, texts, links, kinds, ball holder, table rows, notes and slide of one BGR picture, with the settings used
    and the seconds per step."""
    p, start = pipeline, time.perf_counter()
    boxes = detect_image(p.detector, image, p.detector_settings['imgsz'], detector_confidence(p.settings))
    detected = time.perf_counter()
    depth = depth_of(p.depth_model, image, p.depth, p.device)
    depth_done = time.perf_counter()
    frame = picture_frame(image, boxes, p.settings, depth=depth)
    texts, links, kinds, _ = texts_for(frame, p.suggest, p.suggest_settings, p.radius)
    holder = ball_holder(links, kinds)
    credit = f'Picture: uploaded {name}. Boxes: {CREDIT["detector"]}. Depth: {CREDIT["depth"]}.'
    slide = draw_slide(image, frame, texts, links, p.style, kinds, title_for(name, frame, holder), credit, p.root)
    distances = distance_views(image, frame, p.style, p.root)
    end = time.perf_counter()
    seconds = dict(detector=detected - start, depth=depth_done - detected, rules_and_drawing=end - depth_done,
                   total=end - start)
    return dict(frame=frame, texts=texts, links=links, kinds=kinds, holder=holder,
                rows=player_rows(frame, texts, kinds, holder), notes=list(frame['notes']), slide=slide,
                distances=distances,
                settings=used_settings(p.settings, p.detector_settings),
                seconds={k: round(v, 2) for k, v in seconds.items()})
