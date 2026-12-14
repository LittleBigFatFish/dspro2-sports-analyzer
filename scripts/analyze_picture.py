"""One picture, a folder or a still dataset to the shared frame, with the annotated picture, a top-down view of the
local ground map and a table per picture, plus coverage counts; GPU for the detector.

Texts come from sports_analyzer.suggestions.suggest(frame, settings) when that module exists, otherwise from what the
picture gives alone (team, ball holder, nearest opponent on the map). Every picture also gets one 16:9 slide.

--redraw <run folder> rebuilds all drawings of an earlier run from its frame.json files and the pictures (sha256
checked) into a new run folder, without any model.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'True')
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

import cv2
import yaml

from scripts.build_gsr_view import write_csv
from scripts.run_box_depth import load_model, predict, source
from scripts.run_tracking import checked_weights, environment, shown
from sports_analyzer.comparison import build_view, new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.ground import settings_from
from sports_analyzer.picture import (ball_holder, basic_texts, coverage_row, detect, draw_map, draw_picture,
                                     draw_slide, draw_table, picture_frame, table_rows)

CODE = ('scripts/analyze_picture.py', 'sports_analyzer/picture.py', 'sports_analyzer/ground.py',
        'sports_analyzer/teams.py', 'sports_analyzer/analytics.py', 'sports_analyzer/inference.py',
        'sports_analyzer/depth.py', 'sports_analyzer/depth_speed.py', 'scripts/run_box_depth.py',
        'sports_analyzer/space.py')
SUFFIXES = ('.jpg', '.jpeg', '.png', '.bmp')
COVERAGE = ('enough_people', 'ground_map', 'teams', 'teams_uneven', 'ball', 'ball_on_map', 'holder')
PICTURE_COLUMNS = ['group', 'image', 'folder', 'people', *COVERAGE, 'holder_id', 'ground_mode', 'texts_from', 'notes']
SUMMARY_COLUMNS = ['group', 'images', *(f'{k}{s}' for k in COVERAGE for s in ('', '_share'))]
CREDIT = dict(detector='fine-tuned YOLO26n (Ultralytics, AGPL-3.0) from our training run',
              depth='Ultralytics YOLO26 depth (yolo26n-depth.pt), AGPL-3.0',
              football='skaczylo, Football Image Dataset, github.com/skaczylo/Football-Image-Dataset, CC BY 4.0')


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def load_settings(config):
    """Frame settings, holder radius and the configs used, each with its sha256."""
    paths = {k: config[k] for k in ('tracking_config', 'scoring_config', 'teams_config', 'teams_stills_config',
                                    'ground_config', 'analytics_config', 'depth_config')}
    missing = [p for p in paths.values() if not (ROOT / p).is_file()]
    if missing:
        raise FileNotFoundError(f'missing configs: {missing}')
    loaded = {k: read_yaml(ROOT / p) for k, p in paths.items()}
    teams, depth = loaded['teams_config'], loaded['depth_config']
    confidence = loaded['scoring_config']['report_confidence']
    settings = dict(roles=config['roles'], ball_label=config['ball_label'], min_people=config['min_people'],
                    confidence=confidence, ball_confidence=config.get('ball_confidence', confidence),
                    feature=teams['feature'],
                    warning_share=teams['warning_share'], min_boxes=loaded['teams_stills_config']['min_boxes'],
                    ground=settings_from(loaded['ground_config']),
                    depth_region=depth['regions'][depth['chosen']['region']])
    return settings, loaded, {p: sha256(ROOT / p) for p in paths.values()}


def suggester(config):
    """suggest and its settings when sports_analyzer.suggestions exists, else None."""
    try:
        module = import_module('sports_analyzer.suggestions')
    except ModuleNotFoundError as exc:
        if exc.name != 'sports_analyzer.suggestions':
            raise
        return None, None
    path = ROOT / config['suggestions_config']
    return module.suggest, read_yaml(path) if path.is_file() else {}


def texts_for(frame, suggest, settings, radius):
    """Texts {id: str}, links [(id, id, kind)] and kinds {id: kind} from the rules, or texts and links from the picture
    alone without them (kinds None)."""
    result = suggest(frame, settings) if suggest else basic_texts(frame, radius)
    texts = {int(k): str(v) for k, v in result['texts'].items()}
    kinds = {int(k): str(v['kind']) for k, v in result['players'].items()} if 'players' in result else None
    links = [(int(a), int(b), str(kind)) for a, b, kind in result['links']]
    return texts, links, kinds, 'suggestions' if suggest else 'basic'


def jobs_from(args, config):
    """(group, image path, sha256 or None) per picture, and the dataset records for the manifest."""
    if args.image:
        return [('images', args.image.resolve(), None)], {}
    if args.images:
        files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in SUFFIXES)
        if not files:
            raise FileNotFoundError(f'no pictures in {args.images}')
        return [('images', p.resolve(), None) for p in files][:args.limit], {}
    specs = read_yaml(ROOT / config['coverage']['dataset_config'])['datasets']
    jobs, sources = [], {}
    for name in args.datasets or config['coverage']['datasets']:
        spec = specs[name]
        if spec['format'] != 'stills':
            raise ValueError(f'{name} is not a still dataset')
        root = ROOT / spec['root']
        sample = spec.get('sample') or {}
        view = build_view(root, dict(spec, max_images=sample.get('images'), seed=sample.get('seed')), [spec['split']],
                          ROOT)[:args.limit]
        jobs += [(name, root / r['image'], r['image_sha256']) for r in view]
        sources[name] = dict(source(name, spec), images=len(view))
    return jobs, sources


def save_image(path, image, quality):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == '.jpg' else []):
        raise OSError(f'could not write {path}')


def depth_of(model, image, depth, device):
    """Depth map of one picture, None without a depth model."""
    return predict(model, [image], dict(imgsz=depth['imgsz']), device)[0][0] if model else None


def credit_for(path):
    """Source credit line of one picture and the models."""
    picture = CREDIT['football'] if 'Football-Image-Dataset' in Path(path).as_posix() else f'own picture {shown(path)}'
    return f'Picture: {picture}. Boxes: {CREDIT["detector"]}. Depth: {CREDIT["depth"]}.'


def title_for(path, frame, holder):
    who = f'ball holder P{holder}' if holder is not None else 'no ball holder'
    return f'{Path(path).stem}: {len(frame["players"])} people, {who}, one suggestion per player'


def draw_all(folder, path, image, frame, texts, links, kinds, style):
    """Picture, map, table, slide and table.csv of one picture into its folder."""
    holder = ball_holder(links, kinds)
    save_image(folder / 'picture.jpg', draw_picture(image, frame, links, style, ROOT, holder), style['jpeg_quality'])
    save_image(folder / 'map.png', draw_map(frame, links, style, ROOT, holder), style['jpeg_quality'])
    save_image(folder / 'table.png', draw_table(frame, texts, style, ROOT, kinds, holder), style['jpeg_quality'])
    slide = draw_slide(image, frame, texts, links, style, kinds, title_for(path, frame, holder), credit_for(path), ROOT)
    save_image(folder / 'slide.png', slide, style['jpeg_quality'])
    write_csv(folder / 'table.csv', table_rows(frame, texts), ['tag', 'team', 'role', 'text'])


def detector_confidence(settings):
    """The detector keeps boxes from the lower of the person and the ball confidence; the frame filters each."""
    return min(settings['confidence'], settings['ball_confidence'])


def analyze(models, job, settings, detector_settings, suggest, suggest_settings, radius, style, folder):
    """Frame, texts, drawings and table of one picture into its folder; the picture row."""
    group, path, expected = job
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    digest = sha256(path)
    if expected and digest != expected:
        raise ValueError(f'{path}: differs from the dataset view')
    detector, depth_model, depth, device = models
    boxes = detect(detector, path, detector_settings['imgsz'], detector_confidence(settings))
    frame = picture_frame(image, boxes, settings, depth=depth_of(depth_model, image, depth, device))
    texts, links, kinds, origin = texts_for(frame, suggest, suggest_settings, radius)
    folder.mkdir(parents=True)
    record = dict(image=shown(path), image_sha256=digest, shape=list(image.shape[:2]), frame=frame, texts=texts,
                  links=links, kinds=kinds, texts_from=origin,
                  boxes=[dict(label=l, xyxy=list(x), score=s) for l, x, s in boxes])
    (folder / 'frame.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    draw_all(folder, path, image, frame, texts, links, kinds, style)
    return dict(group=group, image=shown(path), folder=shown(folder), texts_from=origin,
                ground_mode=frame['ground_mode'] or '', notes='; '.join(frame['notes']),
                **coverage_row(frame, radius, settings['min_people']))


def stored_kinds(record, frame, texts, links, suggest, settings):
    """Kinds of a stored record: its own, else from the rules again when they give the stored texts and links."""
    if record.get('kinds'):
        return {int(k): str(v) for k, v in record['kinds'].items()}, 'stored'
    if record.get('texts_from') != 'suggestions' or not suggest:
        return None, 'none: texts not from the suggestions'
    result = suggest(frame, settings)
    again = [(int(a), int(b), str(k)) for a, b, k in result['links']]
    if {int(k): str(v) for k, v in result['texts'].items()} != texts or again != links:
        return None, 'none: the suggestions now give other texts or links'
    return {int(k): str(v['kind']) for k, v in result['players'].items()}, 'suggestions again, same texts and links'


def redraw(args, config, start):
    """All drawings of an earlier run again from its frame.json files and the pictures, into a new run folder."""
    source_run = args.redraw.resolve()
    files = sorted(source_run.glob('*/*/frame.json'))[:args.limit]
    if not files:
        raise FileNotFoundError(f'no frame.json in {source_run}')
    style = config['drawing']
    suggest, suggest_settings = suggester(config)
    target = new_run_dir(args.output or ROOT / config['output'])
    pictures = []
    for i, file in enumerate(files, 1):
        record = json.loads(file.read_text(encoding='utf-8'))
        path = Path(record['image']) if Path(record['image']).is_absolute() else ROOT / record['image']
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        if sha256(path) != record['image_sha256']:
            raise ValueError(f'{path}: differs from the picture of {shown(file)}')
        frame = record['frame']
        texts = {int(k): str(v) for k, v in record['texts'].items()}
        links = [(int(a), int(b), str(k)) for a, b, k in record['links']]
        kinds, kinds_from = stored_kinds(record, frame, texts, links, suggest, suggest_settings)
        folder = target / file.parent.relative_to(source_run)
        folder.mkdir(parents=True)
        (folder / 'frame.json').write_text(json.dumps(dict(record, kinds=kinds), indent=2), encoding='utf-8')
        draw_all(folder, path, image, frame, texts, links, kinds, style)
        pictures.append(dict(folder=shown(folder), source=shown(file.parent), image=record['image'],
                             frame_json_sha256=sha256(file), kinds_from=kinds_from))
        print(f'{i}/{len(files)} {record["image"]}: kinds {kinds_from}', flush=True)
    manifest = dict(
        kind='drawings again from the frame.json files of an earlier run; no model loaded, frames not changed',
        source_run=shown(source_run),
        source_manifest_sha256=sha256(source_run / 'manifest.json') if (source_run / 'manifest.json').is_file()
        else None, drawing=style, space_config_sha256=space_digest(style), suggestion_settings=suggest_settings,
        config=shown(args.config), config_sha256=sha256(args.config),
        code_sha256={p: sha256(ROOT / p) for p in CODE if (ROOT / p).is_file()}, git=git_state(),
        arguments={k: str(v) for k, v in vars(args).items()}, credit=CREDIT, pictures=pictures,
        check='sha256 of every picture matches image_sha256 of its frame.json',
        created_utc=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - start, 1))
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report:', shown(target))


def space_digest(style):
    """sha256 of the space config the drawing uses, None with the space setting off."""
    return sha256(ROOT / style['space_config']) if style.get('space') else None


def summarise(group, rows):
    images = len(rows)
    counts = {k: sum(r[k] for r in rows) for k in COVERAGE}
    return dict(group=group, images=images, **{f'{k}{s}': v if s == '' else round(v / max(images, 1), 4)
                                               for k, v in counts.items() for s in ('', '_share')})


def folder_name(path, used):
    """Picture stem, with a running number when the stem is taken."""
    name, n = path.stem, 1
    while name in used:
        n += 1
        name = f'{path.stem}_{n}'
    used.add(name)
    return name


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/picture.yaml')
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument('--image', type=Path, help='one picture')
    source_group.add_argument('--images', type=Path, help='a folder of pictures')
    source_group.add_argument('--datasets', nargs='+', help='still datasets of the coverage config; the default')
    source_group.add_argument('--redraw', type=Path, help='run folder: its drawings again, without any model')
    parser.add_argument('--limit', type=int, help='first n pictures only, for a trial')
    parser.add_argument('--device', default='0')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    args = parser.parse_args()
    if args.device != 'cpu' and not args.device.isdecimal():
        parser.error('use cpu or a single CUDA device index')
    start = time.perf_counter()
    config = read_yaml(args.config)
    if args.redraw:
        return redraw(args, config, start)
    settings, loaded, config_digests = load_settings(config)
    tracking = loaded['tracking_config']
    weights, weights_manifest = ROOT / tracking['weights'], ROOT / tracking['weights_manifest']
    digest = checked_weights(weights, weights_manifest)
    radius = loaded['analytics_config']['pitch']['radius']
    suggest, suggest_settings = suggester(config)
    jobs, sources = jobs_from(args, config)
    from sports_analyzer.inference import Detector
    detector_settings = tracking['detector']
    detector = Detector(weights, args.device, detector_settings['nms'])
    depth = loaded['depth_config']
    depth_digest = checked_weights(ROOT / depth['model'], ROOT / depth['models_manifest']) if config['use_depth'] \
        else None
    models = detector, load_model(ROOT / depth['model']) if config['use_depth'] else None, depth, args.device
    target = new_run_dir(args.output or ROOT / config['output'])
    rows, used = [], {}
    for i, job in enumerate(jobs, 1):
        folder = target / job[0] / folder_name(job[1], used.setdefault(job[0], set()))
        rows.append(analyze(models, job, settings, detector_settings, suggest, suggest_settings, radius,
                            config['drawing'], folder))
        print(f'{i}/{len(jobs)} {rows[-1]["image"]}: {rows[-1]["people"]} people, {rows[-1]["notes"] or "complete"}',
              flush=True)
    groups = sorted({r['group'] for r in rows})
    summary = [summarise(g, [r for r in rows if r['group'] == g]) for g in groups]
    write_csv(target / 'pictures.csv', rows, PICTURE_COLUMNS)
    write_csv(target / 'coverage.csv', summary, SUMMARY_COLUMNS)
    manifest = dict(
        kind='coverage on still pictures, no labels used; nothing is tuned on these pictures',
        settings=dict(settings, imgsz=detector_settings['imgsz'], nms=detector_settings['nms'],
                      detector_confidence=detector_confidence(settings), holder_radius_m=radius,
                      holder_mode='pitch, on map positions', drawing=config['drawing'],
                      space_config_sha256=space_digest(config['drawing'])),
        texts_from='sports_analyzer.suggestions' if suggest else 'basic texts of sports_analyzer.picture',
        suggestion_settings=suggest_settings,
        weights=dict(file=tracking['weights'], sha256=digest, manifest=tracking['weights_manifest'],
                     manifest_sha256=sha256(weights_manifest), check='sha256 matches the training run manifest'),
        depth_model=dict(file=depth['model'], sha256=depth_digest, imgsz=depth['imgsz'],
                         check='sha256 matches models/MANIFEST.json') if config['use_depth'] else None,
        config=shown(args.config), config_sha256=sha256(args.config), configs=config_digests,
        code_sha256={p: sha256(ROOT / p) for p in CODE if (ROOT / p).is_file()}, git=git_state(),
        environment=environment(args.device), arguments={k: str(v) for k, v in vars(args).items()},
        sources=sources, credit=CREDIT, counts=summary, pictures=len(rows),
        definitions=dict(
            enough_people=f'at least {settings["min_people"]} person boxes (player and referee)',
            ground_map='ground.fit_frame gave a fit from the person boxes (and their depths with use_depth)',
            teams=f'two shirt groups in this picture from at least {settings["min_boxes"]} player boxes, smaller '
                  f'group at least {settings["warning_share"]}',
            teams_uneven='split made but the smaller group under the warning share',
            boxes=f'detector at {detector_confidence(settings)}; person boxes kept from {settings["confidence"]}, '
                  f'ball boxes from {settings["ball_confidence"]}', ball='a ball box',
            ball_on_map='ball box bottom middle placed on the map', holder=f'analytics.holder, pitch mode on map '
            f'positions, radius {radius} m'),
        files={n: sha256(target / n) for n in ('pictures.csv', 'coverage.csv')},
        created_utc=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - start, 1))
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for row in summary:
        print(json.dumps(row), flush=True)
    print('Report:', shown(target))


if __name__ == '__main__':
    main()
