"""Team split per single image on saved detector boxes, with sheets for an eye check; no labels, so no accuracy."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import json
import os
import platform
import random
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import utc_folder, write_csv
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.teams import grass_hue, shirt_feature, small_group, split_teams, track_features

IMAGE_COLUMNS = ['dataset', 'image', 'source', 'footage', 'person_boxes', 'boxes_with_feature', 'split', 'group_0',
                 'group_1', 'smaller_group_share', 'warning', 'sampled']
SUMMARY_COLUMNS = ['dataset', 'group', 'images', 'images_split', 'share_split', 'warnings', 'share_warning',
                   'person_boxes', 'boxes_with_feature']
SAMPLE_COLUMNS = ['dataset', 'index', 'sheet', 'image', 'source', 'footage', 'person_boxes', 'boxes_with_feature',
                  'group_0', 'group_1', 'smaller_group_share', 'warning']
# BGR: group 0 magenta, group 1 yellow, no feature grey.
COLOURS = {0: (255, 0, 255), 1: (0, 255, 255), None: (150, 150, 150)}
NAMES = {0: 'group 0 magenta', 1: 'group 1 yellow', None: 'no feature grey'}


def load_run(folder):
    """Manifest and image records of a comparison run, checked against the manifest."""
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if sha256(folder / 'predictions.json') != manifest['predictions_sha256']:
        raise ValueError(f'{folder.name}: predictions.json differs from its manifest')
    records = json.loads((folder / 'predictions.json').read_text(encoding='utf-8'))['images']
    if len(records) != manifest['dataset']['images'] or len({r['image'] for r in records}) != len(records):
        raise ValueError(f'{folder.name}: predictions do not match the recorded view')
    return manifest, records


def read_boxes(records, labels, confidence):
    """Person boxes per image at or above the confidence; images without boxes are kept."""
    labels = set(labels)
    return {r['image']: [tuple(b['xyxy']) for b in r['boxes'] if b['label'] in labels and b['score'] >= confidence]
            for r in records}


def split_image(features, min_boxes, threshold):
    """Group per box with each box its own track; no split under min_boxes, None for boxes without a feature."""
    stats = dict(person_boxes=len(features), boxes_with_feature=sum(f is not None for f in features))
    if len(features) < min_boxes:
        return [None] * len(features), dict(stats, split=0, group_0='', group_1='', smaller_group_share='',
                                            warning='')
    assignment = split_teams(track_features(enumerate(features)))
    share, warning = small_group(assignment, threshold)
    groups = [assignment.get(i) for i in range(len(features))]
    return groups, dict(stats, split=1, group_0=groups.count(0), group_1=groups.count(1),
                        smaller_group_share=round(share, 4), warning=int(warning))


def sample_images(rows, n, seed):
    """Seeded sample of split images, sorted by path."""
    eligible = sorted(r['image'] for r in rows if r['split'])
    return sorted(random.Random(seed).sample(eligible, min(n, len(eligible))))


def summary_row(dataset, group, rows):
    split = [r for r in rows if r['split']]
    warnings = sum(r['warning'] for r in split)
    return dict(dataset=dataset, group=group, images=len(rows), images_split=len(split),
                share_split=round(len(split) / max(len(rows), 1), 4), warnings=warnings,
                share_warning=round(warnings / max(len(split), 1), 4),
                person_boxes=sum(r['person_boxes'] for r in rows),
                boxes_with_feature=sum(r['boxes_with_feature'] for r in rows))


def summarise(dataset, rows):
    """Rows for all images and, where footage is known, real and video-game frames apart."""
    output = [summary_row(dataset, 'all', rows)]
    for footage in sorted({r['footage'] for r in rows} - {''}):
        output.append(summary_row(dataset, f'footage={footage}', [r for r in rows if r['footage'] == footage]))
    return output


def read_image(path, expected_sha256):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    if sha256(path) != expected_sha256:
        raise ValueError(f'{path}: image differs from the prediction run')
    return image


def process_image(job):
    path, expected, boxes, settings, min_boxes, threshold = job
    image = read_image(path, expected)
    grass = grass_hue(image, settings) if settings.get('grass') else None
    return split_image([shirt_feature(image, b, settings, grass) for b in boxes], min_boxes, threshold)


def draw_sheet(image, boxes, groups, sheet, caption):
    """Image with one box colour per group and a legend band below it, so no label covers a shirt."""
    factor = ceil(sheet['min_width'] / image.shape[1]) if image.shape[1] < sheet['min_width'] else 1
    canvas = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC) if factor > 1 else image.copy()
    height, width = canvas.shape[:2]
    line = max(sheet['min_line'], round(max(height, width) * sheet['line_per_1000'] / 1000))
    pad = line // 2 + 1
    # Grey first, so group colours stay on top where boxes overlap.
    for xyxy, group in sorted(zip(boxes, groups), key=lambda item: item[1] is not None):
        x1, y1, x2, y2 = (int(round(v * factor)) for v in xyxy)
        cv2.rectangle(canvas, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), COLOURS[group], line)
    scale = max(0.6, width / 1600)
    band = np.zeros((int(48 * scale), width, 3), np.uint8)
    x = int(10 * scale)
    for text, colour in [(caption, (255, 255, 255))] + [(f'{NAMES[g]}: {groups.count(g)}', COLOURS[g])
                                                        for g in (0, 1, None)]:
        cv2.putText(band, text, (x, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, max(1, round(2 * scale)),
                    cv2.LINE_AA)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, round(2 * scale)))[0][0] + int(30 * scale)
    return np.vstack([canvas, band]), factor


def source_record(spec):
    if 'source_json' not in spec:
        return dict(spec['source'], files={p: sha256(ROOT / p) for p in spec.get('source_files', [])})
    path = ROOT / spec['source_json']
    record = json.loads(path.read_text(encoding='utf-8'))
    archive = (record.get('archives') or record.get('splits') or {}).get(spec.get('split')) or record
    return dict({k: record.get(k) for k in ('name', 'repository', 'revision', 'licence', 'citation')},
                source_json=spec['source_json'], source_json_sha256=sha256(path), split=spec.get('split'),
                archive=dict(file=archive.get('file') or archive.get('file_name'), url=archive.get('url'),
                             sha256=archive.get('sha256')))


def run_record(folder, manifest, root):
    return dict(run=folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else str(folder),
                manifest_sha256=sha256(folder / 'manifest.json'), predictions_sha256=manifest['predictions_sha256'],
                model=manifest['model'], model_sha256=manifest.get('model_sha256'), imgsz=manifest['imgsz'],
                variant=manifest.get('variant', 'default'), run_confidence=manifest['confidence'],
                dataset_root=manifest['dataset']['root'], view_sha256=manifest['dataset']['view_sha256'],
                images=manifest['dataset']['images'], note=manifest.get('note'), resolved_root=str(root))


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/teams_stills.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names from the config; default all')
    parser.add_argument('--runs', nargs='+', default=[], help='name=run_folder, replaces the run of a config entry')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    teams_path, scoring_path = ROOT / config['teams_config'], ROOT / config['scoring_config']
    teams, scoring = (yaml.safe_load(p.read_text(encoding='utf-8')) for p in (teams_path, scoring_path))
    feature, threshold, confidence = teams['feature'], teams['warning_share'], scoring['report_confidence']
    overrides = dict(spec.split('=', 1) for spec in args.runs)
    names = args.datasets or list(config['datasets'])
    unknown = sorted(set(names) - set(config['datasets'])) or sorted(set(overrides) - set(names))
    if unknown:
        parser.error(f'not in the config or not selected: {unknown}')
    runs, missing = {}, []
    for name in names:
        run = overrides.get(name) or config['datasets'][name].get('run')
        folder = ROOT / run if run else None
        if folder is None or not all((folder / f).is_file() for f in ('manifest.json', 'predictions.json')):
            missing.append(name)
            continue
        manifest, records = load_run(folder)
        if manifest['dataset']['name'] != name:
            parser.error(f'{folder.name} holds {manifest["dataset"]["name"]}, not {name}')
        if manifest['confidence'] > confidence:
            parser.error(f'{folder.name} kept boxes from {manifest["confidence"]}, above {confidence}')
        runs[name] = folder, manifest, records
    if missing:
        parser.error(f'no saved prediction run for: {missing}')
    target = utc_folder(args.output or ROOT / config['output'])
    (target / 'sheets').mkdir()
    images, summary, samples, run_info = [], [], [], {}
    for name in names:
        folder, manifest, records = runs[name]
        root = ROOT / manifest['dataset']['root']
        boxes = read_boxes(records, config['person_labels'], confidence)
        if not any(boxes.values()):
            raise ValueError(f'{folder.name}: no boxes with labels {config["person_labels"]}')
        video_game = set(scoring['datasets'].get(name, {}).get('video_game_sources', []))
        jobs = [(str(root / r['image']), r['image_sha256'], boxes[r['image']], feature, config['min_boxes'], threshold)
                for r in records]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(process_image, jobs, chunksize=8))
        rows = [dict(dataset=name, image=r['image'], source=r.get('source', ''),
                     footage=('video_game' if r.get('source') in video_game else 'real') if video_game else '',
                     **stats, sampled=0) for r, (_, stats) in zip(records, results)]
        chosen = sample_images(rows, config['sample']['images'], config['sample']['seed'])
        by_image = {row['image']: (row, groups, r) for row, (groups, _), r in zip(rows, results, records)}
        for index, image in enumerate(chosen, 1):
            row, groups, record = by_image[image]
            row['sampled'] = 1
            sheet = f'sheets/{name}_{index:02d}_{Path(image).stem}.jpg'
            drawn, factor = draw_sheet(read_image(root / image, record['image_sha256']), boxes[image], groups,
                                       config['sheet'], f'{name} {index:02d}')
            if not cv2.imwrite(str(target / sheet), drawn, [cv2.IMWRITE_JPEG_QUALITY, config['sheet']['jpeg_quality']]):
                raise OSError(f'could not write {sheet}')
            samples.append(dict({k: row[k] for k in SAMPLE_COLUMNS if k in row}, index=index, sheet=sheet,
                                enlarged=factor))
        images += rows
        summary += summarise(name, rows)
        run_info[name] = run_record(folder, manifest, root)
        print(name, json.dumps(summarise(name, rows)[0]), flush=True)
    write_csv(target / 'images.csv', images, IMAGE_COLUMNS)
    write_csv(target / 'summary.csv', summary, SUMMARY_COLUMNS)
    write_csv(target / 'sample.csv', samples, SAMPLE_COLUMNS + ['enlarged'])
    code = ('scripts/check_team_split_stills.py', 'sports_analyzer/teams.py', 'scripts/build_gsr_view.py',
            'sports_analyzer/dataset_preparation.py')
    manifest = dict(kind='eye check, not accuracy: these datasets have no team labels',
                    settings=dict(person_labels=config['person_labels'], report_confidence=confidence,
                                  min_boxes=config['min_boxes'], warning_share=threshold, feature=feature,
                                  per_image=True, sample=config['sample'], sheet=config['sheet'],
                                  colours={NAMES[g]: list(COLOURS[g]) for g in (0, 1, None)}),
                    seed=config['sample']['seed'], runs=run_info,
                    configs={str(args.config): sha256(args.config), config['teams_config']: sha256(teams_path),
                             config['scoring_config']: sha256(scoring_path)},
                    code_sha256={p: sha256(ROOT / p) for p in code}, git=git_state(),
                    arguments={k: str(v) for k, v in vars(args).items()}, python=platform.python_version(),
                    numpy=np.__version__, opencv=cv2.__version__, pyyaml=yaml.__version__, device='cpu',
                    platform=platform.platform(), created_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=round(time.perf_counter() - start, 1),
                    sources={n: dict(source_record(config['datasets'][n]), title=config['datasets'][n]['title'])
                             for n in names},
                    files={n: sha256(target / n) for n in ('images.csv', 'summary.csv', 'sample.csv')})
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report:', target)


if __name__ == '__main__':
    main()
