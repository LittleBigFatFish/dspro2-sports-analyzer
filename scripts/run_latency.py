"""Detector latency per image through Detector.predict, median and p90 after warm-up."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'True')
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

from sports_analyzer.comparison import (yolo_view, view_digest, time_view, summarise_timings,
                                        environment, new_run_dir, sha256, model_entries, build_view, sample_view)
from sports_analyzer.inference import Detector


def shown(path: Path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/model_comparison.yaml')
    parser.add_argument('--device')
    parser.add_argument('--audit-run', type=Path, help='Override the dataset audit path')
    parser.add_argument('--note', default='')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings = config['latency']
    entry = dict(config['datasets'][settings['dataset']])
    if args.audit_run:
        entry['audit_run'] = str(args.audit_run)
    dataset = ROOT / entry['root']
    inference = config.get('inference', {})
    if entry.get('audit_run') and settings.get('seed') is not None:
        view = sample_view(build_view(dataset, entry, [settings['split']], ROOT),
                           settings['images'], settings['seed'])
    else:
        view = yolo_view(dataset, [settings['split']])[:settings['images']]
    if not view:
        parser.error('Empty timing view')
    device = args.device or config['device']
    device = int(device) if str(device).isdigit() else device
    for record in view:
        if 'image_sha256' not in record:
            record['image_sha256'] = sha256(dataset / record['image'])
    env = environment(device)
    rows, summary, models = [], [], []
    runs = [(model_id, path, inference.get('nms')) for model_id, path in model_entries(config['models'], ROOT)]
    runs.extend((model_id, path, False) for model_id, path in
                model_entries(settings.get('nms_free_models', []), ROOT))
    for model_id, model_path, nms in runs:
        variant = 'nms_free' if nms is False else 'default'
        detector = Detector(model_path, device=device, nms=nms,
                            **{key: inference[key] for key in ('half', 'iou', 'max_det') if key in inference})
        models.append({'model': model_id, 'checkpoint': str(model_path), 'variant': variant,
                       'sha256': sha256(model_path)})
        for size in config['image_sizes']:
            if device != 'cpu':
                import torch
                torch.cuda.reset_peak_memory_stats(device)
            timed = time_view(detector, dataset, view, size, settings['confidence'], settings['warmup'])
            rows.extend({'model': model_id, 'variant': variant, 'imgsz': size, **r} for r in timed)
            wall = [r['end_to_end_ms'] for r in timed]
            result = {'model': model_id, 'variant': variant, 'imgsz': size,
                      **summarise_timings(wall), 'fps': 1000*len(wall)/sum(wall),
                      'end2end_head': bool(detector.model.predictor.model.end2end),
                      'stages': {key: summarise_timings([r[key] for r in timed])
                                 for key in ('preprocess_ms', 'inference_ms', 'postprocess_ms')}}
            if device != 'cpu':
                result['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device)/1024**2
                result['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device)/1024**2
            summary.append(result)
            print(f"{result['model']} {variant} imgsz={size}: median {result['median_ms']:.1f} ms, "
                  f"p90 {result['p90_ms']:.1f} ms", flush=True)
        del detector
    target = new_run_dir(ROOT / settings['output'])
    with (target / 'timings.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {'models': models, 'image_sizes': config['image_sizes'], **settings, **env,
                'dataset': {'name': settings['dataset'], 'root': entry['root'], 'images': len(view),
                            'view_sha256': view_digest(view),
                            'audit_path': entry.get('audit_run')},
                'config_sha256': sha256(args.config), 'script_sha256': sha256(Path(__file__)),
                'inference': {**inference, 'rect': True, 'batch': 1},
                'benchmark': 'real dataset still frames; no video decoding or tracking',
                'timing': 'CUDA synchronized perf_counter around Detector.predict: image read, preprocess, inference, NMS, box conversion',
                'nms_free': 'nms=False in predict selects the one-to-one head; no NMS step',
                'summary': summary, 'note': args.note}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Timings:', shown(target))


if __name__ == '__main__':
    main()
