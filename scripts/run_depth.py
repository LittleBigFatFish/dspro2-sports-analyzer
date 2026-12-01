"""Run a local YOLO26 depth checkpoint on an image or a short video."""
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'True')
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

import cv2
import numpy as np

from sports_analyzer.comparison import environment, new_run_dir, sha256
from sports_analyzer.depth import depth_map, frames, visualize


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def run(args, target, report):
    import torch
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    if model.task != 'depth':
        raise ValueError(f'Expected depth checkpoint, got task {model.task!r}')
    use_cuda = args.device != 'cpu'

    def sync():
        if use_cuda:
            torch.cuda.synchronize(int(args.device))

    for index, timestamp, frame in frames(args.source, args.start, args.stride, args.limit):
        row = {'frame_index': index, 'nominal_timestamp_s': timestamp,
               'width': frame.shape[1], 'height': frame.shape[0]}
        report['frames'].append(row)
        stem = f'{index:06d}'
        try:
            sync()
            start = perf_counter()
            result, = model.predict(frame, device=args.device, imgsz=args.imgsz, batch=1,
                                    quantize=32, save=False, verbose=False)
            depth = depth_map(result, frame.shape)
            sync()
            row.update(wall_ms=(perf_counter()-start)*1000, stages_ms=result.speed)
        except (ValueError, AttributeError, RuntimeError) as exc:
            row.update(status='inference_failed', error=str(exc))
            continue
        raw = target / f'{stem}.npy'
        np.save(raw, depth, allow_pickle=False)
        color, overlay, stats = visualize(depth, frame)
        row.update(raw=raw.name, dtype=str(depth.dtype), **stats)
        if color is None:
            row['status'] = 'no_valid_pixels'
            continue
        row['status'] = 'ok' if stats['valid_pixels'] == depth.size else 'partial'
        row.update(visualization=f'{stem}-depth.png', overlay=f'{stem}-overlay.jpg')
        write_image(target / row['visualization'], color)
        write_image(target / row['overlay'], overlay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=768)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--limit', type=int, default=30)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/depth')
    args = parser.parse_args()
    if args.imgsz < 32 or args.start < 0 or min(args.limit, args.stride) < 1:
        parser.error('Require imgsz >=32, start >=0, stride and limit >=1')
    if args.device != 'cpu' and not args.device.isdecimal():
        parser.error('Use cpu or a single CUDA device index')
    if not args.model.is_file() or not args.source.is_file():
        parser.error('Provide an existing local source and checkpoint')
    target = new_run_dir(args.output)
    report = {'args': {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'model_sha256': sha256(args.model), 'source_sha256': sha256(args.source),
              'script_sha256': sha256(Path(__file__)),
              'depth_code_sha256': sha256(ROOT / 'sports_analyzer/depth.py'),
              'depth': {'unit': 'model_estimated_meters', 'grid': 'original_frame_yx',
                        'valid': 'finite and positive', 'visualization': 'per-frame Turbo, p2–p98; black invalid'},
              'opencv': cv2.__version__, 'numpy': np.__version__, 'frames': []}
    try:
        report.update(environment(args.device))
        run(args, target, report)
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        rows = report['frames']
        times = [row['wall_ms'] for row in rows if 'wall_ms' in row]
        report['summary'] = {'frames': len(rows), 'median_wall_ms': median(times) if times else None,
                             'first_frame_wall_ms': times[0] if times else None}
        (target / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(target)
    if report.get('error') or not rows or any(r['status'] not in ('ok', 'partial') for r in rows):
        print('Depth run incomplete. See manifest.json.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
