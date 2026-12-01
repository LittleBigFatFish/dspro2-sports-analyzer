"""Export ball matching errors and a seeded, stratified visual review sample."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import random

from PIL import Image, ImageDraw, ImageOps

from score_comparison import (ROOT, load_ground_truth, load_ignore, load_run,
                              new_run_dir, short_side, size_bin, write_csv)
from sports_analyzer.evaluation import iou_matrix, match


def ball_errors(truth, predictions, confidence, threshold, ignore=()):
    gt = [box for box in truth if box.label == 'ball']
    pred = [box for box in predictions if box.label == 'ball' and box.score >= confidence]
    order, [(assigned, ignored)] = match(gt, pred, [threshold], ignore)
    pred = [pred[i] for i in order]
    overlaps = iou_matrix([box.xyxy for box in pred], [box.xyxy for box in gt])
    best_gt = overlaps.max(axis=0, initial=0)
    best_pred = overlaps.max(axis=1, initial=0)
    seen = set(assigned[assigned >= 0])
    for i, box in enumerate(pred):
        best = float(best_pred[i])
        if ignored[i]:
            continue
        status = ('true_positive' if assigned[i] >= 0 else 'duplicate' if best >= threshold
                  else 'localization_fp' if best > 0 else 'background_fp')
        yield status, box, best
    for j, box in enumerate(gt):
        if j not in seen:
            overlapping = float(best_gt[j])
            yield ('localization_fn' if 0 < overlapping < threshold else 'missed'), box, overlapping


def overlay(path, focus, truth, predictions, label, target):
    """Draw original-pixel annotations on a crop around the sampled event."""
    with Image.open(path) as image:
        x1, y1, x2, y2 = focus
        cx, cy = (x1+x2)/2, (y1+y2)/2
        radius = max(55, (x2-x1)*2, (y2-y1)*2)
        bounds = tuple(map(round, (max(0, cx-radius), max(0, cy-radius),
                                   min(image.width, cx+radius), min(image.height, cy+radius))))
        crop = image.convert('RGB').crop(bounds)
    shown = ImageOps.contain(crop, (430, 310))
    if shown.width < 300:
        shown = shown.resize((300, round(shown.height*300/shown.width)), Image.Resampling.NEAREST)
    sx, sy = shown.width / crop.width, shown.height / crop.height
    draw = ImageDraw.Draw(shown)
    for boxes, colour in ((truth, '#7cff63'), (predictions, '#ff59be')):
        for box in boxes:
            left, top, right, bottom = box.xyxy
            coords = ((left-bounds[0])*sx, (top-bounds[1])*sy,
                      (right-bounds[0])*sx, (bottom-bounds[1])*sy)
            draw.rectangle(coords, outline=colour, width=2)
            if box.score is not None:
                draw.text((coords[0], max(0, coords[1]-12)), f'{box.score:.2f}', fill=colour)
    panel = Image.new('RGB', (max(shown.width, 340), shown.height+38), '#14202a')
    panel.paste(shown, (0, 38))
    draw = ImageDraw.Draw(panel)
    draw.text((5, 4), label, fill='white')
    draw.text((5, 19), 'Green: ground truth   Pink: prediction', fill='white')
    panel.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--per-stratum', type=int, default=2)
    args = parser.parse_args()
    target = new_run_dir(args.output)
    events, sample = [], []
    rng = random.Random(args.seed)
    for folder in args.runs:
        manifest = json.loads((folder / 'manifest.json').read_text())
        records, predictions = load_run(folder, manifest)
        dataset = manifest['dataset']
        root, audit = ROOT / dataset['root'], ROOT / dataset['audit_path']
        truth, sizes = load_ground_truth(root, audit, records)
        ignore = load_ignore(root)
        strata = defaultdict(list)
        for record in records:
            name = record['image']
            for status, box, best in ball_errors(truth[name], predictions[name], args.confidence,
                                                  args.iou, ignore.get(name, ())):
                source = record.get('data_source', 'unknown')
                side = short_side(box, sizes[name], manifest['imgsz'])
                event = dict(model=manifest['model'], image=name, source=source, status=status,
                             score=box.score, max_iou=best, xyxy=box.xyxy,
                             resized_short_side=side, size_bin=size_bin(side, [8, 16]))
                events.append(event)
                if status not in {'true_positive', 'localization_fn'}:
                    strata[source, status].append(event)
        for candidates in strata.values():
            for event in rng.sample(candidates, min(len(candidates), args.per_stratum)):
                name = event['image']
                filename = f'{len(sample)+1:03d}.png'
                overlay(root / name, event['xyxy'], [b for b in truth[name] if b.label == 'ball'],
                        [b for b in predictions[name] if b.label == 'ball' and b.score >= args.confidence],
                        f"{event['model']} / {event['source']} / {event['status']}", target / filename)
                sample.append({**event, 'overlay': filename, 'occlusion': '', 'motion_blur': ''})
    if events:
        write_csv(target / 'events.csv', events, list(events[0]))
    if sample:
        write_csv(target / 'sample.csv', sample, list(sample[0]))
    (target / 'manifest.json').write_text(json.dumps(vars(args), default=str, indent=2))
    print(target)


if __name__ == '__main__':
    main()
