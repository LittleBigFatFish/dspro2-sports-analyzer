"""Score saved predictions against the audited labels; never runs a model."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import platform
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sports_analyzer.annotations.yolo import Box, load_names
from sports_analyzer.comparison import new_run_dir, view_digest, audit_fingerprint
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.evaluation import (GT_MAPPING, PRED_MAPPING, remap, match, centre_match, ranked_curve,
                                        interpolated_ap, wilson)

LABELS = ('person', 'ball')
FIELDS = ['run_id', 'dataset', 'model', 'variant', 'imgsz', 'group', 'metric', 'value', 'low', 'high', 'n']


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def model_name(model) -> str:
    # Fine-tuned weights are named by their run, outputs/training/<run>/weights/best.pt.
    path = Path(model)
    return f'{path.parents[1].name}/{path.stem}' if path.parent.name == 'weights' else path.stem


def variant(manifest) -> str:
    # Runs before the NMS-free comparison have no variant field.
    return manifest.get('variant', 'default')


def find_runs(runs_root: Path, names=None, allow_limited=False):
    """Latest complete run per view, model and size; --limit runs are skipped."""
    folders = [runs_root / n for n in names] if names else sorted(p for p in runs_root.iterdir() if p.is_dir())
    latest, skipped = {}, []
    for folder in folders:
        if not (folder / 'manifest.json').is_file() or not (folder / 'predictions.json').is_file():
            skipped.append({'run_id': folder.name, 'reason': 'incomplete'})
            continue
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('args', {}).get('limit') and not allow_limited:
            skipped.append({'run_id': folder.name, 'reason': 'limited quick check'})
            continue
        key = (manifest['dataset']['name'], manifest['dataset']['view_sha256'], manifest['model'], variant(manifest),
               manifest['imgsz'], manifest.get('model_sha256'), manifest.get('config_sha256'),
               manifest.get('confidence'), manifest.get('device'))
        if key in latest:
            skipped.append({'run_id': latest[key][0].name, 'reason': f'superseded by {folder.name}'})
        latest[key] = folder, manifest
    return sorted(latest.values(), key=lambda item: item[0].name), skipped


def validate_protocol_runs(runs):
    """A protocol compares one run per model under a single set of conditions."""
    manifests = [manifest for _, manifest in runs]
    if len({m['model'] for m in manifests}) != len(manifests):
        raise ValueError('Select exactly one run per model for protocol scoring')
    keys = {
        (m['dataset']['name'], m['dataset']['view_sha256'],
         json.dumps(m['dataset'].get('audit_sha256'), sort_keys=True),
         m['imgsz'], variant(m), m['confidence'], m['device'],
         json.dumps(m.get('inference'), sort_keys=True))
        for m in manifests
    }
    if len(keys) != 1:
        raise ValueError('Protocol runs must use the same dataset view, audit and inference settings')


def load_run(folder: Path, manifest, mapping=PRED_MAPPING):
    if sha256(folder / 'predictions.json') != manifest['predictions_sha256']:
        raise ValueError(f'{folder.name}: predictions.json differs from its manifest')
    records = json.loads((folder / 'predictions.json').read_text(encoding='utf-8'))['images']
    if len(records) != manifest['dataset']['images'] or view_digest(records) != manifest['dataset']['view_sha256']:
        raise ValueError(f'{folder.name}: predictions do not match the recorded view')
    if len({r['image'] for r in records}) != len(records):
        raise ValueError(f'{folder.name}: duplicate prediction records')
    predictions = {r['image']: remap([Box(b['label'], tuple(b['xyxy']), b['score']) for b in r['boxes']],
                                     mapping, strict=False) for r in records}
    return records, predictions


def load_ground_truth(root: Path, audit: Path, records):
    names = load_names(root / 'data.yaml')
    audited = {r['image']: r for r in read_csv(audit / 'images.csv')}
    truth, sizes = {}, {}
    for record in records:
        row = audited.get(record['image'])
        if row is None or row['status'] != 'ok':
            raise ValueError(f'{record["image"]}: not a clean image in audit {audit.name}')
        if row['image_sha256'] != record['image_sha256']:
            raise ValueError(f'{record["image"]}: image differs from audit {audit.name}')
        if sha256(root / row['label']) != row['label_sha256']:
            raise ValueError(f'{row["label"]}: label changed since audit {audit.name}')
        truth[record['image']], sizes[record['image']] = [], (int(row['width']), int(row['height']))
    for row in read_csv(audit / 'boxes.csv'):
        if row['image'] in truth:
            # Check by name: Soccana orders its classes Player, Ball, Referee.
            if names[int(row['class_id'])] != row['label']:
                raise ValueError(f'{row["image"]}: class {row["class_id"]} is not {row["label"]!r}')
            label = row['label'].lower()
            if label not in GT_MAPPING:
                raise ValueError(f'No evaluation mapping for {row["label"]!r}')
            truth[row['image']].append(Box(label, tuple(float(row[k]) for k in ('x1', 'y1', 'x2', 'y2'))))
    return truth, sizes


def load_ignore(root: Path) -> dict:
    regions = defaultdict(list)
    if (root / 'ignore.csv').is_file():
        for row in read_csv(root / 'ignore.csv'):
            regions[row['image']].append(tuple(float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')))
    return dict(regions)


def short_side(box: Box, size, imgsz: int) -> float:
    # Letterbox scale: the longer image side becomes imgsz.
    return min(box.xyxy[2]-box.xyxy[0], box.xyxy[3]-box.xyxy[1]) * imgsz / max(size)


def size_bin(side: float, edges) -> str:
    low, high = edges
    return f'<{low}' if side < low else f'{low}-{high}' if side <= high else f'>{high}'


def score_images(truth, predictions, sizes, ignore, imgsz, thresholds, ignore_iou, edges, margin, labels=LABELS, gt_mapping=GT_MAPPING):
    # A confidence cut keeps a prefix of the ranking, so one pass serves every cut.
    scored = {}
    for name, boxes in truth.items():
        for label in labels:
            gt = [b for b in boxes if gt_mapping[b.label] == label]
            pred = [b for b in predictions.get(name, []) if b.label == label]
            if label == 'ball':
                scored[name, 'ball_centre'] = centre_match(gt, pred, margin)
            order, results = match(gt, pred, thresholds, ignore.get(name, ()), ignore_iou)
            scores = np.array([pred[i].score for i in order], float)
            classes = np.array([b.label for b in gt], str)
            bins = np.array([size_bin(short_side(b, sizes[name], imgsz), edges) for b in gt], str)
            for threshold, (assigned, ignored) in zip(thresholds, results):
                gt_scores = np.full(len(gt), -1.0)
                gt_scores[assigned[assigned >= 0]] = scores[assigned >= 0]
                scored[name, label, threshold] = (scores[~ignored], assigned[~ignored] >= 0, gt_scores, classes, bins)
    return scored


def pooled(scored, names, label, threshold):
    parts = [scored[n, label, threshold] for n in names]
    return [np.concatenate([p[i] for p in parts]) if parts else np.array([]) for i in range(5)]


def centre_scores(scored, names):
    return np.concatenate([scored[n, 'ball_centre'] for n in names] or [np.zeros(0)])


def ap(scores, matched, total):
    return interpolated_ap(*ranked_curve(scores, matched, total)) if total else None


def proportion(metric, hits, n):
    low, high = wilson(int(hits), int(n))
    return {'metric': metric, 'value': hits/n if n else None, 'low': low, 'high': high, 'n': int(n)}


def group_metrics(scored, names, settings, full=True) -> list[dict]:
    c, t, m = settings['report_confidence'], settings['match_iou'], settings['ball_centre_margin']
    rows = []
    counts = np.zeros(3, dtype=int)
    ap50, ap5095 = [], []
    for label in settings.get('labels', LABELS):
        scores, matched, gt_scores, classes, bins = pooled(scored, names, label, t)
        ap_scores, ap_matches, *_ = pooled(scored, names, label, .5)
        rows.append({'metric': f'{label}_AP50', 'value': ap(ap_scores, ap_matches, len(gt_scores)),
                     'low': None, 'high': None, 'n': len(gt_scores)})
        kept = scores >= c
        tp = int((matched & kept).sum())
        fp = int(kept.sum()) - tp
        fn = len(gt_scores) - tp
        counts += (tp, fp, fn)
        ap50.append(rows[-1]['value'])
        rows.extend(operating_metrics(label, tp, fp, fn))
        rows.append(proportion(f'{label}_recall_c{c}_iou{t}', (gt_scores >= c).sum(), len(gt_scores)))
        if label == 'ball':
            centres = centre_scores(scored, names)
            rows.append(proportion(f'ball_centre_recall_c{c}_m{m}px', (centres >= c).sum(), len(centres)))
        if not full:
            continue
        values = [ap(*pooled(scored, names, label, u)[:2], len(gt_scores)) for u in settings['ap_iou']]
        rows.append({'metric': f'{label}_AP50-95', 'value': None if None in values else sum(values)/len(values),
                     'low': None, 'high': None, 'n': len(gt_scores)})
        ap5095.append(rows[-1]['value'])
        for u in settings['grid_iou']:
            scores, matched, gt_scores, _, _ = pooled(scored, names, label, u)
            for cut in settings['grid_confidence']:
                kept = scores >= cut
                rows.append(proportion(f'{label}_precision_c{cut}_iou{u}', (matched & kept).sum(), kept.sum()))
                rows.append(proportion(f'{label}_recall_c{cut}_iou{u}', (gt_scores >= cut).sum(), len(gt_scores)))
        scores, matched, gt_scores, classes, bins = pooled(scored, names, label, t)
        for name in sorted(set(classes.tolist())):
            selected = classes == name
            rows.append(proportion(f'class_{name}_recall_c{c}_iou{t}', (gt_scores[selected] >= c).sum(), selected.sum()))
        if label == 'ball':
            low, high = settings['ball_size_edges']
            for bin_name in (f'<{low}', f'{low}-{high}', f'>{high}'):
                selected = bins == bin_name
                rows.append(proportion(f'ball_recall_size{bin_name}_c{c}_iou{t}',
                                       (gt_scores[selected] >= c).sum(), selected.sum()))
    rows.extend(operating_metrics('micro', *map(int, counts)))
    for name, values in (('mAP50', ap50), ('mAP50-95', ap5095)):
        valid = [v for v in values if v is not None]
        if values:
            rows.append(metric_row(name, sum(valid) / len(valid) if valid else None, len(valid)))
    return rows


def metric_row(metric, value, n=None):
    return {'metric': metric, 'value': value, 'low': None, 'high': None, 'n': n}


def operating_metrics(label, tp, fp, fn):
    return [metric_row(f'{label}_{name}', value) for name, value in
            (('TP', tp), ('FP', fp), ('FN', fn), ('GT', tp+fn),
             ('F1', 2*tp/(2*tp+fp+fn) if tp+fp+fn else None))] + [
        proportion(f'{label}_precision', tp, tp+fp), proportion(f'{label}_recall', tp, tp+fn)]


def weighted_ap(matched, owner, weights, totals):
    """Weights are how often each cluster was drawn."""
    w = weights[owner]
    keep = w > 0
    total = int(weights @ totals)
    if not total:
        return None
    tp = np.cumsum((matched * w)[keep])
    return interpolated_ap(tp/total, tp/np.cumsum(w[keep]))


def cluster_bootstrap_ap(scored, clusters: dict, label, threshold, resamples, seed):
    """Percentile 95% interval of pooled AP, resampling whole clusters."""
    parts = [pooled(scored, names, label, threshold)[:3] for names in clusters.values()]
    order = np.argsort(-np.concatenate([p[0] for p in parts]), kind='stable')
    matched = np.concatenate([p[1] for p in parts])[order]
    owner = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])[order]
    totals = np.array([len(p[2]) for p in parts])
    rng = np.random.default_rng(seed)
    values = [weighted_ap(matched, owner, np.bincount(rng.integers(0, len(parts), len(parts)), minlength=len(parts)),
                          totals) for _ in range(resamples)]
    values = [v for v in values if v is not None]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5])) if values else (None, None)


def describe(records, dataset: dict):
    for record in records:
        if dataset.get('clip_key'):
            record['clip'] = record[dataset['clip_key']]
        if 'video_game_sources' in dataset:
            record['footage'] = 'video_game' if record['source'] in dataset['video_game_sources'] else 'real'
    return records


def build_groups(records, dataset: dict, min_images: int):
    groups = [('all', [r['image'] for r in records], 'all')]
    for level, keys_list in (('group', dataset.get('groups', [])), ('small', dataset.get('small_groups', []))):
        for keys in keys_list:
            members = defaultdict(list)
            for record in records:
                members['|'.join(f'{k}={record[k]}' for k in keys)].append(record['image'])
            groups.extend((name, images, level) for name, images in sorted(members.items())
                          if level == 'group' or len(images) >= min_images)
    return groups


def write_csv(path: Path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def primary_table(rows, notes, settings, small):
    c, t, m = settings['report_confidence'], settings['match_iou'], settings['ball_centre_margin']
    wanted = {'images': 'images', 'person_AP50': 'person_AP50', 'ball_AP50': 'ball_AP50',
              f'person_recall_c{c}_iou{t}': 'person_recall', f'ball_recall_c{c}_iou{t}': 'ball_recall',
              f'ball_centre_recall_c{c}_m{m}px': 'ball_centre_recall'}
    table = defaultdict(dict)
    for row in rows:
        name = wanted.get(row['metric'])
        if name is None or (row['run_id'], row['group']) in small:
            continue
        values = table[row['dataset'], row['group'], model_name(row['model']), row['variant'], row['imgsz'], row['run_id']]
        if name == 'images':
            values['images'] = row['value']
            continue
        values.update({name: row['value'], f'{name}_low': row['low'], f'{name}_high': row['high']})
        if name in ('person_recall', 'ball_recall'):
            values[name.replace('recall', 'n')] = row['n']
    return sorted(({'dataset': dataset, 'group': group, 'note': notes.get((dataset, group), ''), 'model': model,
                    'variant': name, 'imgsz': imgsz, 'run_id': run_id, **values}
                   for (dataset, group, model, name, imgsz, run_id), values in table.items()),
                  key=lambda r: (r['dataset'], r['group'] != 'all', r['group'], r['model'], r['variant'], r['imgsz']))


PRIMARY_FIELDS = ['dataset', 'group', 'note', 'model', 'variant', 'imgsz', 'run_id', 'images',
                  'person_AP50', 'person_AP50_low', 'person_AP50_high', 'ball_AP50', 'ball_AP50_low', 'ball_AP50_high',
                  'person_recall', 'person_recall_low', 'person_recall_high', 'person_n',
                  'ball_recall', 'ball_recall_low', 'ball_recall_high', 'ball_n',
                  'ball_centre_recall', 'ball_centre_recall_low', 'ball_centre_recall_high']


def cross_check(rows, settings, base: Path):
    reference = settings['reference']
    c, t = settings['report_confidence'], settings['match_iou']
    scored = {(r['imgsz'], r['metric']): r for r in rows if r['dataset'] == reference['dataset']
              and r['model'] == reference['model'] and r['variant'] == 'default' and r['group'] == reference['group']}
    output = []
    for ref in read_csv(base / reference['path']):
        imgsz, label = int(ref['imgsz']), ref['label']
        recall = scored.get((imgsz, f'{label}_recall_c{c}_iou{t}'))
        precision = scored.get((imgsz, f'{label}_precision_c{c}_iou{t}'))
        if not recall:
            continue
        tp = round(recall['value']*recall['n'])
        mine = {'tp': tp, 'fp': precision['n']-tp, 'fn': recall['n']-tp, 'precision': precision['value'],
                'recall': recall['value'], 'AP50': scored[imgsz, f'{label}_AP50']['value'],
                'AP50-95': scored[imgsz, f'{label}_AP50-95']['value']}
        for metric, value in mine.items():
            output.append({'imgsz': imgsz, 'label': label, 'metric': metric, 'reference': float(ref[metric]),
                           'scored': value, 'difference': value-float(ref[metric])})
    return output


def title_of(settings, dataset):
    entry = settings['datasets'].get(dataset) or settings.get('pools', {}).get(dataset, {})
    return entry.get('title', dataset)


def ball_figure(target, rows, panels, settings, colours):
    import matplotlib.pyplot as plt
    c, t = settings['report_confidence'], settings['match_iou']
    models = list(dict.fromkeys((r['model'], r['variant']) for r in rows))
    sizes = sorted({r['imgsz'] for r in rows})
    columns = min(4, len(panels))
    lines = -(-len(panels) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(4*columns, 3.8*lines), sharey=True, layout='constrained',
                             squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (dataset, group) in zip(axes.flat, panels):
        n = None
        for k, size in enumerate(sizes):
            for x, (model, name) in enumerate(models):
                row = next((r for r in rows if (r['dataset'], r['group'], r['model'], r['variant'], r['imgsz'], r['metric'])
                            == (dataset, group, model, name, size, f'ball_recall_c{c}_iou{t}')), None)
                if row is None or row['value'] is None:
                    continue
                n = row['n']
                ax.errorbar(x + (k-0.5*(len(sizes)-1))*0.2, row['value'],
                            yerr=[[row['value']-row['low']], [row['high']-row['value']]], fmt='os^'[k % 3],
                            color=colours[k], markersize=6, capsize=3, lw=1.5,
                            label=None if f'imgsz {size}' in ax.get_legend_handles_labels()[1] else f'imgsz {size}')
        ax.set_xticks(range(len(models)), [model_name(m) + ('' if v == 'default' else f'\n{v}') for m, v in models],
                      fontsize=8)
        ax.set_title(f'{title_of(settings, dataset)}\n{group} (n={n} balls)', fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel(f'Ball recall (conf {c}, IoU {t}), Wilson 95%', fontsize=8)
    axes[0][0].legend(fontsize=8, loc='upper left')
    fig.savefig(target / 'ball_recall.png', dpi=150)
    plt.close(fig)


def figures(target: Path, rows, curves, settings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colours = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
    c, t = settings['report_confidence'], settings['match_iou']
    wanted = [(d, g) for d, entry in settings['datasets'].items() for g in entry.get('figure_groups', [])]
    wanted += [(d, 'all') for d in settings.get('pools', {})]
    panels = [(d, g) for d, g in wanted if any(r['dataset'] == d and r['group'] == g for r in rows)]
    # A run set without ball labels has no panel to draw.
    if panels:
        ball_figure(target, rows, panels, settings, colours)
    labels = settings.get('labels', LABELS)
    fig, axes = plt.subplots(1, len(labels), figsize=(6*len(labels), 4.6), layout='constrained', squeeze=False)
    for ax, label in zip(axes[0], labels):
        for k, ((dataset, group, model), curve) in enumerate(curves.items()):
            recalls, precisions, total = curve[label]
            ax.plot(recalls, precisions, color=colours[k % len(colours)], lw=2, ls=['-', '--', '-.', ':'][k % 4],
                    label=f'{model_name(model)}, {group} (n={total})')
        ax.set(title=f'{label}: precision-recall at IoU {t}, imgsz '
                     f'{settings["figure_imgsz"]}', xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        if curves:
            ax.legend(fontsize=7)
    fig.savefig(target / 'pr_curves.png', dpi=150)
    plt.close(fig)


def score_run(folder: Path, manifest, settings, thresholds, truths: dict):
    dataset = settings['datasets'].get(manifest['dataset']['name'], {})
    root = ROOT / manifest['dataset']['root']
    audit = Path(manifest['dataset']['audit_path']) if 'audit_path' in manifest['dataset'] else (
        ROOT / settings['audit_root'] / manifest['dataset']['audit_run'])
    if 'audit_sha256' in manifest['dataset'] and audit_fingerprint(audit) != manifest['dataset']['audit_sha256']:
        raise ValueError(f'{folder.name}: audit changed after inference')
    records, predictions = load_run(folder, manifest, settings.get('pred_mapping', PRED_MAPPING))
    records = describe(records, dataset)
    key = (root, audit, manifest['dataset']['view_sha256'])
    if key not in truths:
        truths[key] = load_ground_truth(root, audit, records)
    truth, sizes = truths[key]
    ignore = load_ignore(root)
    scored = score_images(truth, predictions, sizes, ignore, manifest['imgsz'], thresholds,
                          settings['ignore_iou'], settings['ball_size_edges'], settings['ball_centre_margin'],
                          settings.get('labels', LABELS), settings.get('gt_mapping', GT_MAPPING))
    return records, scored, sum(len(v) for k, v in ignore.items() if k in truth)


def clusters_of(records, key) -> dict:
    clusters = defaultdict(list)
    for record in records if key else []:
        clusters[record[key]].append(record['image'])
    return clusters


def score_groups(scored, groups, clusters, settings, base) -> list[dict]:
    boot, rows = settings['bootstrap'], []
    for group, names, level in groups:
        metrics = group_metrics(scored, names, settings, full=level != 'small')
        if level == 'all' and len(clusters) >= boot['min_clusters']:
            for row in metrics:
                if row['metric'].endswith('_AP50'):
                    row['low'], row['high'] = cluster_bootstrap_ap(
                        scored, clusters, row['metric'].split('_')[0], .5,
                        boot['resamples'], boot['seed'])
        metrics.append({'metric': 'images', 'value': len(names), 'low': None, 'high': None, 'n': len(names)})
        rows.extend({**base, 'group': group, **row} for row in metrics)
    return rows


def score_pool(name, pool, runs, settings, thresholds, truths):
    """Pooled 'all' group over member datasets; clusters stay per clip."""
    scored, records, clusters = {}, [], defaultdict(list)
    for folder, manifest in runs:
        member = manifest['dataset']['name']
        member_records, member_scored, _ = score_run(folder, manifest, settings, thresholds, truths)
        scored.update(((f'{member}/{image}', *rest), value) for (image, *rest), value in member_scored.items())
        records.extend({**r, 'image': f'{member}/{r["image"]}'} for r in member_records)
        for record in member_records:
            clusters[f'{member}/{record[pool["bootstrap_by"]]}'].append(f'{member}/{record["image"]}')
    manifest = runs[0][1]
    base = {'run_id': '+'.join(folder.name for folder, _ in runs), 'dataset': name, 'model': manifest['model'],
            'variant': variant(manifest), 'imgsz': manifest['imgsz']}
    return score_groups(scored, [('all', [r['image'] for r in records], 'all')], clusters, settings, base)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/scoring.yaml')
    parser.add_argument('--runs', nargs='+', help='run ids under the runs folder; default all')
    parser.add_argument('--note', default='')
    parser.add_argument('--allow-limited', action='store_true', help='Score explicitly selected smoke runs')
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    thresholds = sorted(set(settings['ap_iou']) | set(settings['grid_iou']) | {settings['match_iou'], .5})
    if not args.runs and (args.allow_limited or settings.get('protocol')):
        parser.error('Protocol scoring and --allow-limited require explicit --runs')
    runs, skipped = find_runs(ROOT / settings['runs'], args.runs, args.allow_limited)
    if 'models' in settings:
        runs = [(folder, manifest) for folder, manifest in runs if manifest['model'] in settings['models']]
    if not runs:
        parser.error('No eligible prediction runs')
    if settings.get('protocol'):
        try:
            validate_protocol_runs(runs)
        except ValueError as error:
            parser.error(str(error))
    if any(m['confidence'] > settings['report_confidence'] for _, m in runs):
        parser.error('Operating confidence is below the saved prediction floor')
    rows, notes, curves, used, truths, small = [], {}, {}, [], {}, set()
    for folder, manifest in runs:
        name = manifest['dataset']['name']
        dataset = settings['datasets'].get(name, {})
        records, scored, ignored = score_run(folder, manifest, settings, thresholds, truths)
        groups = build_groups(records, dataset, settings['min_group_images'])
        for group, _, level in groups:
            notes[name, group] = dataset.get('notes', {}).get(group, '')
            if level == 'small':
                small.add((folder.name, group))
        base = {'run_id': folder.name, 'dataset': name, 'model': manifest['model'], 'variant': variant(manifest),
                'imgsz': manifest['imgsz']}
        rows.extend(score_groups(scored, groups, clusters_of(records, dataset.get('bootstrap_by')), settings, base))
        if settings.get('plot_all_models') or (manifest['model'], variant(manifest), manifest['imgsz']) == (
                settings['figure_model'], 'default', settings['figure_imgsz']):
            for group, names, _ in groups:
                if group in dataset.get('figure_groups', []):
                    key = (name, group, manifest['model'])
                    curves[key] = {}
                    for label in settings.get('labels', LABELS):
                        scores, matched, gt_scores, _, _ = pooled(scored, names, label, settings['match_iou'])
                        curves[key][label] = (*ranked_curve(scores, matched, len(gt_scores)), len(gt_scores))
        used.append({'run_id': folder.name, 'dataset': name, 'model': manifest['model'], 'variant': variant(manifest),
                     'model_sha256': manifest['model_sha256'], 'checkpoint': manifest.get('checkpoint'),
                     'manifest_sha256': sha256(folder / 'manifest.json'), 'imgsz': manifest['imgsz'],
                     'images': manifest['dataset']['images'], 'view_sha256': manifest['dataset']['view_sha256'],
                     'audit_run': manifest['dataset']['audit_run'], 'predictions_sha256': manifest['predictions_sha256'],
                     'confidence': manifest['confidence'], 'device': manifest['device'],
                     'inference_git_commit': manifest.get('git_commit'), 'ignore_regions': ignored})
        print(f'{folder.name} {name} {Path(manifest["model"]).stem} {variant(manifest)} {manifest["imgsz"]}: '
              f'{len(groups)} groups', flush=True)
    pools = []
    for name, pool in settings.get('pools', {}).items():
        combos = defaultdict(dict)
        for folder, manifest in runs:
            if manifest['dataset']['name'] in pool['members']:
                combos[manifest['model'], variant(manifest), manifest['imgsz']][manifest['dataset']['name']] = folder, manifest
        for combo, members in combos.items():
            if set(members) != set(pool['members']):
                continue
            rows.extend(score_pool(name, pool, [members[m] for m in pool['members']], settings, thresholds, truths))
            notes[name, 'all'] = pool.get('note', '')
            pools.append({'dataset': name, 'model': combo[0], 'variant': combo[1], 'imgsz': combo[2],
                          'runs': [members[m][0].name for m in pool['members']]})
            print(f'{name} {Path(combo[0]).stem} {combo[1]} {combo[2]}: pooled', flush=True)
    target = new_run_dir(ROOT / settings['output'])
    write_csv(target / 'metrics.csv', rows, FIELDS)
    if tuple(settings.get('labels', LABELS)) in (LABELS, tuple(reversed(LABELS))):
        write_csv(target / 'primary.csv', primary_table(rows, notes, settings, small), PRIMARY_FIELDS)
    check = cross_check(rows, settings, ROOT) if settings.get('reference') and (ROOT / settings['reference']['path']).is_file() else []
    if check:
        write_csv(target / 'crosscheck.csv', check, ['imgsz', 'label', 'metric', 'reference', 'scored', 'difference'])
    figures(target, rows, curves, settings)
    import matplotlib
    manifest = {'runs': used, 'pooled': pools, 'skipped_runs': skipped, 'config': settings,
                'args': vars(args) | {'config': str(args.config)}, 'config_sha256': sha256(args.config),
                'notes': {f'{d} {g}': n for (d, g), n in notes.items() if n},
                'interval_methods': {'recall_precision': 'Wilson 95%, n = ground-truth boxes (recall) or kept predictions (precision)',
                                     'AP50': 'cluster bootstrap by clip, percentile 95%, dataset or pool total only, where at least '
                                             f'{settings["bootstrap"]["min_clusters"]} clips',
                                     'ball_centre_recall': f'predicted ball centre inside the truth box grown by '
                                                           f'{settings["ball_centre_margin"]} px, greedy in score order; Wilson 95%'},
                'git': git_state(), 'python': platform.python_version(), 'numpy': np.__version__,
                'matplotlib': matplotlib.__version__,
                'code_sha256': {'script': sha256(Path(__file__)),
                                'evaluation': sha256(ROOT / 'sports_analyzer/evaluation.py')},
                'created_utc': datetime.now(timezone.utc).isoformat(), 'note': args.note}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str), encoding='utf-8')
    print('->', target.relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
