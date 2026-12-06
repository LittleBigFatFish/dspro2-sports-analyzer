"""One compact report row per class set, dataset group, model and size, read from scoring runs."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256

GROUPS = {'soccernet_report_games': ['all'], 'soccernet_test_1fps': ['all'], 'gsr_valid_1fps': ['all'],
          'football': ['split=val', 'split=val|footage=real', 'split=val|footage=video_game'],
          'sportsaction_val_1fps': ['all'], 'soccana_train_fullframes': ['all'],
          'shared_validation': ['all', 'data_source=football', 'data_source=soccernet']}
FIELDS = ['classes', 'dataset', 'group', 'model', 'variant', 'imgsz', 'run_id', 'images', 'ball_n', 'person_AP50',
          'person_recall', 'player_AP50', 'player_recall', 'referee_AP50', 'referee_recall', 'ball_AP50', 'ball_recall',
          'ball_precision', 'ball_centre_recall']


def columns(c, t, m) -> dict:
    wanted = {'images': 'images', 'ball_centre_recall': f'ball_centre_recall_c{c}_m{m}px',
              'ball_precision': 'ball_precision'}
    for label in ('person', 'player', 'referee', 'ball'):
        wanted |= {f'{label}_AP50': f'{label}_AP50', f'{label}_recall': f'{label}_recall_c{c}_iou{t}'}
    return {metric: name for name, metric in wanted.items()}


def table(rows, classes, settings, sizes, variants=('default',)) -> list[dict]:
    wanted = columns(settings['report_confidence'], settings['match_iou'], settings['ball_centre_margin'])
    output = {}
    for row in rows:
        name = wanted.get(row['metric'])
        if (name is None or row['group'] not in GROUPS.get(row['dataset'], ()) or int(row['imgsz']) not in sizes
                or row['variant'] not in variants):
            continue
        key = (row['dataset'], row['group'], row['model'], row['variant'], int(row['imgsz']))
        values = output.setdefault(key, {'classes': classes, 'run_id': row['run_id']})
        values[name] = row['value']
        if name == 'ball_recall':
            values['ball_n'] = row['n']
    order = list(GROUPS)
    return [{'dataset': d, 'group': g, 'model': m, 'variant': v, 'imgsz': s, **values}
            for (d, g, m, v, s), values in sorted(output.items(), key=lambda item: (
                order.index(item[0][0]), GROUPS[item[0][0]].index(item[0][1]), item[0][4], item[0][2]))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--common', required=True, help='scoring run with ball and person')
    parser.add_argument('--football', help='scoring run with ball, player and referee')
    parser.add_argument('--sizes', nargs='+', type=int, default=[640, 1280])
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/report_table')
    args = parser.parse_args()
    rows, sources = [], {}
    for classes, run in (('common', args.common), ('football', args.football)):
        if not run:
            continue
        folder = ROOT / 'outputs/scoring' / run
        settings = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['config']
        with (folder / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
            rows += table(csv.DictReader(stream), classes, settings, args.sizes)
        sources[classes] = {'run': run, 'metrics_sha256': sha256(folder / 'metrics.csv')}
    target = new_run_dir(args.output)
    with (target / 'report_table.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    manifest = {'scoring': sources, 'groups': GROUPS, 'sizes': args.sizes, 'rows': len(rows),
                'table_sha256': sha256(target / 'report_table.csv'), 'code_sha256': sha256(Path(__file__)),
                'git': git_state(), 'created_utc': datetime.now(timezone.utc).isoformat()}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('->', target.relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
