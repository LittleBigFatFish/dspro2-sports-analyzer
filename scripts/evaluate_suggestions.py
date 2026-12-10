"""How much of the player suggestions (sports_analyzer.suggestions) survives the local ground map, on GSR clips; CPU.

There is no annotated right suggestion. Each frame is built twice, from the true pitch positions and from the ground
map of its person boxes (scripts/evaluate_situation.map_frame, aligned to the truth), and the suggestions on the map
are scored against those on the truth: same kind, same holder, same best open option. The tuning clips run by
default; --report runs the report sets once.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import importlib
import json
import math
import os
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import write_csv
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_situation import ground_block, map_frame, read_frames
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.suggestions import CONFIGS, KINDS, settings_from, suggest

CODE = ('scripts/evaluate_suggestions.py', 'sports_analyzer/suggestions.py', 'sports_analyzer/situation.py',
        'sports_analyzer/pass_options.py', 'sports_analyzer/movement.py', 'sports_analyzer/analytics.py',
        'sports_analyzer/ground.py', 'scripts/evaluate_situation.py')
CREDIT = dict(labels='SoccerNet Game State Reconstruction (GSR)')
HOLDERS = ('both', 'truth_only', 'map_only', 'none')


def best_option(result):
    """Target of the pass link of a suggest result (the best open option of the holder), else None."""
    return next((b for a, b, kind in result['links'] if kind == 'pass'), None) if result else None


def holder_state(truth, other):
    a, b = truth['holder'] is not None, other is not None and other['holder'] is not None
    return 'both' if a and b else 'truth_only' if a else 'map_only' if b else 'none'


def evaluate_clip(job):
    """Per player and per frame rows of one clip: kinds and holders on the truth and on the map."""
    dataset, clip_dir, settings, ground_settings, step = job
    ground = importlib.import_module('sports_analyzer.ground')
    shape, balls, frames = read_frames(clip_dir, step)
    base = dict(dataset=dataset, clip=Path(clip_dir).name)
    players, rows = [], []
    for frame in frames:
        truth = suggest(frame, settings)
        mapped = map_frame(frame, shape, ground, ground_settings)
        other = None if mapped is None else suggest(mapped, settings)
        state = holder_state(truth, other) if other else None
        rows.append(dict(base, frame=frame['frame'], mapped=int(other is not None), holders=state,
                         holder_truth=truth['holder'], holder_map=other and other['holder'],
                         best_truth=best_option(truth), best_map=best_option(other)))
        for key, found in truth['players'].items():
            players.append(dict(base, frame=frame['frame'], id=key, role=next(p['role'] for p in frame['players']
                                                                                if p['id'] == key),
                                holders=state, kind_truth=found['kind'],
                                kind_map=other['players'][key]['kind'] if other else None,
                                text_truth=found['text'], text_map=other['players'][key]['text'] if other else None))
    return dict(base, frames=len(frames), balls=balls, players=players, rows=rows)


def kappa(confusion):
    """Cohen's kappa of a {(truth, other): count} table over KINDS; NaN when undefined."""
    total = sum(confusion.values())
    if not total:
        return math.nan
    seen = sum(v for (a, b), v in confusion.items() if a == b) / total
    rows = {k: sum(v for (a, _), v in confusion.items() if a == k) / total for k in KINDS}
    cols = {k: sum(v for (_, b), v in confusion.items() if b == k) / total for k in KINDS}
    chance = sum(rows[k] * cols[k] for k in KINDS)
    return (seen - chance) / (1 - chance) if chance < 1 else math.nan


def kind_row(players, name, subset, keep):
    """Same kind share, most frequent truth kind share and kappa over the mapped players that `keep` accepts."""
    part = [p for p in players if p['dataset'] == name and p['kind_map'] is not None and keep(p)]
    confusion = Counter((p['kind_truth'], p['kind_map']) for p in part)
    truth = Counter(p['kind_truth'] for p in part)
    top = truth.most_common(1)[0] if part else (None, 0)
    return dict(kind='kinds', dataset=name, subset=subset, players=len(part),
                same=sum(v for (a, b), v in confusion.items() if a == b), same_share=share(
                    sum(v for (a, b), v in confusion.items() if a == b), len(part)),
                most_frequent=top[0], most_frequent_share=share(top[1], len(part)), kappa=kappa(confusion),
                confusion=json.dumps({f'{a}>{b}': v for (a, b), v in sorted(confusion.items())}))


def holder_row(rows, name):
    """Frames mapped and skipped, holder found by both, one or none, same holder, same best open option."""
    part = [r for r in rows if r['dataset'] == name]
    mapped = [r for r in part if r['mapped']]
    both = [r for r in mapped if r['holders'] == 'both']
    same = [r for r in both if r['holder_truth'] == r['holder_map']]
    states = Counter(r['holders'] for r in mapped)
    return dict(kind='holders', dataset=name, frames=len(part), mapped=len(mapped), skipped=len(part) - len(mapped),
                **{f'holder_{k}': states[k] for k in HOLDERS}, holder_same=len(same),
                holder_same_share=share(len(same), len(both)),
                best_same=sum(r['best_truth'] == r['best_map'] for r in both),
                best_same_share=share(sum(r['best_truth'] == r['best_map'] for r in both), len(both)),
                best_same_given_holder=sum(r['best_truth'] == r['best_map'] for r in same),
                best_same_given_holder_share=share(sum(r['best_truth'] == r['best_map'] for r in same), len(same)),
                best_both_found=sum(r['best_truth'] is not None and r['best_map'] is not None for r in same))


def frequency_row(players, name):
    """How often each kind occurs on the truth positions, every frame of the step grid."""
    part = [p for p in players if p['dataset'] == name]
    counts = Counter(p['kind_truth'] for p in part)
    return dict(kind='frequency', dataset=name, players=len(part), **{f'n_{k}': counts[k] for k in KINDS},
                **{f'share_{k}': share(counts[k], len(part)) for k in KINDS})


def confusion_rows(players, name):
    part = Counter((p['kind_truth'], p['kind_map']) for p in players if p['dataset'] == name and p['kind_map'])
    return [dict(dataset=name, truth=a, map=b, count=v) for (a, b), v in sorted(part.items())]


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/suggestions.yaml')
    parser.add_argument('--datasets', nargs='+', help='default: the tuning datasets, with --report the report ones')
    parser.add_argument('--report', action='store_true', help='allow the report datasets (run once)')
    parser.add_argument('--output', type=Path, help='run folder root; default evaluation output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    evaluation, datasets = config['evaluation'], config['datasets']
    names = args.datasets or [n for n, d in datasets.items() if (d['use'] == 'report') == args.report]
    unknown = [n for n in names if n not in datasets]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(datasets)}')
    report = [n for n in names if datasets[n]['use'] != 'tuning']
    if report and not args.report:
        parser.error(f'{report} are report datasets: run them once with --report')
    settings = settings_from(config, ROOT, evaluation['axes'])
    ground_path = ROOT / evaluation['ground_config']
    ground_settings = ground_block(ground_path)
    clips = {n: [d for d in gsr.clip_dirs(ROOT / datasets[n]['path'])
                 if not datasets[n].get('clips') or d.name in datasets[n]['clips']] for n in names}
    configs = [args.config] + [ROOT / config[k] for k in CONFIGS] + [ground_path]
    target = new_run_dir(args.output or ROOT / evaluation['output'])
    manifest = dict(settings=dict(evaluation=evaluation, suggest=settings, ground=ground_settings, report=args.report),
                    complete=False, configs={shown(p): sha256(p) for p in configs},
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: datasets[n] for n in names},
                    clips_total={n: len(gsr.clip_dirs(ROOT / datasets[n]['path'])) for n in names},
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        truth='bbox_pitch_raw bottom middle of every annotated person and of the ball, metres; '
                              'frames 1, 1 + step, ...',
                        map='scripts/evaluate_situation.map_frame: ground.fit_frame on the clipped person boxes, '
                            'feet = bottom middle, ball = bottom middle of its box through to_ground, rigidly '
                            'aligned to the true positions; frames without the row fit skipped (few none); persons '
                            'and ball without a true position stay without one',
                        kinds='same kind of suggest on both over the players of the mapped frames; subsets: all, '
                              'placed (truth kind not none), and by holders (both, truth_only, map_only, none)',
                        holder='holder of suggest on both; best = target of the pass link (best open option), '
                               'compared on frames with a holder on both, also when the holder is the same',
                        frequency='kinds of suggest on the truth positions over every frame of the step grid'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        jobs = [(n, str(d), settings, ground_settings, evaluation['step']) for n in names for d in clips[n]]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        players, rows = [p for r in results for p in r['players']], [f for r in results for f in r['rows']]
        summary, confusion = [], []
        for n in names:
            summary.append(frequency_row(players, n))
            summary.append(holder_row(rows, n))
            summary.append(kind_row(players, n, 'all', lambda p: True))
            summary.append(kind_row(players, n, 'placed', lambda p: p['kind_truth'] != 'none'))
            summary += [kind_row(players, n, f'holders_{s}', lambda p, s=s: p['holders'] == s) for s in HOLDERS]
            confusion += confusion_rows(players, n)
        files = ['summary.csv', 'confusion.csv', 'players.csv', 'frames.csv']
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        write_csv(target / 'confusion.csv', confusion, ['dataset', 'truth', 'map', 'count'])
        write_csv(target / 'players.csv', tidy(players), list(dict.fromkeys(k for p in players for k in p)))
        write_csv(target / 'frames.csv', tidy(rows), list(dict.fromkeys(k for f in rows for k in f)))
        for r in summary:
            print(r['kind'], r['dataset'], r.get('subset', ''),
                  json.dumps(tidy({k: v for k, v in r.items() if k not in ('kind', 'dataset', 'subset')})), flush=True)
        manifest.update(files={n: sha256(target / n) for n in files},
                        balls={n: dict(sum((Counter(r['balls']) for r in results if r['dataset'] == n), Counter()))
                               for n in names},
                        clips=[dict(dataset=r['dataset'], clip=r['clip'], frames=r['frames']) for r in results])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
