"""Pass options against real SkillCorner passes, and the ball holder of the image rule against the pitch rule on GSR.

--tune tries the grid on the 12 SkillCorner tune matches (with --benchmark holder: counts on the GSR tuning clips);
a report run reads the frozen chosen block and scores the 8 held-out matches (or GSR valid and test) once. CPU only.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import json
import math
import os
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import write_csv
from scripts.evaluate_flow import share, tidy
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import analytics, gsr
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.pass_options import chance, features, holder, score, top_chance
from sports_analyzer.skillcorner import analytics_frame, iter_frames, match_files, player_teams, read_csv, read_json
from sports_analyzer.skillcorner_eval import check_split, possession_rows, side_of

CODE = ('scripts/evaluate_pass_options.py', 'sports_analyzer/pass_options.py', 'sports_analyzer/analytics.py',
        'sports_analyzer/skillcorner.py', 'sports_analyzer/skillcorner_eval.py', 'sports_analyzer/gsr.py')
VIEWS = ('all', 'seen')
SUBSETS = ('all', 'open_play')
METHODS = ('rule', 'nearest', 'lane', 'room')
EXTRA = ('rule_direction', 'forward')
OUTCOMES = ('same', 'both_none', 'image_only', 'pitch_only', 'different')


def attack_sign(row):
    # left_to_right attacks the goal at positive x.
    return {'left_to_right': 1.0, 'right_to_left': -1.0}.get(row['attacking_side'])


def pass_rows(events, match, set_pieces):
    """Possessions ending in a pass with a targeted player; the pass starts at the last frame of the possession."""
    out = []
    for r in possession_rows(events):
        if r['end_type'] != 'pass' or not r['player_targeted_id']:
            continue
        out.append(dict(frame=int(r['frame_end']), period=int(r['period']), passer=int(r['player_id']),
                        target=int(float(r['player_targeted_id'])), team=side_of(r['team_id'], match),
                        outcome=r['pass_outcome'], completed=r['pass_outcome'] == 'successful',
                        set_piece=r['start_type'] in set_pieces, attack=attack_sign(r)))
    return out


def view_record(frame, item):
    """Features of every teammate of the passer, with metres towards the goal attacked, and the target's index."""
    me = next((p for p in frame['players'] if p['id'] == item['passer'] and p['position'] is not None), None)
    if me is None:
        return None, 'passer_missing'
    found = features(frame, item['passer'])
    index = next((i for i, o in enumerate(found) if o['id'] == item['target']), None)
    if index is None:
        return None, 'target_missing'
    for o in found:
        o['forward'] = (o['position'][0] - me['position'][0]) * (item['attack'] or 0.0)
    return dict(options=found, index=index), None


def match_job(job):
    """Pass records of one match: the frame where each pass starts, in full and with seen players only."""
    match_dir, set_pieces, pitch = job
    paths = match_files(match_dir)
    match, events = read_json(paths['match']), read_csv(paths['events'])
    teams, items = player_teams(match), pass_rows(events, match, set(set_pieces))
    need, frames = {t['frame'] for t in items}, {}
    for raw in iter_frames(paths['tracking']):
        if raw['frame'] in need:
            frame = analytics_frame(raw, teams)
            seen = {p['player_id']: bool(p['is_detected']) for p in raw['player_data']}
            for p in frame['players']:
                p['seen'] = seen[p['id']]
            frames[raw['frame']] = frame
    records, skipped = [], Counter()
    for item in items:
        frame = frames.get(item['frame'])
        if frame is None or not frame['players']:
            skipped['no_tracking'] += 1
            continue
        record = dict(item, match_id=match['id'], holder=holder(frame, pitch), ball=frame['ball'] is not None,
                      views={})
        for view in VIEWS:
            part = frame if view == 'all' else dict(frame, players=[p for p in frame['players'] if p['seen']])
            found, reason = view_record(part, item)
            if reason:
                skipped[f'{view}_{reason}'] += 1
            else:
                record['views'][view] = found
        if record['views']:
            records.append(record)
    return dict(match_id=match['id'], passes=len(items), records=records, skipped=dict(skipped))


def methods(rule, forward_weight=None):
    """Scorers of one option: the rule, nearest teammate first (distance alone), lane alone, room alone."""
    out = dict(rule=lambda o: score(o, rule), nearest=lambda o: -o['distance'], lane=lambda o: o['lane'],
               room=lambda o: o['room'])
    if forward_weight is not None:
        out.update(rule_direction=lambda o: score(o, rule) + forward_weight * o['forward'],
                   forward=lambda o: o['forward'])
    return out


def hits(view, scorers):
    """Chance of the target to be first and among the first three per scorer, ties broken at random."""
    out = {}
    for name, scorer in scorers.items():
        values = [scorer(o) for o in view['options']]
        out.update({f'{name}_top1': top_chance(values, view['index'], 1),
                    f'{name}_top3': top_chance(values, view['index'], 3)})
    n = len(view['options'])
    return dict(out, chance_top1=chance(n, 1), chance_top3=chance(n, 3))


def pooled(rows, keys):
    return {k: sum(r[k] for r in rows) / len(rows) if rows else None for k in keys}


def draws_of(groups, keys, draws, seed):
    """Pooled means of `keys` for each draw of the groups (matches or clips) with replacement."""
    groups = [rows for rows in groups.values() if rows]
    rng = np.random.default_rng(seed)
    sums = np.array([[sum(r[k] for r in rows) for k in keys] for rows in groups], float)
    sizes = np.array([len(rows) for rows in groups], float)
    picks = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    return dict(zip(keys, ((picks @ sums) / (picks @ sizes)[:, None]).T))


def interval(values, level):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    return tuple(float(v) for v in np.percentile(values, [50 * (1 - level), 50 * (1 + level)]))


def summary_rows(records, scorers, lane_open, spec, label):
    """Per view and subset: hit rates of every scorer and of chance, with intervals over matches, and the lane flag."""
    out, lanes = [], []
    names = [*scorers, 'chance']
    for view, subset in product(VIEWS, SUBSETS):
        part = [r for r in records if view in r['views'] and (subset == 'all' or not r['set_piece'])]
        if not part:
            continue
        rows = [dict(hits(r['views'][view], scorers), match_id=r['match_id']) for r in part]
        groups = defaultdict(list)
        for row in rows:
            groups[row['match_id']].append(row)
        keys = [f'{m}_top{k}' for m in names for k in (1, 3)]
        means, sample = pooled(rows, keys), draws_of(groups, keys, spec['draws'], spec['seed'])
        line = dict(set=label, view=view, subset=subset, passes=len(rows), matches=len(groups),
                    options_mean=sum(len(r['views'][view]['options']) for r in part) / len(part))
        for key in keys:
            line.update({key: means[key], **dict(zip((f'{key}_low', f'{key}_high'),
                                                     interval(sample[key], spec['level'])))})
        derived = dict(top3_ratio=lambda m: m['rule_top3'] / m['chance_top3'],
                       top1_ratio=lambda m: m['rule_top1'] / m['chance_top1'],
                       top1_gap=lambda m: m['rule_top1'] - m['nearest_top1'],
                       top3_gap=lambda m: m['rule_top3'] - m['nearest_top3'])
        if 'rule_direction' in scorers:
            derived.update(direction_top1_gain=lambda m: m['rule_direction_top1'] - m['rule_top1'],
                           direction_top3_gain=lambda m: m['rule_direction_top3'] - m['rule_top3'])
        for key, f in derived.items():
            line.update({key: f(means), **dict(zip((f'{key}_low', f'{key}_high'), interval(f(sample), spec['level'])))})
        out.append(line)
        lanes.append(lane_row(part, view, subset, lane_open, spec, label))
    return out, lanes


def lane_row(records, view, subset, lane_open, spec, label):
    """Completion of real passes whose lane to the target we call open against those we call blocked."""
    rows, groups = [], defaultdict(list)
    for r in records:
        found = r['views'][view]
        is_open = found['options'][found['index']]['lane'] >= lane_open
        row = dict(open=int(is_open), open_done=int(is_open and r['completed']), blocked=int(not is_open),
                   blocked_done=int(not is_open and r['completed']))
        rows.append(row)
        groups[r['match_id']].append(row)
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    sample = draws_of(groups, list(total), spec['draws'], spec['seed'])
    rate_open, rate_blocked = sample['open_done'] / sample['open'], sample['blocked_done'] / sample['blocked']
    gap = share(total['open_done'], total['open']) - share(total['blocked_done'], total['blocked']) \
        if total['open'] and total['blocked'] else None
    return dict(set=label, view=view, subset=subset, passes=len(rows), lane_open_m=lane_open,
                open=total['open'], open_completed=total['open_done'],
                open_rate=share(total['open_done'], total['open']),
                open_rate_interval=interval(rate_open, spec['level']), blocked=total['blocked'],
                blocked_completed=total['blocked_done'], blocked_rate=share(total['blocked_done'], total['blocked']),
                blocked_rate_interval=interval(rate_blocked, spec['level']), gap=gap,
                gap_interval=interval(rate_open - rate_blocked, spec['level']))


def tuning_rows(records, grid):
    """Hit rates of every grid rule on all passes, full tracking; forward_weight 0 here."""
    part = [r['views']['all'] for r in records if 'all' in r['views']]
    out = []
    for weight, cap in product(grid['distance_weight'], grid['cap']):
        rule = dict(distance_weight=weight, cap=cap)
        rows = [hits(v, dict(rule=lambda o: score(o, rule))) for v in part]
        out.append(dict(distance_weight=weight, cap=cap, passes=len(rows), **pooled(rows, ('rule_top1', 'rule_top3'))))
    return sorted(out, key=lambda r: (-r['rule_top1'], -r['rule_top3']))


def forward_rows(records, rule, weights):
    part = [r['views']['all'] for r in records if 'all' in r['views']]
    out = []
    for weight in weights:
        rows = [hits(v, dict(rule_direction=lambda o: score(o, rule) + weight * o['forward'])) for v in part]
        out.append(dict(forward_weight=weight, passes=len(rows),
                        **pooled(rows, ('rule_direction_top1', 'rule_direction_top3'))))
    return sorted(out, key=lambda r: (-r['rule_direction_top1'], -r['rule_direction_top3']))


def chosen_block(config):
    """The frozen chosen block; refuses a missing or null value."""
    block = config.get('chosen') or {}
    if any(block.get(k) is None for k in ('distance_weight', 'cap', 'forward_weight')):
        raise ValueError('chosen: distance_weight, cap and forward_weight must be set after --tune')
    if block['cap'] <= 0 or block['distance_weight'] < 0:
        raise ValueError('chosen: cap must be positive and distance_weight not negative')
    return block


def targets(line, config):
    """Status of the two targets on one summary row."""
    ratio, gap = line['top3_ratio'], line['top1_gap']
    return dict(top3=dict(config['top3'], value=ratio, interval=(line['top3_ratio_low'], line['top3_ratio_high']),
                          status='met' if ratio >= config['top3']['min_ratio'] else 'missed'),
                top1=dict(config['top1'], value=gap, rule=line['rule_top1'], nearest=line['nearest_top1'],
                          interval=(line['top1_gap_low'], line['top1_gap_high']),
                          status='met' if gap > 0 else 'missed'))


def pass_lines(records, scorers, lane_open):
    out = []
    for r in records:
        for view, found in r['views'].items():
            target = found['options'][found['index']]
            out.append(dict(match_id=r['match_id'], frame=r['frame'], period=r['period'], view=view, team=r['team'],
                            passer=r['passer'], target=r['target'], holder=r['holder'], outcome=r['outcome'],
                            set_piece=int(r['set_piece']), options=len(found['options']),
                            distance=target['distance'], lane=target['lane'], room=target['room'],
                            forward=target['forward'], lane_open=int(target['lane'] >= lane_open),
                            **hits(found, scorers)))
    return out


def passes(args, config, chosen, manifest, target):
    block = yaml.safe_load((ROOT / config['analytics_config']).read_text(encoding='utf-8'))
    settings, pitch, spec = block['skillcorner'], block['pitch'], config['bootstrap']
    folder = args.source / 'data/matches'
    tune, test = check_split(settings['tune'], settings['test'], [int(p.name) for p in folder.iterdir() if p.is_dir()])
    matches, label = (tune, 'tune') if args.tune else (test, 'test')
    manifest['settings'].update(split=dict(tune=tune, test=test), scored=label, pitch_holder=pitch,
                                set_pieces=settings['set_pieces'])
    jobs = [(folder / str(m), settings['set_pieces'], pitch) for m in matches]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(match_job, jobs))
    records = [r for res in results for r in res['records']]
    lane_open, files = config['rule']['lane_open'], []
    if args.tune:
        tuning = tuning_rows(records, config['grid'])
        best = {k: tuning[0][k] for k in ('distance_weight', 'cap')}
        rule = dict(best, lane_open=lane_open)
        forward = forward_rows(records, rule, config['grid']['forward_weight'])
        write_csv(target / 'tuning.csv', tidy(tuning), list(tuning[0]))
        write_csv(target / 'forward_tuning.csv', tidy(forward), list(forward[0]))
        files += ['tuning.csv', 'forward_tuning.csv']
        weight = forward[0]['forward_weight']
        manifest['best'] = dict(rule=best, forward_weight=weight, top=tuning[:5], forward_top=forward[:3])
    else:
        rule, weight = dict(chosen, lane_open=lane_open), chosen['forward_weight']
    scorers = methods(rule, weight)
    summary, lanes = summary_rows(records, scorers, lane_open, spec, label)
    main = next(r for r in summary if r['view'] == 'all' and r['subset'] == 'all')
    result = targets(main, config['targets'])
    manifest['targets'] = dict(result, judged_on=None if args.tune else 'test, view all, subset all',
                               note='--tune shows the targets on the tune matches only; judged on test')
    with_ball = [r for r in records if r['ball']]
    manifest['counts'] = dict(
        matches={str(res['match_id']): dict(passes=res['passes'], records=len(res['records']), skipped=res['skipped'])
                 for res in results},
        passes=sum(res['passes'] for res in results), records=len(records),
        skipped=dict(sum((Counter(res['skipped']) for res in results), Counter())),
        views={v: sum(v in r['views'] for r in records) for v in VIEWS},
        completed=sum(r['completed'] for r in records), set_piece=sum(r['set_piece'] for r in records),
        holder_with_ball=len(with_ball), holder_is_passer=sum(r['holder'] == r['passer'] for r in with_ball),
        holder_none=sum(r['holder'] is None for r in with_ball))
    lines = pass_lines(records, scorers, lane_open)
    write_csv(target / 'passes.csv', tidy(lines), list(lines[0]))
    write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
    write_csv(target / 'lane.csv', tidy(lanes), list(lanes[0]))
    manifest['rule'] = dict(rule, forward_weight=weight)
    manifest['summary'], manifest['lane'] = summary, lanes
    return files + ['passes.csv', 'summary.csv', 'lane.csv']


def role_of(annotation):
    return (annotation.get('attributes') or {}).get('role')


def gsr_frames(clip_dir):
    """Per labelled frame the number of balls and two analytics frames: image (feet point, box height, ball box
    centre) and pitch (bbox_pitch_raw bottom middle of players and ball, metres)."""
    data = json.loads((Path(clip_dir) / gsr.LABELS).read_text(encoding='utf-8'))
    frames = {str(i['image_id']): int(Path(i['file_name']).stem) for i in data['images']}
    objects = defaultdict(list)
    for a in data['annotations']:
        if a.get('supercategory') == 'object':
            objects[frames[str(a['image_id'])]].append(a)
    out = []
    for frame in sorted(frames.values()):
        items = objects.get(frame, [])
        image, pitch = dict(frame=frame, ball=None, players=[]), dict(frame=frame, ball=None, players=[])
        for a in items:
            if role_of(a) not in analytics.HOLDER_ROLES:
                continue
            box, raw = a.get('bbox_image') or {}, a.get('bbox_pitch_raw') or {}
            values, spot = [box.get(k) for k in 'xywh'], [raw.get('x_bottom_middle'), raw.get('y_bottom_middle')]
            base = dict(id=a['track_id'], team=(a.get('attributes') or {}).get('team'), role=role_of(a))
            if all(map(gsr.number, values)) and values[3] > 0:
                x, y, w, h = values
                image['players'].append(dict(base, position=(x + w/2, y + h), height=h))
            pitch['players'].append(dict(base, position=tuple(spot) if all(map(gsr.number, spot)) else None))
        balls = [a for a in items if role_of(a) == 'ball']
        if len(balls) == 1:
            box, raw = balls[0].get('bbox_image') or {}, balls[0].get('bbox_pitch_raw') or {}
            values, spot = [box.get(k) for k in 'xywh'], [raw.get('x_bottom_middle'), raw.get('y_bottom_middle')]
            if all(map(gsr.number, values)):
                image['ball'] = (values[0] + values[2]/2, values[1] + values[3]/2)
            if all(map(gsr.number, spot)):
                pitch['ball'] = tuple(spot)
        out.append(dict(frame=frame, balls=len(balls), image=image, pitch=pitch))
    return out


def outcome(image_holder, pitch_holder):
    if image_holder is None and pitch_holder is None:
        return 'both_none'
    if image_holder == pitch_holder:
        return 'same'
    if pitch_holder is None:
        return 'image_only'
    return 'pitch_only' if image_holder is None else 'different'


def clip_job(job):
    """Per frame of one clip: balls, which positions the ball has, both holders and how they compare."""
    dataset, clip_dir, image_settings, pitch_settings = job
    rows = []
    for f in gsr_frames(clip_dir):
        row = dict(dataset=dataset, clip=Path(clip_dir).name, frame=f['frame'], balls=f['balls'],
                   ball_image=int(f['image']['ball'] is not None), ball_pitch=int(f['pitch']['ball'] is not None))
        compared = row['ball_image'] and row['ball_pitch']
        row['image_holder'] = holder(f['image'], image_settings, 'image') if row['ball_image'] else None
        row['pitch_holder'] = holder(f['pitch'], pitch_settings) if row['ball_pitch'] else None
        row['compared'] = int(bool(compared))
        row['outcome'] = outcome(row['image_holder'], row['pitch_holder']) if compared else None
        rows.append(row)
    return rows


def holder_summary(rows, datasets, spec):
    out = []
    for name in datasets:
        part = [r for r in rows if r['dataset'] == name]
        compared = [dict(r, **{k: int(r['outcome'] == k) for k in OUTCOMES},
                         image_found=int(r['image_holder'] is not None), pitch_found=int(r['pitch_holder'] is not None),
                         both_found=int(r['image_holder'] is not None and r['pitch_holder'] is not None))
                    for r in part if r['compared']]
        line = dict(dataset=name, clips=len({r['clip'] for r in part}), frames=len(part),
                    frames_no_ball=sum(r['balls'] == 0 for r in part),
                    frames_one_ball=sum(r['balls'] == 1 for r in part),
                    frames_many_balls=sum(r['balls'] > 1 for r in part),
                    one_ball_no_pitch=sum(r['balls'] == 1 and not r['ball_pitch'] for r in part),
                    one_ball_no_image=sum(r['balls'] == 1 and not r['ball_image'] for r in part),
                    image_found_all_frames=share(sum(r['image_holder'] is not None for r in part), len(part)),
                    compared=len(compared))
        if compared:
            groups = defaultdict(list)
            for r in compared:
                groups[r['clip']].append(r)
            keys = [*OUTCOMES, 'image_found', 'pitch_found', 'both_found']
            means, sample = pooled(compared, keys), draws_of(groups, keys, spec['draws'], spec['seed'])
            for key in keys:
                line.update({f'{key}_n': sum(r[key] for r in compared), key: means[key],
                             f'{key}_interval': interval(sample[key], spec['level'])})
            agree = lambda m: m['same'] / (m['same'] + m['different'])
            both = means['same'] + means['different']
            line.update(same_when_both_found=agree(means) if both else None,
                        same_when_both_found_interval=interval(agree(sample), spec['level']))
        out.append(line)
    return out


def holders(args, config, manifest, target):
    block = yaml.safe_load((ROOT / config['analytics_config']).read_text(encoding='utf-8'))
    sets = config['gsr']['tune' if args.tune else 'report']
    manifest['settings'].update(image_holder=block['image'], pitch_holder=block['pitch'], datasets=sets)
    jobs = []
    for name, spec in sets.items():
        dirs = gsr.clip_dirs(ROOT / spec['path'])
        wanted = spec.get('clips')
        if wanted and set(wanted) - {d.name for d in dirs}:
            raise ValueError(f'{name}: clips not found {sorted(set(wanted) - {d.name for d in dirs})}')
        jobs += [(name, d, block['image'], block['pitch']) for d in dirs if not wanted or d.name in wanted]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(clip_job, jobs) for r in part]
    summary = holder_summary(rows, list(sets), config['bootstrap'])
    write_csv(target / 'holder_frames.csv', tidy(rows), list(rows[0]))
    write_csv(target / 'holder.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
    manifest['holder'] = summary
    return ['holder_frames.csv', 'holder.csv']


def main():
    parser = ArgumentParser()
    parser.add_argument('--benchmark', choices=('passes', 'holder'), default='passes')
    parser.add_argument('--tune', action='store_true', help='tuning data only; judges no target')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/pass_options.yaml')
    parser.add_argument('--source', type=Path, default=ROOT / 'data/raw/skillcorner_opendata')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    chosen = None if args.tune or args.benchmark == 'holder' else chosen_block(config)
    target = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(benchmark=args.benchmark, tune=args.tune, complete=False,
                    settings=dict(rule=config['rule'], grid=config['grid'], chosen=chosen,
                                  bootstrap=config['bootstrap']),
                    config=shown(args.config), config_sha256=sha256(args.config),
                    analytics_config=config['analytics_config'],
                    analytics_config_sha256=sha256(ROOT / config['analytics_config']),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        passes='player_possession rows with end_type pass and a player_targeted_id; the positions '
                               'are those of frame_end (the pass starts); completed = pass_outcome successful; '
                               'set piece = passer possession start_type in the set_pieces list',
                        options='teammates of the passer (player or goalkeeper, known team, position) without the '
                                'passer; opponents likewise; seen view: only players with is_detected, the passer and '
                                'the target must be seen',
                        hits='chance of the target to be first or among the first three, ties broken at random; '
                             'chance = 1 / n and min(3, n) / n',
                        uncertainty='percentile interval of pooled values over matches (clips) drawn with '
                                    'replacement',
                        holder='image rule: analytics.holder image mode on the annotated boxes (feet point, box '
                               'height, ball box centre); pitch rule: pitch mode on bbox_pitch_raw bottom middle of '
                               'players and ball; frames with exactly one ball annotation'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        files = (passes(args, config, chosen, manifest, target) if args.benchmark == 'passes'
                 else holders(args, config, manifest, target))
        manifest['files'] = {n: sha256(target / n) for n in files}
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    if args.benchmark == 'passes':
        print('Counts:', json.dumps(tidy({k: v for k, v in manifest['counts'].items() if k != 'matches'})))
        if 'best' in manifest:
            print('Best:', json.dumps(tidy(manifest['best'])))
        for r in manifest['summary']:
            keys = [k for k in r if k.endswith(('top1', 'top3', 'ratio', 'gap', 'gain')) or k == 'passes']
            print('Summary', r['view'], r['subset'], json.dumps(tidy({k: r[k] for k in keys})))
        for r in manifest['lane']:
            print('Lane', r['view'], r['subset'], json.dumps(tidy({k: r[k] for k in r if k not in ('set', 'view',
                                                                                                 'subset')})))
        for name, result in manifest['targets'].items():
            if isinstance(result, dict):
                print(f'Target {name}: {result["status"]}', json.dumps(tidy(result)))
    else:
        for r in manifest['holder']:
            print('Holder', json.dumps(tidy(r)))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
