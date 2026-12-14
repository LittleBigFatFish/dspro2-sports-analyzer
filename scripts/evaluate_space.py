"""Space control map against real SkillCorner passes (--part passes) and our map against the true map (--part map).

passes: at the frame each pass is played, the passer's team margin at four end spots (reception, target now, target
ahead, target lead) with velocities (v) and by distance only (d), and the receiver's room (n); how well each separates
completed from failed passes. --tune sweeps reaction_s and max_speed on the 12 tune matches and measures the ball speed;
without it the frozen settings run on the 8 held-out matches (map: GSR valid and test) and the targets are judged.
map: per moment of the stored flow samples, the map of the annotated boxes through our ground map with flow velocities
against the map of the true positions with true velocities, on the same spots. CPU only.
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
from scripts.evaluate_clip import track_labels
from scripts.evaluate_depth_speed import load_manifest, pitch_points
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_flow_direction import read_samples
from scripts.evaluate_pass_options import draws_of, interval
from scripts.evaluate_situation import rigid
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr, space
from sports_analyzer.clip import build_frame, load_settings, read_yaml
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import status
from sports_analyzer.movement import TEAMS
from sports_analyzer.skillcorner import FPS, iter_frames, match_files, player_teams, read_csv, read_json
from sports_analyzer.skillcorner_eval import check_split, possession_rows, side_of

CODE = ('scripts/evaluate_space.py', 'sports_analyzer/space.py', 'sports_analyzer/skillcorner.py',
        'sports_analyzer/clip.py', 'sports_analyzer/ground.py')
WAYS = ('v', 'd', 'n')
MAP_WAYS = ('v', 'd')
SPOTS = ('reception', 'target_now', 'target_ahead', 'target_lead')
# Bands of the time from the pass to the reception spot, uncapped passes; capped ones are a band of their own.
BANDS = (('under_1s', 1.0), ('1_to_2s', 2.0), ('2_to_3s', math.inf))
OWNERS = ('own', 'other', 'contested')
FIELD = ('player', 'goalkeeper')


def number(value):
    return float(value) if value not in (None, '') else None


def pass_items(events, match, flight):
    """Possessions ending in a pass with a targeted player: pass frame, reception frame and the provider's spot."""
    rows, out = possession_rows(events), []
    for i, r in enumerate(rows):
        if r['end_type'] != 'pass' or not r['player_targeted_id']:
            continue
        nxt = rows[i + 1] if i + 1 < len(rows) and rows[i + 1]['period'] == r['period'] else None
        end, latest = int(r['frame_end']), int(r['frame_end']) + flight
        given = number(r['player_targeted_x_reception']), number(r['player_targeted_y_reception'])
        # Event coordinates face the attacking direction; the tracking ones do not.
        flip = -1.0 if r['attacking_side'] == 'right_to_left' else 1.0
        out.append(dict(frame=end, period=int(r['period']), passer=int(r['player_id']),
                        target=int(float(r['player_targeted_id'])), team=side_of(r['team_id'], match),
                        outcome=r['pass_outcome'], completed=r['pass_outcome'] == 'successful',
                        reception_frame=min(int(nxt['frame_start']), latest) if nxt else latest,
                        capped=nxt is None or int(nxt['frame_start']) > latest,
                        given=(flip * given[0], flip * given[1]) if None not in given else None))
    return out


def positions(raw):
    return {p['player_id']: (p['x'], p['y']) for p in raw['player_data'] if p['x'] is not None and p['y'] is not None}


def match_job(job):
    """Pass records of one match: players with position and velocity at the pass frame, the target's tracked path
    over the next max_flight_s ({frames after the pass: position}, same period) and the reception spot."""
    match_dir, window, flight = job
    paths = match_files(match_dir)
    match, events = read_json(paths['match']), read_csv(paths['events'])
    teams, items = player_teams(match), pass_items(events, match, flight)
    need = {f for t in items for f in (t['frame'] - window, *range(t['frame'], t['frame'] + flight + 1))}
    frames = {raw['frame']: (raw['period'], positions(raw)) for raw in iter_frames(paths['tracking'])
              if raw['frame'] in need}
    records, skipped = [], Counter()
    for item in items:
        now, before = frames.get(item['frame']), frames.get(item['frame'] - window)
        if now is None or not now[1] or item['passer'] not in now[1] or item['target'] not in now[1]:
            skipped['no_tracking'] += 1
            continue
        old = before[1] if before is not None and before[0] == now[0] else {}
        players = [dict(id=k, team=teams.get(k), role='player', position=xy,
                        velocity=tuple((np.asarray(xy) - old[k]) / (window / FPS)) if k in old else None)
                   for k, xy in now[1].items()]
        path = {}
        for step in range(flight + 1):
            later = frames.get(item['frame'] + step)
            if later is not None and later[0] == now[0] and item['target'] in later[1]:
                path[step] = later[1][item['target']]
        reception = path.get(item['reception_frame'] - item['frame'])
        check = math.dist(reception, item['given']) if reception and item['given'] and not item['capped'] else None
        records.append(dict(item, match_id=match['id'], players=players, path=path, reception=reception, check=check,
                            elapsed=(item['reception_frame'] - item['frame']) / FPS,
                            with_velocity=sum(p['velocity'] is not None for p in players)))
    return dict(match_id=match['id'], passes=len(items), records=records, skipped=dict(skipped))


def person(record, id):
    return next(p for p in record['players'] if p['id'] == id)


def ball_speed(records):
    """Median of passer-to-reception distance over the elapsed time, completed passes not capped, m/s."""
    speeds = [math.dist(person(r, r['passer'])['position'], r['reception']) / r['elapsed'] for r in records
              if r['completed'] and not r['capped'] and r['reception'] is not None and r['elapsed'] > 0]
    return float(np.median(speeds)) if speeds else math.nan, len(speeds)


def flight_time(distance, speed, cap):
    """Seconds of a pass over `distance` metres at the ball speed, at most `cap`."""
    return min(distance / speed, cap)


def ahead_spot(path, seconds, fps=FPS):
    """Tracked position `seconds` after the pass from {frames after the pass: position}; None when missing."""
    return path.get(round(seconds * fps))


def lead_spot(position, velocity, seconds):
    """Position moved by its velocity over `seconds`; without a velocity it stays."""
    return tuple(float(v) for v in np.asarray(position, float) + np.asarray(velocity or (0.0, 0.0), float) * seconds)


def room(record):
    """Distance of the nearest opponent of the passer's team to the target at the pass, metres."""
    spot = person(record, record['target'])['position']
    return min((math.dist(p['position'], spot) for p in record['players']
                if p['team'] is not None and p['team'] != record['team']), default=math.inf)


def add_spots(records, speed, cap):
    """The four end spots of every record (None where missing) and the flight time H."""
    for r in records:
        me, mate = person(r, r['passer']), person(r, r['target'])
        r['flight'] = flight_time(math.dist(me['position'], mate['position']), speed, cap)
        r['spots'] = dict(reception=r['reception'], target_now=mate['position'],
                          target_ahead=ahead_spot(r['path'], r['flight']),
                          target_lead=lead_spot(mate['position'], mate['velocity'], r['flight']))
        r['room'] = room(r)
        r['lead_still'] = mate['velocity'] is None


def signed(record, spot, settings, way):
    """Passer's team margin at the spot (v, d: seconds, positive = passer's team first); n: the room, metres."""
    if way == 'n':
        return record['room']
    times = space.control_at(dict(players=record['players']), spot, settings, moving=way == 'v')['times']
    other = next(t for t in times if t != record['team'])
    return times[other] - times[record['team']]


def owner_of(value, limit):
    return 'contested' if abs(value) < limit else 'own' if value > 0 else 'other'


def auc(scores, labels):
    """Chance that a completed pass has a larger score than a failed one, ties counted half."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    good, bad = labels.sum(), (~labels).sum()
    if not good or not bad:
        return math.nan
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse.ravel()]
    return float((ranks[labels].sum() - good * (good + 1) / 2) / (good * bad))


def margins(records, spot, settings, ways=WAYS):
    """Rows with match, completed, elapsed and the value of each way at the spot; passes without the spot left out."""
    return [dict(match_id=r['match_id'], completed=r['completed'], elapsed=r['elapsed'], capped=r['capped'],
                 **{w: signed(r, r['spots'][spot], settings, w) for w in ways})
            for r in records if r['spots'][spot] is not None]


def auc_draws(rows, ways, spec):
    """AUC of each way and of v minus d, with percentile intervals over matches drawn with replacement."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['match_id']].append(row)
    keys, rng = sorted(groups), np.random.default_rng(spec['seed'])
    arrays = {k: (np.array([[r[w] for w in ways] for r in groups[k]]), np.array([r['completed'] for r in groups[k]]))
              for k in keys}
    sample = []
    for _ in range(spec['draws']):
        pick = rng.choice(len(keys), len(keys))
        values = np.concatenate([arrays[keys[i]][0] for i in pick])
        labels = np.concatenate([arrays[keys[i]][1] for i in pick])
        sample.append([auc(values[:, j], labels) for j in range(len(ways))])
    sample = np.array(sample)
    out = {}
    for j, w in enumerate(ways):
        out[f'auc_{w}'] = auc([r[w] for r in rows], [r['completed'] for r in rows])
        out[f'auc_{w}_low'], out[f'auc_{w}_high'] = interval(sample[:, j], spec['level'])
    if 'v' in ways and 'd' in ways:
        out['auc_gap_v_d'] = out['auc_v'] - out['auc_d']
        gap = sample[:, ways.index('v')] - sample[:, ways.index('d')]
        out['auc_gap_v_d_low'], out['auc_gap_v_d_high'] = interval(gap, spec['level'])
    return out


def owner_rows(rows, settings, spot, label, spec):
    """Completion by owner of the end spot for v and d, and the share of completed passes in the passer's team's
    space with the gap v minus d; intervals over matches."""
    out, tags = [], {w: [owner_of(r[w], settings['contested_s']) for r in rows] for w in MAP_WAYS}
    groups = defaultdict(list)
    for k, r in enumerate(rows):
        if r['completed']:
            groups[r['match_id']].append({w: int(tags[w][k] == 'own') for w in MAP_WAYS})
    sample = draws_of(groups, list(MAP_WAYS), spec['draws'], spec['seed'])
    for way in MAP_WAYS:
        line = dict(set=label, spot=spot, way=way, passes=len(rows), contested_s=settings['contested_s'])
        for owner in OWNERS:
            part = [r for r, t in zip(rows, tags[way]) if t == owner]
            done = sum(r['completed'] for r in part)
            line.update({f'{owner}_n': len(part), f'{owner}_completed': done, f'{owner}_rate': share(done, len(part))})
        completed = [t for r, t in zip(rows, tags[way]) if r['completed']]
        line.update(completed_n=len(completed), completed_in_own=share(completed.count('own'), len(completed)))
        line['completed_in_own_low'], line['completed_in_own_high'] = interval(sample[way], spec['level'])
        out.append(line)
    gap = out[0]['completed_in_own'] - out[1]['completed_in_own']
    for line in out:
        line['completed_in_own_gap_v_d'] = gap
        line['completed_in_own_gap_low'], line['completed_in_own_gap_high'] = interval(sample['v'] - sample['d'],
                                                                                       spec['level'])
    return out


def band_of(row):
    if row['capped']:
        return 'capped'
    return next(name for name, top in BANDS if row['elapsed'] < top)


def leak_rows(rows, label):
    """How much the reception spot's timing knows the outcome: AUC of minus the elapsed time, then v and d per band."""
    labels = [r['completed'] for r in rows]
    out = [dict(set=label, band='all', passes=len(rows), completion=share(sum(labels), len(rows)),
                auc_minus_elapsed=auc([-r['elapsed'] for r in rows], labels),
                auc_v=auc([r['v'] for r in rows], labels), auc_d=auc([r['d'] for r in rows], labels))]
    for name in [b for b, _ in BANDS] + ['capped']:
        part = [r for r in rows if band_of(r) == name]
        done = [r['completed'] for r in part]
        out.append(dict(set=label, band=name, passes=len(part), completion=share(sum(done), len(part)),
                        auc_minus_elapsed=auc([-r['elapsed'] for r in part], done),
                        auc_v=auc([r['v'] for r in part], done), auc_d=auc([r['d'] for r in part], done)))
    return out


def settings_of(config, **values):
    return dict(space.settings_from(config), **values)


def frozen(config):
    """Settings of the chosen block and the ball speed; a report run refuses a null value."""
    chosen, speed = config.get('chosen') or {}, config['passes'].get('ball_speed')
    if any(chosen.get(k) is None for k in ('reaction_s', 'max_speed')) or speed is None:
        raise ValueError('chosen reaction_s, max_speed and passes.ball_speed must be set before a report run')
    return space.settings_from(config), float(speed)


def passes(args, config, manifest, target):
    spec, block = config['passes'], read_yaml(ROOT / config['passes']['analytics_config'])['skillcorner']
    folder = ROOT / spec['source'] / 'data/matches'
    tune, test = check_split(block['tune'], block['test'], [int(p.name) for p in folder.iterdir() if p.is_dir()])
    matches, label = (tune, 'tune') if args.tune else (test, 'test')
    settings, speed = (space.settings_from(config), None) if args.tune else frozen(config)
    window, flight = round(spec['velocity_window_s'] * FPS), round(spec['max_flight_s'] * FPS)
    manifest['settings'].update(split=dict(tune=tune, test=test), scored=label, window_frames=window,
                                flight_frames=flight)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(match_job, [(folder / str(m), window, flight) for m in matches]))
    records = [r for res in results for r in res['records']]
    measured, used = ball_speed(records)
    speed = measured if args.tune else speed
    manifest['ball_speed'] = dict(measured=measured, passes=used, used=speed,
                                  source='measured on these passes' if args.tune else 'config passes.ball_speed')
    add_spots(records, speed, spec['max_flight_s'])
    checks = np.array([r['check'] for r in records if r['check'] is not None], float)
    manifest['counts'] = dict(
        matches={str(res['match_id']): dict(passes=res['passes'], records=len(res['records']), skipped=res['skipped'])
                 for res in results},
        passes=sum(res['passes'] for res in results), records=len(records),
        completed=sum(r['completed'] for r in records), outcomes=dict(Counter(r['outcome'] for r in records)),
        skipped=dict(sum((Counter(res['skipped']) for res in results), Counter())),
        spots={s: sum(r['spots'][s] is not None for r in records) for s in SPOTS},
        capped=sum(r['capped'] for r in records),
        capped_failed=sum(r['capped'] and not r['completed'] for r in records),
        flight_capped=sum(r['flight'] >= spec['max_flight_s'] for r in records),
        flight_median_s=float(np.median([r['flight'] for r in records])),
        lead_without_velocity=sum(r['lead_still'] for r in records),
        players_with_velocity=share(sum(r['with_velocity'] for r in records), sum(len(r['players']) for r in records)),
        reception_check=dict(n=len(checks), median_m=float(np.median(checks)) if len(checks) else None,
                             within_1m=share(int((checks <= 1).sum()), len(checks))))
    files, sweep = [], []
    if args.tune:
        for reaction, top in product(config['grid']['reaction_s'], config['grid']['max_speed']):
            trial = settings_of(config, reaction_s=float(reaction), max_speed=float(top))
            for spot in SPOTS:
                rows = margins(records, spot, trial, ('v', 'd'))
                labels = [r['completed'] for r in rows]
                sweep.append(dict(reaction_s=reaction, max_speed=top, spot=spot, passes=len(rows),
                                  auc_v=auc([r['v'] for r in rows], labels), auc_d=auc([r['d'] for r in rows], labels)))
        # max_speed scales every margin alike, so the AUC cannot pick it: ties keep the rule value.
        manifest['best'] = {}
        for spot in SPOTS:
            part = sorted((r for r in sweep if r['spot'] == spot),
                          key=lambda r: (-round(r['auc_v'], 9), abs(r['max_speed'] - config['rule']['max_speed'])))
            manifest['best'][spot] = dict(reaction_s=part[0]['reaction_s'], max_speed=part[0]['max_speed'],
                                          auc_v=part[0]['auc_v'], spread_auc_v=part[0]['auc_v'] - part[-1]['auc_v'])
        write_csv(target / 'sweep.csv', tidy(sweep), list(sweep[0]))
        files.append('sweep.csv')
    summary, owners, lines, leak = [], [], [], []
    for spot in SPOTS:
        rows = margins(records, spot, settings)
        owners += owner_rows(rows, settings, spot, label, config['bootstrap'])
        v, d = owners[-2:]
        summary.append(dict(set=label, spot=spot, passes=len(rows), completed=sum(r['completed'] for r in rows),
                            completion=share(sum(r['completed'] for r in rows), len(rows)),
                            **auc_draws(rows, list(WAYS), config['bootstrap']),
                            completed_in_own_v=v['completed_in_own'], completed_in_own_d=d['completed_in_own'],
                            **{k: v[k] for k in ('completed_in_own_gap_v_d', 'completed_in_own_gap_low',
                                                 'completed_in_own_gap_high')}))
        lines += [dict(spot=spot, **r) for r in rows]
        if spot == 'reception':
            leak = leak_rows(rows, label)
    write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
    write_csv(target / 'owners.csv', tidy(owners), list(owners[0]))
    write_csv(target / 'leak.csv', tidy(leak), list(leak[0]))
    write_csv(target / 'passes.csv', tidy(lines), list(lines[0]))
    manifest.update(sweep=sweep, summary=summary, owners=owners, leak=leak, settings_used=settings)
    return files + ['summary.csv', 'owners.csv', 'leak.csv', 'passes.csv']


def spots_of(players, cell):
    """(N, 2) cell centres from the lower left corner of the players' bounding box up to its upper right corner."""
    xy = np.array([p['position'] for p in players], float)
    low, high = xy.min(axis=0), xy.max(axis=0)
    xs, ys = (np.arange(low[i], high[i] + 1e-9, cell) for i in range(2))
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel()])


def compare(ours, truth, teams):
    """Same owner (three classes), same ignoring contested and each team's share difference of two owner arrays."""
    both = (ours != space.CONTESTED) & (truth != space.CONTESTED)
    out = dict(spots=len(truth), same=int((ours == truth).sum()), decided=int(both.sum()),
               same_decided=int((ours == truth)[both].sum()))
    for i, t in enumerate(teams):
        out[f'share_diff_{t}'] = abs(float(np.mean(ours == i)) - float(np.mean(truth == i)))
    return out


def map_moment(end, rows, points, labels, group, settings, cfg):
    """Our map and the true map of one window end on the same spots; None with a reason when it cannot be built."""
    rate, length = cfg['rate'], group[0]['end'] - group[0]['start']
    seconds, start = length / rate, end - length
    people = [dict(id=int(r[1]), team=labels.get(int(r[1]), (None, None))[1], role=gsr.ROLES[int(r[2])],
                   box=tuple(r[3:7])) for r in rows]
    for p in people:
        p['team'] = p['team'] if p['team'] in TEAMS else None
    moved = {s['track']: (s['rx'], s['ry']) for s in group if s['estimated'] and math.isfinite(s['rx'])}
    ours = build_frame(end, people, None, cfg['shape'], cfg['frame'], moved, seconds)
    now, before = points.get(end, {}), points.get(start, {})
    pairs = [(p['position'], now[p['id']][:2]) for p in ours['players'] if p['position'] is not None and p['id'] in now]
    if not ours['ground_map'] or len(pairs) < 2:
        return None, 'no_map'
    rotation, shift = rigid(*zip(*pairs))
    keep = [p for p in ours['players'] if p['role'] in FIELD and p['team'] in TEAMS and p['position'] is not None
            and p['id'] in now]
    if len({p['team'] for p in keep}) < 2:
        return None, 'one_team'
    turn = lambda v: None if v is None else tuple(float(x) for x in np.asarray(v, float) @ rotation)
    mine = [dict(p, position=tuple(float(x) for x in np.asarray(p['position'], float) @ rotation + shift),
                 velocity=turn(p['velocity'])) for p in keep]
    true = [dict(p, position=tuple(now[p['id']][:2]),
                 velocity=tuple((np.asarray(now[p['id']][:2]) - before[p['id']][:2]) / seconds)
                 if p['id'] in before else None) for p in keep]
    spots = spots_of(true, settings['cell_m'])
    counts = Counter(p['team'] for p in true)
    more = 0 if counts[TEAMS[0]] >= counts[TEAMS[1]] else 1
    out = dict(end=end, players=len(keep), spots=len(spots), tie=int(counts[TEAMS[0]] == counts[TEAMS[1]]),
               ours_velocity=sum(p['velocity'] is not None for p in mine),
               true_velocity=sum(p['velocity'] is not None for p in true))
    for mode, moving in (('moving', True), ('still', False)):
        truth = space.control_points(dict(players=true), spots, settings, moving)[0]
        guess = space.control_points(dict(players=mine), spots, settings, moving)[0]
        base = np.full(len(spots), more, np.int8)
        for name, owner in (('ours', guess), ('more_players', base)):
            out.update({f'{mode}_{name}_{k}': v for k, v in compare(owner, truth, TEAMS).items()})
        out[f'{mode}_true_contested'] = int((truth == space.CONTESTED).sum())
    return out, None


def map_clip(job):
    dataset, clip, npz, clip_dir, samples, settings, frame_settings = job
    with np.load(npz) as data:
        boxes, shape = data['boxes'].astype(float), tuple(data['shape'].tolist())
    rate, points = pitch_points(clip_dir)
    labels, by_end = track_labels(clip_dir), defaultdict(list)
    for s in samples:
        by_end[s['end']].append(s)
    cfg, rows, skipped = dict(rate=rate, shape=shape, frame=frame_settings), [], Counter()
    for end, group in sorted(by_end.items()):
        found = boxes[boxes[:, 0] == end]
        if not len(found):
            skipped['no_boxes'] += 1
            continue
        row, reason = map_moment(end, found, points, labels, group, settings, cfg)
        if reason:
            skipped[reason] += 1
        else:
            rows.append(dict(dataset=dataset, clip=clip, **row))
    return dict(dataset=dataset, clip=clip, rows=rows, skipped=dict(skipped))


def map_summary(rows, spec):
    """Per dataset and mode: pooled agreement over spots and mean share difference over moments, intervals over clips;
    ours also as a ratio to the more-players baseline."""
    out = []
    for dataset in dict.fromkeys(r['dataset'] for r in rows):
        out += dataset_summary([r for r in rows if r['dataset'] == dataset], spec, dataset)
    return out


def dataset_summary(rows, spec, dataset):
    out = []
    for mode, name in product(('moving', 'still'), ('more_players', 'ours')):
        key = lambda k: f'{mode}_{name}_{k}'
        groups = defaultdict(list)
        for r in rows:
            groups[r['clip']].append(dict(spots=r[key('spots')], same=r[key('same')], decided=r[key('decided')],
                                          same_decided=r[key('same_decided')],
                                          diff=sum(r[key(f'share_diff_{t}')] for t in TEAMS) / 2,
                                          one=1))
        total = {k: sum(g[k] for v in groups.values() for g in v) for k in ('spots', 'same', 'decided', 'same_decided',
                                                                          'diff', 'one')}
        sample = draws_of(groups, ['spots', 'same', 'decided', 'same_decided', 'diff', 'one'], spec['draws'],
                          spec['seed'])
        line = dict(dataset=dataset, mode=mode, method=name, moments=len(rows), clips=len(groups),
                    spots=total['spots'], same=share(total['same'], total['spots']),
                    same_interval=interval(sample['same'] / sample['spots'], spec['level']),
                    same_decided=share(total['same_decided'], total['decided']), decided=total['decided'],
                    same_decided_interval=interval(sample['same_decided'] / sample['decided'], spec['level']),
                    share_diff=share(total['diff'], total['one']),
                    share_diff_interval=interval(sample['diff'] / sample['one'], spec['level']))
        if name == 'ours':
            line['same_ratio'] = share(line['same'], out[-1]['same'])
        for t in TEAMS:
            line[f'share_diff_{t}'] = share(sum(r[key(f'share_diff_{t}')] for r in rows), len(rows))
        line['true_contested'] = share(sum(r[f'{mode}_true_contested'] for r in rows), total['spots'])
        out.append(line)
    return out


def maps(args, config, manifest, target):
    settings = space.settings_from(config) if args.tune else frozen(config)[0]
    clip_config = read_yaml(ROOT / config['map']['clip_config'])
    frame_settings, jobs, inputs = load_settings(clip_config, ROOT), [], {}
    for name, spec in config['map']['tune' if args.tune else 'report'].items():
        depth, flow = ROOT / spec['depth_run'], ROOT / spec['samples_run']
        run = load_manifest(depth, 'box depth')
        load_manifest(flow, 'optical flow evaluation')
        inputs.update({shown(f): sha256(f / 'manifest.json') for f in (depth, flow)})
        files = {c['clip']: depth / c['file'] for c in run['clips'] if c['dataset'] == name}
        by_clip = defaultdict(list)
        for s in read_samples(flow / 'samples.csv', [name]):
            by_clip[s['clip']].append(s)
        jobs += [(name, c, str(files[c]), ROOT / spec['path'] / c, by_clip[c], settings, frame_settings)
                 for c in sorted(by_clip)]
    manifest['settings'].update(map_settings=settings, inputs=inputs, clips=[j[1] for j in jobs])
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(map_clip, jobs))
    rows = [r for res in results for r in res['rows']]
    summary = map_summary(rows, config['bootstrap'])
    write_csv(target / 'moments.csv', tidy(rows), list(rows[0]))
    write_csv(target / 'map_summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
    manifest.update(map_summary=summary, map_counts=dict(
        moments=len(rows), skipped=dict(sum((Counter(res['skipped']) for res in results), Counter())),
        ties=sum(r['tie'] for r in rows), players=sum(r['players'] for r in rows),
        ours_velocity=sum(r['ours_velocity'] for r in rows), true_velocity=sum(r['true_velocity'] for r in rows)))
    return ['moments.csv', 'map_summary.csv']


def found_value(spec, manifest):
    """Value a target names: a passes summary row by spot, or our map row by dataset and mode."""
    if spec['part'] == 'passes':
        row = next((r for r in manifest.get('summary', []) if r['spot'] == spec['spot']), None)
    else:
        row = next((r for r in manifest.get('map_summary', []) if r['dataset'] == spec['dataset']
                    and r['mode'] == spec['mode'] and r['method'] == 'ours'), None)
    return None if row is None else row.get(spec['value'])


def judge(targets, part, manifest, tune):
    """Rows of the targets of this part: value, limit and status (not_set while the limit is null)."""
    out = []
    for name, spec in (targets or {}).items():
        if spec['part'] != part:
            continue
        value = found_value(spec, manifest)
        state = 'tune_not_judged' if tune else 'not_set' if spec.get('limit') is None else \
            status([(value, spec['limit'], spec['kind'])])
        out.append(dict(target=name, **{k: v for k, v in spec.items() if k not in ('measure', 'value')},
                        key=spec['value'], value=value, status=state,
                        measure=spec.get('measure')))
    return out


def main():
    parser = ArgumentParser()
    parser.add_argument('--part', choices=('passes', 'map'), default='passes')
    parser.add_argument('--tune', action='store_true',
                        help='tuning data only; without it the frozen settings on the report sets, targets judged')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/space.yaml')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    target = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(part=args.part, tune=args.tune, complete=False,
                    settings=dict(rule=config['rule'], grid=config['grid'], chosen=config.get('chosen'),
                                  passes=config['passes'], map=config['map'], bootstrap=config['bootstrap']),
                    config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        passes='player_possession rows with end_type pass and a player_targeted_id; the map is taken '
                               'at frame_end (the pass is played); completed = pass_outcome successful (offside and '
                               'unsuccessful are failed)',
                        velocity='tracking position at the pass frame minus the position velocity_window_s before, '
                                 'same player and period, over the window; none at a period start',
                        reception='spot: the targeted player\'s tracked position at the frame_start of the next '
                                  'possession of the same period, at most max_flight_s after the pass',
                        target_now='spot: the targeted player\'s tracked position at the pass frame',
                        flight='H = distance passer to target at the pass over passes.ball_speed, at most '
                               'max_flight_s; ball_speed = median passer-to-reception distance over the elapsed time '
                               'of completed passes not capped, measured on the tune matches',
                        target_ahead='spot: the targeted player\'s tracked position H after the pass (same period), '
                                     'dropped when missing',
                        target_lead='spot: the targeted player\'s position at the pass plus his velocity times H '
                                    '(no velocity: his position)',
                        margin='v, d: fastest time of the other team minus that of the passer\'s team, seconds; every '
                               'player with a position counts, the passer too; n: room, the distance of the nearest '
                               'opponent to the target at the pass, metres, the same for every spot',
                        leak='reception spot only: AUC of minus the seconds from the pass to the spot, and AUC of v '
                             'and d per band of that time (capped passes apart)',
                        owner='v and d: own when the margin is at least contested_s, other when at most minus that, '
                              'else contested',
                        map='GSR moments: ends of the one-second windows of the flow samples with annotated boxes; '
                            'ours = clip.build_frame (ground map of the annotated boxes, flow velocity), rigidly '
                            'aligned (rotation or reflection and shift) to the true positions, velocities turned with '
                            'it; truth = true positions and the true move over the same window; players and '
                            'goalkeepers of teams left and right with both positions; spots every cell_m inside the '
                            'true bounding box of those players; more_players = every spot to the team with more '
                            'players, left on a tie'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        files = (passes if args.part == 'passes' else maps)(args, config, manifest, target)
        manifest['targets'] = judge(config.get('targets'), args.part, manifest, args.tune)
        if manifest['targets']:
            write_csv(target / 'targets.csv', tidy(manifest['targets']),
                      list(dict.fromkeys(k for r in manifest['targets'] for k in r)))
            files.append('targets.csv')
        manifest['files'] = {n: sha256(target / n) for n in files}
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    for key in ('ball_speed', 'counts', 'best', 'summary', 'leak', 'owners', 'map_counts', 'map_summary', 'targets'):
        if key in manifest:
            print(key, json.dumps(tidy({k: v for k, v in manifest[key].items() if k != 'matches'})
                                  if isinstance(manifest[key], dict) else tidy(manifest[key])), flush=True)
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
