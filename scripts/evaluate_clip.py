"""Clip mode on SoccerNet GSR against what happens in the next second; CPU only, nothing is tuned.

At the end frame of each one-second window of the optical flow report run the clip frame is built from the annotated
boxes (sports_analyzer.clip.build_frame: local ground map, camera-compensated feet displacement through the map) and
once more with the true velocity in the camera view axes of that frame on the same map positions; a third frame holds
the true pitch positions and velocities. Measured against the true positions one second later: the closing-down list
(movement.closing_down) and the movement state per player.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import write_csv
from scripts.evaluate_depth_speed import load_manifest, pitch_points
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_flow_direction import frame_state, read_samples
from scripts.evaluate_team_split import source_record
from scripts.run_flow import environment
from scripts.run_tracking import shown
from sports_analyzer import gsr
from sports_analyzer.analytics import to_frames
from scripts.analyze_clip import check_runs, clip_source, images_of
from scripts.render_clip import track_teams
from sports_analyzer.clip import build_frame, clip_frame, load_settings, read_yaml
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import status
from sports_analyzer.movement import TEAMS, band, closing_down
from sports_analyzer.stitch import relabel, stitch
from sports_analyzer.tracking import match_boxes

CODE = ('scripts/evaluate_clip.py', 'sports_analyzer/clip.py', 'sports_analyzer/ground.py',
        'sports_analyzer/movement.py', 'scripts/evaluate_flow_direction.py')
METHODS = ('ours', 'true_velocity', 'pitch')
RULES = ('end', 'within')
FIELD = ('player', 'goalkeeper')
CREDIT = dict(labels='SoccerNet Game State Reconstruction (GSR)')
# Own-tracks mode: why a flagged pair is not in the truth set, in the order checked.
REASONS = ('no_match', 'not_field', 'no_position', 'teammates', 'distance', 'no_future')
COVER = ('matched', 'velocity', 'opponents')


def track_labels(clip_dir):
    """{track: (role, team)} with the most frequent role and team of each annotated track."""
    seen = defaultdict(list)
    for row in gsr.read_clip(clip_dir)['rows']:
        if row['track'] is not None:
            seen[row['track']].append((row['role'], row['team']))
    return {t: (Counter(r for r, _ in v).most_common(1)[0][0], Counter(k for _, k in v).most_common(1)[0][0])
            for t, v in seen.items()}


def flagged(frame, horizon, radius):
    return {frozenset((c['presser'], c['target'])) for c in closing_down(frame, horizon, radius)}


def true_gaps(points, a, b, frames):
    """True distances of tracks a and b at the given frames, NaN where one is missing."""
    out = []
    for f in frames:
        p, q = points.get(f, {}).get(a), points.get(f, {}).get(b)
        out.append(math.dist(p[:2], q[:2]) if p is not None and q is not None else math.nan)
    return np.array(out)


def moment(end, rows, shape, points, labels, group, settings, truth, rate, length, ahead):
    """Frames of one window end (ours, true velocity on the map, pitch), counted pairs and state rows."""
    seconds, start = length / rate, end - length
    people = [dict(id=int(r[1]), team=labels.get(int(r[1]), (None, None))[1], role=gsr.ROLES[int(r[2])],
                   box=tuple(r[3:7])) for r in rows]
    for p in people:
        p['team'] = p['team'] if p['team'] in TEAMS else None
    moved = {s['track']: (s['rx'], s['ry']) for s in group if s['estimated'] and math.isfinite(s['rx'])}
    ours = build_frame(end, people, None, shape, settings, moved, seconds)
    state = frame_state(rows, shape, points.get(end, {}), settings['ground'], truth)
    true = {}
    for p in people:
        p0, p1 = points.get(start, {}).get(p['id']), points.get(end, {}).get(p['id'])
        if p0 is not None and p1 is not None:
            true[p['id']] = (np.asarray(p1[:2]) - np.asarray(p0[:2])) / seconds
    side, away = state['axes'] if state['axes'] is not None else (None, None)
    on_map = {k: (float(v @ side), float(v @ away)) for k, v in true.items()} if side is not None else {}
    frames = dict(ours=ours, true_velocity=dict(ours, players=[dict(p, velocity=on_map.get(p['id']))
                                                              for p in ours['players']]),
                  pitch=dict(ours, players=[dict(p, position=tuple(points[end][p['id']][:2]),
                                                 velocity=tuple(float(x) for x in true[p['id']]))
                                            for p in ours['players'] if p['id'] in true]))
    flags = {m: flagged(f, settings['horizon'], settings['radius']) for m, f in frames.items()}
    usable = [p for p in ours['players'] if p['role'] in FIELD and p['team'] in TEAMS and p['position'] is not None
              and p['velocity'] is not None and p['id'] in on_map]
    pairs = []
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            if a['team'] == b['team']:
                continue
            gaps = true_gaps(points, a['id'], b['id'], range(end, end + ahead + 1))
            if not (settings['radius'] < gaps[0] <= settings['near_m']) or not math.isfinite(gaps[-1]):
                continue
            key = frozenset((a['id'], b['id']))
            pairs.append(dict(end=end, a=a['id'], b=b['id'], gap=gaps[0],
                              map_gap=math.dist(a['position'], b['position']),
                              end_true=int(gaps[-1] <= settings['radius']),
                              within_true=int(np.nanmin(gaps[1:]) <= settings['radius']),
                              **{m: int(key in flags[m]) for m in METHODS}))
    speeds = {s['track']: s['true'] for s in group}
    states = [dict(end=end, track=p['id'], true=speeds[p['id']], ours=math.hypot(*p['velocity']))
              for p in ours['players'] if p['velocity'] is not None and p['id'] in speeds
              and math.isfinite(speeds[p['id']]) and p['role'] in FIELD]
    counts = dict(moments=1, moments_map=int(ours['ground_map']), moments_view=int(side is not None),
                  samples=len(group), with_flow=len(moved), with_velocity=sum(p['velocity'] is not None
                                                                              for p in ours['players']))
    return pairs, states, counts


def evaluate_clip(job):
    """Counted pairs, state rows and counts of every window end of one clip with a full next second."""
    dataset, clip, npz, clip_dir, samples, settings, truth = job
    with np.load(npz) as data:
        boxes, shape = data['boxes'].astype(float), tuple(data['shape'].tolist())
    rate, points = pitch_points(clip_dir)
    labels, ahead = track_labels(clip_dir), to_frames(settings['horizon'], rate)
    by_end = defaultdict(list)
    for s in samples:
        by_end[s['end']].append(s)
    last = max(points) if points else 0
    pairs, states, counts = [], [], Counter()
    for end, group in sorted(by_end.items()):
        length = group[0]['end'] - group[0]['start']
        rows = boxes[boxes[:, 0] == end]
        if end + ahead > last or not len(rows):
            counts['moments_skipped'] += 1
            continue
        found, rows_states, c = moment(end, rows, shape, points, labels, group, settings, truth, rate, length, ahead)
        pairs += [dict(dataset=dataset, clip=clip, **p) for p in found]
        states += [dict(dataset=dataset, clip=clip, **s) for s in rows_states]
        counts.update(c)
    return dict(dataset=dataset, clip=clip, pairs=pairs, states=states, counts=dict(counts))


def pair_rows(name, pairs):
    """Base rate, precision and recall of each method's closing-down list per truth rule."""
    out = []
    for rule in RULES:
        truth = np.array([p[f'{rule}_true'] for p in pairs], bool)
        base = share(int(truth.sum()), len(truth))
        for method in METHODS:
            guess = np.array([p[method] for p in pairs], bool)
            hits = int((guess & truth).sum())
            precision = share(hits, int(guess.sum()))
            out.append(dict(kind='closing', dataset=name, rule=rule, method=method, pairs=len(truth),
                            positives=int(truth.sum()), base_rate=base, flagged=int(guess.sum()), hits=hits,
                            precision=precision, recall=share(hits, int(truth.sum())),
                            lift=precision / base if base else math.nan))
    return out


def state_rows(name, states, limits, names):
    """Same band and within one band of our speed against the true speed, and the most frequent true band."""
    true, ours = (band(np.array([s[k] for s in states], float), limits) for k in ('true', 'ours'))
    counts = np.bincount(true, minlength=len(names)) if len(true) else np.zeros(len(names), int)
    row = dict(kind='states', dataset=name, n=len(true), same=share(int((true == ours).sum()), len(true)),
               within_one=share(int((np.abs(true - ours) <= 1).sum()), len(true)),
               majority_band=names[int(counts.argmax())], majority=share(int(counts.max()), len(true)))
    row.update({f'{b}_n': int(counts[k]) for k, b in enumerate(names)})
    row.update({f'{b}_hit': share(int(((true == k) & (ours == k)).sum()), int(counts[k])) for k, b in enumerate(names)})
    return [row]


def judged(summary, name, goal, full):
    found = next((r for r in summary if r['kind'] == 'closing' and r['dataset'] == name and r['rule'] == 'end'
                  and r['method'] == 'ours'), None) if full else None
    lift = found and found['lift']
    return dict(goal, status=status([(lift, goal['min_ratio'], 'min')]),
                values=dict(lift=lift, precision=found and found['precision'], base_rate=found and found['base_rate'],
                            pairs=found and found['pairs']))


def truth_set(field, points, end, ahead, radius, near):
    """{frozenset(a, b): pair} of annotated field opponents more than radius and at most near apart now on the true
    positions with true positions one horizon later; positive when within radius one horizon later."""
    ids, out = sorted(field), {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if field[a] == field[b]:
                continue
            now, later = true_gaps(points, a, b, (end, end + ahead))
            if radius < now <= near and math.isfinite(later):
                out[frozenset((a, b))] = dict(a=a, b=b, gap=float(now), positive=int(later <= radius))
    return out


def out_of_set(a, b, people, points, end, ahead, radius, near):
    """First reason of REASONS why annotated tracks a and b are not a truth pair; None when they are one.

    `people` maps every annotated track of the frame to (role, team), a or b None means a box without annotation."""
    if a is None or b is None:
        return 'no_match'
    (role_a, team_a), (role_b, team_b) = people[a], people[b]
    if role_a not in FIELD or role_b not in FIELD or team_a not in TEAMS or team_b not in TEAMS:
        return 'not_field'
    now, later = true_gaps(points, a, b, (end, end + ahead))
    if not math.isfinite(now):
        return 'no_position'
    if team_a == team_b:
        return 'teammates'
    if not radius < now <= near:
        return 'distance'
    return None if math.isfinite(later) else 'no_future'


def matched_ids(players, rows, threshold):
    """{own track: annotated track} of own player boxes and annotated rows (track at 1, box at 3:7), one to one."""
    if not players or not len(rows):
        return {}
    match = match_boxes([p['box'] for p in players], rows[:, 3:7], threshold)
    return {players[i]['id']: int(rows[a, 1]) for i, a in enumerate(match) if a >= 0}


def flag_rows(flags, mapping, people, truth, points, end, ahead, settings):
    """One row per flagged pair: the annotated tracks it maps to and REASONS entry, or in_set."""
    out = []
    for pair in flags:
        a, b = sorted(pair)
        x, y = mapping(a), mapping(b)
        key = frozenset((x, y)) if x is not None and y is not None else None
        reason = 'in_set' if key in truth else out_of_set(x, y, people, points, end, ahead, settings['radius'],
                                                          settings['near_m'])
        out.append(dict(end=end, a=a, b=b, true_a=x, true_b=y, reason=reason or 'in_set',
                        positive=truth[key]['positive'] if key in truth else ''))
    return out


def own_moment(end, rows, group, own, settings, labels, points, ahead, seconds, shape, threshold):
    """Truth pairs with our coverage and flags (own tracks and annotated boxes), flag rows and state rows."""
    people = {int(r[1]): (gsr.ROLES[int(r[2])], labels.get(int(r[1]), (None, None))[1]) for r in rows}
    field = {k: team for k, (role, team) in people.items() if role in FIELD and team in TEAMS}
    truth = truth_set(field, points, end, ahead, settings['radius'], settings['near_m'])
    boxes = [dict(id=int(r[1]), team=people[int(r[1])][1] if people[int(r[1])][1] in TEAMS else None,
                  role=gsr.ROLES[int(r[2])], box=tuple(r[3:7])) for r in rows]
    moved = {s['track']: (s['rx'], s['ry']) for s in group if s['estimated'] and math.isfinite(s['rx'])}
    annotated = build_frame(end, boxes, None, shape, settings, moved, seconds)
    mine = {p['id']: p for p in own['players']}
    mapping = matched_ids([p for p in own['players'] if p['role'] != 'referee'], rows, threshold)
    back = {v: k for k, v in mapping.items()}
    theirs = {p['id']: p for p in annotated['players']}
    flags = {m: flagged(f, settings['horizon'], settings['radius']) for m, f in (('own', own), ('annotated',
                                                                                                annotated))}
    pairs = []
    for key, t in sorted(truth.items(), key=lambda kv: (kv[1]['a'], kv[1]['b'])):
        x, y = back.get(t['a']), back.get(t['b'])
        hit = x is not None and y is not None
        moving = hit and mine[x]['velocity'] is not None and mine[y]['velocity'] is not None
        apart = moving and mine[x]['team'] in TEAMS and mine[y]['team'] in TEAMS and mine[x]['team'] != mine[y]['team']
        pairs.append(dict(end=end, **t, own_a=x, own_b=y, matched=int(hit), velocity=int(moving), opponents=int(apart),
                          own=int(hit and frozenset((x, y)) in flags['own']),
                          annotated_velocity=int(all(theirs[k]['velocity'] is not None for k in key)),
                          annotated=int(key in flags['annotated'])))
    short = lambda k: int((mine[k].get('velocity_window') or 1.0) < 1.0)
    found = [dict(method='own', short=max(short(r['a']), short(r['b'])), **r)
             for r in flag_rows(flags['own'], mapping.get, people, truth, points, end, ahead, settings)]
    found += [dict(method='annotated', short=0, **r) for r in flag_rows(flags['annotated'], lambda k: k, people, truth,
                                                                        points, end, ahead, settings)]
    speeds = {s['track']: s['true'] for s in group}
    states = []
    for k, a in mapping.items():
        if people[a][0] in FIELD and math.isfinite(speeds.get(a, math.nan)):
            ours, theirs_v = mine[k]['velocity'], theirs[a]['velocity']
            states.append(dict(end=end, track=a, own_track=k, true=speeds[a], window=mine[k].get('velocity_window'),
                               ours=math.hypot(*ours) if ours is not None else math.nan,
                               annotated=math.hypot(*theirs_v) if theirs_v is not None else math.nan))
    counts = dict(moments=1, own_players=len(own['players']), annotated_people=len(rows), matched=len(mapping),
                  own_map=int(own['ground_map']), annotated_map=int(annotated['ground_map']))
    return pairs, found, states, counts


def own_clip(job):
    """Own-tracks mode for one clip: the moments of evaluate_clip with our tracks, teams, map and flow velocity."""
    clip, npz, clip_dir, samples, settings, setup, runs, threshold, stitching = job
    tracking, flow = Path(runs['tracking']), Path(runs['flow'])
    run, _, record, flow_record = check_runs(tracking, flow, clip)
    form, path, fps = clip_source(run, record, setup['teams_config'])
    with np.load(tracking / record['file']) as data:
        stored = dict(tracks=data['tracks'], shape=data['shape'],
                      balls=data['balls'] if 'balls' in data.files else np.empty((0, 6), np.float32))
    with np.load(flow / flow_record['file']) as data:
        camera, motion = data['camera'], data['motion']
    joins = 0
    if stitching:
        keep = [int(k) for k, v in run['settings']['model_names'].items() if v in stitching['classes']]
        mapping, links, _ = stitch(stored['tracks'], camera, motion, lambda wanted: images_of(form, path, set(wanted)),
                                   fps, stitching['stitch'], setup['teams_config'], keep)
        stored['tracks'], motion, joins = relabel(stored['tracks'], mapping), relabel(motion, mapping), len(links)
    roles, teams = track_teams(stored, run['settings']['model_names'], lambda wanted: images_of(form, path, wanted),
                               setup)
    with np.load(npz) as data:
        boxes, shape = data['boxes'].astype(float), tuple(data['shape'].tolist())
    rate, points = pitch_points(clip_dir)
    labels, ahead = track_labels(clip_dir), to_frames(settings['horizon'], rate)
    by_end = defaultdict(list)
    for s in samples:
        by_end[s['end']].append(s)
    last = max(points) if points else 0
    pairs, flags, states, counts, ends = [], [], [], Counter(joins=joins), []
    for end, group in sorted(by_end.items()):
        rows = boxes[boxes[:, 0] == end]
        if end + ahead > last or not len(rows):
            counts['moments_skipped'] += 1
            continue
        ends.append(end)
        own = clip_frame(stored, camera, motion, end, teams, roles, settings, fps)
        seconds = (group[0]['end'] - group[0]['start']) / rate
        found = own_moment(end, rows, group, own, settings, labels, points, ahead, seconds, shape, threshold)
        for rows_out, part in zip((pairs, flags, states), found[:3]):
            rows_out += [dict(dataset='gsr_valid', clip=clip, **r) for r in part]
        counts.update(found[3])
    return dict(clip=clip, pairs=pairs, flags=flags, states=states, counts=dict(counts), ends=ends)


def own_rows(pairs, flags, method):
    """Truth set, coverage, recall (all positives and covered ones) and precision (in the set, and over every flag
    with the reasons of the flags outside the set) of one method."""
    positive = [p for p in pairs if p['positive']]
    if method == 'own':
        cover = {c: sum(p[c] for p in pairs) for c in COVER}
        covered = [p for p in pairs if p['opponents']]
    else:
        cover = dict(matched=len(pairs), velocity=sum(p['annotated_velocity'] for p in pairs), opponents=len(pairs))
        covered = [p for p in pairs if p['annotated_velocity']]
    hits, mine = sum(p[method] for p in positive), [f for f in flags if f['method'] == method]
    in_set = sum(p[method] for p in pairs)
    base = share(len(positive), len(pairs))
    strict = share(hits, len(mine))
    reasons = Counter(f['reason'] for f in mine)
    return dict(kind='own_tracks', method=method, pairs=len(pairs), positives=len(positive), base_rate=base,
                **{f'{c}_pairs': cover[c] for c in COVER}, **{f'{c}_share': share(cover[c], len(pairs)) for c in COVER},
                covered_positives=sum(p['positive'] for p in covered), flagged=len(mine), flagged_in_set=in_set,
                hits=hits, hits_covered=sum(p[method] for p in covered if p['positive']),
                recall_all=share(hits, len(positive)),
                recall_covered=share(sum(p[method] for p in covered if p['positive']),
                                     sum(p['positive'] for p in covered)),
                precision_in_set=share(hits, in_set), precision_all=strict,
                lift_all=strict / base if base else math.nan,
                **{f'out_{r}': reasons.get(r, 0) for r in REASONS})


def short_rows(flags):
    """Our flags that use a velocity from a window shorter than one second, with their own precision."""
    mine = [f for f in flags if f['method'] == 'own']
    short = [f for f in mine if f['short']]
    hits = sum(f['reason'] == 'in_set' and f['positive'] == 1 for f in short)
    in_set = sum(f['reason'] == 'in_set' for f in short)
    return dict(kind='own_short_flags', flagged=len(mine), short_flagged=len(short), short_in_set=in_set,
                short_hits=hits, short_precision_in_set=share(hits, in_set),
                short_precision_all=share(hits, len(short)))


def judged_targets(row, states_row, goals, full):
    """Targets C1 (coverage, at least), C2 (strict precision over the base rate, at least), C3 (recall, above)."""
    values = dict(C1=row['opponents_share'], C2=row['lift_all'], C3=row['recall_all'])
    out = {}
    for key, value in values.items():
        goal = goals[key]
        ok = value >= goal['limit'] if goal['kind'] == 'min' else value > goal['limit']
        out[key] = dict(goal, value=value, status=('met' if ok else 'missed') if full else 'not_measured')
    out['no_velocity_share'] = states_row['no_velocity_share']
    return out


def own_state_rows(states, limits, column, sample='all'):
    """Band of our speed (column) against the band of the true speed for matched players with a true speed."""
    true = band(np.array([s['true'] for s in states], float), limits)
    ours = band(np.array([s[column] for s in states], float), limits)
    known = ours >= 0
    return dict(kind='own_states', method=column, sample=sample, players=len(states), no_velocity=int((~known).sum()),
                no_velocity_share=share(int((~known).sum()), len(states)), with_velocity=int(known.sum()),
                same=share(int((true[known] == ours[known]).sum()), int(known.sum())),
                within_one=share(int((np.abs(true[known] - ours[known]) <= 1).sum()), int(known.sum())))


def old_rows(folder, moments):
    """Closing rows (rule end, method ours) of the annotated-tracks run restricted to the given (clip, end) moments."""
    with (folder / 'pairs.csv').open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['dataset'] == 'gsr_valid' and (r['clip'], int(r['end'])) in
                moments]
    truth = np.array([int(r['end_true']) for r in rows], bool)
    guess = np.array([int(r['ours']) for r in rows], bool)
    hits, base = int((truth & guess).sum()), share(int(truth.sum()), len(rows))
    return dict(kind='annotated_run', method='annotated_run', pairs=len(rows), positives=int(truth.sum()),
                base_rate=base, flagged=int(guess.sum()), hits=hits, precision_in_set=share(hits, int(guess.sum())),
                recall_all=share(hits, int(truth.sum())),
                lift_in_set=share(hits, int(guess.sum())) / base if base else math.nan)


def own_main(args, config, start):
    """--own-tracks: the closing-down list of our own tracks against the truth on gsr_valid, from stored runs."""
    spec, own = config['evaluation'], config['evaluation']['own_tracks']
    name = own['dataset']
    dataset = config['datasets'][name]
    settings = dict(load_settings(config, ROOT), near_m=spec['near_m'])
    settings['velocity'] = dict(settings['velocity'], **(own.get('velocity') or {}))
    if args.min_window_s is not None or args.max_missing is not None:
        settings['velocity'] = dict(settings['velocity'], **{k: v for k, v in (('min_window_s', args.min_window_s),
                                                                               ('max_missing', args.max_missing))
                                                             if v is not None})
    setup = dict(settings=settings, tracking_config=read_yaml(ROOT / config['tracking_config']),
                 teams_config=read_yaml(ROOT / config['teams_config']))
    samples_dir, depth = ROOT / spec['samples_run'], ROOT / config['datasets'][name]['depth_run']
    load_manifest(samples_dir, 'optical flow evaluation')
    samples = read_samples(samples_dir / 'samples.csv', [name])
    files = {c['clip']: depth / c['file'] for c in load_manifest(depth, 'box depth')['clips'] if c['dataset'] == name}
    by_clip = defaultdict(list)
    for s in samples:
        by_clip[s['clip']].append(s)
    clips = sorted(by_clip)[:args.limit] if args.limit else sorted(by_clip)
    runs = {k: str(ROOT / own[k]) for k in ('tracking', 'flow')}
    stitching = read_yaml(ROOT / own['stitch_config']) if args.stitched else None
    jobs = [(c, str(files[c]), ROOT / config['datasets'][name]['path'] / c, by_clip[c], settings, setup, runs,
             own['iou'], stitching and dict(stitch=stitching['stitch'], classes=stitching['classes'])) for c in clips]
    target = new_run_dir(args.output or ROOT / spec['output'])
    old = ROOT / own['annotated_run']
    manifest = dict(mode='own_tracks', stitched=stitching,
                    settings=dict(frame=settings, evaluation=spec, target=config['targets']['B'], limit=args.limit),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in (*CODE, 'scripts/render_clip.py',
                                                               'scripts/analyze_clip.py', 'sports_analyzer/teams.py')},
                    git=git_state(), environment=environment(), credit=CREDIT,
                    sources={name: dict(source_record(dataset), title=dataset['title'], use=dataset['use'])},
                    inputs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json'))
                            for f in (samples_dir, depth, ROOT / own['tracking'], ROOT / own['flow'], old)},
                    clips_total=dict(in_samples=len(by_clip), run=len(clips)),
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        moments='end frames of the one-second windows of samples.csv, as the annotated-tracks mode',
                        own='clip.clip_frame of the stored tracking and flow runs: own boxes, own teams from shirt '
                            'colours, own ground map, velocity from the flow over the second before',
                        annotated='clip.build_frame from the annotated boxes and the annotated-flow displacement, as '
                                  'the annotated-tracks mode, on the same truth set',
                        truth='annotated players and goalkeepers of opposite true teams, more than the pressure '
                              'radius and at most near_m apart now on the true positions, with true positions one '
                              'horizon later; positive when within the radius then; our velocity is not required',
                        match=f'own player and goalkeeper boxes to every annotated box of the frame at IoU '
                              f'{own["iou"]} or more, one to one, highest IoU first (tracking.match_boxes)',
                        coverage='matched: both truth players have a matched own track; velocity: both also have our '
                                 'velocity; opponents: our team split also puts them in different teams',
                        recall_all='flagged truth positives over all truth positives',
                        recall_covered='over the positives with full coverage (opponents)',
                        precision_in_set='hits over flagged pairs that map to a truth pair',
                        precision_all='hits over every flagged pair; a flagged pair outside the truth set is wrong, '
                                      'counted by reason: ' + ', '.join(REASONS),
                        annotated_run='the stored annotated-tracks run restricted to the same moments, its own pair '
                                      'set (our annotated-flow velocity and true view velocity required)'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(own_clip, jobs))
        pairs = [p for r in results for p in r['pairs']]
        flags = [f for r in results for f in r['flags']]
        states = [s for r in results for s in r['states']]
        write_csv(target / 'pairs.csv', tidy(pairs), ['dataset', 'clip', 'end', 'a', 'b', 'gap', 'positive', 'own_a',
                                                      'own_b', *COVER, 'own', 'annotated_velocity', 'annotated'])
        write_csv(target / 'flags.csv', tidy(flags), ['dataset', 'clip', 'method', 'end', 'a', 'b', 'true_a',
                                                      'true_b', 'reason', 'positive', 'short'])
        write_csv(target / 'states.csv', tidy(states), ['dataset', 'clip', 'end', 'track', 'own_track', 'true',
                                                        'window', 'ours', 'annotated'])
        counts = Counter()
        for r in results:
            counts.update(r['counts'])
        moments = {(r['clip'], e) for r in results for e in r['ends']}
        summary = [dict(kind='counts', dataset=name, clips=len(clips), **counts),
                   own_rows(pairs, flags, 'own'), own_rows(pairs, flags, 'annotated'), old_rows(old, moments),
                   own_state_rows(states, settings['limits'], 'ours'),
                   own_state_rows(states, settings['limits'], 'annotated'),
                   own_state_rows([s for s in states if s['window'] is not None and s['window'] < 1.0],
                                  settings['limits'], 'ours', 'short_window'), short_rows(flags)]
        goal = config['targets']['B']
        full = args.limit is None and len(clips) == len(by_clip)
        lift = summary[1]['lift_all'] if full else None
        verdict = dict(goal, status=status([(lift, goal['min_ratio'], 'min')]),
                       values=dict(lift=lift, precision_all=summary[1]['precision_all'],
                                   base_rate=summary[1]['base_rate'], pairs=summary[1]['pairs']))
        summary.append(dict(kind='target', dataset=name, target='B', status=verdict['status'],
                            values=json.dumps(tidy(verdict['values']))))
        checks = judged_targets(summary[1], summary[4], config['targets']['C'], full)
        summary += [dict(kind='target', dataset=name, target=k, status=v['status'], values=json.dumps(tidy(v)))
                    for k, v in checks.items() if k.startswith('C')]
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        manifest.update(targets=dict(B=verdict, **checks, judged_on=name if full else None), counts=dict(counts),
                        files={f: sha256(target / f) for f in ('pairs.csv', 'flags.csv', 'states.csv', 'summary.csv')},
                        clips=[dict(clip=r['clip'], pairs=len(r['pairs']), flags=len(r['flags']), **r['counts'])
                               for r in results])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print(f'Target B: {manifest["targets"]["B"]["status"]}', json.dumps(tidy(manifest['targets']['B']['values'])))
    for key in ('C1', 'C2', 'C3'):
        found = manifest['targets'].get(key) or {}
        print(f'Target {key}: {found.get("status")}', json.dumps(tidy(found.get('value'))))
    print('Report:', shown(target), flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/clip.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names from the config; default all')
    parser.add_argument('--limit', type=int, help='first clips per dataset only, a smoke test; judges no target')
    parser.add_argument('--output', type=Path, help='run folder root; default evaluation output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--own-tracks', action='store_true',
                        help='our own stored tracking and flow runs against the truth on gsr_valid (own_tracks block)')
    parser.add_argument('--stitched', action='store_true',
                        help='with --own-tracks: join broken tracks first (stitch_config of the own_tracks block)')
    parser.add_argument('--min-window-s', type=float,
                        help='with --own-tracks: velocity window of tracks first boxed inside the second before')
    parser.add_argument('--max-missing', type=int,
                        help='with --own-tracks: frames without a box allowed inside the velocity window')
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error('--workers and --limit must be at least 1')
    start = time.perf_counter()
    config = read_yaml(args.config)
    if args.own_tracks:
        if args.datasets:
            parser.error('--own-tracks runs on the dataset of the own_tracks block only')
        return own_main(args, config, start)
    if args.stitched or args.min_window_s is not None or args.max_missing is not None:
        parser.error('--stitched, --min-window-s and --max-missing go with --own-tracks')
    spec = config['evaluation']
    names = args.datasets or list(config['datasets'])
    unknown = [n for n in names if n not in config['datasets']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the config has {list(config["datasets"])}')
    settings = dict(load_settings(config, ROOT), near_m=spec['near_m'])
    truth = read_yaml(ROOT / spec['truth_from'])['truth']
    samples_dir = ROOT / spec['samples_run']
    load_manifest(samples_dir, 'optical flow evaluation')
    samples = read_samples(samples_dir / 'samples.csv', names)
    runs, jobs, totals = {}, [], {}
    for n in names:
        folder = ROOT / config['datasets'][n]['depth_run']
        run = runs.setdefault(folder, load_manifest(folder, 'box depth'))
        files = {c['clip']: folder / c['file'] for c in run['clips'] if c['dataset'] == n}
        by_clip = defaultdict(list)
        for s in samples:
            if s['dataset'] == n:
                by_clip[s['clip']].append(s)
        clips = sorted(by_clip)[:args.limit] if args.limit else sorted(by_clip)
        totals[n] = dict(clip_dirs=len(gsr.clip_dirs(ROOT / config['datasets'][n]['path'])), in_samples=len(by_clip),
                         run=len(clips))
        missing = [c for c in clips if c not in files]
        if missing:
            raise ValueError(f'{shown(folder)} has no boxes for {n} {missing[:3]}')
        jobs += [(n, c, str(files[c]), ROOT / config['datasets'][n]['path'] / c, by_clip[c], settings, truth)
                 for c in clips]
    target = new_run_dir(args.output or ROOT / spec['output'])
    manifest = dict(settings=dict(frame=settings, evaluation=spec, truth=truth, targets=config['targets'],
                                  limit=args.limit),
                    complete=False, config=shown(args.config), config_sha256=sha256(args.config),
                    configs={p: sha256(ROOT / config[p]) for p in ('ground_config', 'movement_config',
                                                                  'scoring_config')},
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
                    credit=CREDIT, sources={n: dict(source_record(config['datasets'][n]),
                                                    title=config['datasets'][n]['title'],
                                                    use=config['datasets'][n]['use']) for n in names},
                    inputs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json')) for f in (samples_dir, *runs)},
                    input_files={'samples.csv': sha256(samples_dir / 'samples.csv')}, clips_total=totals,
                    arguments={k: str(v) for k, v in vars(args).items()},
                    definitions=dict(
                        moment='end frame of a one-second window of samples.csv with annotated boxes (box depth run, '
                               'every fifth frame) and true positions one horizon later',
                        ours='clip.build_frame: ground map of the end frame from its annotated person boxes (frozen '
                             'ground settings, no depths), velocity = rx, ry (end feet minus the camera-moved start '
                             'feet, pixels of the end frame) through the map over the window',
                        true_velocity='same frame, velocity = true bbox_pitch_raw move over the window in the view '
                                      'axes of the end frame (side to the image right, away); frames without view '
                                      'axes have none',
                        pitch='true positions and true velocities on the pitch',
                        pairs='opponents (teams left and right, players and goalkeepers) with our velocity, true '
                              'velocity and map position, true distance now over the pressure radius and at most '
                              'near_m, true positions one horizon later',
                        end='true distance one horizon later within the pressure radius',
                        within='true distance within the radius at any frame of the next horizon',
                        flagged='pair in movement.closing_down of the method frame (map distance now over the radius, '
                                'closest straight-line approach within the horizon under it)',
                        base_rate='share of counted pairs that are positive; precision of flagging pairs at random',
                        states='players and goalkeepers with our velocity: band of its length against the band of '
                               'the true speed of samples.csv'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        pairs = [p for r in results for p in r['pairs']]
        states = [s for r in results for s in r['states']]
        write_csv(target / 'pairs.csv', tidy(pairs), ['dataset', 'clip', 'end', 'a', 'b', 'gap', 'map_gap',
                                                      'end_true', 'within_true', *METHODS])
        write_csv(target / 'states.csv', tidy(states), ['dataset', 'clip', 'end', 'track', 'true', 'ours'])
        summary = []
        for n in names:
            counts = Counter()
            for r in results:
                if r['dataset'] == n:
                    counts.update(r['counts'])
            summary.append(dict(kind='counts', dataset=n, clips=totals[n]['run'], **counts))
            summary += pair_rows(n, [p for p in pairs if p['dataset'] == n])
            summary += state_rows(n, [s for s in states if s['dataset'] == n], settings['limits'], settings['names'])
        name = spec['targets_on']
        full = args.limit is None and name in names and totals[name]['run'] == totals[name]['in_samples']
        result = judged(summary, name, config['targets']['A'], full)
        manifest['targets'] = dict(A=result, judged_on=name if full else None,
                                   note=f'on {name} only, without --limit and with every clip; else not_measured')
        summary.append(dict(kind='target', dataset=name, target='A', status=result['status'],
                            values=json.dumps(tidy(result['values']))))
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        manifest.update(files={f: sha256(target / f) for f in ('pairs.csv', 'states.csv', 'summary.csv')},
                        counts=[r for r in summary if r['kind'] == 'counts'],
                        clips=[dict(dataset=r['dataset'], clip=r['clip'], pairs=len(r['pairs']),
                                    states=len(r['states']), **r['counts']) for r in results])
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    print(f'Target A: {manifest["targets"]["A"]["status"]}', json.dumps(tidy(manifest['targets']['A']['values'])))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
