"""Chain benchmark of the picture pipeline on SoccerNet GSR frames: how much of the per-player result survives when
boxes, teams and positions all come from our own models on one picture instead of from the annotations.

The detector, the team split inside the picture and the local ground map run on the image file of every sampled frame,
as scripts/analyze_picture.py does for an upload. A first pass (GPU) keeps the boxes and box depths of every frame in
the run folder; --detections <run folder> redoes the comparison from them on the CPU. Nothing is tuned here.

Trials on tuning data only: --ball-confidence keeps ball boxes at other thresholds (person boxes stay at the report
confidence; needs detections at --detect-confidence or lower) and --team-rule outliers splits the player boxes of a
picture with teams.mark_outliers at the frozen limit of the teams config, so odd shirts get no team; --team-rule
keeper gives the shirt outliers that the frozen keeper rule accepts the team that rule gives (keeper_none: no team when
it cannot place one), all other players keep the plain split.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'Ultralytics'))
os.environ.setdefault('YOLO_OFFLINE', 'True')
os.environ.setdefault('YOLO_AUTOINSTALL', 'False')

import cv2
import numpy as np
import yaml

from scripts.analyze_picture import depth_of, load_settings
from scripts.build_gsr_view import write_csv
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_situation import clipped, read_frames
from scripts.run_tracking import clip_frames, shown
from sports_analyzer import gsr
from sports_analyzer.analytics import feet
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.depth_speed import box_depths
from sports_analyzer.ground import nearest_opponents, pair_distances, pair_measures
from sports_analyzer.picture import detect, picture_frame, placer, sort_boxes
from sports_analyzer.situation import compare, kappa, situation
from sports_analyzer.teams import grass_hue, keeper_team, mark_outliers, shared_kit, shirt_feature, track_features
from sports_analyzer.tracking import match_boxes

CODE = ('scripts/evaluate_picture_chain.py', 'scripts/analyze_picture.py', 'sports_analyzer/picture.py',
        'sports_analyzer/ground.py', 'sports_analyzer/teams.py', 'sports_analyzer/situation.py',
        'sports_analyzer/analytics.py', 'sports_analyzer/inference.py', 'sports_analyzer/depth.py',
        'sports_analyzer/depth_speed.py', 'sports_analyzer/tracking.py', 'scripts/evaluate_situation.py')
SUGGESTION_CODE = ('sports_analyzer/suggestions.py', 'sports_analyzer/pass_options.py', 'sports_analyzer/movement.py')
TEAMS = gsr.TEAMS
FIELD = ('player', 'goalkeeper')
# Steps of the loss table: one true ingredient more at each step.
VARIANTS = ('ours', 'true_teams', 'annotated_boxes', 'truth')
HOLDERS = ('same', 'other', 'none', 'truth_only', 'ours_only')
TEAM_RULES = ('split', 'outliers', 'keeper', 'keeper_none')
CREDIT = dict(detector='fine-tuned YOLO26n (Ultralytics, AGPL-3.0) from our training run',
              depth='Ultralytics YOLO26 depth (yolo26n-depth.pt), AGPL-3.0',
              labels='SoccerNet Game State Reconstruction (GSR)')


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}


def plain(values):
    """Floats for JSON, NaN as None; None stays None."""
    return None if values is None else [float(v) if math.isfinite(v) else None for v in np.asarray(values, float)]


def numbers(values):
    return None if values is None else np.array([math.nan if v is None else v for v in values], float)


def cached_ground(ground, depths):
    """Ground module stand-in handing the given box depths to fit_frame: picture_frame without the depth model."""
    return SimpleNamespace(fit_frame=lambda boxes, shape, settings, _=None: ground.fit_frame(boxes, shape, settings,
                                                                                           depths),
                           to_ground=ground.to_ground)


def kept(boxes, settings, ball):
    """Boxes and settings of the pipeline with the ball confidence alone changed to `ball`."""
    return boxes, dict(settings, ball_confidence=ball)


def outlier_split(image, frame, settings, outliers):
    """Frame whose player boxes are split by teams.mark_outliers instead of split_teams: outliers get no team, the group
    further left in the picture is 'left'. Unchanged without a split or when the trimmed split has one group."""
    if not frame['split']['split']:
        return frame
    index, features = shirts(image, frame, settings)
    assignment, _ = mark_outliers(features, outliers['limit'], outliers['rounds'])
    if len(set(assignment.values())) < 2:
        return frame
    middle = lambda k: sum(frame['players'][index[k]]['box'][::2]) / 2
    xs = {g: np.mean([middle(k) for k, v in assignment.items() if v == g]) for g in (0, 1)}
    names = dict(zip(sorted(xs, key=xs.get), TEAMS))
    teams = {index[k]: names[g] for k, g in assignment.items()}
    return dict(frame, players=[dict(p, team=teams.get(i)) if p['role'] == 'player' else p
                                for i, p in enumerate(frame['players'])])


def shirts(image, frame, settings):
    """Player indices of a frame and the shirt features {position in that list: feature} of those with one."""
    feature = settings['feature']
    grass = grass_hue(image, feature) if feature.get('grass') else None
    index = [i for i, p in enumerate(frame['players']) if p['role'] == 'player']
    return index, track_features((k, shirt_feature(image, frame['players'][i]['box'], feature, grass))
                                 for k, i in enumerate(index))


def keeper_like(track, boxes, assignment, settings):
    """The accepting tests of teams.keeper_team on one picture: at one end of the split players, box height fits."""
    players = np.array([boxes[t] for t in boxes if t in assignment]).reshape(-1, 2)
    if track not in boxes or len(players) < settings['min_players']:
        return False
    x, height = boxes[track]
    low, high = settings['height']
    return abs(2 * np.mean(players[:, 0] < x) - 1) >= settings['min_side'] and \
        low <= height / np.median(players[:, 1]) <= high


def keeper_split(image, frame, settings, outliers, keeper, strict=False):
    """Frame where shirt outliers of one picture (teams.mark_outliers, frozen limit) that the keeper rule accepts take
    the team that rule gives; strict: no team when it cannot place one. Everybody else keeps the plain split.

    The picture is one frame of the keeper rule, each player box its own track (x centre, box height). Outliers sharing
    a kit (teams.shared_kit) are no candidates. The rule's groups are named by the plain-split side most of their
    players have. Adds keeper_candidates: [(id, placed)].
    """
    if not frame['split']['split']:
        return dict(frame, keeper_candidates=[])
    index, features = shirts(image, frame, settings)
    assignment, marked = mark_outliers(features, outliers['limit'], outliers['rounds'])
    if len(set(assignment.values())) < 2:
        return dict(frame, keeper_candidates=[])
    people = frame['players']
    boxes = {k: ((people[i]['box'][0] + people[i]['box'][2]) / 2, people[i]['box'][3] - people[i]['box'][1])
             for k, i in enumerate(index)}
    sides = [Counter(people[index[k]]['team'] for k, v in assignment.items() if v == g) for g in (0, 1)]
    names = {g: max(TEAMS, key=lambda t: (sides[g][t], -sides[1 - g][t])) for g in (0, 1)}
    if names[0] == names[1]:
        return dict(frame, keeper_candidates=[])
    kit, teams, found = set(shared_kit(features, marked, {0: boxes}, keeper['shared_kit'])), {}, []
    for k in marked:
        if k in kit or not keeper_like(k, boxes, assignment, keeper):
            continue
        group = keeper_team(k, {0: boxes}, assignment, keeper)
        found.append((people[index[k]]['id'], group is not None))
        if group is not None or strict:
            teams[index[k]] = None if group is None else names[group]
    return dict(frame, keeper_candidates=found,
                players=[dict(p, team=teams[i]) if i in teams else p for i, p in enumerate(people)])


def same_frame(a, b):
    """True when two frames give every person the same id, team, role, position and box and the same ball."""
    key = lambda f: (f['ball'], [(p['id'], p['team'], p['role'], p['position'], tuple(p['box'])) for p in f['players']])
    return key(a) == key(b)


def annotated(truth, shape):
    """(index in truth players, clipped xyxy) of every annotated person with a box inside the picture."""
    boxes = [(i, clipped(p['box'], shape)) for i, p in enumerate(truth['players'])]
    return [(i, box) for i, box in boxes if box is not None]


def matched(people, boxes, threshold):
    """{pipeline id: index into boxes} of the detected people at IoU threshold or more, one to one."""
    if not people or not boxes:
        return {}
    match = match_boxes([p['box'] for p in people], boxes, threshold)
    return {people[i]['id']: int(a) for i, a in enumerate(match) if a >= 0}


def naming(pairs):
    """{pipeline team: true team} of the better of the two namings over (true team, pipeline team) pairs; a tie keeps
    the names."""
    pairs = [(t, o) for t, o in pairs if t in TEAMS and o in TEAMS]
    same = sum(t == o for t, o in pairs)
    return dict(zip(TEAMS, TEAMS[::-1] if len(pairs) - same > same else TEAMS))


def renamed(frame, ids, names):
    """Frame with matched people under their annotated id, others under minus their pipeline id, teams by names."""
    return dict(frame, players=[dict(p, id=ids.get(p['id'], -p['id']), team=names.get(p['team']))
                                for p in frame['players']])


def with_truth(frame, people):
    """Frame whose people with an annotated id take the true team and role of that person."""
    return dict(frame, players=[dict(p, team=people[p['id']]['team'], role=people[p['id']]['role'])
                                if p['id'] in people else p for p in frame['players']])


def box_frame(truth, boxes, shape, settings, ground, depths):
    """Truth frame with every position from our ground map of the annotated person boxes; ball from its box."""
    fit = ground.fit_frame([b for _, b in boxes], shape, settings, depths) if boxes else None
    place, where = placer(ground, fit), dict(boxes)
    ball = clipped(truth.get('ball_box'), shape)
    return dict(truth, ball=place(feet(ball)[0]) if ball else None,
                players=[dict(p, position=place(feet(where[i])[0]) if i in where else None)
                         for i, p in enumerate(truth['players'])])


def restricted(result, keys):
    """A situation output with only the players in keys."""
    return dict(result, players={k: v for k, v in result['players'].items() if k in keys})


def ball_outcome(found, truth, limit):
    """found (a ball box near the annotated one), far, missed, false (box without annotated ball) or none."""
    if truth is None:
        return 'false' if found is not None else 'none'
    if found is None:
        return 'missed'
    centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return 'found' if math.dist(centre(found), centre(truth)) <= limit else 'far'


def side(true, ours):
    """right, wrong or none for one person's team against the true team (after the naming)."""
    return 'none' if ours not in TEAMS else 'right' if ours == true else 'wrong'


def holder_outcome(truth, ours):
    if truth is None:
        return 'none' if ours is None else 'ours_only'
    return 'truth_only' if ours is None else 'same' if truth == ours else 'other'


def best_option(result):
    """Receiver of the holder's pass link, None without one."""
    return next((b for a, b, kind in result['links'] if kind == 'pass' and a == result['holder']), None)


def position_parts(ours, boxes, truth, ids):
    """Pair distances and nearest opponents of the matched people placed in all three frames."""
    where = lambda f: {p['id']: p['position'] for p in f['players'] if p['position'] is not None}
    mine, box, true = where(ours), where(boxes), where(truth)
    keys = [k for k in ids if k in mine and k in box and k in true]
    teams = {p['id']: p['team'] for p in truth['players']}
    out = dict(people=len(keys))
    if len(keys) < 2:
        return out
    stack = lambda found: np.array([found[k][:2] for k in keys], float)
    team = np.array([teams[k] for k in keys], object)
    out.update(true=pair_distances(stack(true)), ours=pair_distances(stack(mine)), boxes=pair_distances(stack(box)))
    near = {name: nearest_opponents(stack(found), team)[0] for name, found in (('true', true), ('ours', mine),
                                                                               ('boxes', box))}
    use = near['true'] >= 0
    out.update(nearest_n=int(use.sum()), nearest_ours=int((near['ours'][use] == near['true'][use]).sum()),
               nearest_boxes=int((near['boxes'][use] == near['true'][use]).sum()))
    return out


def compare_frame(record, truth, image, settings, rule, suggest, threshold, ball_px, trial=None):
    """Counts, confusions and pair distances of one frame against its annotations.

    trial: dict(ball, team_rule, outliers) of a trial on tuning data; None is the pipeline as it is.
    """
    ground = import_module('sports_analyzer.ground')
    shape = image.shape[:2]
    trial = trial or dict(ball=settings['ball_confidence'], team_rule='split', outliers=None)
    boxes, used = kept([(label, tuple(xyxy), score) for label, *xyxy, score in record['boxes']], settings,
                       trial['ball'])
    ours = picture_frame(image, boxes, used, ground=cached_ground(ground, numbers(record['people_depths'])))
    if trial['team_rule'] == 'outliers':
        ours = outlier_split(image, ours, settings, trial['outliers'])
    elif trial['team_rule'].startswith('keeper'):
        ours = keeper_split(image, ours, settings, trial['outliers'], trial['keeper'], trial['team_rule'] != 'keeper')
    persons = annotated(truth, shape)
    found = matched(ours['players'], [b for _, b in persons], threshold)
    ids = {k: truth['players'][persons[a][0]]['id'] for k, a in found.items()}
    people = {p['id']: p for p in truth['players']}
    detected = {p['id']: p for p in ours['players']}
    names = naming([(people[ids[k]]['team'], detected[k]['team']) for k in ids if people[ids[k]]['role'] == 'player'])
    counts, confusion = Counter(frames=1, detected=len(ours['players']), split=int(ours['split']['split']),
                                swapped=int(names['left'] != 'left')), defaultdict(Counter)
    counts[f'ground_{ours["ground_mode"] or "none"}'] += 1
    counts['detected_unmatched'] = len(ours['players']) - len(found)
    hit = set(ids.values())
    for p in (truth['players'][i] for i, _ in persons):
        group = 'field' if p['role'] in FIELD else p['role']
        counts[f'{group}_annotated'] += 1
        counts[f'{group}_matched'] += p['id'] in hit
    counts[f'ball_{ball_outcome(ours["ball_box"], clipped(truth.get("ball_box"), shape), ball_px)}'] += 1
    for k, key in ids.items():
        true, mine = people[key], detected[k]
        team = names.get(mine['team'])
        if true['role'] == 'player' and true['team'] in TEAMS:
            counts['team_n'] += 1
            counts[f'team_{side(true["team"], team)}'] += 1
        elif true['role'] == 'goalkeeper':
            counts[f'goalkeeper_{mine["role"]}_{side(true["team"], team)}'] += 1
        elif true['role'] == 'referee':
            counts[f'referee_{mine["role"]}_{"team" if team in TEAMS else "none"}'] += 1
    for k, placed in ours.get('keeper_candidates', []):
        role = people[ids[k]]['role'] if k in ids else 'unmatched'
        counts[f'candidate_{role}'] += 1
        counts[f'candidate_{role}_{"placed" if placed else "unplaced"}'] += 1
    a = renamed(ours, ids, names)
    frames = dict(ours=a, true_teams=with_truth(a, people), truth=truth,
                  annotated_boxes=box_frame(truth, persons, shape, settings['ground'], ground,
                                            numbers(record['annotated_depths'])))
    results = {k: situation(f, rule) for k, f in frames.items()}
    keys = {k for k in results['truth']['players'] if k in hit}
    counts['matched_players'] = len(keys)
    counts['team_players'] = len(results['truth']['players'])
    steps, agreed = {**{v: keys for v in VARIANTS}, 'annotated_boxes_all': set(results['truth']['players'])}, {}
    for name, use in steps.items():
        c, m, _ = compare(restricted(results['truth'], use), results[name if name in results else 'annotated_boxes'])
        agreed[name] = c
        counts.update({f'{name}_{k}': c[k] for k in ('players', 'label_same', 'nearest_n', 'nearest_same',
                                                     'pressure_same')})
        counts[f'{name}_base'] += len(use)
        confusion[name].update(m)
    parts = position_parts(frames['ours'], frames['annotated_boxes'], truth, sorted(hit))
    counts.update({f'positions_{k}': v for k, v in parts.items() if not isinstance(v, np.ndarray)})
    pairs = {k: parts.get(k, np.empty(0)) for k in ('true', 'ours', 'boxes')}
    if suggest:
        function, rules = suggest
        told = {k: function(frames[k], rules) for k in ('truth', 'ours')}
        outcome = holder_outcome(told['truth']['holder'], told['ours']['holder'])
        for k in keys:
            truth_kind, our_kind = told['truth']['players'][k]['kind'], told['ours']['players'][k]['kind']
            counts['kind_n'] += 1
            counts['kind_same'] += truth_kind == our_kind
            counts[f'kind_n_{outcome}'] += 1
            counts[f'kind_same_{outcome}'] += truth_kind == our_kind
            confusion['kind'][truth_kind, our_kind] += 1
        counts[f'holder_{outcome}'] += 1
        counts[f'label_n_{outcome}'] += agreed['ours']['players']
        counts[f'label_same_{outcome}'] += agreed['ours']['label_same']
        if told['truth']['holder'] is not None and told['truth']['holder'] == told['ours']['holder']:
            counts['best_n'] += 1
            counts['best_same'] += best_option(told['truth']) == best_option(told['ours'])
            counts['best_none'] += best_option(told['truth']) is None
    row = dict(frame=truth['frame'], detected=counts['detected'], field_annotated=counts['field_annotated'],
               field_matched=counts['field_matched'], split=counts['split'], ground_mode=ours['ground_mode'] or '',
               matched_players=len(keys), ours_label_same=counts['ours_label_same'],
               ours_players=counts['ours_players'])
    return counts, confusion, pairs, row


def evaluate_clip(job):
    """Counts, confusions, pair distances and frame rows of one clip from its cached detections."""
    dataset, clip_dir, records, settings, rule, suggest, threshold, ball_px, step, trial = job
    _, _, truth_frames = read_frames(clip_dir, step)
    truths = {f['frame']: f for f in truth_frames}
    _, paths, _ = clip_frames('gsr', clip_dir)
    paths = dict(paths)
    counts, confusion, pairs, rows = Counter(), defaultdict(Counter), defaultdict(list), []
    for record in records:
        path = paths[record['frame']]
        if sha256(path) != record['image_sha256']:
            raise ValueError(f'{shown(path)} differs from the cached detections')
        c, m, p, row = compare_frame(record, truths[record['frame']], cv2.imread(str(path)), settings, rule, suggest,
                                     threshold, ball_px, trial)
        counts.update(c)
        for k, v in m.items():
            confusion[k].update(v)
        for k, v in p.items():
            pairs[k].append(v)
        rows.append(dict(dataset=dataset, ball_confidence=trial['ball'], team_rule=trial['team_rule'],
                         clip=Path(clip_dir).name, **row))
    return dict(dataset=dataset, trial=(trial['ball'], trial['team_rule']), counts=counts, confusion=confusion,
                pairs={k: np.concatenate(v) if v else np.empty(0) for k, v in pairs.items()}, rows=rows)


def detect_clip(models, dataset, clip_dir, settings, detector_settings, depth, step, confidence):
    """Cached detections of the sampled frames of one clip, and the frames whose rebuilt frame differs."""
    ground = import_module('sports_analyzer.ground')
    detector, depth_model, device = models
    shape, _, truth_frames = read_frames(clip_dir, step)
    _, paths, _ = clip_frames('gsr', clip_dir)
    paths, records, differ = dict(paths), [], []
    region = settings['depth_region']
    for truth in truth_frames:
        path = paths[truth['frame']]
        image = cv2.imread(str(path))
        start = time.perf_counter()
        boxes = detect(detector, path, detector_settings['imgsz'], confidence)
        depth_map = depth_of(depth_model, image, depth, device)
        people, _ = sort_boxes(boxes, settings['roles'], settings['ball_label'], settings['confidence'])
        persons = [b for _, b in annotated(truth, image.shape[:2])]
        values = lambda xyxy: box_depths(depth_map, xyxy, [region])[:, 0] if depth_map is not None and xyxy else None
        record = dict(dataset=dataset, clip=Path(clip_dir).name, frame=truth['frame'], image=shown(path),
                      image_sha256=sha256(path), shape=list(image.shape[:2]),
                      boxes=[[label, *map(float, xyxy), float(score)] for label, xyxy, score in boxes],
                      people_depths=plain(values([x for _, x in people])), annotated_depths=plain(values(persons)),
                      ms=round((time.perf_counter() - start) * 1000, 1))
        direct = picture_frame(image, boxes, settings, depth=depth_map)
        rebuilt = picture_frame(image, [(l, tuple(x), s) for l, *x, s in record['boxes']], settings,
                                ground=cached_ground(ground, numbers(record['people_depths'])))
        if not same_frame(direct, rebuilt):
            differ.append(f'{record["clip"]}/{record["frame"]}')
        records.append(record)
    return records, differ, list(shape)


def kind_shares(confusion):
    truth = Counter()
    for (a, _), v in confusion.items():
        truth[a] += v
    total = sum(truth.values())
    return (truth.most_common(1)[0][0], share(truth.most_common(1)[0][1], total)) if total else (None, math.nan)


def summary_row(name, counts, confusion, pairs, within, trial=None):
    """Detection, team split, positions, per-player agreement and suggestion numbers of one dataset (and trial)."""
    c = counts
    row = dict(dataset=name, **(trial or {}), frames=c['frames'], split_frames=c['split'],
               split_share=share(c['split'], c['frames']),
               swapped_frames=c['swapped'], field_annotated=c['field_annotated'], field_matched=c['field_matched'],
               field_recall=share(c['field_matched'], c['field_annotated']), referee_annotated=c['referee_annotated'],
               referee_matched=c['referee_matched'], detected=c['detected'], detected_unmatched=c['detected_unmatched'],
               unmatched_share=share(c['detected_unmatched'], c['detected']),
               **{f'ball_{k}': c[f'ball_{k}'] for k in ('found', 'far', 'missed', 'false', 'none')})
    row['ball_annotated'] = sum(c[f'ball_{k}'] for k in ('found', 'far', 'missed'))
    row.update(ball_found_share=share(c['ball_found'], row['ball_annotated']),
               ball_any_share=share(c['ball_found'] + c['ball_far'], row['ball_annotated']),
               ball_false_share=share(c['ball_false'], c['ball_false'] + c['ball_none']))
    row.update({k: c[k] for k in sorted(c) if k.startswith(('ground_', 'goalkeeper_', 'referee_', 'candidate_')) and
                k not in ('referee_annotated', 'referee_matched')})
    row.update(team_n=c['team_n'], **{f'team_{k}': share(c[f'team_{k}'], c['team_n'])
                                      for k in ('right', 'wrong', 'none')})
    row.update(positions_people=c['positions_people'], **{f'pairs_{k}_{m}': v for k in ('ours', 'boxes')
                                                         for m, v in pair_measures(pairs.get(k, []),
                                                                                   pairs.get('true', []),
                                                                                   within).items()})
    row.update(nearest_n=c['positions_nearest_n'], nearest_ours=share(c['positions_nearest_ours'],
                                                                      c['positions_nearest_n']),
               nearest_boxes=share(c['positions_nearest_boxes'], c['positions_nearest_n']))
    row.update(matched_players=c['matched_players'], team_players=c['team_players'])
    for v in (*VARIANTS, 'annotated_boxes_all'):
        m = confusion.get(v, Counter())
        top = kind_shares(m)
        row.update({f'{v}_base': c[f'{v}_base'], f'{v}_players': c[f'{v}_players'],
                    f'{v}_label_same': share(c[f'{v}_label_same'], c[f'{v}_players']),
                    f'{v}_label_same_all': share(c[f'{v}_label_same'], c[f'{v}_base']), f'{v}_kappa': kappa(m),
                    f'{v}_most_frequent': top[0], f'{v}_most_frequent_share': top[1],
                    f'{v}_nearest_same': share(c[f'{v}_nearest_same'], c[f'{v}_nearest_n']),
                    f'{v}_pressure_same': share(c[f'{v}_pressure_same'], c[f'{v}_players']),
                    f'{v}_confusion': json.dumps({f'{a}>{b}': n for (a, b), n in sorted(m.items())})})
    if c['kind_n']:
        top = kind_shares(confusion['kind'])
        row.update(kind_n=c['kind_n'], kind_same=share(c['kind_same'], c['kind_n']), kind_most_frequent=top[0],
                   kind_most_frequent_share=top[1], holder_frames=sum(c[f'holder_{k}'] for k in HOLDERS),
                   **{f'holder_{k}': c[f'holder_{k}'] for k in HOLDERS},
                   best_n=c['best_n'], best_same=share(c['best_same'], c['best_n']), best_none=c['best_none'],
                   kind_confusion=json.dumps({f'{a}>{b}': n for (a, b), n in sorted(confusion['kind'].items())}))
        for k in HOLDERS:
            row.update({f'kind_n_{k}': c[f'kind_n_{k}'], f'kind_same_{k}': share(c[f'kind_same_{k}'], c[f'kind_n_{k}']),
                        f'label_n_{k}': c[f'label_n_{k}'],
                        f'label_same_{k}': share(c[f'label_same_{k}'], c[f'label_n_{k}'])})
    return row


def holder_rows(row):
    """Kind and label agreement of the matched players split by what the two frames say about the ball holder."""
    what = dict(same='both, the same player', other='both, different players', none='neither',
                truth_only='truth only', ours_only='ours only')
    lead = {k: row[k] for k in ('dataset', 'ball_confidence', 'team_rule') if k in row}
    return [dict(lead, holder=k, meaning=what[k], frames=row[f'holder_{k}'], kind_n=row[f'kind_n_{k}'],
                 kind_same=row[f'kind_same_{k}'], label_n=row[f'label_n_{k}'], label_same=row[f'label_same_{k}'])
            for k in HOLDERS] if 'kind_n' in row else []


def step_rows(row):
    """The loss table: label agreement over the matched players as one true ingredient after the other comes in."""
    what = dict(ours='our boxes, our teams, our map', true_teams='our boxes and map, true teams',
                annotated_boxes='annotated boxes, true teams, our map', truth='true positions',
                annotated_boxes_all='annotated boxes, true teams, our map; every annotated player')
    lead = {k: row[k] for k in ('dataset', 'ball_confidence', 'team_rule') if k in row}
    return [dict(lead, step=v, inputs=what[v], base=row[f'{v}_base'], players=row[f'{v}_players'],
                 label_same=row[f'{v}_label_same'], label_same_all=row[f'{v}_label_same_all'], kappa=row[f'{v}_kappa'],
                 nearest_same=row[f'{v}_nearest_same'], pressure_same=row[f'{v}_pressure_same'])
            for v in (*VARIANTS, 'annotated_boxes_all')]


def suggester(path):
    """suggest and its settings when sports_analyzer.suggestions exists, else None."""
    try:
        module = import_module('sports_analyzer.suggestions')
    except ModuleNotFoundError as exc:
        if exc.name != 'sports_analyzer.suggestions':
            raise
        return None
    return module.suggest, module.load_settings(ROOT, path)


def rule_of(path):
    block = read_yaml(ROOT / path).get('chosen') or {}
    if any(v is None for v in block.values()) or not block:
        raise ValueError(f'{path}: chosen block must be set')
    return block


def load_detections(folder):
    path = Path(folder) / 'detections.json'
    if not path.is_file():
        raise FileNotFoundError(f'no detections.json in {folder}')
    return json.loads(path.read_text(encoding='utf-8')), path


def detection_pass(args, config, settings, loaded, clips, step, target, confidence):
    """Detector and depth model on every sampled frame; the cached detections and their manifest part."""
    from scripts.run_box_depth import load_model
    from scripts.run_tracking import checked_weights
    from sports_analyzer.inference import Detector
    tracking, depth = loaded['tracking_config'], loaded['depth_config']
    weights, weights_manifest = ROOT / tracking['weights'], ROOT / tracking['weights_manifest']
    digest = checked_weights(weights, weights_manifest)
    use_depth = config['use_depth']
    depth_digest = checked_weights(ROOT / depth['model'], ROOT / depth['models_manifest']) if use_depth else None
    models = (Detector(weights, args.device, tracking['detector']['nms']),
              load_model(ROOT / depth['model']) if use_depth else None, args.device)
    records, differ = [], []
    for name, dirs in clips.items():
        for clip_dir in dirs:
            found, bad, _ = detect_clip(models, name, clip_dir, settings, tracking['detector'], depth, step,
                                        confidence)
            records += found
            differ += bad
            print(f'{name} {clip_dir.name}: {len(found)} frames', flush=True)
    detections = dict(created_utc=datetime.now(timezone.utc).isoformat(), step=step, confidence=confidence,
                      frames=records,
                      rebuilt_differs=differ)
    (target / 'detections.json').write_text(json.dumps(detections), encoding='utf-8')
    info = dict(weights=dict(file=tracking['weights'], sha256=digest, manifest=tracking['weights_manifest'],
                             manifest_sha256=sha256(weights_manifest), imgsz=tracking['detector']['imgsz'],
                             nms=tracking['detector']['nms'], check='sha256 matches the training run manifest'),
                depth_model=dict(file=depth['model'], sha256=depth_digest, imgsz=depth['imgsz'],
                                 check='sha256 matches models/MANIFEST.json') if use_depth else None,
                rebuilt_differs=differ, gpu_ms_median=float(np.median([r['ms'] for r in records])) if records else None)
    return detections, info


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/picture_chain.yaml')
    parser.add_argument('--datasets', nargs='+', help='default: the report datasets')
    parser.add_argument('--detections', type=Path, help='run folder whose detections.json is used; no GPU needed')
    parser.add_argument('--clips', type=int, help='first n clips per dataset only, for a trial')
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--step', type=int, help='trial: every n-th frame instead of the config step')
    parser.add_argument('--detect-confidence', type=float, help='trial: detector confidence of a GPU pass')
    parser.add_argument('--ball-confidence', type=float, nargs='+', help='trial: ball box thresholds to compare')
    parser.add_argument('--team-rule', nargs='+', choices=TEAM_RULES, default=['split'],
                        help='trial: split as the pipeline, outliers (teams.mark_outliers at the frozen limit), keeper '
                             'or keeper_none (frozen keeper rule for shirt outliers)')
    parser.add_argument('--outlier-limit', type=float, help='trial: outlier limit instead of the frozen one')
    args = parser.parse_args()
    if args.device != 'cpu' and not args.device.isdecimal():
        parser.error('use cpu or a single CUDA device index')
    start = time.perf_counter()
    config = read_yaml(args.config)
    datasets = config['datasets']
    names = args.datasets or [n for n, d in datasets.items() if d['use'] == 'report']
    unknown = [n for n in names if n not in datasets]
    if unknown:
        parser.error(f'unknown datasets {unknown}; known: {list(datasets)}')
    picture_config = read_yaml(ROOT / config['picture_config'])
    settings, loaded, config_digests = load_settings(picture_config)
    step = args.step or config['step']
    frozen = min(settings['confidence'], settings['ball_confidence'])
    detect_confidence = args.detect_confidence or frozen
    balls = args.ball_confidence or [settings['ball_confidence']]
    trial = step != config['step'] or detect_confidence != frozen or balls != [settings['ball_confidence']] or \
        args.team_rule != ['split'] or args.outlier_limit is not None
    if trial and any(datasets[n]['use'] == 'report' for n in names):
        parser.error('trial options run on tuning datasets only')
    outliers = dict(loaded['teams_config']['outliers'], **({} if args.outlier_limit is None
                                                           else dict(limit=args.outlier_limit)))
    trials = [dict(ball=b, team_rule=t, outliers=outliers, keeper=loaded['teams_config']['keeper'])
              for t in args.team_rule for b in balls]
    rule = rule_of(config['situation_config'])
    suggest = suggester(config['suggestions_config'])
    clips = {n: [d for d in gsr.clip_dirs(ROOT / datasets[n]['path'])
                 if not datasets[n].get('clips') or d.name in datasets[n]['clips']][:args.clips] for n in names}
    target = new_run_dir(args.output or ROOT / config['output'])
    paths = [args.config, ROOT / config['picture_config'], ROOT / config['situation_config'],
             *([ROOT / config['suggestions_config']] if suggest else [])]
    code = CODE + (SUGGESTION_CODE if suggest else ())
    manifest = dict(kind='report run, settings frozen' if all(datasets[n]['use'] == 'report' for n in names)
                    else 'run on tuning data', complete=False,
                    settings=dict(step=step, detect_confidence=detect_confidence, ball_confidence=balls,
                                  team_rules=args.team_rule, outliers=outliers, iou=config['iou'],
                                  ball_px=config['ball_px'],
                                  within=config['within'], rule=rule, picture=settings,
                                  use_depth=picture_config['use_depth']),
                    configs={shown(p): sha256(p) for p in paths}, picture_configs=config_digests,
                    code_sha256={p: sha256(ROOT / p) for p in code if (ROOT / p).is_file()}, git=git_state(),
                    arguments={k: str(v) for k, v in vars(args).items()}, credit=CREDIT,
                    suggestions='sports_analyzer.suggestions' if suggest else 'not available',
                    sources={n: datasets[n] for n in names}, clips={n: [d.name for d in v] for n, v in clips.items()},
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        if args.detections:
            detections, path = load_detections(args.detections)
            manifest['detections'] = dict(folder=shown(args.detections), file=shown(path), sha256=sha256(path))
            source = read_yaml(args.detections / 'manifest.json') if (args.detections / 'manifest.json').is_file() \
                else {}
            manifest.update(weights=source.get('weights'), depth_model=source.get('depth_model'))
            if detections['step'] != step:
                raise ValueError(f'detections step {detections["step"]} differs from the step {step}')
            if detections.get('confidence', 0.25) > min(balls + [settings['confidence']]):
                raise ValueError(f'detections kept from confidence {detections.get("confidence")} only')
        else:
            from scripts.run_tracking import environment
            manifest['environment'] = environment(args.device)
            detections, info = detection_pass(args, picture_config, settings, loaded, clips, step, target,
                                              detect_confidence)
            manifest.update(info, detections=dict(folder=shown(target), file='detections.json',
                                                  sha256=sha256(target / 'detections.json')))
        by_clip = defaultdict(list)
        for record in detections['frames']:
            by_clip[record['dataset'], record['clip']].append(record)
        jobs = [(n, str(d), by_clip[n, d.name], settings, rule, suggest, config['iou'], config['ball_px'], step, t)
                for t in trials for n in names for d in clips[n]]
        missing = sorted({f'{n}/{Path(d).name}' for n, d, records, *_ in jobs if not records})
        if missing:
            raise ValueError(f'no cached detections for {missing}')
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        summary, steps, holders, rows = [], [], [], [r for result in results for r in result['rows']]
        for n, t in ((n, t) for t in trials for n in names):
            part = [r for r in results if r['dataset'] == n and r['trial'] == (t['ball'], t['team_rule'])]
            counts, confusion = sum((r['counts'] for r in part), Counter()), defaultdict(Counter)
            for r in part:
                for k, v in r['confusion'].items():
                    confusion[k].update(v)
            pairs = {k: np.concatenate([r['pairs'][k] for r in part]) for k in ('true', 'ours', 'boxes')}
            label = dict(ball_confidence=t['ball'], team_rule=t['team_rule']) if trial else None
            summary.append(summary_row(n, counts, confusion, pairs, config['within'], label))
            steps += step_rows(summary[-1])
            holders += holder_rows(summary[-1])
        write_csv(target / 'summary.csv', tidy(summary), list(dict.fromkeys(k for r in summary for k in r)))
        write_csv(target / 'steps.csv', tidy(steps), list(steps[0]))
        if holders:
            write_csv(target / 'holders.csv', tidy(holders), list(holders[0]))
        write_csv(target / 'frames.csv', tidy(rows), list(rows[0]))
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        for r in steps + holders:
            print(json.dumps(tidy(r)), flush=True)
        files = ['summary.csv', 'steps.csv', 'frames.csv'] + ['holders.csv'] * bool(holders) + \
            ([] if args.detections else ['detections.json'])
        manifest.update(files={n: sha256(target / n) for n in files}, counts=tidy(summary),
                        frames={n: sum(len(by_clip[n, d.name]) for d in clips[n]) for n in names}, complete=True,
                        holders=tidy(holders),
                        definitions=dict(
                            matching=f'detected person boxes (player, goalkeeper, referee labels at the report '
                                     f'confidence) to annotated person boxes clipped to the image, IoU at least '
                                     f'{config["iou"]}, one to one, highest IoU first (tracking.match_boxes)',
                            field='annotated players and goalkeepers with a box in the picture',
                            ball=f'found: best ball box centre within {config["ball_px"]} px of the annotated ball '
                                 f'box centre; far: farther; missed: no ball box; false: ball box, no annotated ball',
                            naming='per picture the pipeline team names (left, right by mean x) mapped to the true '
                                   'ones by the better of the two namings over the matched outfield players; a tie '
                                   'keeps the names; goalkeepers and referees use the same naming',
                            positions='matched people placed in the pipeline frame, in the annotated-box frame and '
                                      'with a true position: all pair distances against the true ones '
                                      '(ground.pair_measures); nearest opponent with the true teams '
                                      '(ground.nearest_opponents), no alignment needed',
                            steps='situation rules on each frame against the same rules on the true frame, over the '
                                  'annotated players and goalkeepers with a team and a true position that were '
                                  'matched; players: of them with an output in both; label_same over those, '
                                  'label_same_all over all matched (no output counts as different); ours: the '
                                  'pipeline frame; true_teams: matched people take the true team and role, unmatched '
                                  'boxes keep our team; annotated_boxes: every annotated person box with its true '
                                  'team and role, positions from our ground map of these boxes (and their depths); '
                                  'truth: the true frame itself; annotated_boxes_all: as annotated_boxes over every '
                                  'annotated player with a team and a true position',
                            suggestions='suggest on the true frame and on the pipeline frame (ids and teams mapped): '
                                        'kind over the matched players; holder same, other, truth_only, ours_only, '
                                        'none; best option = receiver of the holder pass link, compared where both '
                                        'have the same holder (both none counts as same); holders table: kind and '
                                        'label agreement of the matched players split by the holder outcome',
                            boxes=f'detector at {detect_confidence}; person boxes kept from {settings["confidence"]}, '
                                  f'ball boxes from the ball confidence (frozen {settings["ball_confidence"]}, '
                                  f'configs/picture.yaml)',
                            trials='tuning data only: ball_confidence keeps ball boxes at that threshold, person '
                                   'boxes at the report confidence; team_rule outliers splits the player boxes of a '
                                   'split picture with teams.mark_outliers at the frozen limit and rounds of the teams '
                                   'config, outliers get no team, unchanged when the trimmed split has one group'))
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
