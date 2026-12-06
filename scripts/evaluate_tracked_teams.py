"""Team split on our own detector and ByteTrack tracks, scored against the annotated boxes of every frame.

Reads a run of scripts/run_tracking.py; CPU only, no model is loaded. Annotated-track numbers are shown next to ours.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_gsr_view import utc_folder, write_csv
from scripts.evaluate_team_split import TEAMS, gsr_frames, tracking_frames
from scripts.run_tracking import clip_frames, shown
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.teams import frame_positions, grass_hue, mark_outliers, outsider_teams, shirt_feature, \
    track_features
from sports_analyzer.tracking import better_flip, box_outcome, match_boxes, track_quality

ROLES = ('player', 'goalkeeper', 'referee', 'other')
LABELLED = ('player', 'goalkeeper')
UNKNOWN = ('marked', 'no_feature', 'apart')
OUTCOMES = {kind: (('right', 'wrong') if kind in LABELLED else ('team',)) + UNKNOWN + ('missed',) for kind in ROLES}
CODE = ('scripts/evaluate_tracked_teams.py', 'sports_analyzer/tracking.py', 'sports_analyzer/teams.py',
        'scripts/evaluate_team_split.py', 'sports_analyzer/soccernet.py', 'sports_analyzer/gsr.py')


def bin_names(edges):
    starts = [1, *edges]
    return [f'len_{a}_{b - 1}' for a, b in zip(starts, edges)] + [f'len_{edges[-1]}_up']


def length_bin(length, edges):
    return bin_names(edges)[sum(length >= e for e in edges)]


def by_frame(rows):
    return {int(f): rows[rows[:, 0] == f] for f in np.unique(rows[:, 0])}


def team_split(tracks, split, paths, step, teams_config):
    """Features from the boxes of the split tracks every `step`-th frame, then the neither-team and keeper rules."""
    feature, samples, boxes = teams_config['feature'], [], []
    for frame, rows in sorted(by_frame(tracks).items()):
        rows = [r for r in rows.tolist() if int(r[1]) in split]
        if (frame - 1) % step or not rows:
            continue
        image = cv2.imread(str(paths[frame]))
        if image is None:
            raise FileNotFoundError(paths[frame])
        grass = grass_hue(image, feature) if feature.get('grass') else None
        for row in rows:
            samples.append((int(row[1]), shirt_feature(image, tuple(row[3:7]), feature, grass)))
            boxes.append((frame, int(row[1]), tuple(row[3:7])))
    features = track_features(samples)
    assignment, marked = mark_outliers(features, teams_config['outliers']['limit'], teams_config['outliers']['rounds'])
    outsiders = outsider_teams(features, assignment, marked, frame_positions(boxes), teams_config['keeper'])
    return features, assignment, marked, {**assignment, **{t: g for t, g in outsiders.items() if g is not None}}


def evaluate_clip(job):
    dataset, form, clip_dir, npz, scoring, teams_config, split_ids = job
    data = np.load(npz)
    tracks, detections = data['tracks'], data['detections']
    game, annotated = (tracking_frames if form == 'tracking' else gsr_frames)(clip_dir, 1)
    truth = {int(Path(p).stem): [r for r in rows if r[1] in ROLES and r[3] is not None]
             for p, rows in annotated.items()}
    paths = dict(clip_frames(form, clip_dir)[1])
    ids, counts = np.unique(tracks[:, 1].astype(int), return_counts=True)
    length = dict(zip(ids.tolist(), counts.tolist()))
    split = {t for t in length if Counter(tracks[tracks[:, 1] == t, 2].astype(int).tolist()).most_common(1)[0][0]
             in split_ids}
    features, assignment, marked, teams = team_split(tracks, split, paths, scoring['feature_step'], teams_config)
    row = Counter(pred_tracks=len(length), split_tracks=len(split), featured_tracks=len(features),
                  marked_tracks=len(marked), team_tracks_assigned=len(teams))
    predicted, raw = by_frame(tracks), by_frame(detections)
    pairs, labels, players, records = [], {}, set(), []
    for frame in sorted(set(truth) | set(predicted)):
        boxes, gt = predicted.get(frame, np.empty((0, 8))), truth.get(frame, [])
        match = match_boxes(boxes[:, 3:7], [r[3] for r in gt], scoring['iou'])
        found = {}
        for track, a in zip(boxes[:, 1].astype(int).tolist(), match.tolist()):
            if a < 0:
                row['pred_unmatched'] += 1
                row['pred_unmatched_team'] += track in teams
            else:
                found[a] = track
                pairs.append((track, gt[a][0]))
        row['pred_boxes'] += len(boxes)
        hit = set(match_boxes(raw.get(frame, np.empty((0, 7)))[:, 2:6], [r[3] for r in gt], scoring['iou']).tolist())
        for a, (track, kind, team, _) in enumerate(gt):
            label = TEAMS.get(team)
            if kind in LABELLED and label is not None:
                labels[track] = label
                if kind == 'player':
                    players.add(track)
            records.append((kind, label, found.get(a), a in hit))
    flip = better_flip([(label, t) for kind, label, t, _ in records if kind == 'player' and label is not None
                        and t is not None], assignment)
    edges = scoring['length_bins']
    for kind, label, track, raw_hit in records:
        if kind in LABELLED and label is None:
            row[f'{kind}_no_team'] += 1
            continue
        outcome = box_outcome(label, track, teams, flip, features, split)
        row[f'{kind}_boxes'] += 1
        row[f'{kind}_{outcome}'] += 1
        if kind == 'player':
            row['player_detected_raw'] += raw_hit
            if track is not None:
                name = length_bin(length[track], edges)
                row[f'{name}_boxes'] += 1
                row[f'{name}_{outcome if outcome in ("right", "wrong") else "unknown"}'] += 1
        row['labelled_matched'] += kind in LABELLED and track is not None
    row.update(track_quality(pairs, labels, players))
    return dict(dataset=dataset, game=game, clip=Path(clip_dir).name, flip=flip, **row)


def count_columns(edges):
    columns = ['pred_tracks', 'split_tracks', 'featured_tracks', 'marked_tracks', 'team_tracks_assigned', 'pred_boxes',
               'pred_unmatched', 'pred_unmatched_team', 'player_detected_raw', 'labelled_matched',
               'player_tracks_found', 'pieces', 'pure_boxes', 'pure_total', 'team_tracks', 'mixed_tracks',
               'mixed_player_boxes', 'mixed_minority_boxes', 'player_no_team', 'goalkeeper_no_team']
    columns += [f'{kind}_{c}' for kind in ROLES for c in ('boxes', *OUTCOMES[kind])]
    return columns + [f'{b}_{c}' for b in bin_names(edges) for c in ('boxes', 'right', 'wrong', 'unknown')]


def share_columns(edges):
    columns = ['player_share_detected', 'player_share_detected_raw', 'pred_share_unmatched',
               'pred_unmatched_share_team', 'tracks_per_player_track', 'purity', 'share_mixed_tracks',
               'player_share_in_mixed', 'share_minority']
    columns += [f'{kind}_share_{c}' for kind in ROLES for c in (*OUTCOMES[kind][:-4], 'unknown', *OUTCOMES[kind][-4:])]
    return columns + [f'{b}_share_{c}' for b in bin_names(edges) for c in ('boxes', 'right', 'wrong', 'unknown')]


ANNOTATED = ['annotated_player_boxes', 'annotated_share_right', 'annotated_share_wrong', 'annotated_share_unknown',
             'annotated_goalkeeper_share_right', 'annotated_goalkeeper_share_wrong',
             'annotated_goalkeeper_share_unknown', 'annotated_referee_share_team']
ANNOTATED_COUNTS = ['player_boxes', 'persons_player_boxes_right', 'persons_player_boxes_unknown', 'goalkeeper_boxes',
                    'persons_goalkeeper_boxes_own', 'persons_goalkeeper_boxes_wrong',
                    'persons_goalkeeper_boxes_unknown', 'persons_referee_boxes', 'persons_referee_boxes_team']


def pooled(rows, edges):
    total = Counter()
    for row in rows:
        total.update({k: row.get(k, 0) for k in count_columns(edges)})
    share = lambda a, b: round(a / max(b, 1), 5)
    out = dict(total, player_share_detected=share(total['player_boxes'] - total['player_missed'], total['player_boxes']),
               player_share_detected_raw=share(total['player_detected_raw'], total['player_boxes']),
               pred_share_unmatched=share(total['pred_unmatched'], total['pred_boxes']),
               pred_unmatched_share_team=share(total['pred_unmatched_team'], total['pred_unmatched']),
               tracks_per_player_track=share(total['pieces'], total['player_tracks_found']),
               purity=share(total['pure_boxes'], total['pure_total']),
               share_mixed_tracks=share(total['mixed_tracks'], total['team_tracks']),
               player_share_in_mixed=share(total['mixed_player_boxes'], total['player_boxes']),
               share_minority=share(total['mixed_minority_boxes'], total['labelled_matched']))
    for kind in ROLES:
        for outcome in OUTCOMES[kind]:
            out[f'{kind}_share_{outcome}'] = share(total[f'{kind}_{outcome}'], total[f'{kind}_boxes'])
        out[f'{kind}_share_unknown'] = share(sum(total[f'{kind}_{u}'] for u in UNKNOWN), total[f'{kind}_boxes'])
    for name in bin_names(edges):
        out[f'{name}_share_boxes'] = share(total[f'{name}_boxes'], total['player_boxes'])
        for c in ('right', 'wrong', 'unknown'):
            out[f'{name}_share_{c}'] = share(total[f'{name}_{c}'], total[f'{name}_boxes'])
    return out


def annotated_shares(rows):
    """Annotated-track split (setting `persons`, neither-team rule on) pooled from its clips.csv rows."""
    t = {k: sum(int(r[k]) for r in rows) for k in ANNOTATED_COUNTS}
    share = lambda a, b: round(a / max(b, 1), 5)
    right, unknown = share(t['persons_player_boxes_right'], t['player_boxes']), \
        share(t['persons_player_boxes_unknown'], t['player_boxes'])
    return dict(annotated_player_boxes=t['player_boxes'], annotated_share_right=right,
                annotated_share_wrong=round(1 - right - unknown, 5) + 0.0 if t['player_boxes'] else 0,
                annotated_share_unknown=unknown,
                annotated_goalkeeper_share_right=share(t['persons_goalkeeper_boxes_own'], t['goalkeeper_boxes']),
                annotated_goalkeeper_share_wrong=share(t['persons_goalkeeper_boxes_wrong'], t['goalkeeper_boxes']),
                annotated_goalkeeper_share_unknown=share(t['persons_goalkeeper_boxes_unknown'], t['goalkeeper_boxes']),
                annotated_referee_share_team=share(t['persons_referee_boxes_team'], t['persons_referee_boxes']))


def main():
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='tracking run folder from scripts/run_tracking.py')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tracking.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names of the run; default all')
    parser.add_argument('--step', type=int, help='feature frame step; default feature_step from the config')
    parser.add_argument('--output', type=Path, help='run folder root; default scoring output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    scoring = dict(config['scoring'], **({'feature_step': args.step} if args.step else {}))
    teams_path = ROOT / config['teams_config']
    teams_config = yaml.safe_load(teams_path.read_text(encoding='utf-8'))
    run_manifest = json.loads((args.run / 'manifest.json').read_text(encoding='utf-8'))
    names = {int(k): v for k, v in run_manifest['settings']['model_names'].items()}
    split_ids = [k for k, v in names.items() if v in scoring['split_classes']]
    if len(split_ids) != len(scoring['split_classes']):
        raise ValueError(f'Split classes {scoring["split_classes"]} not all in the model classes {names}')
    datasets = args.datasets or list(run_manifest['sources'])
    jobs = []
    for clip in run_manifest.get('clips') or []:
        if clip['dataset'] in datasets:
            spec = teams_config['datasets'][clip['dataset']]
            jobs.append((clip['dataset'], spec['format'], str(ROOT / spec['path'] / clip['clip']),
                         str(args.run / clip['file']), scoring, teams_config, split_ids))
    if not jobs:
        raise ValueError(f'No finished clips of {datasets} in {args.run}')
    with ProcessPoolExecutor(args.workers) as pool:
        clips = list(pool.map(evaluate_clip, jobs))
    annotated_dir = ROOT / scoring['annotated_run']
    with (annotated_dir / 'clips.csv').open(encoding='utf-8') as stream:
        reference = list(csv.DictReader(stream))
    edges = scoring['length_bins']
    keyed = lambda key: [r for r in reference if all(r[k] == v for k, v in key.items())]
    clip_rows, games, summary = [], [], []
    for row in clips:
        clip_rows.append(dict({k: row[k] for k in ('dataset', 'game', 'clip', 'flip')}, **pooled([row], edges),
                              **annotated_shares(keyed(dict(dataset=row['dataset'], clip=row['clip'])))))
    for name in datasets:
        rows = [r for r in clips if r['dataset'] == name]
        for game in sorted({r['game'] for r in rows}, key=lambda g: (len(g), g)):
            part = [r for r in rows if r['game'] == game]
            games.append(dict(dataset=name, game=game, clips=len(part), **pooled(part, edges),
                              **annotated_shares(keyed(dict(dataset=name, game=game)))))
        worst = min((g for g in games if g['dataset'] == name), key=lambda g: g['player_share_right'])
        summary.append(dict(dataset=name, use=teams_config['datasets'][name]['use'], clips=len(rows),
                            games=len({r['game'] for r in rows}), **pooled(rows, edges),
                            **annotated_shares(keyed(dict(dataset=name))), worst_game=worst['game'],
                            worst_game_player_share_right=worst['player_share_right']))
        print(name, summary[-1]['use'], json.dumps({k: summary[-1][k] for k in (
            'player_share_detected', 'player_share_right', 'player_share_wrong', 'player_share_unknown',
            'player_share_missed', 'annotated_share_right', 'tracks_per_player_track', 'purity', 'mixed_tracks',
            'share_mixed_tracks', 'player_share_in_mixed', 'pred_share_unmatched', 'goalkeeper_share_right',
            'referee_share_team')}), flush=True)
    columns = [*count_columns(edges), *share_columns(edges), *ANNOTATED]
    target = utc_folder(args.output or ROOT / scoring['output'])
    write_csv(target / 'clips.csv', clip_rows, ['dataset', 'game', 'clip', 'flip', *columns])
    write_csv(target / 'games.csv', games, ['dataset', 'game', 'clips', *columns])
    write_csv(target / 'summary.csv', summary, ['dataset', 'use', 'clips', 'games', *columns, 'worst_game',
                                                'worst_game_player_share_right'])
    manifest = dict(tracking_run=shown(args.run), tracking_manifest_sha256=sha256(args.run / 'manifest.json'),
                    tracking_settings=run_manifest['settings'], scoring=scoring,
                    teams=dict(feature=teams_config['feature'], outliers=teams_config['outliers'],
                               keeper=teams_config['keeper']),
                    annotated_run=scoring['annotated_run'], annotated_clips_sha256=sha256(annotated_dir / 'clips.csv'),
                    annotated_setting='persons: players, goalkeepers, referees and others in one split, at 1 fps',
                    config=shown(args.config), config_sha256=sha256(args.config), teams_config=config['teams_config'],
                    teams_config_sha256=sha256(teams_path), code_sha256={p: sha256(ROOT / p) for p in CODE},
                    git=git_state(), arguments={k: str(v) for k, v in vars(args).items()},
                    python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                    pyyaml=yaml.__version__, device='cpu', platform=platform.platform(),
                    sources={n: run_manifest['sources'][n] for n in datasets}, credit=run_manifest.get('credit'),
                    definitions=dict(
                        matching='per frame, one to one, highest IoU first, IoU >= iou; annotated boxes of players, '
                                 'goalkeepers, referees and others; ball excluded',
                        player='annotated outfield player box with a team label, every annotated frame',
                        right_wrong='team of the matched predicted track under the better group-to-label flip per '
                                    'clip, chosen on the split before the keeper rule as in score_split',
                        unknown='marked: track left out by the neither-team rule without a keeper team; no_feature: '
                                'track without a shirt feature at the sampled frames; apart: track class kept out of '
                                'the split',
                        tracks_per_player_track='distinct predicted tracks per annotated outfield track with a match',
                        purity='boxes of the main annotated track over matched boxes, predicted tracks whose main '
                               'annotated track is an outfield player',
                        mixed='predicted tracks matched to team-labelled players or goalkeepers of both teams; '
                              'minority: boxes of the smaller team in them'),
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=round(time.perf_counter() - start, 1),
                    files={n: sha256(target / n) for n in ('clips.csv', 'games.csv', 'summary.csv')})
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report:', shown(target))


if __name__ == '__main__':
    main()
