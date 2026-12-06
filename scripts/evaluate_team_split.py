"""Team split from shirt colour on annotated boxes, scored against the SoccerNet team labels.

Clean split on outfield players only, plus two realistic inputs where goalkeepers (and referees and staff) are mixed in.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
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
from sports_analyzer import gsr, soccernet
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.teams import (assign_nearest, frame_positions, grass_hue, mark_outliers, outsider_teams,
                                   score_split, shirt_feature, small_group, split_teams, track_features)

TEAMS = {'left': 0, 'right': 1}
# Realistic inputs: a detector with a referee class, and a plain person detector.
SETTINGS = {'keepers': ('player', 'goalkeeper'), 'persons': ('player', 'goalkeeper', 'referee', 'other')}
OUTSIDERS = {'keepers': (), 'persons': ('referee', 'other')}
PLAYER_COUNTS = ['player_boxes_right', 'player_boxes_marked', 'player_boxes_unknown', 'player_tracks_marked',
                 'player_tracks_wrong', 'broken', 'goalkeeper_tracks', 'goalkeeper_tracks_marked',
                 'goalkeeper_boxes_marked', 'goalkeeper_boxes_own', 'goalkeeper_boxes_wrong',
                 'goalkeeper_boxes_unknown']
OUTSIDER_COUNTS = ['tracks', 'tracks_marked', 'boxes', 'boxes_marked', 'boxes_team']


def setting_counts(name):
    outsiders = [f'{name}_{k}_{c}' for k in OUTSIDERS[name] for c in OUTSIDER_COUNTS]
    return [f'{name}_{c}' for c in PLAYER_COUNTS] + outsiders


def setting_shares(name):
    shares = [f'{name}_{c}' for c in ('share_right', 'share_marked', 'share_unknown', 'goalkeeper_share_own',
                                      'goalkeeper_share_wrong', 'goalkeeper_share_unknown')]
    return shares + [f'{name}_{k}_{c}' for k in OUTSIDERS[name] for c in ('share_marked', 'share_team')]


COUNTS = [c for name in SETTINGS for c in setting_counts(name)]
CLIP_COLUMNS = ['dataset', 'game', 'clip', 'player_tracks', 'player_boxes', 'boxes_right', 'tracks_wrong',
                'tracks_unassigned', 'smaller_group_share', 'warning', 'goalkeeper_boxes', 'goalkeeper_boxes_right',
                *COUNTS]
GROUP_COLUMNS = ['clips', 'player_tracks', 'player_boxes', 'boxes_right', 'share_right', 'tracks_wrong',
                 'share_tracks_wrong', 'tracks_unassigned', 'warnings', 'goalkeeper_boxes', 'goalkeeper_boxes_right',
                 'goalkeeper_share_right']
SETTING_COLUMNS = [c for name in SETTINGS for c in setting_counts(name) + setting_shares(name)]


def tracking_frames(clip_dir, step):
    clip = soccernet.read_clip(clip_dir)
    frames = defaultdict(list)
    for row in clip['rows']:
        if (row['frame'] - 1) % step == 0:
            kind, team = soccernet.role_parts(row['role'])
            xyxy, _ = soccernet.clip_box(row['x'], row['y'], row['w'], row['h'], clip['width'], clip['height'])
            frames[clip['image_dir'] / f'{row["frame"]:06d}{clip["extension"]}'].append(
                (row['track'], kind, team, xyxy))
    return clip['game'], frames


def gsr_frames(clip_dir, step):
    clip = gsr.read_clip(clip_dir)
    images = {i['image_id']: i for i in clip['images']
              if (i['frame'] - 1) % step == 0 and i['is_labeled'] and i['has_labeled_person']}
    frames = defaultdict(list)
    for row in clip['rows']:
        image = images.get(row['image_id'])
        if image is not None:
            xyxy, _ = soccernet.clip_box(row['x'], row['y'], row['w'], row['h'], image['width'], image['height'])
            frames[clip['image_dir'] / image['file_name']].append((row['track'], row['role'], row['team'] or 'none',
                                                                   xyxy))
    return clip['game'], frames


def realistic(name, samples, weights, truth, boxes, outliers, keeper):
    """All tracks of the setting in one split: left-out tracks, keeper rule, then counts per role."""
    kinds = SETTINGS[name]
    features = track_features([s for k in kinds for s in samples[k]])
    assignment, marked = mark_outliers(features, outliers['limit'], outliers['rounds'])
    outsiders = outsider_teams(features, assignment, marked, frame_positions([b for k in kinds for b in boxes[k]]),
                               keeper)
    teams = {**assignment, **{t: g for t, g in outsiders.items() if g is not None}}
    players = truth['player']
    split = score_split(assignment, players, weights['player'])
    final = score_split(teams, players, weights['player'], flip=split['flip'])
    # broken: one team has fewer than half of its boxes on its group, whether mixed up or left out
    broken = any(2 * sum(weights['player'][t] for t in players if players[t] == label and t in assignment
                         and assignment[t] ^ split['flip'] == label)
                 < sum(weights['player'][t] for t in players if players[t] == label) for label in (0, 1))
    on_team = lambda kind, own: sum(weights[kind][t] for t, label in truth[kind].items() if t in teams
                                    and (teams[t] ^ split['flip'] == label) == own)
    row = dict(player_boxes_right=final['right'], player_tracks_wrong=final['tracks_wrong'],
               player_boxes_marked=sum(weights['player'][t] for t in marked if t in weights['player']),
               player_tracks_marked=sum(t in weights['player'] for t in marked),
               player_boxes_unknown=sum(w for t, w in weights['player'].items() if t not in teams),
               broken=int(broken),
               goalkeeper_tracks=len(weights['goalkeeper']),
               goalkeeper_tracks_marked=sum(t in weights['goalkeeper'] for t in marked),
               goalkeeper_boxes_marked=sum(weights['goalkeeper'][t] for t in marked if t in weights['goalkeeper']),
               goalkeeper_boxes_own=on_team('goalkeeper', True), goalkeeper_boxes_wrong=on_team('goalkeeper', False),
               goalkeeper_boxes_unknown=sum(w for t, w in weights['goalkeeper'].items() if t not in teams))
    for kind in OUTSIDERS[name]:
        row.update({f'{kind}_tracks': len(weights[kind]),
                    f'{kind}_tracks_marked': sum(t in weights[kind] for t in marked),
                    f'{kind}_boxes': sum(weights[kind].values()),
                    f'{kind}_boxes_marked': sum(weights[kind][t] for t in marked if t in weights[kind]),
                    f'{kind}_boxes_team': sum(w for t, w in weights[kind].items() if t in teams)})
    return {f'{name}_{k}': v for k, v in row.items()}


def evaluate_clip(job):
    dataset, form, clip_dir, step, settings, threshold, outliers, keeper = job
    game, frames = (tracking_frames if form == 'tracking' else gsr_frames)(clip_dir, step)
    samples, weights, truth, boxes = defaultdict(list), defaultdict(Counter), defaultdict(dict), defaultdict(list)
    for path, rows in sorted(frames.items()):
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        grass = grass_hue(image, settings) if settings.get('grass') else None
        for track, kind, team, xyxy in rows:
            if kind not in SETTINGS['persons'] or xyxy is None:
                continue
            samples[kind].append((track, shirt_feature(image, xyxy, settings, grass)))
            weights[kind][track] += 1
            boxes[kind].append((path, track, xyxy))
            if team in TEAMS:
                truth[kind][track] = TEAMS[team]
    players, keepers = track_features(samples['player']), track_features(samples['goalkeeper'])
    assignment = split_teams(players)
    share, warning = small_group(assignment, threshold)
    result = score_split(assignment, truth['player'], weights['player'])
    keeper_result = score_split(assign_nearest(players, assignment, keepers), truth['goalkeeper'],
                                weights['goalkeeper'], flip=result['flip'])
    row = dict(dataset=dataset, game=game, clip=Path(clip_dir).name, player_tracks=result['tracks'],
               player_boxes=result['boxes'], boxes_right=result['right'], tracks_wrong=result['tracks_wrong'],
               tracks_unassigned=result['tracks_unassigned'], smaller_group_share=round(share, 4),
               warning=int(warning), goalkeeper_boxes=keeper_result['boxes'],
               goalkeeper_boxes_right=keeper_result['right'])
    for name in SETTINGS:
        row.update(realistic(name, samples, weights, truth, boxes, outliers, keeper))
    return row


def pooled(rows):
    total = {k: sum(r[k] for r in rows) for k in ('player_tracks', 'player_boxes', 'boxes_right', 'tracks_wrong',
                                                  'tracks_unassigned', 'goalkeeper_boxes', 'goalkeeper_boxes_right',
                                                  *COUNTS)}
    share = lambda a, b: round(total[a] / max(total[b], 1), 5)
    for name in SETTINGS:
        for column, part in (('share_right', 'player_boxes_right'), ('share_marked', 'player_boxes_marked'),
                             ('share_unknown', 'player_boxes_unknown')):
            total[f'{name}_{column}'] = share(f'{name}_{part}', 'player_boxes')
        for end in ('own', 'wrong', 'unknown'):
            total[f'{name}_goalkeeper_share_{end}'] = share(f'{name}_goalkeeper_boxes_{end}', 'goalkeeper_boxes')
        for kind in OUTSIDERS[name]:
            for end in ('marked', 'team'):
                total[f'{name}_{kind}_share_{end}'] = share(f'{name}_{kind}_boxes_{end}', f'{name}_{kind}_boxes')
    return dict(total, clips=len(rows), warnings=sum(r['warning'] for r in rows),
                share_right=round(total['boxes_right'] / max(total['player_boxes'], 1), 5),
                share_tracks_wrong=round(total['tracks_wrong'] / max(total['player_tracks'], 1), 5),
                goalkeeper_share_right=round(total['goalkeeper_boxes_right'] / max(total['goalkeeper_boxes'], 1), 5))


def source_record(spec):
    path = ROOT / spec['source_json']
    record = json.loads(path.read_text(encoding='utf-8'))
    archive = (record.get('archives') or record.get('splits') or {}).get(spec['split'], {})
    return dict({k: record.get(k) for k in ('name', 'repository', 'revision', 'licence', 'citation')},
                source_json=spec['source_json'], source_json_sha256=sha256(path), split=spec['split'],
                archive={k: archive.get(k) for k in ('file', 'url', 'sha256')}, path=spec['path'])


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/teams.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names from the config; default all')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    names = args.datasets or list(config['datasets'])
    jobs = []
    for name in names:
        spec = config['datasets'][name]
        dirs = (soccernet if spec['format'] == 'tracking' else gsr).clip_dirs(ROOT / spec['path'])
        jobs += [(name, spec['format'], str(d), config['frame_step'], config['feature'], config['warning_share'],
                  config['outliers'], config['keeper']) for d in dirs]
    with ProcessPoolExecutor(args.workers) as pool:
        clips = list(pool.map(evaluate_clip, jobs))
    games, summary = [], []
    for name in names:
        rows = [r for r in clips if r['dataset'] == name]
        by_game = defaultdict(list)
        for row in rows:
            by_game[row['game']].append(row)
        game_rows = [dict(dataset=name, game=g, **pooled(by_game[g])) for g in sorted(by_game, key=lambda g: (len(g), g))]
        worst = min(game_rows, key=lambda r: r['share_right'])
        games += game_rows
        summary.append(dict(dataset=name, use=config['datasets'][name]['use'], games=len(game_rows), **pooled(rows),
                            worst_game=worst['game'], worst_game_share_right=worst['share_right']))
        print(name, json.dumps({k: summary[-1][k] for k in ('clips', 'share_right', 'worst_game',
                                                             'worst_game_share_right', 'share_tracks_wrong',
                                                             'warnings', 'goalkeeper_share_right')}), flush=True)
        for setting in SETTINGS:
            print(' ', setting, json.dumps({k[len(setting)+1:]: summary[-1][k] for k in setting_shares(setting)}),
                  flush=True)
    target = utc_folder(args.output or ROOT / config['output'])
    write_csv(target / 'clips.csv', clips, CLIP_COLUMNS)
    write_csv(target / 'games.csv', games, ['dataset', 'game', *GROUP_COLUMNS, *SETTING_COLUMNS])
    write_csv(target / 'summary.csv', summary, ['dataset', 'use', 'games', *GROUP_COLUMNS, 'worst_game',
                                                'worst_game_share_right', *SETTING_COLUMNS])
    code = ('scripts/evaluate_team_split.py', 'sports_analyzer/teams.py', 'sports_analyzer/soccernet.py',
            'sports_analyzer/gsr.py')
    manifest = dict(settings=dict(frame_step=config['frame_step'], warning_share=config['warning_share'],
                                  feature=config['feature'], outliers=config['outliers'], keeper=config['keeper'],
                                  realistic={k: list(v) for k, v in SETTINGS.items()}),
                    config=str(args.config), config_sha256=sha256(args.config),
                    code_sha256={p: sha256(ROOT / p) for p in code}, git=git_state(),
                    arguments={k: str(v) for k, v in vars(args).items()}, python=platform.python_version(),
                    numpy=np.__version__, opencv=cv2.__version__, pyyaml=yaml.__version__, device='cpu',
                    platform=platform.platform(), created_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=round(time.perf_counter() - start, 1),
                    sources={n: dict(source_record(config['datasets'][n]), title=config['datasets'][n]['title'],
                                     use=config['datasets'][n]['use']) for n in names},
                    files={n: sha256(target / n) for n in ('clips.csv', 'games.csv', 'summary.csv')})
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report:', target)


if __name__ == '__main__':
    main()
