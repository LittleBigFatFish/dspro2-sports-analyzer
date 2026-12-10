"""Possession per team on a tracking run with ball boxes, next to the same rule on the annotated boxes; CPU only."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from configparser import ConfigParser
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
from scripts.check_team_split_stills import COLOURS
from scripts.check_team_split_video import band
from scripts.evaluate_team_split import gsr_frames, tracking_frames
from scripts.evaluate_tracked_teams import by_frame, evaluate_clip, team_split
from scripts.run_tracking import clip_frames, shown
from sports_analyzer import gsr, soccernet
from sports_analyzer.analytics import centre, to_frames
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.possession import (CLIP_COLUMNS, COUNTS, RATIOS, TEAM_NAMES, VARIANTS, active_teams,
                                        annotated_people, apply_rule, choose_ball, clip_measures, image_frames,
                                        named_teams, pass_summary, pooled, reference_ball, segment_rows, share_summary,
                                        split_tracks, target_status, track_people)

FORMATS = ('tracking', 'gsr')
IDENTITY = ['dataset', 'game', 'clip', 'fps', 'flip', 'team_player_boxes', 'team_player_right', 'team_player_wrong']
SUMMARY_KEYS = ('within', 'share_within', 'constant_within', 'constant_share_within', 'mean_difference',
                'median_difference')
PASS_KEYS = ('judged', 'within', 'share_within', 'share_within_all', 'within_one', 'share_within_one',
             'constant_within', 'constant_share_within', 'constant_within_one', 'constant_share_within_one',
             'mean_relative_difference', 'median_relative_difference', 'reference_passes', 'ours_passes')
SUMMARY_COLUMNS = ['dataset', 'use', 'clips', 'judged', 'not_judged', 'share_not_judged', *COUNTS, *RATIOS,
                   *[f'{v}_{k}' for v in VARIANTS for k in SUMMARY_KEYS], *[f'pass_{k}' for k in PASS_KEYS],
                   'target_status', 'pass_target_status', 'pass_within_one_target_status']
REFERENCE = 'the same rule with the same settings on the annotated boxes of every frame; not a possession label'
CODE = ('scripts/run_possession.py', 'sports_analyzer/possession.py', 'sports_analyzer/analytics.py',
        'scripts/evaluate_tracked_teams.py', 'scripts/evaluate_team_split.py', 'scripts/run_tracking.py',
        'scripts/check_team_split_video.py', 'scripts/check_team_split_stills.py', 'scripts/build_gsr_view.py',
        'sports_analyzer/tracking.py', 'sports_analyzer/teams.py', 'sports_analyzer/soccernet.py',
        'sports_analyzer/gsr.py', 'sports_analyzer/dataset_preparation.py')
BALL = (0, 0, 255)


def check_balls(run, manifest):
    """Refuses a tracking run written without ball boxes."""
    settings = manifest['settings']
    if not settings.get('ball_class') or 'balls' not in (settings.get('columns') or {}):
        raise ValueError(f'{shown(run)} has no balls array (ball_class not set when it was tracked); '
                         'possession needs a tracking run with ball boxes')


def run_clips(run, manifest):
    """Clip records of the run: from its manifest, or from the record files of a run that is still being written."""
    records = manifest.get('clips')
    if records is None:
        records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(run.glob('*/*.json'))]
    return [r for r in records if (run / r['file']).is_file()]


def clip_fps(form, clip_dir):
    if form == 'gsr':
        return float(gsr.read_clip(clip_dir)['info']['frame_rate'])
    parser = ConfigParser(interpolation=None)
    if not parser.read(Path(clip_dir) / 'seqinfo.ini', encoding='utf-8'):
        raise FileNotFoundError(f'Missing {Path(clip_dir) / "seqinfo.ini"}')
    return float(parser['Sequence']['frameRate'])


def annotated_truth(form, clip_dir):
    """{frame: [(track, kind, team, xyxy)]} of every annotated frame, ball rows included."""
    _, annotated = (tracking_frames if form == 'tracking' else gsr_frames)(clip_dir, 1)
    return {int(Path(p).stem): rows for p, rows in annotated.items()}


def load_tracks(npz, record):
    if sha256(npz) != record['sha256']:
        raise ValueError(f'{record["clip"]}: tracks differ from the tracking run record')
    data = np.load(npz)
    if 'balls' not in data.files:
        raise ValueError(f'{shown(npz)} has no balls array; possession needs a tracking run with ball boxes')
    return data['tracks'], data['balls']


def process_clip(job):
    record, form, clip_dir, npz, scoring, teams_config, split_ids, rule, settings, out, overlay = job
    tracks, balls = load_tracks(npz, record)
    team = evaluate_clip((record['dataset'], form, clip_dir, npz, scoring, teams_config, split_ids))
    _, frames, _ = clip_frames(form, clip_dir)
    paths, numbers, fps = dict(frames), [f for f, _ in frames], clip_fps(form, clip_dir)
    split = split_tracks(tracks, split_ids)
    groups = team_split(tracks, split, paths, scoring['feature_step'], teams_config)[3]
    chosen = choose_ball(balls, settings['ball_min_score'])
    people = track_people(tracks, split, named_teams(groups, team['flip']))
    ours = apply_rule(image_frames(numbers, people, chosen), rule, fps)
    truth = annotated_truth(form, clip_dir)
    persons, annotated = annotated_people(truth)
    reference = apply_rule(image_frames(numbers, persons, reference_ball(persons, annotated)), rule, fps)
    row = dict(dataset=record['dataset'], game=team['game'], clip=record['clip'], fps=fps, flip=team['flip'],
               team_player_boxes=team.get('player_boxes', 0), team_player_right=team.get('player_right', 0),
               team_player_wrong=team.get('player_wrong', 0),
               **clip_measures(ours, reference, chosen, annotated, set(truth), settings))
    detail = dict(dataset=record['dataset'], clip=record['clip'], game=team['game'], fps=fps, frames=len(numbers),
                  flip=team['flip'], groups={str(g): TEAM_NAMES[g ^ team['flip']] for g in (0, 1)},
                  rule_frames={k: to_frames(rule[k], fps) for k in ('hold', 'ball_gap')},
                  share_team=settings['share_team'], reference_kind=REFERENCE,
                  ours=dict(segments=segment_rows(ours), shares=ours['shares'], passes=ours['passes']),
                  reference=dict(segments=segment_rows(reference), shares=reference['shares'],
                                 passes=reference['passes']))
    folder = Path(out) / record['dataset']
    folder.mkdir(exist_ok=True)
    (folder / f'{record["clip"]}.json').write_text(json.dumps(detail, indent=2), encoding='utf-8')
    if overlay:
        write_overlay(folder / f'{record["clip"]}.mp4', frames, tracks, split, groups, team['flip'], ours, chosen, fps)
    return row


def draw_overlay(image, rows, groups, holder, chosen, filled, counts, names, frame):
    """Our split boxes in group colours (grey without a team), the holder's box thicker, the ball, shares on top."""
    canvas = image.copy()
    line = max(2, round(max(image.shape[:2]) / 640))
    # Grey first, so group colours stay on top where boxes overlap.
    for track, xyxy in sorted(rows, key=lambda r: groups.get(r[0]) is not None):
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        colour = COLOURS[groups.get(track)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 3 * line if track == holder else line)
        cv2.putText(canvas, str(track), (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    ball = chosen or filled
    if ball is not None:
        cv2.circle(canvas, (int(round(ball[0])), int(round(ball[1]))), 5 * line, BALL, line if chosen else 1,
                   cv2.LINE_AA)
    width, total = canvas.shape[1], sum(counts.values())
    shares = [counts[g] / total if total else None for g in (0, 1)]
    text = lambda g: f'group {g} = {names[g]}: ' + ('-' if shares[g] is None else f'{shares[g]:.2f}')
    items = [(f'f{frame} last holder share, ours', (255, 255, 255)), (text(0), COLOURS[0]), (text(1), COLOURS[1])]
    top = band(width, items, max(0.55, width / 1900))
    bar = np.full((max(8, width // 160), width, 3), COLOURS[None], np.uint8)
    if total:
        split = int(round(width * shares[0]))
        bar[:, :split], bar[:, split:] = COLOURS[0], COLOURS[1]
    return np.vstack([top, bar, canvas])


def write_overlay(path, frames, tracks, split, groups, flip, ours, chosen, fps):
    """Every frame of the clip with draw_overlay, as mp4v video."""
    boxes = by_frame(tracks)
    # The track of the active possession per frame: active_teams with each holder as its own team.
    holders = active_teams(ours['owners'], ours['segments'], {s['player']: s['player'] for s in ours['segments']})
    filled = {f['frame']: f['ball'] for f in ours['frames'] if f['interpolated']}
    names = {g: TEAM_NAMES[g ^ flip] for g in (0, 1)}
    counts, writer = Counter(), None
    try:
        for frame, image_path in frames:
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            team = ours['active'].get(frame)
            if team is not None:
                counts[TEAM_NAMES.index(team) ^ flip] += 1
            rows = [(int(r[1]), tuple(r[3:7])) for r in boxes.get(frame, np.empty((0, 8))).tolist()
                    if int(r[1]) in split]
            ball = chosen.get(frame)
            drawn = draw_overlay(image, rows, groups, holders.get(frame), None if ball is None else centre(ball),
                                 filled.get(frame), counts, names, frame)
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, drawn.shape[1::-1])
                if not writer.isOpened():
                    raise OSError(f'could not open {path} for writing')
            writer.write(drawn)
    finally:
        if writer is not None:
            writer.release()


def rounded(row, digits=6):
    return {k: round(v, digits) if isinstance(v, float) else int(v) if isinstance(v, bool) else v
            for k, v in row.items()}


def summary_row(name, use, rows, targets):
    """Pooled counts and ratios, the share comparison of both holding variants at the target tolerance and the pass
    count comparison at pass_tolerance."""
    out = dict(dataset=name, use=use, clips=len(rows))
    for v in VARIANTS:
        part = share_summary(rows, dict(targets, variant=v))
        out.update({k: part[k] for k in ('judged', 'not_judged', 'share_not_judged')},
                   **{f'{v}_{k}': part[k] for k in SUMMARY_KEYS})
    part = pass_summary(rows, targets)
    return dict(out, **pooled(rows), **{f'pass_{k}': part[k] for k in PASS_KEYS})


def target_block(rows, targets, specs, root=ROOT, configured=True):
    """Target on the clips of targets_on: not_measured unless the run holds all of them, it is a report set and
    ball_min_score is the one of the config (`configured`), so no candidate value is scored on a report set."""
    name = targets['targets_on']
    spec = specs[name]
    part = [r for r in rows if r['dataset'] == name]
    lister = soccernet.clip_dirs if spec['format'] == 'tracking' else gsr.clip_dirs
    # The dataset folder is listed only when the run holds clips of it.
    complete = bool(part) and {r['clip'] for r in part} == {p.name for p in lister(root / spec['path'])}
    summary, passes = share_summary(part, targets), pass_summary(part, targets)
    return dict(targets, use=spec['use'], clips=len(part), complete=complete, ball_min_score_from_config=configured,
                summary=summary, status=target_status(summary, targets, complete and configured, spec['use']),
                pass_summary=passes,
                pass_status=target_status(passes, targets, complete and configured, spec['use'], 'pass_min_clips'),
                pass_within_one_status=target_status(passes, targets, complete and configured, spec['use'],
                                                     'pass_within_one_min_clips', 'share_within_one'))


def selected(records, names, clips, limit):
    """Records of the wanted datasets and clips, the first `limit` per dataset, in dataset order."""
    out = []
    for name in names:
        part = sorted((r for r in records if r['dataset'] == name and (not clips or r['clip'] in clips)),
                      key=lambda r: r['clip'])
        out += part[:limit]
    return out


def main():
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='tracking run folder from scripts/run_tracking.py')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/possession.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names of the run; default all with annotations')
    parser.add_argument('--clips', nargs='+', help='clip names only, e.g. SNMOT-060')
    parser.add_argument('--limit', type=int, help='first n clips per dataset only, for a trial')
    parser.add_argument('--ball-min-score', type=float,
                        help='default ball_min_score from the config; another value leaves the target not_measured')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--overlay', help='clip name; also writes <dataset>/<clip>.mp4 for it')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be at least 1')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings = dict(config, **({'ball_min_score': args.ball_min_score} if args.ball_min_score is not None else {}))
    tracking_path, analytics_path = ROOT / config['tracking_config'], ROOT / config['analytics_config']
    tracking = yaml.safe_load(tracking_path.read_text(encoding='utf-8'))
    rule = yaml.safe_load(analytics_path.read_text(encoding='utf-8'))['image']
    teams_path = ROOT / tracking['teams_config']
    teams_config = yaml.safe_load(teams_path.read_text(encoding='utf-8'))
    scoring, specs = tracking['scoring'], teams_config['datasets']
    run = args.run.resolve()
    run_manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    check_balls(run, run_manifest)
    names = {int(k): v for k, v in run_manifest['settings']['model_names'].items()}
    split_ids = [k for k, v in names.items() if v in scoring['split_classes']]
    if len(split_ids) != len(scoring['split_classes']):
        raise ValueError(f'Split classes {scoring["split_classes"]} not all in the model classes {names}')
    datasets = args.datasets or [n for n in run_manifest['sources'] if specs.get(n, {}).get('format') in FORMATS]
    unknown = [n for n in datasets if specs.get(n, {}).get('format') not in FORMATS]
    if unknown:
        raise ValueError(f'{unknown}: not annotated datasets of {tracking["teams_config"]}; possession needs them')
    untracked = [n for n in datasets if n not in run_manifest['sources']]
    if untracked:
        raise ValueError(f'{untracked}: not in the tracking run {shown(run)}')
    records = selected(run_clips(run, run_manifest), datasets, args.clips, args.limit)
    missing = sorted(set(args.clips or ()) - {r['clip'] for r in records})
    if missing:
        raise ValueError(f'{missing}: no finished clip of {datasets} in {shown(run)}, or past --limit')
    if not records:
        raise ValueError(f'No finished clips of {datasets} in {shown(run)}')
    if args.overlay and args.overlay not in {r['clip'] for r in records}:
        raise ValueError(f'Overlay clip {args.overlay} is not among the selected clips')
    manifest = dict(complete=False, reference=REFERENCE, settings=settings, rule=rule, scoring=scoring,
                    teams=dict(feature=teams_config['feature'], outliers=teams_config['outliers'],
                               keeper=teams_config['keeper']),
                    config=shown(args.config), config_sha256=sha256(args.config),
                    configs={config['tracking_config']: sha256(tracking_path),
                             config['analytics_config']: sha256(analytics_path),
                             tracking['teams_config']: sha256(teams_path)},
                    tracking_run=dict(run=shown(run), manifest_sha256=sha256(run / 'manifest.json'),
                                      complete=run_manifest.get('complete'), settings=run_manifest['settings']),
                    arguments={k: str(v) for k, v in vars(args).items()}, datasets=datasets,
                    clips=[dict(dataset=r['dataset'], clip=r['clip'], file=r['file'], sha256=r['sha256'])
                           for r in records],
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(),
                    environment=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                                     pyyaml=yaml.__version__, device='cpu', platform=platform.platform(),
                                     workers=args.workers),
                    credit=run_manifest.get('credit'), sources={n: run_manifest['sources'][n] for n in datasets},
                    definitions=dict(
                        ours='split-class tracks with the team of the team split as in evaluate_tracked_teams '
                             '(groups named by the better flip of matched player boxes, never from possession); '
                             'marked or featureless split tracks hold without a team; other classes (referee) never',
                        reference='annotated players and goalkeepers with their team (none: held without a team), '
                                  'the annotated ball box centre; of several annotated balls in a frame the one '
                                  'nearest to an annotated player or goalkeeper in player heights, the lower track '
                                  'on a tie; referees and others left out; a rule-based yardstick, so it also counts '
                                  'dead-ball phases such as a ball held at the touchline',
                        ball='highest-scoring ball box at ball_min_score or more per frame, its centre; gaps up to '
                             'ball_gap of the rule filled inside the clip, for ours and the reference alike',
                        share_team='share of the annotated team left: GSR attribute team, SoccerNet Tracking role '
                                   '"... team left", which is also the first of the two team names',
                        active='frames whose last holder (holding, last_holder) has a known team',
                        frame_agreement='same active team over frames where both are active',
                        coverage='frames where both are active over frames where the reference is active',
                        ball_share_inside='our chosen centres (not filled) inside any annotated ball box of the '
                                          'frame grown by ball_margin_px, over frames where both have a ball',
                        annotated_frames='frames with annotations (GSR: is_labeled and has_labeled_person)',
                        annotated_multi_ball_frames='frames with more than one annotated ball box',
                        rule_frames='hold and ball_gap in frames per clip json: round(seconds * fps), halves to even',
                        judged='every frame annotated, reference active in min_reference_frames or more and one '
                               'possession of a known team in ours',
                        passes='analytics.passes on the possessions within max_gap of the rule: a holder change '
                               'inside one team is a pass of that team, between the teams a turnover, with a holder '
                               'without a team a transfer (not counted); ours and the reference alike',
                        pass_relative_difference='|ours - reference| passes over the reference passes of the clip',
                        pass_judged='judged and at least one pass in the reference',
                        pass_within_one='pass-judged clips whose pass count is within one pass of the reference; '
                                        'measure and target added after the tuning run on train and before any '
                                        'report run, since with 2 to 3 passes per clip within 25% is nearly equal',
                        pass_constant='constant guess of the pass count per clip: the median reference count of '
                                      'the pass-judged train clips at ball_min_score 0.25',
                        pass_count_ratio='our passes over the reference passes summed over all clips; '
                                         'turnover_count_ratio the same for turnovers',
                        overlay='our split-class boxes in group colours (grey: no team), the holder of the active '
                                'possession thicker, the chosen ball as a red ring (thin: filled gap), the running '
                                'last_holder share of both groups on top'),
                    targets=dict(config['targets'], status='not_measured', pass_status='not_measured',
                                 pass_within_one_status='not_measured'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    target = utc_folder(args.output or ROOT / config['output'])
    try:
        jobs = [(r, specs[r['dataset']]['format'], str(ROOT / specs[r['dataset']]['path'] / r['clip']),
                 str(run / r['file']), scoring, teams_config, split_ids, rule, settings, str(target),
                 r['clip'] == args.overlay) for r in records]
        with ProcessPoolExecutor(max(1, min(args.workers, len(jobs)))) as pool:
            rows = list(pool.map(process_clip, jobs))
        targets = target_block(rows, config['targets'], specs,
                               configured=settings['ball_min_score'] == config['ball_min_score'])
        summary = [summary_row(n, specs[n]['use'], [r for r in rows if r['dataset'] == n], config['targets'])
                   for n in datasets if any(r['dataset'] == n for r in rows)]
        summary.append(summary_row('all', ' '.join(sorted({s['use'] for s in summary})), rows, config['targets']))
        for s in summary:
            on = s['dataset'] == targets['targets_on']
            s.update(target_status=targets['status'] if on else '',
                     pass_target_status=targets['pass_status'] if on else '',
                     pass_within_one_target_status=targets['pass_within_one_status'] if on else '')
        write_csv(target / 'clips.csv', [rounded(r) for r in rows], IDENTITY + list(CLIP_COLUMNS))
        write_csv(target / 'summary.csv', [rounded(s) for s in summary], SUMMARY_COLUMNS)
        for s in summary:
            print(s['dataset'], s['use'], json.dumps({k: rounded(s)[k] for k in (
                'clips', 'judged', 'ball_share_inside', 'frame_agreement', 'coverage', 'last_holder_share_within',
                'last_holder_constant_share_within', 'last_holder_mean_difference', 'pass_judged', 'pass_share_within',
                'pass_share_within_one', 'pass_count_ratio')}), flush=True)
        print('Target:', targets['status'], 'passes:', targets['pass_status'], 'within one:',
              targets['pass_within_one_status'], f'on {targets["targets_on"]}, {targets["clips"]} clips', flush=True)
        manifest.update(complete=True, targets=targets,
                        files={n: sha256(target / n) for n in ('clips.csv', 'summary.csv')})
    except BaseException as error:
        manifest['error'] = repr(error)
        raise
    finally:
        manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                        seconds=round(time.perf_counter() - start, 1))
        (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report:', shown(target))


if __name__ == '__main__':
    main()
