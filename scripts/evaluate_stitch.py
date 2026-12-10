"""Joined broken tracks (sports_analyzer/stitch.py) against the annotated identities of SoccerNet Tracking, from a
stored tracking run and a stored flow run over its tracks; CPU only, no model is loaded.

Per clip, before and after joining: tracks against annotated players, identity switches, IDF1, pieces per annotated
player, joins right or wrong, the share of matched player boxes whose track lived one second, track lengths.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import json
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_clip import check_runs, clip_source
from scripts.build_gsr_view import write_csv
from scripts.evaluate_flow import share, tidy
from scripts.evaluate_team_split import TEAMS, tracking_frames
from scripts.run_flow import environment
from scripts.run_tracking import clip_frames, shown
from sports_analyzer.clip import read_yaml
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import by_frame
from sports_analyzer.stitch import assign, chains, hungarian, pair_table, piece_features, pieces, read_images, select
from sports_analyzer.teams import mark_outliers
from sports_analyzer.tracking import match_boxes, track_quality

CODE = ('scripts/evaluate_stitch.py', 'sports_analyzer/stitch.py', 'sports_analyzer/teams.py',
        'sports_analyzer/flow.py', 'sports_analyzer/tracking.py')
FIELD = ('player', 'goalkeeper')
DATASETS = ('sn_tracking_train', 'sn_tracking_test')


def frame_matches(tracks, parts, truth, threshold):
    """(frame, our track, annotated track) of our boxes of the pieces matched to annotated field boxes, one to one."""
    ours = tracks[np.isin(tracks[:, 1].astype(int), list(parts))]
    out = []
    for frame in sorted(truth):
        rows = ours[ours[:, 0] == frame]
        boxes = truth[frame]
        if not len(rows) or not boxes:
            continue
        match = match_boxes(rows[:, 3:7], [b[3] for b in boxes], threshold)
        out += [(frame, int(t), boxes[a][0]) for t, a in zip(rows[:, 1].tolist(), match.tolist()) if a >= 0]
    return out


def main_identity(matches):
    """{our track: annotated track with most matched boxes}."""
    seen = defaultdict(Counter)
    for _, t, a in matches:
        seen[t][a] += 1
    return {t: max(sorted(c), key=c.get) for t, c in seen.items()}


def judge(links, main):
    """Joins whose two pieces have the same main annotated player (right), another (wrong) or no main (not judged)."""
    out = Counter(dict.fromkeys(('right', 'wrong', 'not_judged'), 0))
    for a, b in links:
        out['not_judged' if a not in main or b not in main else 'right' if main[a] == main[b] else 'wrong'] += 1
    return out


def switches(matches, mapping):
    """Identity switches: changes of our (stitched) track along the matched boxes of each annotated track."""
    last, count = {}, 0
    for frame, t, a in sorted(matches, key=lambda m: (m[2], m[0])):
        s = mapping[t]
        count += a in last and last[a] != s
        last[a] = s
    return count


def id_true_positives(matches, mapping):
    """Boxes matched under the best one-to-one pairing of our tracks with annotated tracks (the IDF1 numerator)."""
    counts = Counter((mapping[t], a) for _, t, a in matches)
    ours, theirs = sorted({k[0] for k in counts}), sorted({k[1] for k in counts})
    if not counts:
        return 0
    n = max(len(ours), len(theirs))
    cost = np.zeros((n, n))
    for (s, a), c in counts.items():
        cost[ours.index(s), theirs.index(a)] = -c
    return int(-sum(cost[i, j] for i, j in enumerate(hungarian(cost))))


def lived(matches, frames, mapping, length):
    """Matched boxes whose stitched track started at least `length` frames before, and those boxed in every frame of
    the `length` frames before (what the movement window needs)."""
    by_track = defaultdict(list)
    for t, fs in frames.items():
        by_track[mapping[t]] += fs
    first, run_start = {}, {}
    for s, fs in by_track.items():
        fs = np.unique(fs)
        first[s] = int(fs[0])
        breaks = np.flatnonzero(np.diff(fs) != 1) + 1
        starts = np.repeat(fs[np.r_[0, breaks]], np.diff(np.r_[0, breaks, len(fs)]))
        run_start[s] = dict(zip(fs.tolist(), starts.tolist()))
    age = full = 0
    for f, t, _ in matches:
        s = mapping[t]
        age += f - first[s] >= length
        full += f - run_start[s][f] >= length
    return age, full


def measures(mapping, links, parts, frames, matches, main, counts, length):
    """One row of counts for a mapping of our tracks; lengths in frames for the pooled percentiles."""
    sizes = Counter()
    for t, p in parts.items():
        sizes[mapping[t]] += p['boxes']
    age, full = lived(matches, frames, mapping, length)
    quality = track_quality([(mapping[t], a) for _, t, a in matches], counts['labels'], counts['players'])
    return dict(tracks=len(sizes), annotated=len(counts['players_seen']), joins=len(links), **judge(links, main),
                switches=switches(matches, mapping), idtp=id_true_positives(matches, mapping),
                our_boxes=counts['our_boxes'], annotated_boxes=counts['annotated_boxes'], matched=len(matches),
                lived_1s=age, window_1s=full, pieces=quality['pieces'], players_found=quality['player_tracks_found'],
                pure_boxes=quality['pure_boxes'], pure_total=quality['pure_total']), sorted(sizes.values())


def evaluate_clip(job):
    clip, clip_dir, track_file, flow_file, fps, grid, teams_config, keep, threshold, step = job
    with np.load(track_file) as data:
        tracks = data['tracks']
    with np.load(flow_file) as data:
        camera, motion = data['camera'], data['motion']
    _, annotated = tracking_frames(clip_dir, 1)
    truth = {int(Path(p).stem): [r for r in rows if r[1] in FIELD and r[3] is not None]
             for p, rows in annotated.items()}
    labels = {r[0]: TEAMS[r[2]] for rows in truth.values() for r in rows if TEAMS.get(r[2]) is not None}
    players = {r[0] for rows in truth.values() for r in rows if r[1] == 'player'}
    parts = pieces(tracks, keep, motion)
    features = piece_features(parts, tracks, read_images(dict(clip_frames('tracking', clip_dir)[1])),
                              teams_config['feature'], step)
    teams = mark_outliers(features, teams_config['outliers']['limit'], teams_config['outliers']['rounds'])[0] \
        if len(features) >= 4 else {}
    table = pair_table(parts, features, teams, by_frame(camera), fps, max(g['max_gap_s'] for g in grid),
                       max(g['height_ratio'] for g in grid))
    matches = frame_matches(tracks, parts, truth, threshold)
    main = main_identity(matches)
    ids = tracks[:, 1].astype(int)
    frames = {t: tracks[ids == t, 0].astype(int).tolist() for t in parts}
    counts = dict(labels=labels, players=players, players_seen={r[0] for rows in truth.values() for r in rows},
                  our_boxes=int(np.isin(ids, list(parts)).sum()), annotated_boxes=sum(len(r) for r in truth.values()))
    length = round(fps)
    rows, lengths = [], {}
    for i, settings in enumerate([None, *grid]):
        links = assign(select(table, settings, fps)) if settings else []
        row, sizes = measures(chains(links, parts), links, parts, frames, matches, main, counts, length)
        rows.append(dict(clip=clip, setting=i, **row))
        lengths[i] = sizes
    return dict(clip=clip, rows=rows, lengths=lengths, candidates=len(table), featured=len(features),
                teamed=len(teams), pieces=len(parts))


def pooled(rows, lengths, fps):
    """Sums over clips with the shares, IDF1 and track length percentiles in seconds."""
    total = Counter()
    for r in rows:
        total.update({k: v for k, v in r.items() if k not in ('clip', 'setting')})
    judged = total['right'] + total['wrong']
    sizes = np.array(lengths, float) / fps
    return dict(clips=len(rows), **total, tracks_per_clip=share(total['tracks'], len(rows)),
                annotated_per_clip=share(total['annotated'], len(rows)),
                wrong_share=share(total['wrong'], judged),
                idf1=share(2 * total['idtp'], total['our_boxes'] + total['annotated_boxes']),
                pieces_per_player=share(total['pieces'], total['players_found']),
                purity=share(total['pure_boxes'], total['pure_total']),
                lived_1s_share=share(total['lived_1s'], total['matched']),
                window_1s_share=share(total['window_1s'], total['matched']),
                length_median_s=float(np.median(sizes)) if len(sizes) else None,
                length_p10_s=float(np.percentile(sizes, 10)) if len(sizes) else None)


def pick(rows, limit):
    """Setting with the most right joins and wrong joins under `limit` of the judged ones; fewer wrong on a tie."""
    allowed = [r for r in rows if r['setting'] and r['wrong_share'] is not None and r['wrong_share'] < limit]
    return max(allowed, key=lambda r: (r['right'], -r['wrong']), default=None)


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/stitch.yaml')
    parser.add_argument('--dataset', choices=DATASETS, help='default the dataset of the config')
    parser.add_argument('--sweep', action='store_true', help='the grid of the config instead of the stitch block')
    parser.add_argument('--limit', type=int, help='first clips only, a smoke test')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error('--workers and --limit must be at least 1')
    start = time.perf_counter()
    config = read_yaml(args.config)
    dataset = args.dataset or config['dataset']
    if args.sweep and dataset != config['dataset']:
        parser.error(f'the sweep runs on the tuning dataset {config["dataset"]} only')
    teams_config = read_yaml(ROOT / config['teams_config'])
    base = config['stitch']
    grid = [dict(base, max_gap_s=g, position_limit=p) for g, p in product(config['sweep']['max_gap_s'],
                                                                          config['sweep']['position_limit'])] \
        if args.sweep else [base]
    tracking, flow = ((ROOT / config[k]).resolve() for k in ('tracking_run', 'flow_run'))
    run = json.loads((tracking / 'manifest.json').read_text(encoding='utf-8'))
    names = run['settings']['model_names']
    keep = [int(k) for k, v in names.items() if v in config['classes']]
    clips = sorted(c['clip'] for c in run['clips'] if c['dataset'] == dataset)
    clips = clips[:args.limit] if args.limit else clips
    jobs = []
    for clip in clips:
        run, _, record, flow_record = check_runs(tracking, flow, clip)
        _, path, fps = clip_source(run, record, teams_config)
        jobs.append((clip, path, tracking / record['file'], flow / flow_record['file'], fps, grid, teams_config, keep,
                     config['iou'], base['feature_step']))
    target = new_run_dir(args.output or ROOT / config['output'])
    manifest = dict(dataset=dataset, sweep=args.sweep, grid=grid, complete=False, config=shown(args.config),
                    config_sha256=sha256(args.config), code_sha256={p: sha256(ROOT / p) for p in CODE},
                    git=git_state(), environment=environment(), source=run['sources'][dataset],
                    inputs={shown(f): dict(manifest_sha256=sha256(f / 'manifest.json')) for f in (tracking, flow)},
                    arguments={k: str(v) for k, v in vars(args).items()}, clips_total=len(clips),
                    definitions=dict(
                        setting='0 = our tracks as stored, i = the i-th entry of grid',
                        matched='our boxes of player-class tracks matched to annotated player and goalkeeper boxes of '
                                'the frame at IoU iou or more, one to one, highest IoU first (tracking.match_boxes)',
                        joins='right: both pieces have the same annotated player with most matched boxes; wrong: '
                              'another; not_judged: a piece without matched boxes',
                        switches='changes of our stitched track along the matched boxes of each annotated track',
                        idf1='2 IDTP / (our boxes + annotated boxes), IDTP from the best one-to-one pairing of '
                             'stitched tracks and annotated tracks over the matched boxes',
                        pieces='stitched tracks per annotated outfield player found (tracking.track_quality)',
                        lived_1s='matched boxes whose stitched track started at least one second before',
                        window_1s='matched boxes whose stitched track is boxed in every frame of the second before',
                        length='boxes per stitched player-class track, in seconds at the clip frame rate'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_clip, jobs))
        fps = jobs[0][4]
        rows = [r for res in results for r in res['rows']]
        write_csv(target / 'clips.csv', tidy(rows), list(rows[0]))
        summary = []
        for i, settings in enumerate([None, *grid]):
            lengths = [n for res in results for n in res['lengths'][i]]
            summary.append(dict(setting=i, max_gap_s=settings and settings['max_gap_s'],
                                position_limit=settings and settings['position_limit'],
                                **pooled([r for r in rows if r['setting'] == i], lengths, fps)))
        write_csv(target / 'summary.csv', tidy(summary), list(summary[0]))
        best = pick(summary, config['max_wrong_share']) if args.sweep else None
        for r in summary:
            print(json.dumps(tidy(r)), flush=True)
        manifest.update(complete=True, picked=best and dict(setting=best['setting'], max_gap_s=best['max_gap_s'],
                                                            position_limit=best['position_limit']),
                        files={f: sha256(target / f) for f in ('clips.csv', 'summary.csv')},
                        clips=[{k: v for k, v in res.items() if k not in ('rows', 'lengths')} for res in results])
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(seconds=round(time.perf_counter() - start, 1), workers=args.workers,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        manifest_path.write_text(json.dumps(tidy(manifest), indent=2), encoding='utf-8')
    if args.sweep:
        print('Picked:', json.dumps(tidy(manifest['picked'])))
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
