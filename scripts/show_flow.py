"""By-eye checks of a flow run: sheets of the pairs flagged as cuts and of likely missed cuts, the sum of their hand
labels, and videos of the movement per track without the camera; CPU only, no model is loaded.
"""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import random
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_team_split_video import band, sample_clips
from scripts.run_flow import annotated_boxes, per_frame, tracks_jobs
from scripts.run_tracking import clip_frames, shown
from sports_analyzer.analytics import feet
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import CAMERA_COLUMNS, by_frame, camera_part, displacement, speed, usable, window_matrix
from sports_analyzer.tracking import read_frames, read_video

CODE = ('scripts/show_flow.py', 'sports_analyzer/flow.py')
LABELS = dict(cut='the two frames are from different shots',
              transition='the pair lies inside a fade, wipe or dissolve between two shots',
              none='the same shot goes on')
STATS = ('hist_corr', 'grey_diff', 'tracked', 'inlier_share')
CUT_COLUMNS = ['number', 'dataset', 'clip', 'frame', *STATS, 'sheet', 'label']
CANDIDATE_COLUMNS = ['number', 'dataset', 'clip', 'frame', 'why', *STATS, 'sheet', 'label']
# Shrunk frame size on the sheets, pairs per sheet and pairs side by side.
TILE = (320, 180)
PER_SHEET = 12
ACROSS = 2
IMAGE_FPS = 25
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, DARK, GREY, RED, ORANGE = (255, 255, 255), (30, 30, 30), (170, 170, 170), (60, 60, 255), (0, 165, 255)


def write_rows(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8', newline='\n')


def clip_jobs(run, manifest, names, clips):
    """Dataset, clip, form, frame path, tracks file (None for annotated boxes) and flow file per clip, sorted."""
    records = sorted((c for c in manifest['clips'] if c['dataset'] in names and (not clips or c['clip'] in clips)),
                     key=lambda c: (c['dataset'], c['clip']))
    if manifest['settings']['source'] == 'annotated':
        found = {(c['dataset'], c['clip']): ('gsr', str(ROOT / manifest['sources'][c['dataset']]['path'] / c['clip']),
                                             None) for c in records}
    else:
        tracking = ROOT / manifest['tracking_run']
        tracking_manifest = json.loads((tracking / 'manifest.json').read_text(encoding='utf-8'))
        jobs = tracks_jobs(tracking_manifest, names, SimpleNamespace(clips=clips, limit=None, run=tracking))
        found = {(d, c): (form, path, tracks) for d, c, form, path, tracks in jobs}
    out = []
    for c in records:
        form, path, tracks = found[c['dataset'], c['clip']]
        out.append(dict(dataset=c['dataset'], clip=c['clip'], form=form, path=path, tracks=tracks,
                        flow=str(run / c['file']), sha256=c['sha256']))
    return out


def load_camera(job):
    if sha256(job['flow']) != job['sha256']:
        raise ValueError(f'{job["dataset"]} {job["clip"]}: flow file differs from the run record')
    with np.load(job['flow']) as data:
        return data['camera']


def pair_rows(job, camera):
    """One dict per frame pair: dataset, clip, later frame, cut and the four pair statistics."""
    column = {k: CAMERA_COLUMNS.index(k) for k in ('frame', 'cut', *STATS)}
    return [dict(dataset=job['dataset'], clip=job['clip'], frame=int(r[column['frame']]), cut=int(r[column['cut']]),
                 hist_corr=round(float(r[column['hist_corr']]), 4), grey_diff=round(float(r[column['grey_diff']]), 2),
                 tracked=int(r[column['tracked']]), inlier_share=round(float(r[column['inlier_share']]), 4))
            for r in camera]


def order(pair):
    return pair['dataset'], pair['clip'], pair['frame']


def numbered(pairs, prefix):
    """Pairs numbered from 1 with the sheet each goes on."""
    return [dict(p, number=i, sheet=f'sheets/{prefix}_{(i - 1) // PER_SHEET + 1:03d}.jpg')
            for i, p in enumerate(pairs, 1)]


def flagged_sample(pairs, n, seed):
    """Flagged pairs, `n` of them drawn with the seed when there are more, in clip and frame order, numbered."""
    flagged = sorted((p for p in pairs if p['cut']), key=order)
    if len(flagged) > n:
        flagged = sorted(random.Random(seed).sample(flagged, n), key=order)
    return numbered(flagged, 'flagged')


def candidates(pairs, n):
    """Pairs not flagged with the `n` lowest hist_corr and the `n` highest grey_diff, in clip and frame order."""
    rest = sorted((p for p in pairs if not p['cut']), key=order)
    low = {order(p) for p in sorted(rest, key=lambda p: p['hist_corr'])[:n]}
    high = {order(p) for p in sorted(rest, key=lambda p: -p['grey_diff'])[:n]}
    chosen = []
    for p in rest:
        key = order(p)
        if key in low or key in high:
            chosen.append(dict(p, why='both' if key in low and key in high else 'hist_corr' if key in low
                               else 'grey_diff'))
    return numbered(chosen, 'candidates')


def fit(image, size=TILE):
    """Image shrunk to fit `size` (width, height), centred on black."""
    width, height = size
    factor = min(width / image.shape[1], height / image.shape[0])
    small = cv2.resize(image, (max(1, round(image.shape[1] * factor)), max(1, round(image.shape[0] * factor))),
                       interpolation=cv2.INTER_AREA)
    out = np.zeros((height, width, 3), np.uint8)
    top, left = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    out[top:top + small.shape[0], left:left + small.shape[1]] = small
    return out


def frame_source(job, wanted=None):
    """(frame, BGR image) of a clip in order as run_clip reads it; image clips only at the `wanted` frames."""
    if job['form'] == 'video':
        return read_video(job['path'])
    return read_frames([(f, p) for f, p in clip_frames(job['form'], job['path'])[1] if wanted is None or f in wanted])


def needed_frames(job, wanted):
    """{frame: shrunk image} of the wanted frames; the clip is read once in order."""
    images = {}
    for frame, image in frame_source(job, wanted):
        if frame in wanted:
            images[frame] = fit(image)
        if len(images) == len(wanted):
            break
    missing = sorted(set(wanted) - set(images))
    if missing:
        raise ValueError(f'{job["dataset"]} {job["clip"]}: frames {missing[:5]} not in the clip')
    return images


def tile(before, after, lines):
    """Frames c - 1 and c side by side over a dark caption band with white text."""
    pair = np.hstack([before, np.full((before.shape[0], 4, 3), 255, np.uint8), after])
    caption = np.full((14 + 22 * len(lines), pair.shape[1], 3), DARK, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(caption, text, (8, 24 + 22 * i), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    return np.vstack([pair, caption])


def caption(pair):
    first = f'{pair["number"]}  {pair["dataset"]} {pair["clip"]}  frames {pair["frame"] - 1} | {pair["frame"]}'
    if 'why' in pair:
        first += f'  ({pair["why"]})'
    return [first, f'hist_corr {pair["hist_corr"]:.3f}  grey_diff {pair["grey_diff"]:.1f}  tracked {pair["tracked"]}  '
                   f'inliers {pair["inlier_share"]:.2f}']


def sheet(tiles):
    """Tiles in rows of ACROSS with white gaps; the last row filled up with white."""
    blank = np.full_like(tiles[0], 255)
    gap = np.full((tiles[0].shape[0], 10, 3), 255, np.uint8)
    rows = []
    for i in range(0, len(tiles), ACROSS):
        part = tiles[i:i + ACROSS] + [blank] * (ACROSS - len(tiles[i:i + ACROSS]))
        rows.append(np.hstack([x for t in part for x in (t, gap)][:-1]))
    space = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    return np.vstack([x for r in rows for x in (r, space)][:-1])


def write_sheets(target, pairs, images):
    """One jpg per sheet name of the pairs; returns the written names."""
    names = list(dict.fromkeys(p['sheet'] for p in pairs))
    for name in names:
        tiles = [tile(images[p['dataset'], p['clip']][p['frame'] - 1], images[p['dataset'], p['clip']][p['frame']],
                      caption(p)) for p in pairs if p['sheet'] == name]
        path = target / name
        path.parent.mkdir(exist_ok=True)
        if not cv2.imwrite(str(path), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f'could not write {path}')
    return names


def show_cuts(target, jobs, sample, n, seed):
    """cuts.csv and candidates.csv with their sheets; returns the counts and the written files."""
    pairs = [p for job in jobs for p in pair_rows(job, load_camera(job))]
    flagged, near = flagged_sample(pairs, sample, seed), candidates(pairs, n)
    wanted = {}
    for p in flagged + near:
        wanted.setdefault((p['dataset'], p['clip']), set()).update((p['frame'] - 1, p['frame']))
    images = {(j['dataset'], j['clip']): needed_frames(j, wanted[j['dataset'], j['clip']])
              for j in jobs if (j['dataset'], j['clip']) in wanted}
    files = []
    for name, rows, columns in (('cuts.csv', flagged, CUT_COLUMNS), ('candidates.csv', near, CANDIDATE_COLUMNS)):
        write_rows(target / name, [dict(r, label='') for r in rows], columns)
        files += [name, *write_sheets(target, rows, images)]
    counts = dict(clips=len(jobs), pairs=len(pairs), flagged=sum(p['cut'] for p in pairs), sampled=len(flagged),
                  sample=sample, seed=seed, candidates=len(near), candidates_per_measure=n,
                  candidates_why=dict(Counter(p['why'] for p in near)))
    print('Cuts:', json.dumps(counts), flush=True)
    return counts, files


def read_labels(path):
    """Rows of a sheet csv filled in by hand; ValueError naming the rows without a label or with an unknown one."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {'number', 'dataset', 'clip', 'label'} <= set(rows[0]):
        raise ValueError(f'{shown(path)}: no rows, or no number, dataset, clip and label columns')
    bad = [r['number'] for r in rows if (r['label'] or '').strip().lower() not in LABELS]
    if bad:
        raise ValueError(f'{shown(path)}: rows {", ".join(bad)} have no label or one not in {list(LABELS)}')
    return [dict(r, label=r['label'].strip().lower()) for r in rows]


def label_summary(rows, candidate_rows=None):
    """Counts per label, real = cut + transition and its share; of the candidates the missed ones."""
    counts = Counter(r['label'] for r in rows)
    out = dict(labelled=len(rows), counts={k: counts[k] for k in LABELS}, real=counts['cut'] + counts['transition'])
    out.update(share_real=out['real'] / len(rows), share_hard_cuts=counts['cut'] / len(rows))
    if candidate_rows is not None:
        missed = Counter(r['label'] for r in candidate_rows)
        out['candidates'] = dict(labelled=len(candidate_rows), counts={k: missed[k] for k in LABELS},
                                 missed=missed['cut'] + missed['transition'], missed_hard_cuts=missed['cut'])
    return out


def clip_boxes(job):
    """{frame: {track: xyxy}} from where run_clip takes them: annotated boxes or the tracks of the tracking run."""
    if job['tracks'] is None:
        frames = annotated_boxes(job['path'])
    else:
        with np.load(job['tracks']) as data:
            frames = per_frame(data['tracks'], [1, 2, 3, 4, 5, 6])
    return {int(f): {int(r[0]): tuple(r[2:6].tolist()) for r in rows} for f, rows in frames.items()}


def clip_fps(job):
    if job['form'] != 'video':
        return IMAGE_FPS
    capture = cv2.VideoCapture(job['path'])
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not fps > 0:
        raise ValueError(f'{job["dataset"]} {job["clip"]}: no frame rate in {shown(job["path"])}')
    return fps


def shots(camera):
    """{frame: shot}: 0 at the first frame, one more after every cut pair."""
    frames, cut = camera[:, 0].astype(int), camera[:, CAMERA_COLUMNS.index('cut')].astype(int)
    return {int(frames[0]) - 1: 0, **dict(zip(frames.tolist(), np.cumsum(cut).tolist()))}


def estimates(rows, boxes, frame, settings, seconds):
    """{track: (vector, m/s)} without the camera over the window of pairs ending at `frame`, if it is usable."""
    start = frame - settings['window']
    if not usable(rows, start, frame):
        return {}
    matrix, out = window_matrix(rows, start, frame), {}
    for track, box in boxes.get(frame, {}).items():
        first = boxes.get(start, {}).get(track)
        if first is None:
            continue
        vector = displacement(feet(first)[0], feet(box)[0], matrix)[0]
        heights = [b[3] - b[1] for b in (boxes.get(f, {}).get(track) for f in range(start, frame + 1)) if b is not None]
        out[track] = vector, float(speed(vector, np.mean(heights), seconds, settings['player_height_m'],
                                         settings['vertical_gain'])[0])
    return out


def outlined(canvas, text, at, scale, thick):
    for colour, width in ((DARK, thick + 2), (WHITE, thick)):
        cv2.putText(canvas, text, at, FONT, scale, colour, width, cv2.LINE_AA)


def draw_movement(image, tracks, found, items):
    """Boxes, a white arrow with a dark outline from each feet point, a dot where there is none, a band on top."""
    canvas = image.copy()
    factor = max(image.shape[:2]) / 1280
    thick, font = max(1, round(2 * factor)), 0.55 * factor
    for track, box in tracks.items():
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GREY, 1)
        start = tuple(int(round(v)) for v in feet(box)[0])
        if track in found:
            vector, metres = found[track]
            tip = (int(round(start[0] + vector[0])), int(round(start[1] + vector[1])))
            head = min(0.4, 12 * factor / max(float(np.hypot(*vector)), 1.0))
            for colour, width in ((DARK, thick + 2), (WHITE, thick)):
                cv2.arrowedLine(canvas, start, tip, colour, width, cv2.LINE_AA, tipLength=head)
            text = f'{metres:.1f}'
            (w, h), _ = cv2.getTextSize(text, FONT, font, thick)
            # Beyond the tip, so the number does not cover the arrow head.
            outlined(canvas, text, (tip[0] + 6 if vector[0] >= 0 else tip[0] - 6 - w, tip[1] + h // 2), font, thick)
        else:
            cv2.circle(canvas, start, thick + 2, DARK, -1, cv2.LINE_AA)
            cv2.circle(canvas, start, thick, WHITE, -1, cv2.LINE_AA)
    width = canvas.shape[1]
    return np.vstack([band(width, items, max(0.55, width / 1900)), canvas])


def frame_items(frame, rows, shot, shape, seconds):
    """Band text: frame, shot, camera shift of the image centre over this pair, CUT or no estimate."""
    row = rows.get(frame)
    text = f'f{frame}  shot {shot}'
    if row is None:
        return [(f'{text}  first frame', WHITE)]
    centre = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
    dx, dy = camera_part(row[1:7].reshape(2, 3), centre)[0]
    items = [(f'{text}  camera {dx:+.1f} {dy:+.1f} px', WHITE)]
    if row[CAMERA_COLUMNS.index('cut')]:
        items.append(('CUT', RED))
    elif not row[CAMERA_COLUMNS.index('valid')]:
        items.append(('no estimate', ORANGE))
    return items + [(f'arrows: last {seconds:.1f} s without camera, m/s', GREY)]


def write_movie(path, job, settings):
    """Every frame of the clip with draw_movement, as mp4v video; returns frames and estimated track boxes."""
    camera = load_camera(job)
    boxes, fps = clip_boxes(job), clip_fps(job)
    rows, shot, seconds = by_frame(camera), shots(camera), settings['window'] / fps
    writer, count, drawn_arrows = None, 0, 0
    try:
        for frame, image in frame_source(job):
            found = estimates(rows, boxes, frame, settings, seconds)
            items = frame_items(frame, rows, shot.get(frame, 0), image.shape, seconds)
            drawn = draw_movement(image, boxes.get(frame, {}), found, items)
            if writer is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, drawn.shape[1::-1])
                if not writer.isOpened():
                    raise OSError(f'could not open {path} for writing')
            writer.write(drawn)
            count, drawn_arrows = count + 1, drawn_arrows + len(found)
    finally:
        if writer is not None:
            writer.release()
    if count != len(camera) + 1:
        raise ValueError(f'{job["dataset"]} {job["clip"]}: {count} frames read, the flow run has {len(camera) + 1}')
    return dict(dataset=job['dataset'], clip=job['clip'], frames=count, fps=round(fps, 3),
                track_boxes=sum(len(b) for b in boxes.values()), arrows=drawn_arrows)


def overlay_jobs(jobs, videos, seed):
    """All selected clips, or `videos` of them drawn with the seed per dataset."""
    if videos is None:
        return jobs
    chosen = set()
    for name in sorted({j['dataset'] for j in jobs}):
        chosen |= {(name, c) for c in sample_clips([j['clip'] for j in jobs if j['dataset'] == name], videos, seed)}
    return [j for j in jobs if (j['dataset'], j['clip']) in chosen]


def main():
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='complete run folder of scripts/run_flow.py')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/flow.yaml')
    parser.add_argument('--datasets', nargs='+', help='dataset names of the run; default all')
    parser.add_argument('--clips', nargs='+', help='clip names; default all')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/flow_show')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cuts', action='store_true', help='sheets of the flagged pairs and of likely missed cuts')
    parser.add_argument('--sample', type=int, default=200, help='flagged pairs drawn with the seed when there are more')
    parser.add_argument('--candidates', type=int, default=40, help='lowest hist_corr and highest grey_diff pairs each')
    parser.add_argument('--labels', type=Path, help='cuts.csv of --cuts with the label column filled in by hand')
    parser.add_argument('--candidate-labels', type=Path, help='candidates.csv of --cuts filled in by hand')
    parser.add_argument('--overlay', action='store_true', help='mp4 per clip with the movement per track')
    parser.add_argument('--videos', type=int, help='clips per dataset drawn with the seed for --overlay')
    args = parser.parse_args()
    if not (args.cuts or args.labels or args.overlay):
        parser.error('give at least one of --cuts, --labels and --overlay')
    if args.candidate_labels and not args.labels:
        parser.error('--candidate-labels goes with --labels')
    if args.overlay and not args.clips and args.videos is None:
        parser.error('--overlay needs --clips or --videos, so not every clip of the run is rendered')
    if args.sample < 1 or args.candidates < 0 or (args.videos is not None and args.videos < 1):
        parser.error('--sample and --videos must be at least 1, --candidates at least 0')
    args.run = args.run.resolve()
    missing = [shown(p) for p in (args.run / 'manifest.json', args.labels, args.candidate_labels)
               if p and not p.is_file()]
    if missing:
        parser.error(f'missing {missing}')
    start = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    settings = {k: config['evaluation'][k] for k in ('window', 'player_height_m', 'vertical_gain')}
    flow_run = json.loads((args.run / 'manifest.json').read_text(encoding='utf-8'))
    if not flow_run.get('complete'):
        raise ValueError(f'{shown(args.run)} is not complete')
    names = args.datasets or list(flow_run['sources'])
    unknown = [n for n in names if n not in flow_run['sources']]
    if unknown:
        parser.error(f'unknown datasets {unknown}; the run has {list(flow_run["sources"])}')
    jobs = clip_jobs(args.run, flow_run, names, args.clips)
    absent = sorted(set(args.clips or ()) - {j['clip'] for j in jobs})
    if absent:
        parser.error(f'clips {absent} are not in the run for {names}')
    labels = read_labels(args.labels) if args.labels else None
    candidate_labels = read_labels(args.candidate_labels) if args.candidate_labels else None
    known = {(c['dataset'], c['clip']) for c in flow_run['clips']}
    foreign = sorted({(r['dataset'], r['clip']) for r in (labels or []) + (candidate_labels or [])} - known)
    if foreign:
        raise ValueError(f'labelled clips {foreign[:5]} are not in {shown(args.run)}')
    target = new_run_dir(args.output)
    manifest = dict(complete=False, arguments={k: str(v) for k, v in vars(args).items()}, settings=settings,
                    flow_run=dict(run=shown(args.run), manifest_sha256=sha256(args.run / 'manifest.json'),
                                  source=flow_run['settings']['source'], tracking_run=flow_run.get('tracking_run')),
                    config=shown(args.config), config_sha256=sha256(args.config), git=git_state(),
                    code_sha256={p: sha256(ROOT / p) for p in CODE}, seed=args.seed,
                    clips=[dict(dataset=j['dataset'], clip=j['clip']) for j in jobs],
                    definitions=dict(
                        labels=LABELS, real='cut + transition', share_real='real / labelled rows',
                        share_hard_cuts='cut / labelled rows', missed='candidates labelled cut or transition',
                        frame='the later frame c of the pair; the sheet shows c - 1 left and c right',
                        candidates='pairs not flagged with the lowest hist_corr and with the highest grey_diff, '
                                   '--candidates each over the selected clips, without duplicates; why names the list',
                        arrow='from the feet point (bottom centre of the box) of frame c by feet(c) - M feet(c - '
                              'window), M the chained matrix of the window; only if every pair of the window is valid '
                              'and not a cut and the track has a box at both ends; else a dot',
                        speed='flow.speed of the arrow with the mean box height of the track over the boxed frames of '
                              'the window, window / fps seconds; fps of the video file, 25 for image clips',
                        camera='shift of the image centre by the matrix of the pair ending at the frame, px'),
                    started_utc=datetime.now(timezone.utc).isoformat())
    manifest_path, files = target / 'manifest.json', []
    write_json(manifest_path, manifest)
    try:
        if args.cuts:
            manifest['cuts'], written = show_cuts(target, jobs, args.sample, args.candidates, args.seed)
            files += written
        if labels is not None:
            result = label_summary(labels, candidate_labels)
            write_json(target / 'cut_check.json', result)
            files.append('cut_check.json')
            manifest['labels'] = dict(file=shown(args.labels), sha256=sha256(args.labels), summary=result)
            if args.candidate_labels:
                manifest['candidate_labels'] = dict(file=shown(args.candidate_labels),
                                                    sha256=sha256(args.candidate_labels))
            print('Labels:', json.dumps(result), flush=True)
        if args.overlay:
            manifest['videos'] = []
            for job in overlay_jobs(jobs, args.videos, args.seed):
                name = f'videos/{job["dataset"]}/{job["clip"]}.mp4'
                manifest['videos'].append(dict(write_movie(target / name, job, settings), file=name))
                files.append(name)
                print('Video:', name, flush=True)
        manifest['complete'] = True
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(files={n: sha256(target / n) for n in files if (target / n).is_file()},
                        seconds=round(time.perf_counter() - start, 1),
                        finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(manifest_path, manifest)
    print('Report:', shown(target), flush=True)


if __name__ == '__main__':
    main()
