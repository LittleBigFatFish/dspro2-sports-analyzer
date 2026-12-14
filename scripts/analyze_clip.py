"""Moments of one clip to the shared frame and one suggestion per player, from a stored tracking run and a stored flow
run over its tracks; CPU only, no model is loaded.

Per moment: the frame as JSON, the suggestion table (with movement state and who closes down whom), the marked picture
and the top-down map with a velocity arrow per moving player and a faint dot at its position one second ahead.
"""
from argparse import ArgumentParser
from configparser import ConfigParser
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from scripts.build_gsr_view import write_csv
from scripts.run_flow import environment
from scripts.run_tracking import clip_frames, shown
from sports_analyzer import gsr
from sports_analyzer.clip import (clip_frame, clip_map, clip_picture, clip_slide, clip_teams, drawing_frame,
                                  feature_frames, holder_kinds, load_settings, read_yaml, states, track_roles,
                                  window_length)
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.movement import closing_down
from sports_analyzer.picture import draw_table, table_rows
from sports_analyzer.suggestions import load_settings as suggestion_settings, suggest
from sports_analyzer.tracking import read_frames, read_video

CODE = ('scripts/analyze_clip.py', 'sports_analyzer/clip.py', 'sports_analyzer/ground.py',
        'sports_analyzer/movement.py', 'sports_analyzer/suggestions.py', 'sports_analyzer/picture.py',
        'sports_analyzer/flow.py', 'sports_analyzer/teams.py', 'sports_analyzer/space.py')


def find_clip(manifest, clip, what, folder):
    found = [c for c in manifest['clips'] if c['clip'] == clip]
    if not found:
        raise SystemExit(f'{shown(folder)} ({what}) has no clip {clip}')
    return found[0]


def check_runs(tracking, flow, clip):
    """Tracking and flow manifests and the clip records; stops with what is missing and the command that makes it."""
    manifests = []
    for folder, what in ((tracking, 'tracking run'), (flow, 'flow run')):
        path = folder / 'manifest.json'
        if not path.is_file():
            raise SystemExit(f'no manifest.json in {shown(folder)} ({what})')
        manifests.append(json.loads(path.read_text(encoding='utf-8')))
    run, flows = manifests
    record = find_clip(run, clip, 'tracking run', tracking)
    used = flows.get('tracking_run')
    if flows['settings'].get('source') != 'tracks' or used is None or (ROOT / used).resolve() != tracking.resolve():
        raise SystemExit(f'{shown(flow)} is not a flow run over the tracks of {shown(tracking)} (it used '
                         f'{used or "annotated boxes"}); make one with: python scripts/run_flow.py --source tracks '
                         f'--run {shown(tracking)} --datasets {record["dataset"]} --clips {clip}')
    if not any(c['clip'] == clip for c in flows['clips']):
        raise SystemExit(f'{shown(flow)} has no flow for {clip}; make it with: python scripts/run_flow.py --source '
                         f'tracks --run {shown(tracking)} --datasets {record["dataset"]} --clips {clip}')
    return run, flows, record, find_clip(flows, clip, 'flow run', flow)


def clip_source(run, record, teams_config):
    """(form, path, frames per second) of the clip's images: a video file or a SoccerNet image folder."""
    if 'video' in record:
        capture = cv2.VideoCapture(str(ROOT / record['video']))
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        return 'video', ROOT / record['video'], fps
    form = teams_config['datasets'][record['dataset']]['format']
    path = ROOT / run['sources'][record['dataset']]['path'] / record['clip']
    seq = ConfigParser(interpolation=None)
    if seq.read(path / 'seqinfo.ini', encoding='utf-8') and seq.has_option('Sequence', 'frameRate'):
        return form, path, float(seq['Sequence']['frameRate'])
    return form, path, float(json.loads((path / gsr.LABELS).read_text(encoding='utf-8'))['info']['frame_rate'])


def images_of(form, path, wanted):
    """{frame: BGR image} of the wanted frames, read in order."""
    frames = read_video(path) if form == 'video' else read_frames((f, p) for f, p in clip_frames(form, path)[1]
                                                                  if f in wanted)
    return {f: image for f, image in frames if f in wanted}


def moments(args, first, last, length, fps):
    """Frames to analyse: the one asked for, or every S seconds from the first frame with a full second before."""
    if args.frame is not None:
        if not first + length <= args.frame <= last:
            raise SystemExit(f'--frame must be in {first + length}..{last}: the second before must be in the clip')
        return [args.frame]
    return list(range(first + length, last + 1, max(1, round(args.every * fps))))


def save_image(path, image, quality):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == '.jpg' else []):
        raise OSError(f'could not write {path}')


def slide_title(clip, frame, fps, holder):
    """<clip>, second <t>: N people, ball holder Pk (or no ball holder), with movement (or why not)."""
    who = f'ball holder {holder}' if holder else 'no ball holder'
    moving = sum(p['velocity'] is not None for p in frame['players'])
    motion = f'movement for {moving}' if moving else 'no movement'
    return f'{clip}, second {frame["frame"] / fps:.1f}: {len(frame["players"])} people, {who}, {motion}'


def write_moment(folder, frame, result, image, style, extra, settings, clip, fps, credit):
    """frame.json, table.csv, table.png, picture.jpg, map.png and slide.png of one moment."""
    folder.mkdir(parents=True)
    closing = closing_down(frame, settings['horizon'], settings['radius'])
    links = result['links'] + [(c['presser'], c['target'], 'closes') for c in closing]
    shown_frame, texts, drawn = drawing_frame(frame, result['texts'], links)
    number = {p['id']: int(p['tag'][1:]) for p in frame['players']}
    holder, kinds = holder_kinds(result, number)
    style = dict(style, arrows=[*style['arrows'], 'closes'], links=dict(style['links'], closes=extra['closes']),
                 link_names=dict(style.get('link_names') or {}, closes=extra['names']['closes']))
    record = dict(frame=frame, texts=result['texts'], kinds={k: v['kind'] for k, v in result['players'].items()},
                  links=links, holder=result['holder'], notes=result['notes'], closing_down=closing,
                  states=states(frame, settings['limits'], settings['names']))
    (folder / 'frame.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    rows = [dict(row, track=p['id'], state=record['states'][p['id']] or '', kind=kinds[number[p['id']]])
            for row, p in zip(table_rows(shown_frame, texts), frame['players'])]
    write_csv(folder / 'table.csv', rows, ['tag', 'track', 'team', 'role', 'state', 'kind', 'text'])
    save_image(folder / 'table.png', draw_table(shown_frame, texts, style, ROOT, kinds, holder), style['jpeg_quality'])
    save_image(folder / 'picture.jpg', clip_picture(image, frame, shown_frame, drawn, style, extra, settings['limits'],
                                                    ROOT, holder), style['jpeg_quality'])
    save_image(folder / 'map.png', clip_map(frame, shown_frame, drawn, style, extra, settings, ROOT, holder),
               style['jpeg_quality'])
    title = slide_title(clip, frame, fps, holder and f'P{holder}')
    save_image(folder / 'slide.png', clip_slide(image, frame, shown_frame, texts, drawn, style, extra, settings, kinds,
                                                holder, title, credit, ROOT), style['jpeg_quality'])
    moving = sum(s not in (None, settings['names'][0]) for s in record['states'].values())
    return dict(frame=frame['frame'], folder=shown(folder), people=len(frame['players']),
                with_velocity=sum(p['velocity'] is not None for p in frame['players']), moving=moving,
                closing_down=len(closing), holder=result['holder'] if result['holder'] is not None else '',
                holder_tag=f'P{holder}' if holder else '',
                notes='; '.join(dict.fromkeys(frame['notes'] + result['notes'])))


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/clip.yaml')
    parser.add_argument('--tracking', type=Path, required=True, help='run folder of scripts/run_tracking.py')
    parser.add_argument('--flow', type=Path, required=True, help='run folder of scripts/run_flow.py --source tracks')
    parser.add_argument('--clip', required=True)
    when = parser.add_mutually_exclusive_group(required=True)
    when.add_argument('--frame', type=int, help='one frame number')
    when.add_argument('--every', type=float, help='a moment every S seconds')
    parser.add_argument('--output', type=Path, help='run folder root; default output from the config')
    args = parser.parse_args()
    if args.every is not None and args.every <= 0:
        parser.error('--every must be above 0')
    start = time.perf_counter()
    config = read_yaml(args.config)
    tracking, flow = args.tracking.resolve(), args.flow.resolve()
    run, flows, record, flow_record = check_runs(tracking, flow, args.clip)
    settings = load_settings(config, ROOT)
    tracking_config = read_yaml(ROOT / config['tracking_config'])
    teams_config = read_yaml(ROOT / config['teams_config'])
    style, extra = read_yaml(ROOT / config['picture_config'])['drawing'], config['drawing']
    form, path, fps = clip_source(run, record, teams_config)
    with np.load(tracking / record['file']) as data:
        # Older tracking runs stored no ball boxes.
        stored = dict(tracks=data['tracks'], shape=data['shape'],
                      balls=data['balls'] if 'balls' in data.files else np.empty((0, 6), np.float32))
    with np.load(flow / flow_record['file']) as data:
        camera, motion = data['camera'], data['motion']
    length, seconds = window_length(settings['window_s'], fps)
    numbers = moments(args, int(record['first_frame']), int(record['last_frame']), length, fps)
    names = run['settings']['model_names']
    roles = track_roles(stored['tracks'], names, settings['roles'])
    split_ids = [int(k) for k, v in names.items() if v in tracking_config['scoring']['split_classes']]
    split = {t for t in roles if int(np.bincount(stored['tracks'][stored['tracks'][:, 1] == t, 2].astype(int)).argmax())
             in split_ids}
    step = tracking_config['scoring']['feature_step']
    images = images_of(form, path, feature_frames(stored['tracks'], step) | set(numbers))
    teams = clip_teams(stored['tracks'], split, images, step, teams_config)
    words = suggestion_settings(ROOT, config['suggestions_config'])
    source = run['sources'][record['dataset']]
    credit = f'{source.get("name") or source.get("title")}; {extra["credit"]}'
    target = new_run_dir(args.output or ROOT / config['output'])
    rows = []
    for number in numbers:
        frame = clip_frame(stored, camera, motion, number, teams, roles, settings, fps)
        result = suggest(frame, words)
        rows.append(write_moment(target / args.clip / f'{number:06d}', frame, result, images[number], style, extra,
                                 settings, args.clip, fps, credit))
        print(f'{args.clip} frame {number}: {rows[-1]["people"]} people, {rows[-1]["with_velocity"]} with velocity, '
              f'{rows[-1]["closing_down"]} closing down; {rows[-1]["notes"] or "complete"}', flush=True)
    write_csv(target / 'moments.csv', rows, list(rows[0]))
    manifest = dict(
        kind='clip mode from stored runs; no model is loaded, nothing is tuned',
        clip=args.clip, dataset=record['dataset'], source=dict(form=form, path=shown(path), fps=fps),
        tracking_run=dict(folder=shown(tracking), manifest_sha256=sha256(tracking / 'manifest.json'),
                          file=record['file'], sha256=sha256(tracking / record['file'])),
        flow_run=dict(folder=shown(flow), manifest_sha256=sha256(flow / 'manifest.json'), file=flow_record['file'],
                      sha256=sha256(flow / flow_record['file'])),
        settings=dict(frame=settings, window_frames=length, window_seconds=seconds, feature_step=step,
                      split_classes=tracking_config['scoring']['split_classes'], drawing=extra),
        teams=dict(tracks=len(teams), left=sum(v == 'left' for v in teams.values()),
                   right=sum(v == 'right' for v in teams.values())),
        config=shown(args.config), config_sha256=sha256(args.config),
        configs={config[k]: sha256(ROOT / config[k]) for k in ('tracking_config', 'teams_config', 'ground_config',
                                                               'scoring_config', 'movement_config',
                                                               'suggestions_config', 'picture_config')},
        space_config=dict(file=style['space_config'], sha256=sha256(ROOT / style['space_config'])) if style.get('space')
        else None,
        code_sha256={p: sha256(ROOT / p) for p in CODE}, git=git_state(), environment=environment(),
        sources={record['dataset']: run['sources'][record['dataset']]},
        arguments={k: str(v) for k, v in vars(args).items()},
        definitions=dict(
            moment='one frame of the clip with a full window before it inside the clip',
            players='track boxes of the frame (classes of the roles setting); id = track id, tag P1.. from left to '
                    'right; drawings show the tag numbers',
            teams='shirt colour of the split-class tracks every feature_step frames (outliers and keeper rule of '
                  'the teams config); the group further left over the clip is left',
            velocity='feet displacement of the track from the window start to the frame minus the chained camera '
                     'movement of the flow run, through the ground map of the frame, over the window; none when a '
                     'pair of the window is a cut or not valid, or the track is not boxed in every frame of it',
            ball='highest scoring ball box of the frame at the report confidence, bottom middle on the map',
            arrows='players above the first band limit: map arrow to the position one horizon ahead (faint dot), '
                   'picture arrow along the image movement of the window'),
        moments=rows, files={'moments.csv': sha256(target / 'moments.csv')},
        created_utc=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - start, 1))
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report:', shown(target))


if __name__ == '__main__':
    main()
