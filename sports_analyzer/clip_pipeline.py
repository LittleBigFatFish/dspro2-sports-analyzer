"""One uploaded clip to the clip mode live on the CPU: detector and ByteTrack with the settings of the stored tracking
runs, team split, optical flow as scripts/run_flow.py over the tracks, rules and the rendered video of
scripts/render_clip.py; no run folder, the rendered video is returned as bytes."""
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
import math
import shutil
import tempfile
import time

import cv2
import numpy as np

from scripts.check_team_split_video import possession_result
from scripts.render_clip import ROOT, clip_items, display_setup, track_teams, write_clip
from scripts.run_flow import per_frame
from scripts.run_tracking import checked_weights, shown
from sports_analyzer import tracking
from sports_analyzer.clip import read_yaml, states
from sports_analyzer.flow import CAMERA_COLUMNS, clip_flow
from sports_analyzer.movement import BANDS

CONFIG = 'configs/clip.yaml'
LIMITS = ('max_seconds', 'default_seconds', 'max_mib', 'formats')
MIN_SECONDS = 2.0


class ClipError(ValueError):
    pass


@dataclass
class ClipPipeline:
    model: object
    new_tracker: object
    detector: dict
    classes: list
    ball: object
    names: dict
    tracker_config: str
    flow: dict
    setup: dict
    upload: dict
    device: str
    root: Path


def clip_config(root=ROOT):
    path = Path(root) / CONFIG
    if not path.is_file():
        raise ClipError(f'Missing config: {shown(path)}.')
    return read_yaml(path)


def clip_limits(root=ROOT):
    """Longest and default clip length in seconds, largest upload in MiB and the file formats; loads no model."""
    upload = clip_config(root)['upload']
    return {k: upload[k] for k in LIMITS}


def checked(path, manifest):
    """sha256 of the detector weights listed in the training manifest; ClipError when missing or different."""
    for file in (path, manifest):
        if not file.is_file():
            raise ClipError(f'Missing file: {shown(file)}. The clip mode needs the fine-tuned detector weights with '
                            'their training manifest (see the README).')
    try:
        return checked_weights(path, manifest)
    except (ValueError, KeyError) as exc:
        raise ClipError(f'{shown(path)} does not match its manifest {shown(manifest)}: wrong or changed weights '
                        'file.') from exc


def check_lap():
    if find_spec('lap') is None:
        raise ClipError('The tracker (ByteTrack) needs the package lap, which is missing in this environment. It is '
                        'pinned in requirements-video.txt; install it with: python -m pip install -r '
                        'requirements-video.txt')


def load_clip_pipeline(root=ROOT, device='cpu'):
    """Detector, tracker, flow, clip and suggestion settings, once; weights checked against their manifest."""
    root = Path(root)
    config = clip_config(root)
    track_config = read_yaml(root / config['tracking_config'])
    weights = root / track_config['weights']
    checked(weights, root / track_config['weights_manifest'])
    check_lap()
    tracker = tracking.tracker_settings(root / track_config['tracker'])
    detector = dict(track_config['detector'], device=device)
    tracking.check_confidence(detector['confidence'], tracker)
    flow = read_yaml(root / config['upload']['flow_config'])
    model = tracking.load_model(weights)
    names = {str(k): v for k, v in model.names.items()}
    classes = tracking.class_ids(names, track_config['track_classes'])
    ball = tracking.ball_id(names, track_config.get('ball_class'), track_config['track_classes'])
    return ClipPipeline(model, lambda: tracking.new_tracker(tracker), detector, classes, ball, names,
                        track_config['tracker'], flow, display_setup(root / CONFIG, root), config['upload'], device,
                        root)


def video_info(path):
    """Frames per second and frame count of a video file; ClipError when it cannot be read."""
    capture = cv2.VideoCapture(str(path))
    try:
        fps, count = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not capture.read()[0] or not fps or not math.isfinite(fps) or fps <= 0:
            raise ClipError('The video could not be read. Upload an mp4, mov or avi file that plays in a video '
                            'player.')
    finally:
        capture.release()
    return fps, count


def window(fps, start, seconds, limits):
    """First frame (from 1) and the number of frames of the part to analyse."""
    if start < 0 or seconds is not None and seconds <= 0:
        raise ClipError('Start must be at least 0 and the length above 0 seconds.')
    seconds = min(seconds or limits['max_seconds'], limits['max_seconds'])
    return round(start * fps) + 1, max(1, round(seconds * fps))


def cut(path, first, count):
    """(frame from 1, BGR image) of frames first .. first + count - 1 of the video, numbered again from 1."""
    for number, image in tracking.read_video(path):
        if number >= first + count:
            break
        if number >= first:
            yield number - first + 1, image


def reported(frames, total, low, high, text, progress):
    """Passes frames through and reports the share done between low and high every 10 frames."""
    for i, item in enumerate(frames):
        if progress and i % 10 == 0:
            progress(low + (high - low) * min(1.0, i / max(total, 1)), text)
        yield item


def tag_of(frame):
    return {p['id']: p['tag'] for p in frame['players']}


def second_items(items, fps):
    """Index of the first rendered item of every second of the clip."""
    out, second = [], -1
    for i, m in enumerate(items):
        now = int((m['frame']['frame'] - 1) // fps)
        if now > second:
            out.append(i)
            second = now
    return out


def moment_of(m, fps, settings):
    """One moment for the page: rows per player with kind, suggestion and movement state, closing down and notes."""
    frame, result = m['frame'], m['result']
    tags, kinds = tag_of(frame), {k: v['kind'] for k, v in result['players'].items()}
    found = states(frame, settings['limits'], settings['names'])
    rows = [dict(tag=p['tag'], team=p['team'] or '', role=p['role'], kind=kinds.get(p['id'], ''),
                 text=result['texts'].get(p['id'], ''), state=found[p['id']] or '') for p in frame['players']]
    closing = [dict(by=tags[c['presser']], on=tags[c['target']], seconds=round(c['time_to_reach'], 2))
               for c in m['closing']]
    return dict(time=round((frame['frame'] - 1) / fps, 2), frame=frame['frame'], people=len(frame['players']),
                moving=sum(s not in (None, settings['names'][0]) for s in found.values()),
                holder=tags.get(result['holder']), rows=rows, closing=closing,
                notes=list(dict.fromkeys(frame['notes'] + result['notes'])))


def closing_events(items, fps, gap):
    """Closing-down pairs merged over rendered frames: one event while the pair comes back within `gap` items."""
    step = items[1]['frame']['frame'] - items[0]['frame']['frame'] if len(items) > 1 else 1
    open_, done = {}, []
    for i, m in enumerate(items):
        tags = tag_of(m['frame'])
        for c in m['closing']:
            key = tags[c['presser']], tags[c['target']]
            event = open_.get(key)
            if event is None or i - event['last'] > gap:
                if event is not None:
                    done.append(event)
                event = open_[key] = dict(by=key[0], on=key[1], start=m['frame']['frame'], reach=c['time_to_reach'])
            event['last'], event['end'] = i, m['frame']['frame']
    return sorted((dict(time=round((e['start'] - 1) / fps, 2), by=e['by'], on=e['on'],
                        seconds_to_reach=round(e['reach'], 2),
                        held_seconds=round((e['end'] - e['start'] + step) / fps, 2))
                   for e in [*done, *open_.values()]), key=lambda e: (e['time'], e['by'], e['on']))


def player_summary(items, events, fps, settings):
    """One row per stable tag: team, role, seconds seen, share of each movement state, top state, closing down."""
    step = items[1]['frame']['frame'] - items[0]['frame']['frame'] if len(items) > 1 else 1
    seen, counts, info = {}, {}, {}
    for m in items:
        found = states(m['frame'], settings['limits'], settings['names'])
        for p in m['frame']['players']:
            tag = p['tag']
            seen[tag] = seen.get(tag, 0) + 1
            info.setdefault(tag, (p['team'] or '', p['role']))
            if found[p['id']] is not None:
                counts.setdefault(tag, dict.fromkeys(settings['names'], 0))[found[p['id']]] += 1
    rows = []
    for tag in sorted(seen, key=lambda t: int(t[1:])):
        count = counts.get(tag, {})
        total = sum(count.values())
        shares = {BANDS[i]: round(count.get(name, 0) / total, 3) if total else 0.0
                  for i, name in enumerate(settings['names'])}
        top = max(shares, key=shares.get) if total else None
        rows.append(dict(tag=tag, team=info[tag][0], role=info[tag][1], seconds_seen=round(seen[tag] * step / fps, 2),
                         **shares, top_state=top, closes_down=sum(e['by'] == tag for e in events),
                         closed_down=sum(e['on'] == tag for e in events)))
    return rows


def clip_warnings(items):
    """Count displayed frames with limited spatial or team information."""
    notes = []
    for label, count in (
        ('Fewer than two teams on the map', sum(not m.get('both_teams', True) for m in items)),
        ('No perspective fit', sum((m['frame'].get('ground_mode') or '').startswith('few_') for m in items)),
        ('Players without a team', sum(any(p['role'] != 'referee' and p['team'] is None
                                           for p in m['frame']['players']) for m in items)),
    ):
        if count:
            notes.append(f'{label} in {count} of {len(items)} rendered frames')
    return notes


def clip_notes(items, cuts, plain):
    """Camera cuts, frames without a ground map and the share of player-frames without movement."""
    people = [p for m in items for p in m['frame']['players']]
    missing = sum(p['velocity'] is None for p in people)
    notes = []
    if cuts:
        notes.append(f'{cuts} camera cut(s): the map and the held drawings start again after each')
    if plain:
        notes.append(f'{plain} of {len(items)} rendered frames without a ground map or at a cut: shown as the plain '
                     'frame with boxes')
    if people:
        notes.append(f'{missing / len(people):.0%} of the player-frames have no movement (track younger than the '
                     'window, outside the map or at a cut)')
    return notes


def used_settings(p, fps, every):
    video = p.setup['video']
    return dict(imgsz=p.detector['imgsz'], confidence=p.detector['confidence'],
                ball_confidence=p.setup['settings']['ball_confidence'], nms=p.detector.get('nms'),
                tracker=f'ByteTrack ({p.tracker_config})', device=str(p.device), fps=fps, render_every=every,
                display={k: video[k] for k in ('link_on_s', 'link_off_s', 'holder_change_s', 'smooth_s',
                                               'panel_refresh_s', 'map_share', 'map_margin_m', 'centre_s')},
                display_note='hold times, smoothing, panel refresh and map anchoring are display settings chosen by '
                             'eye, not tuned on anything')


def clip_possession(stored, roles, teams, count, fps, cuts, root):
    """Use the full-rate tracks and the same team labels as the rendered clip."""
    if cuts:
        return None
    image = read_yaml(root / 'configs/analytics.yaml')['image']
    gates = read_yaml(root / 'configs/teams_video.yaml')['possession']
    settings = dict(radius=image['radius'], hold=image['hold'], **gates)
    split = {track for track, role in roles.items() if role in ('player', 'goalkeeper')}
    groups = {'left': 0, 'right': 1}
    labels = {track: groups.get(team) for track, team in teams.items()}
    report = possession_result(count, stored['tracks'], split, labels, stored['balls'],
                               stored['shape'], fps, dict(settings=settings))
    return dict(report, source_fps=fps, settings=settings, team_labels=dict(team_1='left', team_2='right'),
                timebase='one-based source frames relative to the selected segment')


def analyse_clip(pipeline, video_path, start=0.0, seconds=None, progress=None):
    """The clip mode on one video file: rendered mp4 bytes, moments per second, players, closing-down events, notes,
    seconds per step and the settings used. The caller deletes the upload; a temporary folder is removed here."""
    p, began = pipeline, time.perf_counter()
    note = progress or (lambda fraction, text: None)
    fps, total = video_info(video_path)
    first, count = window(fps, start, seconds, clip_limits(p.root))
    if total and first > total:
        raise ClipError(f'The start at {start} s is after the end of the video ({total / fps:.1f} s).')
    frames = lambda: cut(video_path, first, count)
    expected = min(count, total - first + 1) if total else count
    seen = []
    note(0.0, 'Detecting and tracking players')
    tracks, detections, balls = tracking.track_clip(
        p.model, reported(counted(frames(), seen), expected, 0.0, 0.55, 'Detecting and tracking players', progress),
        p.detector, p.classes, p.new_tracker(), p.ball)
    if len(seen) < MIN_SECONDS * fps:
        raise ClipError(f'The clip is shorter than {MIN_SECONDS:g} seconds ({len(seen) / fps:.1f} s from the start).')
    if len({s for _, s in seen}) != 1:
        raise ClipError('The frames of the video change size; the clip mode needs one frame size.')
    players = [int(i) for i, n in p.names.items() if p.setup['settings']['roles'].get(n) in ('player', 'goalkeeper')]
    if not np.isin(tracks[:, 2], players).any():
        raise ClipError('No players were found in this clip.')
    stored = dict(tracks=tracks, shape=np.array(seen[0][1]), balls=balls)
    tracked = time.perf_counter()
    note(0.55, 'Sorting players into teams')
    roles, teams = track_teams(stored, p.names, lambda wanted: {f: im for f, im in frames() if f in wanted}, p.setup)
    teamed = time.perf_counter()
    note(0.6, 'Measuring camera movement')
    dense = p.flow['dense'] if p.flow['dense']['enabled'] else None
    camera, motion, _ = clip_flow(reported(frames(), len(seen), 0.6, 0.75, 'Measuring camera movement', progress),
                                  per_frame(detections, [2, 3, 4, 5]), per_frame(tracks, [1, 2, 3, 4, 5, 6]),
                                  p.flow['camera'], dense)
    flowed = time.perf_counter()
    note(0.75, 'Rules and drawing')
    every = int(p.upload['render_every'])
    numbers = list(range(1, len(seen) + 1, every))
    made = clip_items(stored, camera, motion, numbers, fps, every, roles, teams, p.setup)
    credit = f'Uploaded clip; {p.setup["config"]["drawing"]["credit"]}'
    folder = Path(tempfile.mkdtemp(prefix='clip_upload_'))
    try:
        out = folder / 'clip.mp4'
        code, plain = write_clip(reported(frames(), len(seen), 0.8, 1.0, 'Rules and drawing', progress), numbers,
                                 made, p.setup, out, fps, every, 'uploaded clip', credit)
        video = out.read_bytes()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    cuts = int(camera[:, CAMERA_COLUMNS.index('cut')].sum()) if len(camera) else 0
    possession = clip_possession(stored, roles, teams, len(seen), fps, cuts, p.root)
    done = time.perf_counter()
    note(1.0, 'Done')
    items, settings = made['items'], p.setup['settings']
    gap = max(1, round(p.setup['video']['link_off_s'] * fps / every))
    events = closing_events(items, fps, gap)
    seconds_used = dict(track=tracked - began, teams=teamed - tracked, flow=flowed - teamed,
                        rules_and_render=done - flowed, total=done - began)
    return dict(video=video, codec=code, possession=possession, fps=fps / every, frames=len(numbers),
                seconds_rendered=round(len(numbers) * every / fps, 2), shots=len(set(made['shots'])),
                moments=[moment_of(items[i], fps, settings) for i in second_items(items, fps)],
                players=player_summary(items, events, fps, settings), events=events,
                warnings=clip_warnings(items), notes=clip_notes(items, cuts, plain),
                seconds={k: round(v, 2) for k, v in seconds_used.items()},
                settings=used_settings(p, fps, every))


def counted(frames, seen):
    """Passes (frame, image) pairs through and keeps (frame, (height, width)) of each in `seen`."""
    for frame, image in frames:
        seen.append((frame, image.shape[:2]))
        yield frame, image
