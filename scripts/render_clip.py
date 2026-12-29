"""One clip as a 1920x1080 video with the suggestions moving: the frame with boxes, links and movement arrows and a
short panel under it on the left, the local ground map on the right; CPU only, from a stored tracking run and a
stored flow run over its tracks, no model is loaded.

Suggestions are computed on every rendered frame; what is drawn is held (video block of configs/clip.yaml) so that it
does not flicker. Tags come from the track id, numbered in order of first appearance, and stay for the whole clip.
"""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from scripts.analyze_clip import check_runs, clip_source, images_of
from scripts.run_flow import environment
from scripts.run_tracking import clip_frames, shown
from sports_analyzer import situation as rules
from sports_analyzer.clip import (anchor_centres, clip_frame, clip_teams, edged_arrow, faint_dot, feature_frames, feet,
                                  hold, hold_one, load_settings, map_scale, median_spread, read_yaml, retag, rolling,
                                  stable_tags, track_roles, window_length)
from sports_analyzer.comparison import new_run_dir
from sports_analyzer.dataset_preparation import git_state, sha256
from sports_analyzer.flow import CAMERA_COLUMNS
from sports_analyzer.movement import band_name, closing_down
from sports_analyzer.picture import TEAMS, colour, connect, fit, ink, space_key, space_layer, space_of, wrap, write
from sports_analyzer.suggestions import load_settings as suggestion_settings, suggest
from sports_analyzer.tracking import read_frames, read_video

CODE = ('scripts/render_clip.py', 'scripts/analyze_clip.py', 'sports_analyzer/clip.py', 'sports_analyzer/ground.py',
        'sports_analyzer/movement.py', 'sports_analyzer/suggestions.py', 'sports_analyzer/situation.py',
        'sports_analyzer/picture.py', 'sports_analyzer/flow.py', 'sports_analyzer/teams.py', 'sports_analyzer/space.py')
KINDS = ('pass', 'press', 'mark', 'closes')


def frames_wanted(args, first, last, fps):
    start = first + round(args.start * fps) if args.start else first
    end = min(last, start + round(args.seconds * fps) - 1) if args.seconds else last
    if not first <= start <= end:
        raise SystemExit(f'nothing to render: frames {start}..{end} of {first}..{last}')
    return list(range(start, end + 1, args.every))


def shots_of(camera, numbers):
    """Shot number per frame: one more after every frame pair flagged as a cut; and the cut frames."""
    cut = CAMERA_COLUMNS.index('cut')
    cuts = sorted(int(r[0]) for r in camera if r[cut])
    return [sum(c <= n for c in cuts) for n in numbers], set(cuts)


def moments(stored, camera, motion, numbers, teams, roles, tags, settings, words, fps):
    """Per rendered frame: the frame with clip tags, the suggestion result, the situations and the closing-down list."""
    out = []
    for n in numbers:
        frame = retag(clip_frame(stored, camera, motion, n, teams, roles, settings, fps), tags)
        out.append(dict(frame=frame, result=suggest(frame, words, require_opponents=True),
                        sits=rules.player_situations(frame, words['situation']),
                        closing=closing_down(frame, settings['horizon'], settings['radius'])))
    return out


def anchors(items, shots, video, room, fps, every):
    """Fixed scale of the clip and the smoothed map centre per frame."""
    found = [median_spread([p['position'] for p in m['frame']['players'] if p['position'] is not None
                            and p['role'] != 'referee']) for m in items]
    scale = map_scale([f[1] for f in found if f], room, video['map_share'], video['map_margin_m'])
    half = max(0, round(video['centre_s'] * fps / every / 2))
    return scale, anchor_centres([f[0] if f else None for f in found], shots, half)


def steady(items, shots, video, settings, fps, every):
    """Held holder and links, smoothed movement and panel counts per frame; holds start again at every camera cut."""
    per = lambda seconds: max(1, round(seconds * fps / every))
    on, off, change, smooth, refresh = (per(video[k]) for k in ('link_on_s', 'link_off_s', 'holder_change_s',
                                                                 'smooth_s', 'panel_refresh_s'))
    links, owner, speeds, moves, texts, counts, shot = {}, {}, {}, {}, {}, None, None
    for i, m in enumerate(items):
        if shots[i] != shot:
            links, owner, speeds, moves, texts, shot = {}, {}, {}, {}, {}, shots[i]
        frame, result = m['frame'], m['result']
        # Clear held links and advice as soon as the opposing team disappears.
        m['both_teams'] = len({s['team'] for s in m['sits'].values()}) >= 2
        if not m['both_teams']:
            links, owner, texts = {}, {}, {}
        present = {(a, b, k) for a, b, k in result['links'] if k in KINDS}
        present |= {(c['presser'], c['target'], 'closes') for c in m['closing']}
        m['holder'] = hold_one(owner, result['holder'], change)
        shown_links = hold(links, present, on, off)
        m['links'] = sorted((l for l in shown_links if belongs(l, m['holder'])), key=lambda l: KINDS.index(l[2]))
        if result['holder'] is not None:
            texts[result['holder']] = result['texts'][result['holder']]
        m['holder_text'] = texts.get(m['holder'])
        m['velocity'] = {p['id']: rolling(speeds, p['id'], p['velocity'], smooth) for p in frame['players']}
        m['moved'] = {p['id']: rolling(moves, p['id'], frame['moved'].get(p['id']), smooth) for p in frame['players']}
        m['moving'] = {k for k, v in m['velocity'].items()
                       if v is not None and math.hypot(*v) * 3.6 >= settings['limits'][0]}
        if (counts is None or i % refresh == 0 or shots[i] != shots[i - 1]
                or items[i - 1]['both_teams'] != m['both_teams']):
            counts = panel_counts(m, settings)
        m['counts'] = counts
    return items


def link_width(kind, line, style):
    """Line width of a link kind: dashed kinds are drawn at half width, so they get twice the line."""
    return 2 * line if kind in style.get('dashed', ()) else line


def belongs(link, holder):
    """A pass is drawn only from the shown holder, a press only onto it; marks and closing down always."""
    a, b, kind = link
    return kind not in ('pass', 'press') or (a if kind == 'pass' else b) == holder


def panel_counts(m, settings):
    """Players under pressure per team, free players (of the holder's team when there is a holder), states."""
    sits, people = m['sits'], {p['id']: p for p in m['frame']['players']}
    pressure = Counter(s['team'] for s in sits.values() if s['label'] == 'under_pressure')
    free = Counter(s['team'] for s in sits.values() if s['label'] == 'free')
    side = people[m['holder']]['team'] if m['holder'] in people else None
    states = Counter(band_name(math.hypot(*v), settings['limits'], settings['names']) for k, v in m['velocity'].items()
                     if v is not None and people[k]['role'] != 'referee')
    return dict(pressure=pressure, free=free, side=side, states=states)


def layout(video):
    """Rectangles (x, y, width, height) of the left column (picture, legend, panel) and of the map on the right, and
    the row of the credit line."""
    gap, width, height = video['margin'], video['width'], video['height']
    top, bottom = gap + int(1.5 * video['title_size']), height - gap - int(1.4 * video['legend_size'])
    left = int(width * video['left']) - gap
    x0 = 2 * gap + left
    return dict(picture=(gap, top, left, bottom - top), map=(x0, top, width - gap - x0, bottom - top), bottom=bottom)


def map_room(box, video):
    """Room for the players inside the map rectangle: (left, top, width, height); two rows less with the space line."""
    x, y, w, h = box
    size = video['map_text']
    extra = 2 * int(1.2 * size) if video.get('space') else 0
    return x + size, y + int(2.2 * size) + extra, w - 2 * size, h - int(4.6 * size) - extra


def draw_boxes(canvas, m, origin, shape, factor, style, video, plain):
    """Boxes, tags, ball, holder, links and movement arrows on the fitted picture; text items for write."""
    (ox, oy), colours, size = origin, style['colours'], video['tag_size']
    line, frame = 2, m['frame']
    canvas = canvas[oy:oy + shape[0], ox:ox + shape[1]]
    at = lambda x, y: (int(x * factor), int(y * factor))
    boxes = {p['id']: (at(*p['box'][:2]), at(*p['box'][2:])) for p in frame['players']}
    for p in frame['players']:
        cv2.rectangle(canvas, *boxes[p['id']], colour(p, colours), line, cv2.LINE_AA)
    if frame['ball_box']:
        (x1, y1), (x2, y2) = at(*frame['ball_box'][:2]), at(*frame['ball_box'][2:])
        cv2.circle(canvas, ((x1 + x2) // 2, (y1 + y2) // 2), max(x2 - x1, y2 - y1) // 2 + 6, tuple(colours['ball']),
                   line, cv2.LINE_AA)
    if not plain:
        if m['holder'] in boxes:
            (x1, y1), (x2, y2) = boxes[m['holder']]
            cv2.rectangle(canvas, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), tuple(colours['ball']), 3, cv2.LINE_AA)
        foot = {k: ((a[0] + b[0]) // 2, b[1]) for k, (a, b) in boxes.items()}
        for a, b, kind in m['links']:
            if a in foot and b in foot:
                connect(canvas, foot[a], foot[b], kind, style, link_width(kind, line + 2, style))
        for p in frame['players']:
            moved = m['moved'].get(p['id'])
            if p['id'] in m['moving'] and moved is not None:
                x, y = feet(p['box'])
                edged_arrow(canvas, at(x, y), at(x + moved[0], y + moved[1]), tuple(video['arrow']), line + 1)
    items = []
    for p in frame['players']:
        (x1, y1), _ = boxes[p['id']]
        text = f'{p["tag"]} ball' if p['id'] == m['holder'] and not plain else p['tag']
        place = (ox + x1, oy + max(0, y1 - int(1.35 * size)))
        items.append((text, place, size, ink(colour(p, colours)), colour(p, colours)))
    return items


def draw_map(canvas, m, box, scale, centre, style, video, settings, plain):
    """Players, ball, holder, links and movement on the fixed-scale map, over the space background with the space
    setting; text items for write."""
    x, y, w, h = box
    colours, size, text = style['colours'], video['map_text'], tuple(style['colours']['text'])
    items = [('local ground map: one scale for the clip, centred on the players', (x + size, y + size // 2),
              size, text, None)]
    frame = m['frame']
    if plain or scale is None or centre is None:
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), tuple(colours['header']), 1)
        why = 'camera cut' if frame['ground_map'] else 'ground map not usable'
        return items + [(f'no map in this frame: {why}', (x + size, y + h // 2), size, text, None)]
    rx, ry, rw, rh = map_room(box, video)
    to_px = lambda p: (int(rx + rw / 2 + (p[0] - centre[0]) * scale), int(ry + rh / 2 - (p[1] - centre[1]) * scale))
    if video.get('space'):
        found = space_of(frame, style, ROOT, True)
        if found:
            space_layer(canvas, found, to_px, (x + 1, ry - size // 2, x + w - 1, ry + rh + size // 2), style)
        items += space_key(canvas, found, (x + size, y + size // 2 + int(1.2 * size)), w - 2 * size, size, style,
                           ROOT / style['font'], 2)
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), tuple(colours['header']), 1)
    inside = lambda q: rx - size <= q[0] <= rx + rw + size and ry - size <= q[1] <= ry + rh + size
    points = {p['id']: to_px(p['position']) for p in frame['players'] if p['position'] is not None}
    points = {k: q for k, q in points.items() if inside(q)}
    for a, b, kind in m['links']:
        if a in points and b in points:
            connect(canvas, points[a], points[b], kind, style, link_width(kind, 3, style))
    people = {p['id']: p for p in frame['players']}
    for k in m['moving']:
        if k in points:
            v = m['velocity'][k]
            end = to_px((people[k]['position'][0] + v[0] * settings['horizon'],
                         people[k]['position'][1] + v[1] * settings['horizon']))
            faint_dot(canvas, end, 6, tuple(video['predicted']), video['predicted_share'])
            edged_arrow(canvas, points[k], end, tuple(video['arrow']), 2)
    radius = max(7, size // 2)
    for k, q in points.items():
        cv2.circle(canvas, q, radius, colour(people[k], colours), -1, cv2.LINE_AA)
        cv2.circle(canvas, q, radius, (0, 0, 0), 1, cv2.LINE_AA)
        if k == m['holder']:
            cv2.circle(canvas, q, radius + 4, tuple(colours['ball']), 2, cv2.LINE_AA)
        items.append((people[k]['tag'], (q[0] + radius + 2, q[1] - size), size, text, None))
    if frame['ball'] is not None and inside(to_px(frame['ball'])):
        cv2.circle(canvas, to_px(frame['ball']), max(4, radius // 2), tuple(colours['ball']), -1, cv2.LINE_AA)
    metres = next((b for b in (20, 10, 5, 2) if b * scale <= rw / 3), 1)
    x0, y0 = rx, y + h - size
    cv2.line(canvas, (x0, y0), (x0 + int(metres * scale), y0), text, 2)
    items.append((f'{metres} m', (x0 + int(metres * scale) + size // 2, y0 - int(0.7 * size)), size, text, None))
    items.append(('camera side', (x + w // 2 - 3 * size, y0 - int(0.7 * size)), size, text, None))
    away = len([p for p in frame['players'] if p['position'] is not None]) - len(points)
    if away:
        items.append((f'{away} outside the view', (x + w - 9 * size, y0 - int(0.7 * size)), size, text, None))
    return items


def panel_lines(m, video, plain):
    """Ball holder and its sentence, the presser, counts and movement states."""
    people = {p['id']: p for p in m['frame']['players']}
    if plain:
        return ['no suggestions in this frame: ' + ('camera cut' if m['frame']['ground_map'] else 'no ground map')]
    holder = people.get(m['holder'])
    if holder:
        first = f'Ball: {holder["tag"]} ({holder["team"]}): {m["holder_text"]}'
    else:
        first = 'Ball: not found' if m['frame']['ball'] is None else 'Ball: no player holds it'
    press = [(a, b) for a, b, k in m['links'] if k == 'press' and a in people and b in people]
    second = f'Press: {people[press[0][0]]["tag"]} on {people[press[0][1]]["tag"]}' if press else 'Press: none'
    c = m['counts']
    pressure = ', '.join(f'{t} {c["pressure"][t]}' for t in TEAMS)
    free = f'free attackers ({c["side"]}): {c["free"][c["side"]]}' if c['side'] in TEAMS else \
        'free: ' + ', '.join(f'{t} {c["free"][t]}' for t in TEAMS)
    states = ', '.join(f'{video["states"][s]} {c["states"][s]}' for s in video['states'] if c['states'][s])
    if not m.get('both_teams', True):
        return [first, 'Pressure and pass options unavailable. Fewer than two teams on the map.',
                f'Moving: {states or "no movement known"}']
    return [first, second, f'{free}; under pressure: {pressure}', f'Moving: {states or "no movement known"}']


def render(image, m, view, scale, centre, style, video, settings, clip, fps, credit, cut):
    """One 1920x1080 video frame."""
    colours, path = style['colours'], ROOT / style['font']
    canvas = np.full((video['height'], video['width'], 3), colours['background'], np.uint8)
    frame, plain = m['frame'], not m['frame']['ground_map'] or cut
    px, py, pw, ph = view['picture']
    picture = fit(image, pw, int(ph * video['picture_share']))
    canvas[py:py + picture.shape[0], px:px + picture.shape[1]] = picture
    items = draw_boxes(canvas, m, (px, py), picture.shape, picture.shape[1] / image.shape[1], style, video, plain)
    found, end = legend(canvas, frame, (px, py + picture.shape[0] + video['legend_size'] // 2), pw, style, video, path)
    items += found + draw_map(canvas, m, view['map'], scale, centre, style, video, settings, plain)
    x, y, w, h = px, end + video['margin'], pw, py + ph - end - video['margin']
    cv2.line(canvas, (x, y - video['margin'] // 2), (x + w, y - video['margin'] // 2), tuple(colours['header']), 1)
    size, step, row = video['panel_size'], int(1.3 * video['panel_size']), y
    for k, text in enumerate(panel_lines(m, video, plain)):
        for part in wrap(text, size, w - size, path)[:3 if k == 0 else 2]:
            if row + step <= y + h:
                items.append((part, (x + size // 2, row), size, tuple(colours['text']), None))
                row += step
        row += size // 3
    holder = {p['id']: p['tag'] for p in frame['players']}.get(m['holder'], 'none') if not plain else 'none'
    moving = sum(p['velocity'] is not None for p in frame['players'])
    title = f'{clip}   {frame["frame"] / fps:5.1f} s   {len(frame["players"])} people   ball holder {holder}   ' \
            f'movement for {moving}'
    items.append((title, (video['margin'], video['margin']), video['title_size'], tuple(colours['text']), None))
    items.append((credit, (video['margin'], view['bottom'] + video['margin'] // 2), video['legend_size'] - 4,
                  tuple(colours['header']), None))
    write(canvas, items, path)
    return canvas


def legend(canvas, frame, origin, width, style, video, path):
    """Team chips, link and arrow samples and the short notes under the picture; text items for write."""
    (x, y), colours, size = origin, style['colours'], video['legend_size']
    count = Counter(p['team'] if p['role'] != 'referee' else 'referee' for p in frame['players'])
    items, step = [], int(1.6 * size)
    for name, key in (('left team', 'left'), ('right team', 'right'), ('referee', 'referee')):
        items.append((f'{name}: {count[key]}', (x, y), size, ink(colours[key]), colours[key]))
        x += int((len(name) + 4) * size * 0.55 + size)
    items.append(('ball', (x, y), size, ink(colours['ball']), colours['ball']))
    x, y = origin[0], y + step
    middle = y + int(0.6 * size)
    for kind, name in (('pass', 'pass'), ('press', 'press'), ('mark', 'mark'), ('closes', 'closes down')):
        connect(canvas, (x, middle), (x + 2 * size, middle), kind, style, link_width(kind, 3, style))
        items.append((name, (x + int(2.4 * size), y), size, tuple(colours['text']), None))
        x += int(2.4 * size + len(name) * size * 0.55 + size)
    edged_arrow(canvas, (x, middle), (x + 2 * size, middle), tuple(video['arrow']), 3)
    items.append(('moves (last second)', (x + int(2.4 * size), y), size, tuple(colours['text']), None))
    x += int(2.4 * size + 19 * size * 0.55 + size)
    faint_dot(canvas, (x + size // 2, middle), size // 3, tuple(video['predicted']), video['predicted_share'])
    items.append(('in 1 s', (x + int(1.2 * size), y), size, tuple(colours['text']), None))
    x += int(1.2 * size + 6 * size * 0.55 + size)
    cv2.rectangle(canvas, (x, y + 2), (x + int(0.7 * size), y + size), tuple(colours['ball']), 3)
    items.append(('ball holder', (x + int(1.1 * size), y), size, tuple(colours['text']), None))
    notes = [n for n in frame['notes'] if not n.startswith('no movement for')]
    if notes:
        items.append((wrap('notes: ' + '; '.join(notes), size, width, path)[0], (origin[0], y + step), size,
                      tuple(colours['header']), None))
    return items, y + step * (1 + bool(notes))


def writer_for(path, size, fps, codes):
    """VideoWriter of the first codec whose test file reads back, and its name."""
    with tempfile.TemporaryDirectory() as folder:
        for code in codes:
            test = Path(folder) / f'test_{code}.mp4'
            probe = cv2.VideoWriter(str(test), cv2.VideoWriter_fourcc(*code), fps, size)
            ok = probe.isOpened()
            if ok:
                for _ in range(3):
                    probe.write(np.zeros((size[1], size[0], 3), np.uint8))
            probe.release()
            capture = cv2.VideoCapture(str(test))
            ok = ok and capture.read()[0]
            capture.release()
            if ok:
                return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size), code
    raise RuntimeError(f'none of the codecs {codes} could write a readable file')


def display_setup(config_path, root=ROOT):
    """Clip config, video block, frame settings, the configs it names, drawing style and suggestion settings."""
    config = read_yaml(config_path)
    video = dict(config['video'], **{k: config['drawing'][k] for k in ('arrow', 'predicted', 'predicted_share')})
    style = read_yaml(root / config['picture_config'])['drawing']
    style = dict(style, arrows=[*style['arrows'], 'closes'],
                 links=dict(style['links'], closes=config['drawing']['closes']))
    video['space'] = bool(style.get('space'))
    tracking_config, teams_config = (read_yaml(root / config[k]) for k in ('tracking_config', 'teams_config'))
    return dict(config=config, video=video, settings=load_settings(config, root), style=style,
                tracking_config=tracking_config, teams_config=teams_config,
                words=suggestion_settings(root, config['suggestions_config']))


def track_teams(stored, names, images, setup):
    """Role per track and team per split track; `images(wanted)` gives {frame: BGR image} for the shirt features."""
    settings, tracking_config, tracks = setup['settings'], setup['tracking_config'], stored['tracks']
    roles = track_roles(tracks, names, settings['roles'])
    split_ids = [int(k) for k, v in names.items() if v in tracking_config['scoring']['split_classes']]
    split = {t for t in roles if int(np.bincount(tracks[tracks[:, 1] == t, 2].astype(int)).argmax()) in split_ids}
    step = tracking_config['scoring']['feature_step']
    return roles, clip_teams(tracks, split, images(feature_frames(tracks, step)), step, setup['teams_config'])


def clip_items(stored, camera, motion, numbers, fps, every, roles, teams, setup):
    """Stable tags, the steady per-frame items, shots and map anchoring of the frames to render."""
    video, settings, tracks = setup['video'], setup['settings'], stored['tracks']
    tags = stable_tags(tracks, roles, numbers[0], numbers[-1])
    items = moments(stored, camera, motion, numbers, teams, roles, tags, settings, setup['words'], fps)
    shots, cuts = shots_of(camera, numbers)
    view = layout(video)
    scale, centres = anchors(items, shots, video, map_room(view['map'], video)[2:], fps, every)
    steady(items, shots, video, settings, fps, every)
    return dict(roles=roles, teams=teams, tags=tags, items=items, shots=shots, cuts=cuts, view=view, scale=scale,
                centres=centres)


def write_clip(frames, numbers, made, setup, out_path, fps, every, clip, credit):
    """Renders the wanted frames of (frame, BGR image) pairs into out_path; returns the codec and the plain count."""
    video = setup['video']
    writer, code = writer_for(out_path, (video['width'], video['height']), fps / every, video['fourcc'])
    wanted, index, plain, cuts = set(numbers), {n: i for i, n in enumerate(numbers)}, 0, made['cuts']
    try:
        for n, image in frames:
            if n not in wanted:
                continue
            i = index[n]
            m = made['items'][i]
            plain += int(not m['frame']['ground_map'] or n in cuts)
            writer.write(render(image, m, made['view'], made['scale'], made['centres'][i], setup['style'], video,
                                setup['settings'], clip, fps, credit, n in cuts))
            if n >= numbers[-1]:
                break
    finally:
        writer.release()
    return code, plain


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/clip.yaml')
    parser.add_argument('--tracking', type=Path, required=True, help='run folder of scripts/run_tracking.py')
    parser.add_argument('--flow', type=Path, required=True, help='run folder of scripts/run_flow.py --source tracks')
    parser.add_argument('--clip', required=True)
    parser.add_argument('--start', type=float, default=0.0, help='seconds from the first frame')
    parser.add_argument('--seconds', type=float, help='length in seconds; default to the end')
    parser.add_argument('--every', type=int, default=1, help='render every k-th frame')
    parser.add_argument('--output', type=Path, help='run folder root; default video output from the config')
    args = parser.parse_args()
    if args.every < 1 or args.start < 0 or args.seconds is not None and args.seconds <= 0:
        parser.error('--every must be at least 1, --start at least 0 and --seconds above 0')
    started = time.perf_counter()
    setup = display_setup(args.config)
    config, video, settings = setup['config'], setup['video'], setup['settings']
    tracking, flow = args.tracking.resolve(), args.flow.resolve()
    run, flows, record, flow_record = check_runs(tracking, flow, args.clip)
    form, path, fps = clip_source(run, record, setup['teams_config'])
    with np.load(tracking / record['file']) as data:
        stored = dict(tracks=data['tracks'], shape=data['shape'],
                      balls=data['balls'] if 'balls' in data.files else np.empty((0, 6), np.float32))
    with np.load(flow / flow_record['file']) as data:
        camera, motion = data['camera'], data['motion']
    numbers = frames_wanted(args, int(record['first_frame']), int(record['last_frame']), fps)
    names = run['settings']['model_names']
    roles, teams = track_teams(stored, names, lambda wanted: images_of(form, path, wanted), setup)
    made = clip_items(stored, camera, motion, numbers, fps, args.every, roles, teams, setup)
    tags, shots, scale = made['tags'], made['shots'], made['scale']
    source = run['sources'][record['dataset']]
    credit = f'{source.get("name") or source.get("title")}; {config["drawing"]["credit"]}'
    target = new_run_dir(args.output or ROOT / video['output'])
    out_path = target / f'{args.clip}.mp4'
    wanted = set(numbers)
    frames = read_video(path) if form == 'video' else read_frames((f, p) for f, p in clip_frames(form, path)[1]
                                                                  if f in wanted)
    code, plain = write_clip(frames, numbers, made, setup, out_path, fps, args.every, args.clip, credit)
    seconds = round(time.perf_counter() - started, 1)
    manifest = dict(
        kind='one clip as a video from stored runs; no model is loaded, nothing is tuned',
        clip=args.clip, dataset=record['dataset'], video=dict(file=out_path.name, sha256=sha256(out_path), codec=code,
                                                               fps=fps / args.every, frames=len(numbers),
                                                               seconds=round(len(numbers) * args.every / fps, 2),
                                                               size=[video['width'], video['height']]),
        frames=dict(first=numbers[0], last=numbers[-1], every=args.every, plain=plain, shots=len(set(shots))),
        tags=len(tags), teams=dict(left=sum(v == 'left' for v in teams.values()),
                                   right=sum(v == 'right' for v in teams.values())),
        map=dict(pixels_per_metre=scale, note='scale fixed for the clip; centre = median player averaged over '
                                              'centre_s within one camera shot'),
        source=dict(form=form, path=shown(path), fps=fps),
        tracking_run=dict(folder=shown(tracking), manifest_sha256=sha256(tracking / 'manifest.json')),
        flow_run=dict(folder=shown(flow), manifest_sha256=sha256(flow / 'manifest.json')),
        settings=dict(frame=settings, video=video, window=window_length(settings['window_s'], fps)),
        display_note='hold times, smoothing, panel refresh and map anchoring are display settings chosen by eye, '
                     'not tuned on anything',
        config=shown(args.config), config_sha256=sha256(args.config), code_sha256={p: sha256(ROOT / p) for p in CODE},
        git=git_state(), environment=environment(), sources={record['dataset']: source},
        arguments={k: str(v) for k, v in vars(args).items()}, created_utc=datetime.now(timezone.utc).isoformat(),
        seconds=seconds)
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'{args.clip}: {len(numbers)} frames, codec {code}, {plain} plain frames, {seconds} s')
    print('Video:', shown(out_path))


if __name__ == '__main__':
    main()
