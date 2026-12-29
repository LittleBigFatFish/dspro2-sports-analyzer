"""One moment of a clip to the shared frame from stored runs: no model runs here.

A tracking run (scripts/run_tracking.py) gives the boxes, track ids and ball boxes of the frame; the team of each track
comes from the shirt colour of its boxes over the clip (as in scripts/check_team_split_video.py). The local ground map
of that frame places the feet points. A flow run over the same tracks (scripts/run_flow.py --source tracks) gives the
camera movement per frame pair; the feet displacement of a track over the second before the frame, without the camera,
becomes its velocity on the map through movement.ground_velocity. Players keep their track id as id; the tag P1, P2,
... numbers them from left to right in the frame.
"""
from collections import Counter
from pathlib import Path
import math

import cv2
import numpy as np
import yaml

from . import flow, ground
from .movement import BANDS, band_name, next_positions, speed_of
from .picture import draw_map, draw_picture, draw_table, fit, fit_size, ink, text_width, wrap, write
from .teams import frame_positions, grass_hue, mark_outliers, outsider_teams, shirt_feature, track_features

TEAMS = ('left', 'right')


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}


def load_settings(config, root):
    """Frame settings of the clip mode from a configs/clip.yaml dict and the configs it names, under `root`."""
    root = Path(root)
    moves = read_yaml(root / config['movement_config'])
    return dict(ground=ground.settings_from(read_yaml(root / config['ground_config'])), min_people=config['min_people'],
                window_s=config['window_s'], roles=config['roles'],
                ball_confidence=read_yaml(root / config['scoring_config'])['report_confidence'],
                limits=moves['bands']['limits_kmh'], names=moves['bands']['names'],
                horizon=moves['next']['horizon_s'], radius=moves['next']['pressure_radius_m'],
                velocity=dict(dict(min_window_s=None, max_missing=0), **(config.get('velocity') or {})))


def feet(xyxy):
    x1, _, x2, y2 = xyxy
    return (x1 + x2) / 2, y2


def placed(fit, point):
    """Map metres of an image point, None without a fit or for a point the map cannot place."""
    if fit is None:
        return None
    x, y = ground.to_ground(fit, point)
    return (float(x), float(y)) if math.isfinite(x) and math.isfinite(y) else None


def window_length(window_s, fps):
    """Frame pairs of the window and its length in seconds."""
    length = max(1, round(window_s * fps))
    return length, length / fps


def track_roles(tracks, names, roles):
    """{track: role} from the most frequent class of each track; classes not in `roles` are left out."""
    ids, out = tracks[:, 1].astype(int), {}
    for t in np.unique(ids).tolist():
        name = names[str(Counter(tracks[ids == t, 2].astype(int).tolist()).most_common(1)[0][0])]
        if name in roles:
            out[t] = roles[name]
    return out


def feature_frames(tracks, step):
    """Frames with track boxes whose shirt features are read: every `step`-th frame from frame 1."""
    return {int(f) for f in np.unique(tracks[:, 0]) if (int(f) - 1) % step == 0}


def clip_teams(tracks, split, images, step, teams_config):
    """{track: 'left' or 'right'} of the split tracks from shirt colour every `step`-th frame of decoded `images`.

    Groups as in scripts/check_team_split_video.py (outliers left out, keeper rule); the group whose boxes stand
    further left over the clip is 'left'. Tracks without a group are left out.
    """
    feature, samples, boxes = teams_config['feature'], [], []
    for frame in sorted(feature_frames(tracks, step)):
        rows = [r for r in tracks[tracks[:, 0] == frame].tolist() if int(r[1]) in split]
        if not rows:
            continue
        image = images[frame]
        grass = grass_hue(image, feature) if feature.get('grass') else None
        for row in rows:
            samples.append((int(row[1]), shirt_feature(image, tuple(row[3:7]), feature, grass)))
            boxes.append((frame, int(row[1]), tuple(row[3:7])))
    features = track_features(samples)
    if len(features) < 2:
        return {}
    assignment, marked = mark_outliers(features, teams_config['outliers']['limit'], teams_config['outliers']['rounds'])
    outsiders = outsider_teams(features, assignment, marked, frame_positions(boxes), teams_config['keeper'])
    groups = {**assignment, **{t: g for t, g in outsiders.items() if g is not None}}
    if len(set(groups.values())) < 2:
        return {}
    ids = tracks[:, 1].astype(int)
    xs = {g: np.mean([(r[3] + r[5]) / 2 for t, k in groups.items() if k == g for r in tracks[ids == t]])
          for g in (0, 1)}
    names = dict(zip(sorted(xs, key=xs.get), TEAMS))
    return {t: names[g] for t, g in groups.items()}


def best_ball(balls, frame, confidence):
    """xyxy of the highest scoring ball box of the frame at `confidence` or more, None without one."""
    rows = balls[(balls[:, 0] == frame) & (balls[:, 5] >= confidence)]
    return tuple(float(v) for v in rows[rows[:, 5].argmax(), 1:5]) if len(rows) else None


def window_state(camera, start, end):
    """Why the camera rows of the window start..end cannot be used, None when every pair is there, valid, no cut."""
    rows = flow.by_frame(camera)
    pairs = [rows.get(f) for f in range(start + 1, end + 1)]
    cut, valid = flow.CAMERA_COLUMNS.index('cut'), flow.CAMERA_COLUMNS.index('valid')
    if any(r is None for r in pairs):
        return 'the second before is not in the clip' if start < min(rows, default=1) - 1 else 'no flow for the window'
    if any(r[cut] for r in pairs):
        return 'camera cut inside the second before'
    if not all(r[valid] for r in pairs):
        return 'camera movement not found inside the second before'
    return None


def displacements(camera, motion, tracks, end, length):
    """{track: (dx, dy)} feet displacement without the camera over the `length` pairs up to frame `end`, in the
    pixels of frame `end`, for each track boxed in every frame of the window; and why the window is not usable or None.
    """
    start = end - length
    reason = window_state(camera, start, end)
    if reason:
        return {}, reason
    seen = Counter(int(t) for f, t in np.asarray(motion)[:, :2].tolist() if start < f <= end)
    matrix = flow.window_matrix(flow.by_frame(camera), start, end)
    before = {int(r[1]): r[3:7] for r in tracks[tracks[:, 0] == start]}
    after = {int(r[1]): r[3:7] for r in tracks[tracks[:, 0] == end]}
    out = {}
    for t in sorted(set(before) & set(after)):
        if seen[t] == length:
            out[t] = tuple(float(v) for v in flow.displacement(feet(before[t]), feet(after[t]), matrix)[0])
    return out, None


def relaxed_displacements(camera, tracks, end, length, max_missing=0, min_length=None):
    """displacements with gaps and young tracks allowed: a track boxed at `end` and at the window start (or, when
    min_length is set, first boxed inside the window at least min_length pairs before `end`) with at most
    `max_missing` frames without a box between, valid camera pairs and no cut over its own window. Each displacement is
    scaled to the full window, so dividing by the window seconds gives the speed over the shorter window.

    Returns {track: (dx, dy)}, the reason of the full window or None, and {track: pairs of its own window}.
    """
    start = end - length
    reason = window_state(camera, start, end)
    rows = flow.by_frame(camera)
    inside = tracks[(tracks[:, 0] >= start) & (tracks[:, 0] <= end)]
    boxes = {}
    for r in inside:
        boxes.setdefault(int(r[1]), {})[int(r[0])] = r[3:7]
    out, windows = {}, {}
    for t in sorted(boxes):
        seen = boxes[t]
        if end not in seen:
            continue
        begin = min(seen)
        if begin > start and (min_length is None or end - begin < min_length):
            continue
        if window_state(camera, begin, end) or (end - begin + 1) - len(seen) > max_missing:
            continue
        matrix = flow.window_matrix(rows, begin, end)
        moved = flow.displacement(feet(seen[begin]), feet(seen[end]), matrix)[0] * length / (end - begin)
        out[t], windows[t] = tuple(float(v) for v in moved), end - begin
    return out, reason if not out else None, windows


def velocity_on_map(fit, point, moved, seconds):
    """m/s on the map of a feet point that moved by `moved` pixels over `seconds` and ends at `point`, or None."""
    if fit is None or moved is None:
        return None
    start = (point[0] - moved[0], point[1] - moved[1])
    found = ground.to_ground(fit, start), ground.to_ground(fit, point)
    v = [(b - a) / seconds for a, b in zip(*found)]
    return tuple(float(x) for x in v) if all(map(math.isfinite, v)) else None


def build_frame(number, people, ball_box, shape, settings, moved, seconds, notes=()):
    """Shared frame of one moment from people dict(id, team, role, box), the ball box or None, (height, width) and the
    feet displacements {id: (dx, dy)} over the `seconds` before; settings hold ground (fit_frame) and min_people.
    """
    people = sorted(people, key=lambda p: (p['box'][0], p['box'][1]))
    fit = ground.fit_frame([p['box'] for p in people], shape, settings['ground']) if people else None
    players = []
    for k, p in enumerate(people, 1):
        point = feet(p['box'])
        position = placed(fit, point)
        velocity = velocity_on_map(fit, point, moved.get(p['id']), seconds) if position else None
        players.append(dict(id=p['id'], tag=f'P{k}', team=p['team'], role=p['role'], position=position,
                            velocity=velocity, box=tuple(float(v) for v in p['box'])))
    notes = list(notes)
    if len(people) < settings['min_people']:
        notes.append(f'fewer than {settings["min_people"]} people ({len(people)})')
    if not any(p['team'] in TEAMS for p in players):
        notes.append('no team split')
    if any(p['role'] != 'referee' and p['team'] is None for p in players):
        notes.append('some players have no team assignment')
    if fit and fit['mode'].startswith('few_'):
        notes.append('no perspective fit, distances may be unreliable')
    if ball_box is None:
        notes.append('no ball')
    if fit is None:
        notes.append('ground map not usable')
    lost = [p['tag'] for p in players if p['position'] is not None and p['velocity'] is None]
    if lost and fit is not None and moved:
        notes.append(f'no movement for {" ".join(lost)} (not tracked through the second before)')
    return dict(frame=number, ball=placed(fit, feet(ball_box)) if ball_box else None, players=players,
                ball_box=ball_box, ground_map=fit is not None, ground_mode=fit['mode'] if fit else None,
                seconds=seconds, notes=notes)


def clip_frame(run, camera, motion, number, teams, roles, settings, fps):
    """Shared frame of frame `number` of a clip from stored arrays: run holds tracks and balls of the tracking run,
    camera and motion come from the flow run; teams {track: team}, roles {track: role}.
    """
    tracks = run['tracks']
    rows = tracks[tracks[:, 0] == number]
    people = [dict(id=int(r[1]), team=teams.get(int(r[1])), role=roles[int(r[1])], box=tuple(r[3:7]))
              for r in rows if int(r[1]) in roles]
    length, seconds = window_length(settings['window_s'], fps)
    relax = settings.get('velocity') or {}
    windows = None
    if relax.get('min_window_s') is None and not relax.get('max_missing'):
        moved, reason = displacements(camera, motion, tracks, number, length)
    else:
        shortest = None if relax.get('min_window_s') is None else max(1, round(relax['min_window_s'] * fps))
        moved, reason, windows = relaxed_displacements(camera, tracks, number, length, relax.get('max_missing') or 0,
                                                       shortest)
    notes = [f'no movement: {reason}'] if reason else []
    frame = build_frame(number, people, best_ball(run['balls'], number, settings['ball_confidence']),
                        tuple(int(v) for v in run['shape']), settings, moved, seconds, notes)
    if windows is not None:
        for p in frame['players']:
            p['velocity_window'] = round(windows[p['id']] / fps, 3) if p['velocity'] is not None else None
    return dict(frame, moved={int(k): v for k, v in moved.items()}, window=[number - length, number],
                shape=[int(v) for v in run['shape']])


def states(frame, limits, names=BANDS):
    """{id: band name or None} of every player."""
    return {p['id']: band_name(speed_of(p.get('velocity')), limits, names) for p in frame['players']}


def drawing_frame(frame, texts, links):
    """Copy of frame, texts and links with each id replaced by the number of its tag, for the picture drawings."""
    number = {p['id']: int(p['tag'][1:]) for p in frame['players']}
    players = [dict(p, id=number[p['id']]) for p in frame['players']]
    return (dict(frame, players=players), {number[k]: v for k, v in texts.items()},
            [(number[a], number[b], kind) for a, b, kind in links])


def holder_kinds(result, number):
    """Ball holder and {id: kind} of a suggestion result in the ids of the drawing frame."""
    holder = result['holder']
    return number.get(holder), {number[k]: v['kind'] for k, v in result['players'].items()}


def map_view(frame, style, root=Path('.')):
    """Pixel of a map point as draw_map of sports_analyzer.picture places it, or None when nothing is placed."""
    view, path = style['map'], Path(root) / style['font']
    width, height, margin = view['width'], view['height'], view['margin_m']
    size = max(14, round(max(width, height) * style['text_per_1000'] / 1000))
    side, small = int(1.5 * size), int(0.8 * size)
    rows = len(wrap(view['note'], small, width - 2 * side, path)) + bool(style.get('space'))
    key_y = size // 3 + rows * int(1.2 * small) + size // 3
    top, bottom = key_y + 2 * size, int(4 * size)
    placed_people = [p for p in frame['players'] if p['position'] is not None]
    players = [p['position'] for p in placed_people if p['role'] != 'referee']
    every = (players or [p['position'] for p in placed_people]) + ([frame['ball']] if frame['ball'] else [])
    if not every:
        return None
    xs, ys = [p[0] for p in every], [p[1] for p in every]
    low, high = (min(xs) - margin, min(ys) - margin), (max(xs) + margin, max(ys) + margin)
    rooms = (width - 2 * side, height - top - bottom)
    scale = min(rooms[0] / (high[0] - low[0]), rooms[1] / (high[1] - low[1]))
    shift = [(room - (high[k] - low[k]) * scale) / 2 for k, room in enumerate(rooms)]
    return lambda p: (int(side + shift[0] + (p[0] - low[0]) * scale), int(top + shift[1] + (high[1] - p[1]) * scale))


def faint_dot(canvas, centre, radius, colour, share):
    """Disc blended into the canvas with opacity `share`, in place; only the square around it is touched."""
    (x, y), height, width = centre, *canvas.shape[:2]
    x0, y0 = max(x - radius - 1, 0), max(y - radius - 1, 0)
    x1, y1 = min(x + radius + 2, width), min(y + radius + 2, height)
    if x1 <= x0 or y1 <= y0:
        return
    part = canvas[y0:y1, x0:x1]
    layer = part.copy()
    cv2.circle(layer, (x - x0, y - y0), radius, colour, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, share, part, 1 - share, 0, part)


def edged_arrow(canvas, start, end, colour, line):
    """Arrow in `colour` over an edge of the opposite brightness, as the link lines of the picture mode."""
    tip = min(0.4, 8 * line / max(math.dist(start, end), 1))
    for shade, thick in ((ink(colour), line + 2), (colour, line)):
        cv2.arrowedLine(canvas, start, end, shade, thick, cv2.LINE_AA, tipLength=tip)


def moving(frame, limits):
    """Players whose speed is above the first band limit."""
    return [p for p in frame['players'] if p.get('velocity') is not None and p['position'] is not None
            and speed_of(p['velocity']) * 3.6 >= limits[0]]


def overlay_map(canvas, frame, style, extra, limits, horizon, root=Path('.')):
    """Velocity arrow of each moving player to its predicted position after `horizon` seconds, a faint dot there."""
    to_px = map_view(frame, style, root)
    if to_px is None:
        return canvas
    line = max(2, round(max(canvas.shape[:2]) * style['line_per_1000'] / 1000))
    movers = moving(frame, limits)
    ahead = next_positions(dict(frame, players=movers), horizon)
    for p in movers:
        start, end = to_px(p['position']), to_px(ahead[p['id']])
        faint_dot(canvas, end, max(6, line * 3), tuple(extra['predicted']), extra['predicted_share'])
        edged_arrow(canvas, start, end, tuple(extra['arrow']), line)
    return canvas


def picture_factor(frame, style):
    width = frame['shape'][1]
    return math.ceil(style['min_width'] / width) if width < style['min_width'] else 1


def overlay_picture(canvas, frame, style, extra, limits):
    """Arrow from the feet point of each moving player along its image movement of the second before."""
    factor = picture_factor(frame, style)
    line = max(2, round(max(frame['shape']) * factor * style['line_per_1000'] / 1000))
    for p in moving(frame, limits):
        moved = frame['moved'].get(p['id'])
        if moved is None:
            continue
        x, y = feet(p['box'])
        start, end = (int(x * factor), int(y * factor)), (int((x + moved[0]) * factor), int((y + moved[1]) * factor))
        edged_arrow(canvas, start, end, tuple(extra['arrow']), line)
    return canvas


def move_key(width, size, line, style, extra, root=Path('.')):
    """Dark band with the legend of the overlay: the movement arrow of the last second and the faint dot ahead."""
    path, colours = Path(root) / style['font'], style['colours']
    text, (x, y) = tuple(colours['text']), (size, size // 3)
    band = np.full((int(1.8 * size), width, 3), colours['background'], np.uint8)
    middle = y + int(0.6 * size)
    edged_arrow(band, (x, middle), (x + 3 * size, middle), tuple(extra['arrow']), line)
    items = [(extra['names']['moves'], (x + int(3.4 * size), y), size, text, None)]
    x += int(3.4 * size + text_width(extra['names']['moves'], size, path) + 1.4 * size)
    faint_dot(band, (x + size // 2, middle), max(6, size // 3), tuple(extra['predicted']), extra['predicted_share'])
    items.append((extra['names']['ahead'], (x + int(1.3 * size), y), size, text, None))
    write(band, items, path)
    return band


def clip_picture(image, frame, shown, links, style, extra, limits, root=Path('.'), holder=None):
    """Picture of the picture mode with the movement arrows and their legend band below."""
    canvas = overlay_picture(draw_picture(image, shown, links, style, root, holder), frame, style, extra, limits)
    side = max(frame['shape']) * picture_factor(frame, style)
    line = max(2, round(side * style['line_per_1000'] / 1000))
    size = max(14, round(side * style['text_per_1000'] / 1000))
    return np.vstack([canvas, move_key(canvas.shape[1], size, line, style, extra, root)])


def clip_map(frame, shown, links, style, extra, settings, root=Path('.'), holder=None):
    """Map of the picture mode, shortened by the legend band, with the arrows and dots and the band below it; the space
    background uses the velocities."""
    view = style['map']
    size = max(14, round(max(view['width'], view['height']) * style['text_per_1000'] / 1000))
    line = max(2, round(max(view['width'], view['height']) * style['line_per_1000'] / 1000))
    key = move_key(view['width'], int(0.8 * size), line, style, extra, root)
    short = dict(style, map=dict(view, height=view['height'] - key.shape[0]))
    canvas = overlay_map(draw_map(shown, links, short, root, holder, True), frame, short, extra, settings['limits'],
                         settings['horizon'], root)
    return np.vstack([canvas, key])


def clip_slide(image, frame, shown, texts, links, style, extra, settings, kinds=None, holder=None, title='',
               credit='', root=Path('.')):
    """16:9 slide as draw_slide of sports_analyzer.picture lays it out, from the overlaid picture and map."""
    slide, colours, path = style['slide'], style['colours'], Path(root) / style['font']
    width, height, gap = slide['width'], slide['height'], slide['margin']
    canvas = np.full((height, width, 3), colours['background'], np.uint8)
    top, bottom = gap + int(1.5 * slide['title_size']), height - gap - int(1.5 * slide['credit_size'])
    picture = fit(clip_picture(image, frame, shown, links, style, extra, settings['limits'], root, holder),
                  int(width * slide['left']) - gap, bottom - top)
    canvas[top:top + picture.shape[0], gap:gap + picture.shape[1]] = picture
    x0 = 2 * gap + picture.shape[1]
    across, high = width - gap - x0, int((bottom - top) * slide['map_share'])
    view = dict(style, map=dict(style['map'], width=across, height=high),
                text_per_1000=slide['map_text'] * 1000 / max(across, high))
    canvas[top:top + high, x0:x0 + across] = clip_map(frame, shown, links, view, extra, settings, root, holder)
    cv2.rectangle(canvas, (x0, top), (x0 + across - 1, top + high - 1), tuple(colours['header']), 1)
    rest = bottom - top - high - gap
    canvas[top + high + gap:bottom, x0:x0 + across] = draw_table(shown, texts, style, root, kinds, holder,
                                                                 (across, rest))
    write(canvas, [(title, (gap, gap), fit_size(title, slide['title_size'], width - 2 * gap, path),
                    tuple(colours['text']), None),
                   (credit, (gap, bottom + gap // 2), fit_size(credit, slide['credit_size'], width - 2 * gap, path),
                    tuple(colours['header']), None)], path)
    return canvas


def stable_tags(tracks, roles, first, last):
    """{track: number} of the tracks with a role boxed in frames first..last, numbered from 1 in the order of their
    first frame, then from left to right."""
    rows = tracks[(tracks[:, 0] >= first) & (tracks[:, 0] <= last)]
    seen = {}
    for f, t, x in sorted((int(r[0]), int(r[1]), float(r[3])) for r in rows if int(r[1]) in roles):
        seen.setdefault(t, (f, x))
    return {t: k for k, t in enumerate(sorted(seen, key=lambda t: (*seen[t], t)), 1)}


def retag(frame, numbers):
    """Copy of a frame whose players carry the tag P<number> of the clip instead of the left to right number."""
    return dict(frame, players=[dict(p, tag=f'P{numbers[p["id"]]}') for p in frame['players']])


def hold(state, present, on, off):
    """Shown keys after one frame: a key is shown once present for `on` frames in a row and kept until it has been
    missing for more than `off` frames. `state` {key: [run, missing, shown]} is updated in place."""
    for key in present:
        s = state.setdefault(key, [0, 0, False])
        s[0], s[1] = s[0] + 1, 0
        s[2] = s[2] or s[0] >= on
    for key in [k for k in state if k not in present]:
        s = state[key]
        s[0], s[1] = 0, s[1] + 1
        if not s[2] or s[1] > off:
            del state[key]
    return {k for k, s in state.items() if s[2]}


def hold_one(state, value, frames):
    """Shown value after one frame: it changes once another value (None included) came `frames` frames in a row.
    `state` dict(shown, next, run) is updated in place; the first value is shown at once."""
    if 'shown' not in state:
        state.update(shown=value, next=value, run=0)
    elif value == state['shown']:
        state.update(next=value, run=0)
    else:
        state['run'] = state['run'] + 1 if value == state['next'] else 1
        state['next'] = value
        if state['run'] >= frames:
            state.update(shown=value, run=0)
    return state['shown']


def rolling(history, key, value, count):
    """Mean of the last `count` values of a key, the new value included; None (and a cleared history) for None."""
    if value is None:
        history.pop(key, None)
        return None
    values = history.setdefault(key, [])
    values.append(value)
    del values[:-count]
    return tuple(float(v) for v in np.mean(values, axis=0))


def map_scale(spreads, room, share, margin):
    """Pixels per metre fixed for a clip: the players of `share` of the frames fit the room (width, height) around
    their median. `spreads` holds per frame the largest (|dx|, |dy|) of a player from the median player, metres."""
    spreads = np.asarray(spreads, float).reshape(-1, 2)
    if not len(spreads):
        return None
    reach = np.quantile(spreads, share, axis=0) + margin
    return float(min(room[0] / 2 / max(reach[0], 1e-6), room[1] / 2 / max(reach[1], 1e-6)))


def median_spread(positions):
    """Median point and the largest (|dx|, |dy|) from it of (N, 2) positions; None without positions."""
    positions = np.asarray(positions, float).reshape(-1, 2)
    if not len(positions):
        return None
    middle = np.median(positions, axis=0)
    return tuple(float(v) for v in middle), tuple(float(v) for v in np.abs(positions - middle).max(axis=0))


def anchor_centres(medians, shots, half):
    """Map centre per frame: mean of the median points within `half` frames on both sides in the same shot.

    medians holds a point or None per frame, shots a shot number per frame (a camera cut starts a new one).
    """
    out = []
    for i, shot in enumerate(shots):
        near = [medians[j] for j in range(max(0, i - half), min(len(medians), i + half + 1))
                if shots[j] == shot and medians[j] is not None]
        out.append(tuple(float(v) for v in np.mean(near, axis=0)) if near else None)
    return out
