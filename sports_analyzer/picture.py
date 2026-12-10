"""One picture to the shared frame: detector boxes, team split from shirt colour in this picture, local ground map.

The drawings take a frame plus texts {player id: str} and links [(id, id, kind)] only, so any rule set can fill them:
the picture with boxes and tags, a top-down view of the local ground map and a table with one line per player.
"""
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analytics import feet, holder
from .depth_speed import box_depths
from .teams import grass_hue, shirt_feature, small_group, split_teams, track_features

TEAMS = ('left', 'right')
# Scale bar lengths in metres; the longest up to a quarter of the shown width is used.
BARS = (1, 2, 5, 10, 20, 50)


def detect(detector, image_path, imgsz, confidence):
    """(label, xyxy, score) of every box of one picture from a sports_analyzer.inference.Detector."""
    boxes, _ = detector.predict(Path(image_path), imgsz, confidence)
    return [(b.label, tuple(b.xyxy), b.score) for b in boxes]


def sort_boxes(boxes, roles, ball_label, confidence):
    """Person boxes (role, xyxy) from left to right and the best ball box or None, at or above the confidence."""
    people = sorted(((roles[l], tuple(map(float, x))) for l, x, s in boxes if l in roles and s >= confidence),
                    key=lambda b: (b[1][0], b[1][1]))
    balls = [(s, tuple(map(float, x))) for l, x, s in boxes if l == ball_label and s >= confidence]
    return people, max(balls)[1] if balls else None


def split_people(image, people, feature, min_boxes, warning_share):
    """Team per person: player boxes split in two by shirt colour, as in the per-image check; others get None.

    No split under min_boxes player boxes. The group standing further left in the picture is 'left'.
    """
    grass = grass_hue(image, feature) if feature.get('grass') else None
    index = [i for i, (role, _) in enumerate(people) if role == 'player']
    teams = [None] * len(people)
    if len(index) < min_boxes:
        return teams, dict(split=False, warning=False, share=None)
    features = [shirt_feature(image, people[i][1], feature, grass) for i in index]
    assignment = split_teams(track_features(enumerate(features)))
    share, warning = small_group(assignment, warning_share)
    if len(set(assignment.values())) < 2:
        return teams, dict(split=False, warning=True, share=round(share, 4))
    xs = {g: np.mean([sum(people[index[k]][1][::2]) / 2 for k, v in assignment.items() if v == g]) for g in (0, 1)}
    names = dict(zip(sorted(xs, key=xs.get), TEAMS))
    for k, group in assignment.items():
        teams[index[k]] = names[group]
    return teams, dict(split=True, warning=bool(warning), share=round(share, 4))


def placer(ground, fit):
    """Image point to map metres, None without a fit or for a point the map cannot place."""
    def place(point):
        if fit is None:
            return None
        x, y = ground.to_ground(fit, point)
        return (float(x), float(y)) if math.isfinite(x) and math.isfinite(y) else None
    return place


def picture_frame(image, boxes, settings, ground=None, depth=None):
    """Shared frame of one BGR picture from (label, xyxy, score) boxes; `ground` defaults to sports_analyzer.ground.

    `depth` is an optional depth map of the picture; its box medians go to the ground map fit.
    """
    ground = ground or import_module('sports_analyzer.ground')
    people, ball_box = sort_boxes(boxes, settings['roles'], settings['ball_label'], settings['confidence'])
    teams, split = split_people(image, people, settings['feature'], settings['min_boxes'], settings['warning_share'])
    xyxy = [x for _, x in people]
    depths = box_depths(depth, xyxy, [settings['depth_region']])[:, 0] if depth is not None and people else None
    fit = ground.fit_frame(xyxy, image.shape[:2], settings['ground'], depths) if people else None
    place = placer(ground, fit)
    players = [dict(id=i, team=team, role=role, position=place(feet(xyxy)[0]), box=xyxy)
               for i, ((role, xyxy), team) in enumerate(zip(people, teams), 1)]
    notes = []
    if len(people) < settings['min_people']:
        notes.append(f'fewer than {settings["min_people"]} people ({len(people)})')
    if not split['split']:
        notes.append('no team split')
    elif split['warning']:
        notes.append(f'team split uneven (smaller team {split["share"]:.0%} of the players)')
    if ball_box is None:
        notes.append('no ball')
    if fit is None:
        notes.append('ground map not usable')
    return dict(frame=0, ball=place(feet(ball_box)[0]) if ball_box else None, players=players, ball_box=ball_box,
                ground_map=fit is not None, ground_mode=fit['mode'] if fit else None, split=split, notes=notes)


def opponents(frame, player):
    return [p for p in frame['players'] if p['team'] in TEAMS and p['team'] != player['team']
            and p['role'] != 'referee' and p['position'] is not None]


def nearest_opponent(frame, player):
    """(id, metres) of the nearest placed opponent on the map, or None."""
    if player['team'] not in TEAMS or player['position'] is None:
        return None
    x, y = player['position']
    found = [(math.hypot(p['position'][0] - x, p['position'][1] - y), p['id']) for p in opponents(frame, player)]
    return (min(found)[1], min(found)[0]) if found else None


def basic_texts(frame, radius):
    """Texts and links from what one picture gives without rules: team, ball holder, nearest opponent on the map."""
    owner = holder(frame, radius) if frame['ball'] is not None else None
    texts, links, pairs = {}, [], set()
    for p in frame['players']:
        if p['role'] == 'referee':
            texts[p['id']] = 'referee'
            continue
        parts = [f'team {p["team"]}' if p['team'] else 'team unknown'] + ['has the ball'] * (p['id'] == owner)
        near = nearest_opponent(frame, p)
        if p['position'] is None:
            parts.append('not on the map')
        elif near:
            parts.append(f'nearest opponent P{near[0]} at {near[1]:.1f} m')
            if frozenset((p['id'], near[0])) not in pairs:
                pairs.add(frozenset((p['id'], near[0])))
                links.append((p['id'], near[0], 'nearest'))
        texts[p['id']] = ', '.join(parts)
    return dict(texts=texts, links=links)


def coverage_row(frame, radius, min_people):
    """What one frame allows, as 0 or 1 per item."""
    owner = holder(frame, radius) if frame['ball'] is not None else None
    split = frame['split']
    return dict(people=len(frame['players']), enough_people=int(len(frame['players']) >= min_people),
                ground_map=int(frame['ground_map']), teams=int(split['split'] and not split['warning']),
                teams_uneven=int(split['split'] and split['warning']), ball=int(frame['ball_box'] is not None),
                ball_on_map=int(frame['ball'] is not None), holder=int(owner is not None),
                holder_id=owner if owner is not None else '')


@lru_cache(maxsize=None)
def font(path, size):
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default(size)


def ink(background):
    """Black or white text, whichever reads better on a BGR background."""
    b, g, r = background
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 140 else (255, 255, 255)


def write(canvas, items, path):
    """Texts (text, (x, y) top left, size, BGR colour, BGR background or None) onto a BGR canvas, in place."""
    picture = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    for text, (x, y), size, colour, background in items:
        face = font(path, size)
        if background is not None:
            left, top, right, bottom = draw.textbbox((x, y), text, font=face)
            pad = max(2, size // 6)
            draw.rectangle((left - pad, top - pad, right + pad, bottom + pad), fill=tuple(background[::-1]))
        draw.text((x, y), text, font=face, fill=tuple(colour[::-1]))
    canvas[:] = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)


def text_width(text, size, path):
    return font(path, size).getlength(text)


def colour(player, colours):
    if player['role'] == 'referee':
        return tuple(colours['referee'])
    return tuple(colours[player['team']] if player['team'] in TEAMS else colours['none'])


def connect(canvas, start, end, kind, style, line):
    """Line between two points in the colour of the link kind; an arrow for the kinds listed under arrows."""
    colour = tuple(style['links'].get(kind, style['links']['default']))
    if kind in style['arrows']:
        cv2.arrowedLine(canvas, start, end, colour, line, cv2.LINE_AA,
                        tipLength=min(0.3, 6 * line / max(math.dist(start, end), 1)))
    else:
        cv2.line(canvas, start, end, colour, line, cv2.LINE_AA)


def legend(frame):
    count = lambda test: sum(map(test, frame['players']))
    return [('left team', 'left', count(lambda p: p['team'] == 'left' and p['role'] != 'referee')),
            ('right team', 'right', count(lambda p: p['team'] == 'right' and p['role'] != 'referee')),
            ('no team', 'none', count(lambda p: p['team'] not in TEAMS and p['role'] != 'referee')),
            ('referee', 'referee', count(lambda p: p['role'] == 'referee')),
            ('ball', 'ball', int(frame['ball_box'] is not None))]


def legend_band(frame, width, size, style, path):
    """Dark band with the colour legend and the notes of the frame."""
    colours, items, x, y = style['colours'], [], size, size // 2
    for name, key, n in legend(frame):
        text = f'{name}: {n}'
        items.append((text, (x, y), size, ink(colours[key]), colours[key]))
        x += int(text_width(text, size, path) + 1.5 * size)
    notes = '; '.join(frame['notes']) or 'nothing missing'
    items.append((f'notes: {notes}', (size, y + 2 * size), size, tuple(colours['text']), None))
    band = np.full((int(3.6 * size), width, 3), colours['background'], np.uint8)
    write(band, items, path)
    return band


def scale_up(image, min_width):
    factor = math.ceil(min_width / image.shape[1]) if image.shape[1] < min_width else 1
    return (cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC) if factor > 1
            else image.copy()), factor


def sizes(canvas, style):
    side = max(canvas.shape[:2])
    return max(2, round(side * style['line_per_1000'] / 1000)), max(14, round(side * style['text_per_1000'] / 1000))


def draw_picture(image, frame, links, style, root=Path('.')):
    """The picture with each box in its team colour, a tag P<id>, the ball ringed, links as arrows, a legend band."""
    canvas, factor = scale_up(image, style['min_width'])
    line, size = sizes(canvas, style)
    path, colours = root / style['font'], style['colours']
    boxes = {p['id']: [v * factor for v in p['box']] for p in frame['players']}
    for p in sorted(frame['players'], key=lambda p: p['team'] in TEAMS):
        x1, y1, x2, y2 = (int(round(v)) for v in boxes[p['id']])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour(p, colours), line, cv2.LINE_AA)
    for a, b, kind in links:
        connect(canvas, *(tuple(int(round(v)) for v in feet(boxes[i])[0]) for i in (a, b)), kind, style, line)
    if frame['ball_box']:
        x1, y1, x2, y2 = (v * factor for v in frame['ball_box'])
        radius = int(max(x2 - x1, y2 - y1) / 2 + 3 * line)
        cv2.circle(canvas, (int((x1 + x2) / 2), int((y1 + y2) / 2)), radius, tuple(colours['ball']), line, cv2.LINE_AA)
    tags = [(f'P{p["id"]}', (int(boxes[p['id']][0]), int(boxes[p['id']][1] - 1.4 * size)), size,
             ink(colour(p, colours)), colour(p, colours)) for p in frame['players']]
    write(canvas, tags, path)
    return np.vstack([canvas, legend_band(frame, canvas.shape[1], size, style, path)])


def bar_length(span):
    """Longest scale bar length in metres up to a quarter of the span."""
    fitting = [b for b in BARS if b <= span / 4]
    return fitting[-1] if fitting else BARS[0]


def map_points(frame):
    """Placed people by id and the points that set the view: players and ball, referees only without players."""
    points = {p['id']: p['position'] for p in frame['players'] if p['position'] is not None}
    ball = [frame['ball']] if frame['ball'] is not None else []
    players = [p['position'] for p in frame['players'] if p['id'] in points and p['role'] != 'referee']
    return points, (players or list(points.values())) + ball


def draw_map(frame, links, style, root=Path('.')):
    """Top-down view of the local ground map: x to the right, away from the camera upwards; no pitch markings."""
    view, colours, path = style['map'], style['colours'], root / style['font']
    width, height, margin = view['width'], view['height'], view['margin_m']
    canvas = np.full((height, width, 3), colours['background'], np.uint8)
    size = max(14, round(max(width, height) * style['text_per_1000'] / 1000))
    line = max(2, round(max(width, height) * style['line_per_1000'] / 1000))
    top, bottom, side = int(3 * size), int(4 * size), int(1.5 * size)
    small = int(0.8 * size)
    items = [(text, (side, size // 3 + i * int(1.2 * small)), small, tuple(colours['text']), None)
             for i, text in enumerate(wrap(view['note'], small, width - 2 * side, path))]
    points, every = map_points(frame)
    if not every:
        items.append(('ground map not usable: no player could be placed', (side, height // 2), size,
                      tuple(colours['text']), None))
        write(canvas, items, path)
        return canvas
    xs, ys = [p[0] for p in every], [p[1] for p in every]
    low, high = (min(xs) - margin, min(ys) - margin), (max(xs) + margin, max(ys) + margin)
    rooms = (width - 2 * side, height - top - bottom)
    scale = min(rooms[0] / (high[0] - low[0]), rooms[1] / (high[1] - low[1]))
    shift = [(room - (high[k] - low[k]) * scale) / 2 for k, room in enumerate(rooms)]
    to_px = lambda p: (int(side + shift[0] + (p[0] - low[0]) * scale), int(top + shift[1] + (high[1] - p[1]) * scale))
    outside = [i for i, p in points.items() if not (0 <= to_px(p)[0] < width and top <= to_px(p)[1] < height - bottom)]
    points = {i: p for i, p in points.items() if i not in outside}
    for a, b, kind in links:
        if a in points and b in points:
            connect(canvas, to_px(points[a]), to_px(points[b]), kind, style, line)
    radius = max(8, size // 2)
    for p in frame['players']:
        if p['id'] in points:
            cv2.circle(canvas, to_px(points[p['id']]), radius, colour(p, colours), -1, cv2.LINE_AA)
            cv2.circle(canvas, to_px(points[p['id']]), radius, (0, 0, 0), 2, cv2.LINE_AA)
            x, y = to_px(points[p['id']])
            items.append((f'P{p["id"]}', (x + radius + 4, y - size), size, tuple(colours['text']), None))
    if frame['ball'] is not None:
        cv2.circle(canvas, to_px(frame['ball']), max(5, radius // 2), tuple(colours['ball']), -1, cv2.LINE_AA)
        cv2.circle(canvas, to_px(frame['ball']), max(5, radius // 2), (0, 0, 0), 2, cv2.LINE_AA)
    metres = bar_length((width - 2 * side) / scale)
    x0, y0 = side, height - int(1.5 * size)
    cv2.line(canvas, (x0, y0), (x0 + int(metres * scale), y0), tuple(colours['text']), line)
    for x in (x0, x0 + int(metres * scale)):
        cv2.line(canvas, (x, y0 - size // 2), (x, y0 + size // 2), tuple(colours['text']), line)
    items.append((f'{metres} m', (x0 + int(metres * scale) + size // 2, y0 - int(0.6 * size)), size,
                  tuple(colours['text']), None))
    items.append(('camera side', (width // 2 - 3 * size, height - int(1.9 * size)), size, tuple(colours['text']), None))
    unplaced = ' '.join(f'P{p["id"]}' for p in frame['players'] if p['position'] is None)
    away = ' '.join(f'P{i}' for i in outside)
    missing = '; '.join(t for t in (unplaced and f'not on the map: {unplaced}', away and f'outside the view: {away}')
                        if t)
    if missing:
        items.append((missing, (width // 2 + 4 * size, height - int(1.9 * size)), small, tuple(colours['text']), None))
    write(canvas, items, path)
    return canvas


def table_rows(frame, texts):
    """One row per player: tag, team, role and the text."""
    return [dict(tag=f'P{p["id"]}', team=p['team'] or '', role=p['role'], text=texts.get(p['id'], ''))
            for p in frame['players']]


def wrap(text, size, width, path):
    lines, current = [], ''
    for word in text.split():
        trial = f'{current} {word}'.strip()
        if current and text_width(trial, size, path) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + [current] if current else lines or ['']


def draw_table(frame, texts, style, root=Path('.')):
    """Table as a picture: tag on the team colour, team, then the text, wrapped."""
    colours, path, width = style['colours'], root / style['font'], style['table']['width']
    size = max(14, round(width * style['text_per_1000'] / 1000))
    step, columns = int(1.5 * size), (size, int(5 * size), int(11 * size))
    rows, items, y = table_rows(frame, texts), [], size
    items.append(('tag', (columns[0], y), size, tuple(colours['text']), None))
    items.append(('team', (columns[1], y), size, tuple(colours['text']), None))
    items.append(('suggestion', (columns[2], y), size, tuple(colours['text']), None))
    y += step + size // 2
    for p, row in zip(frame['players'], rows):
        items.append((row['tag'], (columns[0], y), size, ink(colour(p, colours)), colour(p, colours)))
        items.append((row['team'] or ('referee' if p['role'] == 'referee' else '-'), (columns[1], y), size,
                      tuple(colours['text']), None))
        for text in wrap(row['text'], size, width - columns[2] - size, path):
            items.append((text, (columns[2], y), size, tuple(colours['text']), None))
            y += step
    canvas = np.full((y + size, width, 3), colours['background'], np.uint8)
    write(canvas, items, path)
    return canvas
