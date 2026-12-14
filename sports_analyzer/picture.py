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
import yaml

from .analytics import feet, holder
from .depth_speed import box_depths
from .teams import grass_hue, shirt_feature, small_group, split_teams, track_features

TEAMS = ('left', 'right')
# Scale bar lengths in metres; the longest up to a quarter of the shown width is used.
BARS = (1, 2, 5, 10, 20, 50)
# Kinds of the suggestions that mark the ball holder.
HOLDER_KINDS = ('pass', 'protect', 'carry_or_pass')


def detect(detector, image_path, imgsz, confidence):
    """(label, xyxy, score) of every box of one picture from a sports_analyzer.inference.Detector."""
    boxes, _ = detector.predict(Path(image_path), imgsz, confidence)
    return [(b.label, tuple(b.xyxy), b.score) for b in boxes]


def sort_boxes(boxes, roles, ball_label, confidence, ball_confidence=None):
    """Person boxes (role, xyxy) from left to right at or above the confidence and the best ball box or None at or
    above ball_confidence (default: the confidence)."""
    ball_confidence = confidence if ball_confidence is None else ball_confidence
    people = sorted(((roles[l], tuple(map(float, x))) for l, x, s in boxes if l in roles and s >= confidence),
                    key=lambda b: (b[1][0], b[1][1]))
    balls = [(s, tuple(map(float, x))) for l, x, s in boxes if l == ball_label and s >= ball_confidence]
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
    people, ball_box = sort_boxes(boxes, settings['roles'], settings['ball_label'], settings['confidence'],
                                  settings.get('ball_confidence'))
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


def link_colour(kind, style):
    return tuple(style['links'].get(kind, style['links']['default']))


def dashes(start, end, step):
    """(start, end) of the dashes of a line: `step` pixels long with gaps of 0.6 steps."""
    length = math.dist(start, end)
    point = lambda t: tuple(int(round(a + (b - a) * min(t, length) / length)) for a, b in zip(start, end))
    return [(point(k * 1.6 * step), point(k * 1.6 * step + step)) for k in range(math.ceil(length / (1.6 * step)))]


def connect(canvas, start, end, kind, style, line):
    """Line between two points in the colour of the link kind over an edge of the opposite brightness: an arrow for the
    kinds listed under arrows, thinner and dashed for the kinds listed under dashed, else plain."""
    dashed = kind in style.get('dashed', ())
    width = max(1, line // 2) if dashed else line
    tip = min(0.3, 6 * line / max(math.dist(start, end), 1))
    shade = link_colour(kind, style)
    for colour, thick in ((ink(shade), width + 2), (shade, width)):
        if dashed:
            for a, b in dashes(start, end, 4 * line):
                cv2.line(canvas, a, b, colour, thick, cv2.LINE_AA)
        elif kind in style['arrows']:
            cv2.arrowedLine(canvas, start, end, colour, thick, cv2.LINE_AA, tipLength=tip)
        else:
            cv2.line(canvas, start, end, colour, thick, cv2.LINE_AA)


def ball_holder(links, kinds=None):
    """Id of the ball holder: by its kind in the suggestions, else the start of a pass or the end of a press link."""
    found = [i for i, kind in (kinds or {}).items() if kind in HOLDER_KINDS]
    return found[0] if found else next((a if k == 'pass' else b for a, b, k in links if k in ('pass', 'press')), None)


def link_kinds(links, style):
    """Kinds of the links, in the order of the link names of the style, unnamed kinds last."""
    names = list(style.get('link_names') or {})
    return sorted({k for _, _, k in links}, key=lambda k: (names.index(k) if k in names else len(names), k))


def link_key(canvas, kinds, holder, origin, size, line, style, path):
    """Line samples with their names from origin (x, y) to the right, drawn in place; text items for write."""
    (x, y), items, names = origin, [], style.get('link_names') or {}
    middle, text = y + int(0.6 * size), tuple(style['colours']['text'])
    for kind in kinds:
        connect(canvas, (x, middle), (x + 3 * size, middle), kind, style, line)
        items.append((names.get(kind, kind), (x + int(3.4 * size), y), size, text, None))
        x += int(3.4 * size + text_width(names.get(kind, kind), size, path) + 1.4 * size)
    if holder:
        cv2.rectangle(canvas, (x, y + size // 8), (x + int(0.7 * size), y + int(1.1 * size)),
                      tuple(style['colours']['ball']), max(2, line // 2 * 2), cv2.LINE_AA)
        items.append(('ball holder', (x + int(1.1 * size), y), size, text, None))
    return items


def tag_size(text, size, path):
    """(width, height) of a tag with its background, and the offset of the text in it."""
    left, top, right, bottom = font(path, size).getbbox(text)
    pad = max(2, size // 6)
    return (right - left + 2 * pad, bottom - top + 2 * pad), (pad - left, pad - top)


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def spots(anchor, size, gap, rings):
    """(ring, rectangle) of a tag of size (w, h) above, below, right and left of an anchor rectangle, ring by ring."""
    (x1, y1, x2, y2), (w, h) = anchor, size
    cx, cy = (x1 + x2 - w) / 2, (y1 + y2 - h) / 2
    for k in range(rings):
        d = gap + k * h
        for x, y in ((cx, y1 - d - h), (cx, y2 + d), (x2 + d, cy), (x1 - d - w, cy)):
            yield k, (x, y, x + w, y + h)


def place_tags(anchors, sizes, bounds, blocked=(), first=None, gap=2, rings=4):
    """Greedy tag rectangles, one per anchor rectangle, anchor `first` (an index) first, then from the top: the spot
    inside the bounds over no placed tag, then the nearest ring, then the fewest pixels over other anchors and blocked
    rectangles. (rectangle, ring) per anchor; ring 0 touches its anchor."""
    order = sorted(range(len(anchors)), key=lambda i: (i != first, anchors[i][1], anchors[i][0]))
    placed, out = [], [None] * len(anchors)
    for i in order:
        others = [a for j, a in enumerate(anchors) if j != i] + list(blocked)

        def cost(spot):
            k, r = spot
            inside = bounds[0] <= r[0] and bounds[1] <= r[1] and r[2] <= bounds[2] and r[3] <= bounds[3]
            cover = sum(overlap(r, a) for a in others)
            return not inside, sum(overlap(r, t) for t in placed), k + (cover > 0), cover

        k, rect = min(spots(anchors[i], sizes[i], gap, rings), key=cost)
        placed.append(rect)
        out[i] = tuple(int(round(v)) for v in rect), k
    return out


def leader(canvas, anchor, rect, colour, width):
    """Thin line from the middle of a tag to the nearest point of its anchor rectangle."""
    mx, my = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
    near = int(min(max(mx, anchor[0]), anchor[2])), int(min(max(my, anchor[1]), anchor[3]))
    cv2.line(canvas, (mx, my), near, colour, width, cv2.LINE_AA)


def tags(canvas, labels, anchors, bounds, blocked, first, size, line, path, backgrounds, leaders):
    """Tags (text) placed next to their anchors with a leader line when moved away; text items for write."""
    shapes = [tag_size(t, size, path) for t in labels]
    found = place_tags(anchors, [s for s, _ in shapes], bounds, blocked, first, line)
    items = []
    for text, anchor, (_, (ox, oy)), (rect, ring), back, lead in zip(labels, anchors, shapes, found, backgrounds,
                                                                    leaders):
        if ring:
            leader(canvas, anchor, rect, lead, max(1, line // 2))
        items.append((text, (rect[0] + ox, rect[1] + oy), size, ink(back), back))
    return items


def legend(frame):
    count = lambda test: sum(map(test, frame['players']))
    return [('left team', 'left', count(lambda p: p['team'] == 'left' and p['role'] != 'referee')),
            ('right team', 'right', count(lambda p: p['team'] == 'right' and p['role'] != 'referee')),
            ('no team', 'none', count(lambda p: p['team'] not in TEAMS and p['role'] != 'referee')),
            ('referee', 'referee', count(lambda p: p['role'] == 'referee')),
            ('ball', 'ball', int(frame['ball_box'] is not None))]


def legend_band(frame, width, size, style, path, kinds=(), holder=False, line=2):
    """Dark band with the colour legend, the line legend of the link kinds drawn and the notes of the frame."""
    colours, items, x, y, step = style['colours'], [], size, size // 2, int(1.7 * size)
    for name, key, n in legend(frame):
        text = f'{name}: {n}'
        items.append((text, (x, y), size, ink(colours[key]), colours[key]))
        x += int(text_width(text, size, path) + 1.5 * size)
    keyed = bool(kinds or holder)
    notes = wrap(f'notes: {"; ".join(frame["notes"]) or "nothing missing"}', size, width - 2 * size, path)
    band = np.full((y + step * (1 + keyed + len(notes)), width, 3), colours['background'], np.uint8)
    if keyed:
        items += link_key(band, kinds, holder, (size, y + step), size, line, style, path)
    items += [(t, (size, y + step * (1 + keyed + k)), size, tuple(colours['text']), None) for k, t in enumerate(notes)]
    write(band, items, path)
    return band


def scale_up(image, min_width):
    factor = math.ceil(min_width / image.shape[1]) if image.shape[1] < min_width else 1
    return (cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC) if factor > 1
            else image.copy()), factor


def sizes(canvas, style):
    side = max(canvas.shape[:2])
    return max(2, round(side * style['line_per_1000'] / 1000)), max(14, round(side * style['text_per_1000'] / 1000))


def draw_picture(image, frame, links, style, root=Path('.'), holder=None):
    """The picture with each box in its team colour and a tag P<id> next to it, the ball ringed, the ball holder boxed
    in the ball colour, links in the style of their kind, and a band with the colour and line legend."""
    canvas, factor = scale_up(image, style['min_width'])
    line, size = sizes(canvas, style)
    path, colours = root / style['font'], style['colours']
    boxes = {p['id']: tuple(int(round(v * factor)) for v in p['box']) for p in frame['players']}
    for p in sorted(frame['players'], key=lambda p: p['team'] in TEAMS):
        x1, y1, x2, y2 = boxes[p['id']]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour(p, colours), line, cv2.LINE_AA)
    if holder in boxes:
        x1, y1, x2, y2 = boxes[holder]
        cv2.rectangle(canvas, (x1 - 2 * line, y1 - 2 * line), (x2 + 2 * line, y2 + 2 * line), tuple(colours['ball']),
                      2 * line, cv2.LINE_AA)
    for a, b, kind in links:
        if a in boxes and b in boxes:
            connect(canvas, *(tuple(int(round(v)) for v in feet(boxes[i])[0]) for i in (a, b)), kind, style, line)
    blocked = []
    if frame['ball_box']:
        x1, y1, x2, y2 = (v * factor for v in frame['ball_box'])
        radius, middle = int(max(x2 - x1, y2 - y1) / 2 + 3 * line), (int((x1 + x2) / 2), int((y1 + y2) / 2))
        cv2.circle(canvas, middle, radius, tuple(colours['ball']), line, cv2.LINE_AA)
        blocked.append((middle[0] - radius, middle[1] - radius, middle[0] + radius, middle[1] + radius))
    ids = [p['id'] for p in frame['players']]
    shades = [colour(p, colours) for p in frame['players']]
    write(canvas, tags(canvas, [f'P{i} ball' if i == holder else f'P{i}' for i in ids], [boxes[i] for i in ids],
                       (0, 0, canvas.shape[1], canvas.shape[0]), blocked, ids.index(holder) if holder in ids else None,
                       size, line, path, shades, shades), path)
    band = legend_band(frame, canvas.shape[1], size, style, path, link_kinds([l for l in links if l[0] in boxes and
                                                                               l[1] in boxes], style),
                       holder in boxes, line)
    return np.vstack([canvas, band])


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


@lru_cache(maxsize=None)
def space_settings(path):
    """Rule settings of sports_analyzer.space from a configs/space.yaml file, read once per path."""
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    return import_module('sports_analyzer.space').settings_from(config)


def space_of(frame, style, root, moving):
    """Space control of the placed players with the cell size added, None with the setting off or fewer than two
    teams; `moving` uses the velocities (clip mode), else distances only."""
    if not style.get('space'):
        return None
    settings = space_settings(str(Path(root) / style['space_config']))
    found = import_module('sports_analyzer.space').space_control(frame, settings, moving)
    return dict(found, cell=settings['cell_m']) if len(found['teams']) == 2 and found['owner'].size else None


def space_tones(style):
    """BGR tone per team, the team colour at space_share over the background, and the contested tone."""
    colours, share = style['colours'], style['space_share']
    back = np.array(colours['background'], float)
    blend = lambda c: tuple(int(round(v)) for v in back * (1 - share) + np.array(c, float) * share)
    return dict({t: blend(colours[t]) for t in TEAMS}, contested=tuple(style['space_contested']))


def space_layer(canvas, found, to_px, bounds, style):
    """Each cell of a space control result in the tone of the team first there, contested cells in the contested tone,
    upscaled with soft edges and painted over the plain background inside bounds (x0, y0, x1, y1), in place."""
    tones, (x, y), half = space_tones(style), (found['x'], found['y']), found['cell'] / 2
    palette = np.array([tones[found['teams'][0]], tones[found['teams'][1]], tones['contested']], np.uint8)
    (left, top), (right, bottom) = to_px((x[0] - half, y[-1] + half)), to_px((x[-1] + half, y[0] - half))
    if right <= left or bottom <= top:
        return
    cells = palette[np.where(found['owner'] < 0, 2, found['owner'])][::-1]
    layer = cv2.resize(cells, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
    x0, y0 = max(left, bounds[0], 0), max(top, bounds[1], 0)
    x1, y1 = min(right, bounds[2], canvas.shape[1]), min(bottom, bounds[3], canvas.shape[0])
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = layer[y0 - top:y1 - top, x0 - left:x1 - left]


def space_words(found):
    """(tone key, text) of the numbers line: share of the map per team and contested, or why there is none."""
    if found is None:
        return [(None, 'space: not shown, fewer than two teams on the map')]
    shares = [(t, f'{t} {found["shares"][t]:.0%}') for t in found['teams']]
    how = 'with movement' if found['moving'] else 'by distance only'
    return [(None, 'space, first there:'), *shares, ('contested', f'contested {found["contested"]:.0%}'),
            (None, f'({how}; visible players only)')]


def space_key(canvas, found, origin, width, size, style, path, rows=1):
    """Numbers line of the space map from origin: a swatch in the map tone before each share; with rows=2 the part in
    brackets moves to a second row when the line does not fit; text shrinks until each row fits. Swatches drawn in
    place; text items for write."""
    words, tones, text = space_words(found), space_tones(style), tuple(style['colours']['text'])
    span = lambda part, s: sum(int(text_width(t, s, path) + 0.6 * s) + (int(1.2 * s) if k else 0) for k, t in part)
    lines = [words[:-1], words[-1:]] if rows > 1 and len(words) > 1 and span(words, size) > width else [words]
    items, step = [], int(1.2 * size)
    for row, part in enumerate(lines):
        (x, y), shown = origin, size
        y += row * step
        while shown > 10 and span(part, shown) > width:
            shown -= 1
        for key, piece in part:
            if key:
                box = (x, y + shown // 8), (x + int(0.9 * shown), y + int(1.05 * shown))
                cv2.rectangle(canvas, *box, tones[key], -1)
                cv2.rectangle(canvas, *box, tuple(style['colours']['header']), 1)
                x += int(1.2 * shown)
            items.append((piece, (x, y), shown, text, None))
            x += int(text_width(piece, shown, path) + 0.6 * shown)
    return items


def draw_map(frame, links, style, root=Path('.'), holder=None, moving=False):
    """Top-down view of the local ground map: x to the right, away from the camera upwards; no pitch markings. With
    the space setting the background shows the team first at each spot, by distance or with `moving` velocities."""
    view, colours, path = style['map'], style['colours'], root / style['font']
    width, height, margin = view['width'], view['height'], view['margin_m']
    canvas = np.full((height, width, 3), colours['background'], np.uint8)
    size = max(14, round(max(width, height) * style['text_per_1000'] / 1000))
    line = max(2, round(max(width, height) * style['line_per_1000'] / 1000))
    side, small, text = int(1.5 * size), int(0.8 * size), tuple(colours['text'])
    note = wrap(view['note'], small, width - 2 * side, path)
    items = [(t, (side, size // 3 + i * int(1.2 * small)), small, text, None) for i, t in enumerate(note)]
    space_y = size // 3 + len(note) * int(1.2 * small)
    key_y = space_y + bool(style.get('space')) * int(1.2 * small) + size // 3
    top, bottom = key_y + 2 * size, int(4 * size)
    points, every = map_points(frame)
    if not every:
        items.append(('ground map not usable: no player could be placed', (side, height // 2), size, text, None))
        write(canvas, items, path)
        return canvas
    xs, ys = [p[0] for p in every], [p[1] for p in every]
    low, high = (min(xs) - margin, min(ys) - margin), (max(xs) + margin, max(ys) + margin)
    rooms = (width - 2 * side, height - top - bottom)
    scale = min(rooms[0] / (high[0] - low[0]), rooms[1] / (high[1] - low[1]))
    shift = [(room - (high[k] - low[k]) * scale) / 2 for k, room in enumerate(rooms)]
    to_px = lambda p: (int(side + shift[0] + (p[0] - low[0]) * scale), int(top + shift[1] + (high[1] - p[1]) * scale))
    if style.get('space'):
        found = space_of(frame, style, root, moving)
        if found:
            space_layer(canvas, found, to_px, (0, key_y + int(1.4 * small), width, height - int(2.2 * size)), style)
        items += space_key(canvas, found, (side, space_y), width - 2 * side, small, style, path)
    outside = [i for i, p in points.items() if not (0 <= to_px(p)[0] < width and top <= to_px(p)[1] < height - bottom)]
    points = {i: to_px(p) for i, p in points.items() if i not in outside}
    shown = [l for l in links if l[0] in points and l[1] in points]
    for a, b, kind in shown:
        connect(canvas, points[a], points[b], kind, style, line)
    if shown or holder in points:
        items += link_key(canvas, link_kinds(shown, style), holder in points, (side, key_y), small, line, style, path)
    radius, placed = max(8, size // 2), [p for p in frame['players'] if p['id'] in points]
    for p in placed:
        cv2.circle(canvas, points[p['id']], radius, colour(p, colours), -1, cv2.LINE_AA)
        cv2.circle(canvas, points[p['id']], radius, (0, 0, 0), 2, cv2.LINE_AA)
        if p['id'] == holder:
            cv2.circle(canvas, points[p['id']], radius + line + 2, tuple(colours['ball']), line, cv2.LINE_AA)
    blocked = []
    if frame['ball'] is not None:
        (x, y), r = to_px(frame['ball']), max(5, radius // 2)
        cv2.circle(canvas, (x, y), r, tuple(colours['ball']), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), r, (0, 0, 0), 2, cv2.LINE_AA)
        blocked.append((x - r, y - r, x + r, y + r))
    ids = [p['id'] for p in placed]
    dots = [(x - radius, y - radius, x + radius, y + radius) for x, y in (points[i] for i in ids)]
    items += tags(canvas, [f'P{i} ball' if i == holder else f'P{i}' for i in ids], dots,
                  (0, key_y + int(1.4 * small), width, height - int(2.2 * size)), blocked,
                  ids.index(holder) if holder in ids else None, size, line, path,
                  [tuple(colours['background'])] * len(ids), [tuple(colours['referee'])] * len(ids))
    metres = bar_length((width - 2 * side) / scale)
    x0, y0 = side, height - int(1.5 * size)
    cv2.line(canvas, (x0, y0), (x0 + int(metres * scale), y0), text, line)
    for x in (x0, x0 + int(metres * scale)):
        cv2.line(canvas, (x, y0 - size // 2), (x, y0 + size // 2), text, line)
    items.append((f'{metres} m', (x0 + int(metres * scale) + size // 2, y0 - int(0.6 * size)), size, text, None))
    items.append(('camera side', (width // 2 - 3 * size, height - int(1.9 * size)), size, text, None))
    unplaced = ' '.join(f'P{p["id"]}' for p in frame['players'] if p['position'] is None)
    away = ' '.join(f'P{i}' for i in outside)
    missing = '; '.join(t for t in (unplaced and f'not on the map: {unplaced}', away and f'outside the view: {away}')
                        if t)
    if missing:
        items.append((missing, (width // 2 + 4 * size, height - int(1.9 * size)), small, text, None))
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


def table_groups(frame, holder=None):
    """(title, players) groups: the team of the ball holder with the holder first, the other team, players without a
    team, referees; without a holder team left and team right."""
    field = [p for p in frame['players'] if p['role'] != 'referee']
    first = next((p for p in field if p['id'] == holder), None)
    side = first['team'] if first and first['team'] in TEAMS else None
    groups = [('ball holder', [first])] if first and side is None else []
    for team in ([side] + [t for t in TEAMS if t != side] if side else TEAMS):
        state = '' if side is None else ', with the ball' if team == side else ', without the ball'
        groups.append((f'team {team}{state}', [first] * (team == side) +
                       [p for p in field if p['team'] == team and p is not first]))
    groups += [('no team', [p for p in field if p['team'] not in TEAMS and p is not first]),
               ('referees', [p for p in frame['players'] if p['role'] == 'referee'])]
    return [(title, people) for title, people in groups if people]


def chip(kind):
    return kind.replace('_', ' ')


def table_blocks(frame, texts, kinds, holder, size, width, style, path):
    """(height, items with y from the block top, rule above, people) of a header per group, a row per player and one
    line with the referee tags."""
    colours, groups, kinds = style['colours'], table_groups(frame, holder), kinds or {}
    label = lambda p: f'P{p["id"]} ball' if p['id'] == holder else f'P{p["id"]}'
    people = [p for title, group in groups if title != 'referees' for p in group]
    x_chip = size // 2 + int(max((text_width(label(p), size, path) for p in people), default=0) + size)
    found = [chip(kinds[p['id']]) for p in people if p['id'] in kinds]
    x_text = x_chip + (int(max(text_width(c, size, path) for c in found) + size) if found else 0)
    step, row, head, header, blocks = int(1.2 * size), int(1.45 * size), int(1.8 * size), tuple(colours['header']), []
    for title, group in groups:
        items, x = [(title, (size // 2, int(0.45 * size)), size, header, None)], int(size // 2 + 1.5 * size)
        if title == 'referees':
            x += int(text_width(title, size, path))
            for p in group:
                items.append((label(p), (x, int(0.45 * size)), size, ink(colour(p, colours)), colour(p, colours)))
                x += int(text_width(label(p), size, path) + size)
            blocks.append((head, items, True, len(group)))
            continue
        blocks.append((head, items, True, 0))
        for p in group:
            lines, shade = wrap(texts.get(p['id'], ''), size, width - x_text - size // 2, path), colour(p, colours)
            items = [(label(p), (size // 2, 0), size, ink(shade), shade)]
            if p['id'] in kinds:
                back = tuple(style['chips'].get(kinds[p['id']], style['chips']['default']))
                items.append((chip(kinds[p['id']]), (x_chip, 0), size, ink(back), back))
            items += [(t, (x_text, k * step), size, tuple(colours['text']), None) for k, t in enumerate(lines)]
            blocks.append((row + (len(lines) - 1) * step, items, False, 1))
    return blocks


def draw_table(frame, texts, style, root=Path('.'), kinds=None, holder=None, box=None):
    """Table as a picture, grouped: ball holder, its team, the other team, no team, referees. Per player the tag on the
    team colour, the kind as a chip when kinds {id: kind} are given, then the text, wrapped. `box` (width, height)
    takes the largest text size of the slide table sizes that fits; rows that still do not fit are counted at the end.
    """
    colours, path = style['colours'], root / style['font']
    if box:
        (width, height), (big, low) = box, style['slide']['table_size']
        for size in range(big, low - 1, -1):
            blocks = table_blocks(frame, texts, kinds, holder, size, width, style, path)
            if sum(b[0] for b in blocks) + size <= height:
                break
    else:
        width = style['table']['width']
        size = max(14, round(width * style['text_per_1000'] / 1000))
        blocks = table_blocks(frame, texts, kinds, holder, size, width, style, path)
        height = sum(b[0] for b in blocks) + size
    canvas = np.full((height, width, 3), colours['background'], np.uint8)
    items, y = [], size // 2
    room = height - size // 2 - (0 if sum(b[0] for b in blocks) + size <= height else int(1.6 * size))
    for n, (h, block, rule, _) in enumerate(blocks):
        if y + h > room:
            more = f'not shown, see table.csv: {sum(b[3] for b in blocks[n:])} more people'
            items.append((more, (size // 2, y), size, tuple(colours['text']), None))
            break
        if rule and n:
            cv2.line(canvas, (size // 2, y + size // 6), (width - size // 2, y + size // 6), tuple(colours['header']),
                     1, cv2.LINE_AA)
        items += [(t, (x, y + dy), s, c, b) for t, (x, dy), s, c, b in block]
        y += h
    write(canvas, items, path)
    return canvas


def fit(image, width, height):
    """Image scaled to fit width x height, sides kept in ratio."""
    factor = min(width / image.shape[1], height / image.shape[0])
    shape = max(1, round(image.shape[1] * factor)), max(1, round(image.shape[0] * factor))
    return cv2.resize(image, shape, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)


def fit_size(text, size, width, path, low=12):
    """Largest text size up to `size` at which the text fits the width."""
    while size > low and text_width(text, size, path) > width:
        size -= 1
    return size


def draw_slide(image, frame, texts, links, style, kinds=None, title='', credit='', root=Path('.')):
    """One 16:9 slide: the marked picture on the left, the top-down map over the grouped table on the right, a title
    line at the top and a credit line at the bottom. `kinds` {id: kind} adds the kind chips to the table."""
    slide, colours, path = style['slide'], style['colours'], root / style['font']
    width, height, gap = slide['width'], slide['height'], slide['margin']
    canvas = np.full((height, width, 3), colours['background'], np.uint8)
    holder = ball_holder(links, kinds)
    top, bottom = gap + int(1.5 * slide['title_size']), height - gap - int(1.5 * slide['credit_size'])
    picture = fit(draw_picture(image, frame, links, style, root, holder), int(width * slide['left']) - gap,
                  bottom - top)
    canvas[top:top + picture.shape[0], gap:gap + picture.shape[1]] = picture
    x0 = 2 * gap + picture.shape[1]
    across, high = width - gap - x0, int((bottom - top) * slide['map_share'])
    view = dict(style, map=dict(style['map'], width=across, height=high),
                text_per_1000=slide['map_text'] * 1000 / max(across, high))
    canvas[top:top + high, x0:x0 + across] = draw_map(frame, links, view, root, holder)
    cv2.rectangle(canvas, (x0, top), (x0 + across - 1, top + high - 1), tuple(colours['header']), 1)
    rest = bottom - top - high - gap
    canvas[top + high + gap:bottom, x0:x0 + across] = draw_table(frame, texts, style, root, kinds, holder,
                                                                 (across, rest))
    write(canvas, [(title, (gap, gap), fit_size(title, slide['title_size'], width - 2 * gap, path),
                    tuple(colours['text']), None),
                   (credit, (gap, bottom + gap // 2), fit_size(credit, slide['credit_size'], width - 2 * gap, path),
                    tuple(colours['header']), None)], path)
    return canvas
