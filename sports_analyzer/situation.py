"""Pressure and space per player and the team picture on one frame of positions in metres.

A frame is the pitch-mode frame of sports_analyzer.analytics: dict(frame, ball, players), each player dict(id, team,
role, position). Any common ground frame works: distances are what count; directions, width (y extent), depth
(x extent) and centroid are in the axes of the frame given. The source of the positions plays no part.
"""
import math

import numpy as np

from .analytics import holder

LABELS = ('under_pressure', 'marked', 'free')
FIELD = ('player', 'goalkeeper')
SHAPE_KEYS = ('width', 'depth', 'spread')
RULE_KEYS = ('pressure_m', 'marked_m', 'space_steps_m', 'directions', 'ball_m', 'holder_m', 'min_team')


def placed(frame, roles=FIELD):
    """Players with a team, a role in `roles` and a position."""
    return [p for p in frame['players']
            if p.get('team') is not None and p['role'] in roles and p.get('position') is not None]


def label(distance, pressure, marked):
    """under_pressure with the nearest opponent within `pressure` metres, marked within `marked`, else free."""
    if distance is not None and distance <= pressure:
        return 'under_pressure'
    return 'marked' if distance is not None and distance <= marked else 'free'


def directions(count):
    """`count` unit vectors, the first along +x, counter-clockwise."""
    angles = 2 * math.pi * np.arange(count) / count
    return np.column_stack([np.cos(angles), np.sin(angles)])


def open_space(point, opponents, marked, steps, count):
    """Move (dx, dy) and its length to the nearest spot whose nearest opponent is farther than `marked` metres.

    Spots lie on rings of the `steps` radii in `count` directions; on the first ring with an open spot the one
    farthest from the opponents wins. (0, 0) and 0 when the point itself is open, None and None without an open spot.
    """
    point, opponents = np.asarray(point, float), np.asarray(opponents, float).reshape(-1, 2)
    if not len(opponents) or np.linalg.norm(opponents - point, axis=1).min() > marked:
        return (0.0, 0.0), 0.0
    unit = directions(count)
    for step in steps:
        spots = point + step * unit
        gap = np.linalg.norm(spots[:, None] - opponents[None], axis=2).min(axis=1)
        if (gap > marked).any():
            move = step * unit[int(np.argmax(np.where(gap > marked, gap, -np.inf)))]
            return (float(move[0]), float(move[1])), float(step)
    return None, None


def player_situations(frame, rule):
    """{id: dict(team, role, nearest, distance, pressure, label, space, step)} of every placed player.

    nearest is the id of the nearest opponent and distance its distance (None without an opponent), pressure the
    count of opponents within pressure_m; space and step come from open_space.
    """
    people = placed(frame)
    xy = np.array([p['position'][:2] for p in people], float).reshape(-1, 2)
    teams = np.array([p['team'] for p in people], object)
    out = {}
    for i, p in enumerate(people):
        others = np.flatnonzero(teams != p['team'])
        gaps = np.linalg.norm(xy[others] - xy[i], axis=1)
        nearest, distance = (people[others[int(np.argmin(gaps))]]['id'], float(gaps.min())) if len(others) else \
            (None, None)
        space, step = open_space(xy[i], xy[others], rule['marked_m'], rule['space_steps_m'], rule['directions'])
        out[p['id']] = dict(team=p['team'], role=p['role'], nearest=nearest, distance=distance,
                            pressure=int((gaps <= rule['pressure_m']).sum()),
                            label=label(distance, rule['pressure_m'], rule['marked_m']), space=space, step=step)
    return out


def unmarked(situations, team=None):
    """(id, nearest defender, distance) of the free players of `team` (all teams when None), sorted by id."""
    return sorted(((k, s['nearest'], s['distance']) for k, s in situations.items()
                   if s['label'] == 'free' and (team is None or s['team'] == team)), key=lambda r: r[0])


def attacking(frame, radius):
    """Team of the ball holder (analytics.holder within `radius` metres); None without one."""
    if frame.get('ball') is None or (found := holder(frame, radius)) is None:
        return None
    return next((p['team'] for p in frame['players'] if p['id'] == found), None)


def around_ball(frame, radius):
    """{team: placed players within `radius` metres of the ball} over the teams in the frame; None without a ball."""
    ball, people = frame.get('ball'), placed(frame)
    if ball is None:
        return None
    counts = {t: 0 for t in sorted({p['team'] for p in people})}
    for p in people:
        counts[p['team']] += math.hypot(p['position'][0] - ball[0], p['position'][1] - ball[1]) <= radius
    return counts


def team_shape(frame, minimum):
    """{team: dict(players, width, depth, spread, centroid)} of the outfield players, teams with `minimum` or more.

    width is the y extent, depth the x extent, spread the mean distance between teammates.
    """
    out, outfield = {}, placed(frame, ('player',))
    for team in sorted({p['team'] for p in outfield}):
        xy = np.array([p['position'][:2] for p in outfield if p['team'] == team], float)
        if len(xy) < minimum:
            continue
        pairs = np.linalg.norm(xy[:, None] - xy[None], axis=2)[np.triu_indices(len(xy), 1)]
        out[team] = dict(players=len(xy), width=float(np.ptp(xy[:, 1])), depth=float(np.ptp(xy[:, 0])),
                         spread=float(pairs.mean()), centroid=tuple(float(v) for v in xy.mean(axis=0)))
    return out


def situation(frame, rule):
    """Players, attacking team, unmarked players per team, players around the ball and team shapes of one frame."""
    players = player_situations(frame, rule)
    teams = sorted({s['team'] for s in players.values()})
    return dict(frame=frame.get('frame'), players=players, attacking=attacking(frame, rule['holder_m']),
                unmarked={t: unmarked(players, t) for t in teams}, around_ball=around_ball(frame, rule['ball_m']),
                teams=team_shape(frame, rule['min_team']))


def angle(a, b):
    """Angle in degrees between two vectors."""
    cos = (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def space_state(s):
    """none without an open spot, here when already open, move otherwise."""
    return 'none' if s['step'] is None else 'here' if s['step'] == 0 else 'move'


def compare(truth, other, max_angle=45.0):
    """Counts and errors of `other` against `truth` (two outputs of situation) over what both have."""
    counts = dict(players=0, label_same=0, nearest_n=0, nearest_same=0, pressure_same=0, pressure_within1=0,
                  space_same=0, direction_n=0, direction_same=0, attacking_n=0, attacking_same=0, ball_n=0,
                  ball_same=0)
    confusion, errors = {}, {k: [] for k in (*SHAPE_KEYS, 'centroid')}
    for key, a in truth['players'].items():
        b = other['players'].get(key)
        if b is None:
            continue
        counts['players'] += 1
        counts['label_same'] += a['label'] == b['label']
        confusion[a['label'], b['label']] = confusion.get((a['label'], b['label']), 0) + 1
        if a['nearest'] is not None and b['nearest'] is not None:
            counts['nearest_n'] += 1
            counts['nearest_same'] += a['nearest'] == b['nearest']
        counts['pressure_same'] += a['pressure'] == b['pressure']
        counts['pressure_within1'] += abs(a['pressure'] - b['pressure']) <= 1
        state_a, state_b = space_state(a), space_state(b)
        counts['space_same'] += state_a == state_b
        if state_a == state_b == 'move':
            counts['direction_n'] += 1
            counts['direction_same'] += angle(a['space'], b['space']) <= max_angle
    if truth['attacking'] is not None:
        counts['attacking_n'] += 1
        counts['attacking_same'] += truth['attacking'] == other['attacking']
    if truth['around_ball'] is not None and other['around_ball'] is not None:
        for team, count in truth['around_ball'].items():
            counts['ball_n'] += 1
            counts['ball_same'] += other['around_ball'].get(team) == count
    for team, a in truth['teams'].items():
        b = other['teams'].get(team)
        if b is None:
            continue
        for k in SHAPE_KEYS:
            errors[k].append(abs(b[k] - a[k]) / a[k] if a[k] > 0 else math.nan)
        errors['centroid'].append(math.dist(a['centroid'], b['centroid']))
    return counts, confusion, errors


def kappa(confusion):
    """Cohen's kappa of a {(truth, other): count} table; NaN when undefined."""
    total = sum(confusion.values())
    if not total:
        return math.nan
    seen = sum(v for (a, b), v in confusion.items() if a == b) / total
    rows = {k: sum(v for (a, _), v in confusion.items() if a == k) / total for k in LABELS}
    cols = {k: sum(v for (_, b), v in confusion.items() if b == k) / total for k in LABELS}
    chance = sum(rows[k] * cols[k] for k in LABELS)
    return (seen - chance) / (1 - chance) if chance < 1 else math.nan
