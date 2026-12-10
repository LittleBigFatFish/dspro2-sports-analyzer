"""Ball holder and the ranked pass options of the holder on one frame of positions in metres (pitch mode).

A pass option is a teammate of the passer with its distance, its lane (smallest distance of an opponent to the
straight pass, counting only opponents between passer and receiver) and its room (distance to the nearest opponent).
Score: min(lane, cap) + min(room, cap) - distance_weight * distance; the direction of attack is not used.
"""
import math

from sports_analyzer import analytics

FEATURES = ('distance', 'lane', 'room')


def holder(frame, settings, mode='pitch'):
    """Ball holder by analytics.holder with a settings block of configs/analytics.yaml (pitch or image)."""
    return analytics.holder(frame, settings['radius'], mode, settings.get('max_z'))


def point(position):
    return float(position[0]), float(position[1])


def sides(frame, passer):
    """The passer and its teammates and opponents: players and goalkeepers of a known team with a position."""
    able = [p for p in frame['players'] if p['role'] in analytics.HOLDER_ROLES and p['position'] is not None
            and p.get('team') is not None]
    me = next((p for p in able if p['id'] == passer), None)
    if me is None:
        return None, [], []
    others = [p for p in able if p['id'] != passer]
    return me, [p for p in others if p['team'] == me['team']], [p for p in others if p['team'] != me['team']]


def lane(a, b, points):
    """Smallest distance of a point to the segment a-b, among the points whose projection falls between a and b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    best = math.inf
    if not length:
        return best
    for x, y in points:
        t = ((x - a[0])*dx + (y - a[1])*dy) / length**2
        if 0 <= t <= 1:
            best = min(best, abs((x - a[0])*dy - (y - a[1])*dx) / length)
    return best


def room(spot, points):
    return min((math.dist(spot, q) for q in points), default=math.inf)


def score(option, rule):
    cap = rule['cap']
    return min(option['lane'], cap) + min(option['room'], cap) - rule['distance_weight'] * option['distance']


def features(frame, passer):
    """Per teammate of `passer`: id, position, distance, lane and room in metres; empty when the passer is unknown."""
    me, mates, rivals = sides(frame, passer)
    if me is None:
        return []
    start, spots = point(me['position']), [point(p['position']) for p in rivals]
    out = []
    for p in mates:
        end = point(p['position'])
        out.append(dict(id=p['id'], position=end, distance=math.dist(start, end), lane=lane(start, end, spots),
                        room=room(end, spots)))
    return out


def options(frame, passer, rule):
    """Teammates of `passer` ranked by score, best first; ties by distance."""
    out = [dict(o, open=o['lane'] >= rule['lane_open'], score=score(o, rule)) for o in features(frame, passer)]
    return sorted(out, key=lambda o: (-o['score'], o['distance'], str(o['id'])))


def pass_options(frame, rule, settings):
    """Holder by the pitch rule and its ranked pass options; no options without a holder."""
    who = holder(frame, settings)
    return dict(holder=who, options=options(frame, who, rule) if who is not None else [])


def top_chance(scores, index, k):
    """Chance that item `index` is among the first k when ranked by score, high first, ties broken at random."""
    mine = scores[index]
    better, tied = sum(s > mine for s in scores), sum(s == mine for s in scores)
    return min(1.0, max(0.0, (k - better) / tied))


def chance(n, k):
    """Chance that one of n options is among the first k of a random order."""
    return min(k, n) / n if n else None
