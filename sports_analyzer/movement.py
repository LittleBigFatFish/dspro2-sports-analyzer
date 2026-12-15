"""Movement state of a player from its speed, and what happens in the next second from positions and velocities.

Frames are in the pitch mode format of sports_analyzer.analytics: dict(frame, ball, players), each
player dict(id, team, role, position, velocity); positions in metres, velocities in m/s, both only from a clip.
"""
import math

import numpy as np

BANDS = ('standing_walking', 'jogging', 'running', 'high_speed', 'sprint')
TEAMS = ('left', 'right')
FIELD_ROLES = ('player', 'goalkeeper')


def kmh(speed):
    return np.asarray(speed, float) * 3.6


def band(speed, limits):
    """Band index 0 to len(limits) of speeds in m/s for rising limits in km/h; a speed on a limit is in the upper band.

    -1 where the speed is not finite.
    """
    values = kmh(speed)
    index = np.searchsorted(np.asarray(limits, float), np.where(np.isfinite(values), values, 0), side='right')
    return np.where(np.isfinite(values), index, -1)


def band_name(speed, limits, names=BANDS):
    """Name of the band of one speed in m/s; None for a missing or not finite speed."""
    if speed is None:
        return None
    index = int(band(speed, limits))
    return names[index] if index >= 0 else None


def band_agreement(true, estimate, limits):
    """Count, share in the same band, share within one band and the (true, estimated) band table of two speed lists."""
    truth, guess = band(true, limits), band(estimate, limits)
    use = (truth >= 0) & (guess >= 0)
    truth, guess, table = truth[use], guess[use], np.zeros((len(limits) + 1,) * 2, int)
    np.add.at(table, (truth, guess), 1)
    n = len(truth)
    return dict(n=n, same=float(np.mean(truth == guess)) if n else math.nan,
                within_one=float(np.mean(np.abs(truth - guess) <= 1)) if n else math.nan), table


def speed_of(velocity):
    return None if velocity is None else math.hypot(*velocity)


def movement_states(frame, limits, names=BANDS):
    """{id: band name or None} for every player of a frame from the length of its velocity."""
    return {p['id']: band_name(speed_of(p.get('velocity')), limits, names) for p in frame['players']}


def velocity(start, end, seconds):
    """(N, 2) velocity in m/s from positions `seconds` apart."""
    return (np.asarray(end, float) - np.asarray(start, float)) / seconds


def track_velocities(earlier, frame, seconds):
    """Copy of `frame` with the velocity of each player whose id also has a position in the `earlier` frame."""
    before = {p['id']: p['position'] for p in earlier['players'] if p.get('position') is not None}
    players = []
    for p in frame['players']:
        found = before.get(p['id'])
        moved = None if found is None or p.get('position') is None else velocity(found, p['position'], seconds)
        players.append(dict(p, velocity=None if moved is None else tuple(float(v) for v in moved)))
    return dict(frame, players=players)


def predict(position, velocity, seconds):
    """Position after `seconds` at constant velocity; arrays (N, 2) or single points."""
    return np.asarray(position, float) + np.asarray(velocity, float) * seconds


def closing_speed(p1, v1, p2, v2):
    """How fast the distance between two players shrinks (m/s, negative when it grows); NaN for the same point."""
    gap, relative = np.asarray(p2, float) - np.asarray(p1, float), np.asarray(v2, float) - np.asarray(v1, float)
    distance = np.linalg.norm(gap, axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.sum(gap * relative, axis=-1) / distance


def time_to_reach(p1, v1, p2, v2):
    """Seconds until the distance is gone at the current closing speed; inf when the players do not close."""
    distance = np.linalg.norm(np.asarray(p2, float) - np.asarray(p1, float), axis=-1)
    closing = closing_speed(p1, v1, p2, v2)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(closing > 0, distance / np.where(closing > 0, closing, 1), np.inf)


def closest_approach(p1, v1, p2, v2, horizon):
    """Smallest distance between two players moving at constant velocity within [0, horizon] seconds, and its time."""
    gap, relative = np.asarray(p2, float) - np.asarray(p1, float), np.asarray(v2, float) - np.asarray(v1, float)
    rate = np.sum(relative * relative, axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        when = np.where(rate > 0, -np.sum(gap * relative, axis=-1) / np.where(rate > 0, rate, 1), 0.0)
    when = np.clip(when, 0, horizon)
    return np.linalg.norm(gap + relative * when[..., None], axis=-1), when


def opponents(a, b):
    return a.get('team') in TEAMS and b.get('team') in TEAMS and a['team'] != b['team']


def moving(p):
    return p.get('role') in FIELD_ROLES and p.get('position') is not None and p.get('velocity') is not None


def closing_down(frame, horizon, radius):
    """Opponent pairs outside `radius` now whose predicted distance falls under it within `horizon` seconds.

    Each item names the one closing down (the larger speed towards the other) and the one closed down, with the
    distance now, the closest predicted distance, its time, the closing speed and the time to reach. Sorted by time.
    """
    players = [p for p in frame['players'] if moving(p)]
    found = []
    for i, a in enumerate(players):
        for b in players[i + 1:]:
            if not opponents(a, b):
                continue
            pa, pb = (np.asarray(p['position'], float) for p in (a, b))
            va, vb = (np.asarray(p['velocity'], float) for p in (a, b))
            distance = float(np.linalg.norm(pb - pa))
            closest, when = closest_approach(pa, va, pb, vb, horizon)
            if distance <= radius or closest > radius:
                continue
            towards = (pb - pa) / distance
            first, second = (a, b) if float(va @ towards) >= float(-vb @ towards) else (b, a)
            found.append(dict(presser=first['id'], target=second['id'], distance=distance, closest=float(closest),
                              time=float(when), closing_speed=float(closing_speed(pa, va, pb, vb)),
                              time_to_reach=float(time_to_reach(pa, va, pb, vb))))
    return sorted(found, key=lambda item: item['time'])


def next_positions(frame, horizon):
    """{id: predicted position after `horizon` seconds} for every player with a position and a velocity."""
    return {p['id']: tuple(float(v) for v in predict(p['position'], p['velocity'], horizon))
            for p in frame['players'] if p.get('position') is not None and p.get('velocity') is not None}


def degrade(velocities, rng, speed_error, angle=0.0):
    """(N, 2) velocities with a normal speed error and the direction turned by `angle` degrees, sign random.

    The speed error has the standard deviation `speed_error` (m/s) and the speed stays at 0 or more; a zero velocity
    gets a random direction.
    """
    velocities = np.asarray(velocities, float).reshape(-1, 2)
    speed = np.hypot(velocities[:, 0], velocities[:, 1])
    heading = np.where(speed > 0, np.arctan2(velocities[:, 1], velocities[:, 0]),
                       rng.uniform(-math.pi, math.pi, len(speed)))
    heading = heading + np.radians(angle) * rng.choice([-1.0, 1.0], len(speed))
    speed = np.maximum(speed + rng.normal(0, speed_error, len(speed)), 0)
    return np.column_stack([speed * np.cos(heading), speed * np.sin(heading)])


def ground_velocity(fit, feet, displacement, seconds):
    """m/s on the local ground map of an image displacement of a feet point over `seconds`; None without a fit."""
    from .ground import to_ground
    if fit is None:
        return None
    start = np.asarray(feet, float)
    a, b = (np.asarray(to_ground(fit, tuple(p)), float) for p in (start, start + np.asarray(displacement, float)))
    return tuple(float(v) for v in (b - a) / seconds)
