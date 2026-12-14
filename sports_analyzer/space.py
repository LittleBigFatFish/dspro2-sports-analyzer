"""Space control map: which team reaches each spot first, from positions and, when known, velocities.

Time of one player to a spot: he keeps his velocity for the reaction time, then runs straight at the top speed,
t = reaction_s + |spot - (position + velocity * reaction_s)| / max_speed; without a velocity it is zero.
A spot belongs to the team whose fastest player has the smaller time; it is contested when the margin (time of the
other team's fastest player minus this team's) is below contested_s. Players without a team or a position and
referees are ignored. Frames are in the pitch mode format of sports_analyzer.analytics.
"""
import math

import numpy as np

KEYS = ('reaction_s', 'max_speed', 'cell_m', 'margin_m', 'contested_s')
CONTESTED, NO_TEAMS = -1, -2


def settings_from(config):
    """dict(reaction_s, max_speed, cell_m, margin_m, contested_s) of a configs/space.yaml dict, chosen block first."""
    chosen, rule = config.get('chosen') or {}, config.get('rule') or {}
    out = {k: rule.get(k) if chosen.get(k) is None else chosen[k] for k in KEYS}
    missing = [k for k, v in out.items() if v is None]
    if missing:
        raise ValueError(f'space settings missing: {missing}')
    return {k: float(v) for k, v in out.items()}


def able(players):
    return [p for p in players if p.get('team') is not None and p.get('position') is not None
            and p.get('role') != 'referee']


def teams_of(players):
    return tuple(sorted({p['team'] for p in able(players)}, key=str))


def reach_times(players, points, settings, moving=True):
    """(P, N) seconds for each player to reach each of the (N, 2) points in metres; moving=False ignores velocities."""
    points = np.asarray(points, float).reshape(-1, 2)
    if not players:
        return np.zeros((0, len(points)))
    reaction = settings['reaction_s']
    start = np.array([p['position'] for p in players], float).reshape(-1, 2)
    speed = np.array([p.get('velocity') if moving and p.get('velocity') is not None else (0.0, 0.0)
                      for p in players], float).reshape(-1, 2)
    start = start + speed * reaction
    gap = np.linalg.norm(points[None, :, :] - start[:, None, :], axis=-1)
    return reaction + gap / settings['max_speed']


def use_velocity(players, moving):
    return any(p.get('velocity') is not None for p in players) if moving is None else bool(moving)


def team_times(players, points, settings, moving):
    """(teams, (T, N) seconds of each team's fastest player) for the teams present, in sorted order."""
    players, teams = able(players), teams_of(players)
    times = reach_times(players, points, settings, moving)
    side = np.array([p['team'] for p in players], object)
    best = [times[side == t].min(axis=0) for t in teams]
    return teams, np.array(best, float).reshape(len(teams), times.shape[1])


def owners(best, contested_s):
    """Owner index per point (0, 1, CONTESTED) and the absolute margin from (2, N) team times."""
    margin = np.abs(best[1] - best[0])
    owner = np.where(best[0] <= best[1], 0, 1).astype(np.int8)
    return np.where(margin < contested_s, np.int8(CONTESTED), owner).astype(np.int8), margin


def grid(players, settings):
    """x (W,) and y (H,) cell centres covering the players' bounding box plus margin_m."""
    spots = np.array([p['position'] for p in able(players)], float).reshape(-1, 2)
    if not len(spots):
        return np.zeros(0), np.zeros(0)
    cell, margin = settings['cell_m'], settings['margin_m']
    low, high = spots.min(axis=0) - margin, spots.max(axis=0) + margin
    count = np.maximum(1, np.ceil((high - low) / cell).astype(int))
    centre = (low + high) / 2
    axes = [centre[i] + (np.arange(count[i]) - (count[i] - 1) / 2) * cell for i in range(2)]
    return axes[0], axes[1]


def control_points(frame, points, settings, moving=None):
    """Owner (N,), margin (N,), teams and moving flag of the map at the (N, 2) points."""
    players = frame['players']
    moving = use_velocity(able(players), moving)
    teams, best = team_times(players, points, settings, moving)
    n = len(np.asarray(points).reshape(-1, 2))
    if len(teams) < 2:
        return np.full(n, NO_TEAMS, np.int8), np.full(n, np.nan), teams, moving
    owner, margin = owners(best[:2], settings['contested_s'])
    return owner, margin, teams[:2], moving


def space_control(frame, settings, moving=None):
    """Map over the players' bounding box plus margin: x, y, owner (H, W), margin (H, W), teams, shares, contested."""
    x, y = grid(frame['players'], settings)
    xx, yy = np.meshgrid(x, y)
    owner, margin, teams, moving = control_points(frame, np.column_stack([xx.ravel(), yy.ravel()]), settings, moving)
    owner, margin = owner.reshape(len(y), len(x)), margin.reshape(len(y), len(x))
    cells = owner.size
    shares = {t: float(np.mean(owner == i)) if cells and len(teams) == 2 else math.nan for i, t in enumerate(teams)}
    contested = float(np.mean(owner == CONTESTED)) if cells and len(teams) == 2 else math.nan
    return dict(x=x, y=y, owner=owner, margin=margin, teams=teams, shares=shares, contested=contested, moving=moving)


def control_at(frame, point, settings, moving=None):
    """dict(team or None when contested or fewer than two teams, margin seconds, times={team: seconds}) at one spot."""
    players = frame['players']
    moving = use_velocity(able(players), moving)
    teams, best = team_times(players, [point], settings, moving)
    times = {t: float(best[i, 0]) for i, t in enumerate(teams)}
    if len(teams) < 2:
        return dict(team=None, margin=math.nan, times=times)
    owner, margin = owners(best[:2], settings['contested_s'])
    return dict(team=None if owner[0] == CONTESTED else teams[int(owner[0])], margin=float(margin[0]), times=times)
