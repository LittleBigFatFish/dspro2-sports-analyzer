"""Local ground map of one picture from its person boxes: metres sideways (x) and away from the camera (y).

A player of box height h at the feet is taken as player_height_m tall, so the scale there is player_height_m / h metres
per pixel and x = (u - width / 2) * player_height_m / h. Pinhole geometry puts the distance from the camera at k / h;
the factor k (focal length times player height) is not known from one picture and comes from one of the axis rules.
No camera calibration. Only distances and directions between points of one picture mean something; the origin is
arbitrary.
"""
import math

import numpy as np

from .depth_speed import heights, line, logs, touches_border

AXES = ('angle', 'distance', 'tilt', 'focal')
RATIOS = ('row', 'depth')
FEW = ('none', 'own', 'depth')
# Axes that need the row fit; the others also serve frames without one.
ROW_AXES = ('angle', 'tilt')


def feet(xyxy):
    """Bottom middle points of xyxy boxes."""
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    return np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]])


def row_line(xyxy, shape, minimum=6, margin=2):
    """Slope a and intercept b of h = a * bottom + b over the boxes off the border; None under `minimum` or a <= 0."""
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    use = ~touches_border(xyxy, shape, margin)
    if use.sum() < minimum:
        return None
    a, b = line(xyxy[use, 3], heights(xyxy)[use])
    return (float(a), float(b)) if a > 0 else None


def depth_heights(xyxy, depths, use, alpha=None, minimum=6):
    """Heights exp(c - alpha log d) from model depths d; alpha fitted on the used boxes when None; NaN where unknown."""
    x, y = logs(depths), logs(heights(xyxy))
    use = np.asarray(use, bool) & np.isfinite(x) & np.isfinite(y)
    nothing = np.full(len(x), math.nan)
    if alpha is None:
        if use.sum() < minimum:
            return nothing
        slope, c = line(x[use], y[use])
        alpha = -slope
        if not alpha > 0:
            return nothing
    elif not use.any():
        return nothing
    else:
        c = float(np.median(y[use] + alpha * x[use]))
    return np.exp(c - alpha * x)


def axis_base(axis, h, fitted, shape, player_height=1.8):
    """k per unit of the axis factor; NaN when the axis needs the row fit and there is none.

    angle: factor = distance of the median player in camera heights (player_height / a); distance: in metres;
    tilt: factor = cotangent of the camera tilt, with the horizon -b / a against the image centre row;
    focal: factor = focal length in image widths.
    """
    height, width = shape[:2]
    if axis == 'distance':
        return float(np.median(h))
    if axis == 'focal':
        return player_height * width
    if axis not in AXES:
        raise ValueError(f'Unknown axis {axis}; known: {AXES}')
    if fitted is None:
        return math.nan
    a, b = fitted
    return player_height * float(np.median(h)) / a if axis == 'angle' else player_height * (height / 2 + b / a)


def check(settings):
    """Refuses unknown choices and a few-box axis that needs the row fit."""
    if settings['axis'] not in AXES or settings['ratios'] not in RATIOS or settings['few'] not in FEW:
        raise ValueError(f'axis one of {AXES}, ratios one of {RATIOS}, few one of {FEW}')
    if settings['few'] != 'none' and settings['few_axis'] not in set(AXES) - set(ROW_AXES):
        raise ValueError(f'few_axis must not need the row fit: one of {sorted(set(AXES) - set(ROW_AXES))}')


def variant(name, factor=1.0, alpha=None):
    """Map choices of a variant name: <ratios>_<axis> (row frames only) or few_<own|depth>_<axis> (frames without)."""
    parts = name.split('_')
    if parts[0] == 'few':
        return dict(ratios='row', axis='angle', factor=1.0, few=parts[1], few_axis=parts[2], few_factor=factor,
                    alpha=alpha)
    return dict(ratios=parts[0], axis=parts[1], factor=factor, few='none', few_axis='distance', few_factor=1.0,
                alpha=alpha)


def settings_from(config):
    """fit_frame settings from a configs/ground.yaml dict: the map block and the frozen chosen block."""
    block = config.get('chosen') or {}
    if not block.get('main') or not block.get('factors'):
        raise ValueError('chosen: main and factors must be set after --tune')
    out = dict(config['map'], **variant(block['main'], block['factors'][block['main']], block.get('alpha')))
    if block.get('few') not in (None, 'none'):
        few = variant(block['few'], block['factors'][block['few']], block.get('alpha'))
        out.update({k: few[k] for k in ('few', 'few_axis', 'few_factor')})
    check(out)
    return out


def fit_frame(boxes, shape, settings, depths=None):
    """Ground map fit of one picture from person xyxy boxes and (height, width); None when it is not usable.

    With the row fit (min_boxes off the border, positive slope) the heights come from h = a * bottom + b, or with
    ratios depth from the model depths (log h = c - alpha log d fitted on the frame), the row fit where a depth is
    missing. Without it the few setting decides: none (not usable), own box heights, or the model depths with the
    fixed alpha. `depths` are the model depths per box, needed for ratios or few depth only.
    """
    check(settings)
    xyxy = np.asarray(boxes, float).reshape(-1, 4)
    if not len(xyxy):
        return None
    ph, margin, minimum = settings['player_height_m'], settings['border_px'], settings['min_boxes']
    off = ~touches_border(xyxy, shape, margin)
    fitted = row_line(xyxy, shape, minimum, margin)
    depths = np.full(len(xyxy), math.nan) if depths is None else np.asarray(depths, float).reshape(-1)
    if fitted is not None:
        a, b = fitted
        h = a * xyxy[:, 3] + b
        if settings['ratios'] == 'depth':
            model = depth_heights(xyxy, depths, off, None, minimum)
            h = np.where(np.isfinite(model), model, h)
        mode, axis, factor = settings['ratios'], settings['axis'], settings['factor']
    elif settings['few'] == 'none':
        return None
    else:
        h = heights(xyxy)
        if settings['few'] == 'depth':
            model = depth_heights(xyxy, depths, off if off.any() else np.ones(len(xyxy), bool), settings['alpha'])
            h = np.where(np.isfinite(model), model, h)
        mode, axis, factor = f'few_{settings["few"]}', settings['few_axis'], settings['few_factor']
        a, b = 0.0, float(np.median(h))
    h = np.maximum(h, settings['min_height_px'])
    base = axis_base(axis, h, fitted, shape, ph)
    if not base > 0:
        return None
    return dict(mode=mode, axis=axis, a=float(a), b=float(b), shape=(int(shape[0]), int(shape[1])), player_height=ph,
                floor=settings['min_height_px'], base=base, k=factor * base, heights=h.tolist(),
                feet=feet(xyxy).tolist())


def ground(fit, u, h):
    return np.column_stack([(np.asarray(u, float) - fit['shape'][1] / 2) * fit['player_height'] / h, fit['k'] / h])


def to_ground(fit, point):
    """(x, y) metres of an image point on the ground; the scale is h = a * row + b (few-box fits: the median height)."""
    px, py = point
    h = max(fit['a'] * py + fit['b'], fit['floor'])
    x, y = ground(fit, [px], np.array([h]))[0]
    return float(x), float(y)


def place(fit):
    """(N, 2) metres of the fit's own boxes, each with the height the fit chose for it."""
    return ground(fit, np.asarray(fit['feet'], float)[:, 0], np.asarray(fit['heights'], float))


def view_axes(pitch, depth):
    """Unit pitch directions (side, away) of the camera view from pitch points and their true depth; None if flat."""
    pitch, depth = np.asarray(pitch, float).reshape(-1, 2), np.asarray(depth, float)
    p, q, _ = np.linalg.lstsq(np.column_stack([pitch, np.ones(len(pitch))]), depth, rcond=None)[0]
    norm = math.hypot(p, q)
    if not norm > 1e-9 * np.abs(depth).max():
        return None
    away = np.array([p, q]) / norm
    return np.array([-away[1], away[0]]), away


def pair_index(count):
    return np.triu_indices(count, 1)


def pair_distances(positions):
    """Distances of all pairs i < j in pair_index order."""
    positions = np.asarray(positions, float).reshape(-1, 2)
    i, j = pair_index(len(positions))
    return np.linalg.norm(positions[j] - positions[i], axis=1)


def oracle_factor(y1, away):
    """Least squares factor f of away = f * y1 + c; NaN under two points or without spread."""
    y1, away = np.asarray(y1, float), np.asarray(away, float)
    if len(y1) < 2 or not np.ptp(y1) > 0:
        return math.nan
    return float(np.linalg.lstsq(np.column_stack([y1, np.ones(len(y1))]), away, rcond=None)[0][0])


def nearest_opponents(positions, teams):
    """Per person the index of the nearest person of the other team and that distance; -1 and NaN without one."""
    positions, teams = np.asarray(positions, float).reshape(-1, 2), np.asarray(teams, object)
    index, distance = np.full(len(teams), -1), np.full(len(teams), math.nan)
    for i, team in enumerate(teams):
        if team not in ('left', 'right'):
            continue
        others = np.flatnonzero((teams != team) & np.isin(teams, ('left', 'right')))
        if len(others):
            d = np.linalg.norm(positions[others] - positions[i], axis=1)
            index[i], distance[i] = others[d.argmin()], d.min()
    return index, distance


def pair_measures(estimate, true, within=0.2):
    """Median absolute and relative error, share with a relative error of at most `within`, count; true > 0 only."""
    estimate, true = np.asarray(estimate, float), np.asarray(true, float)
    use = true > 0
    if not use.any():
        return dict(abs=math.nan, rel=math.nan, within=math.nan, n=0)
    error = np.abs(estimate[use] - true[use])
    rel = error / true[use]
    return dict(abs=float(np.median(error)), rel=float(np.median(rel)), within=float(np.mean(rel <= within)),
                n=int(use.sum()))
