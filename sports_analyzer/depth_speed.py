"""Depth per player box, checked against box heights, feet rows and GSR pitch positions, and speeds from it."""
import math
import random

import cv2
import numpy as np

from .flow import mae, pearson, rmse, spearman, speed

PERSONS = ('player', 'goalkeeper', 'referee')
REFERENCES = ('relative', 'raw')
# Residuals over this many robust standard deviations (1.4826 x median absolute residual) are left out once.
CUT = 3.0


def frame_grid(first, last, step):
    """Frames first, first + step, ... up to last."""
    return list(range(first, last + 1, step))


def sample(items, count, seed):
    """Sorted seeded sample of `count` items; all of them, sorted, when count is None or not smaller."""
    items = sorted(items)
    if count is None or count >= len(items):
        return items
    return sorted(random.Random(seed).sample(items, count))


def batches(items, size):
    """Lists of up to `size` items in order."""
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def person_ids(names):
    """Class ids whose name is a person class, case-insensitive; names is a dict or a list."""
    pairs = names.items() if isinstance(names, dict) else enumerate(names)
    return sorted(int(k) for k, v in pairs if str(v).lower() in PERSONS)


def clip_rows(rows, shape):
    """Rows track, cls, x1, y1, x2, y2 with the box clipped to the image; boxes left without area are dropped."""
    rows = np.array(rows, float).reshape(-1, 6)
    height, width = shape[:2]
    rows[:, [2, 4]] = rows[:, [2, 4]].clip(0, width)
    rows[:, [3, 5]] = rows[:, [3, 5]].clip(0, height)
    return rows[(rows[:, 4] > rows[:, 2]) & (rows[:, 5] > rows[:, 3])]


def yolo_rows(lines, width, height, keep):
    """Rows index, cls, x1, y1, x2, y2 of YOLO label lines with a class in `keep`, clipped to the image."""
    rows = []
    for line in lines:
        parts = line.split()
        if parts and int(parts[0]) in keep:
            cx, cy, w, h = (float(v) for v in parts[1:5])
            rows.append((len(rows), int(parts[0]), (cx - w / 2) * width, (cy - h / 2) * height,
                         (cx + w / 2) * width, (cy + h / 2) * height))
    return clip_rows(rows, (height, width))


def region(xyxy, share, shape):
    """Pixel bounds left, top, right, bottom of a region given as shares x0, x1, y0, y1 of the box."""
    x1, y1, x2, y2 = xyxy
    height, width = shape[:2]
    left, right = (int(round(x1 + f * (x2 - x1))) for f in share[:2])
    top, bottom = (int(round(y1 + f * (y2 - y1))) for f in share[2:])
    return max(left, 0), max(top, 0), min(right, width), min(bottom, height)


def region_median(depth, xyxy, share):
    """Median of the finite, positive depth pixels in a region of the box; NaN without one."""
    left, top, right, bottom = region(xyxy, share, depth.shape)
    pixels = depth[top:bottom, left:right]
    pixels = pixels[np.isfinite(pixels) & (pixels > 0)]
    return float(np.median(pixels)) if pixels.size else math.nan


def box_depths(depth, boxes, regions):
    """(N, R) region medians of xyxy boxes for the regions (shares) in order."""
    values = [[region_median(depth, box, share) for share in regions] for box in np.asarray(boxes).reshape(-1, 4)]
    return np.array(values, float).reshape(-1, len(regions))


def depth_stats(depth):
    """Min, median and max of the finite, positive pixels of a depth map; NaN without one."""
    pixels = depth[np.isfinite(depth) & (depth > 0)]
    return (float(pixels.min()), float(np.median(pixels)), float(pixels.max())) if pixels.size else (math.nan,) * 3


def truth_depth(pitch, feet, threshold=5.0, minimum=6, max_residual=3.0):
    """Relative depth of each pitch point and the reason (ok, few_points, no_fit, residual, non_positive), residual.

    H maps pitch metres to image feet points (RANSAC); the depth is the third component of H [X, Y, 1], its sign fixed
    so the median is positive. The residual is the median image distance of all points to their mapped position.
    """
    pitch, feet = np.asarray(pitch, float).reshape(-1, 2), np.asarray(feet, float).reshape(-1, 2)
    if len(pitch) < minimum:
        return None, 'few_points', math.nan
    matrix, _ = cv2.findHomography(pitch, feet, cv2.RANSAC, threshold)
    if matrix is None:
        return None, 'no_fit', math.nan
    mapped = np.column_stack([pitch, np.ones(len(pitch))]) @ matrix.T
    with np.errstate(divide='ignore', invalid='ignore'):
        residual = float(np.median(np.linalg.norm(mapped[:, :2] / mapped[:, 2:] - feet, axis=1)))
    if not residual <= max_residual:
        return None, 'residual', residual
    depth = mapped[:, 2] if np.median(mapped[:, 2]) > 0 else -mapped[:, 2]
    if (depth <= 0).any():
        return None, 'non_positive', residual
    return depth, 'ok', residual


def line(x, y):
    """Slope and intercept by least squares, refitted once without the points whose residual is over the cut."""
    design = np.column_stack([x, np.ones(len(x))])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = np.abs(y - design @ coef)
    keep = residual <= CUT * 1.4826 * np.median(residual)
    if 2 <= keep.sum() < len(x):
        coef = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
    return coef


def usable(x, y, fitted):
    return np.asarray(fitted, bool) & np.isfinite(x) & np.isfinite(y)


def leave_one_out(x, y, fitted, minimum=6):
    """y predicted at every finite x by the line through the other usable fitted points; NaN under `minimum`."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    use, out = usable(x, y, fitted), np.full(len(x), math.nan)
    if use.sum() < minimum:
        return out
    for i in np.flatnonzero(np.isfinite(x)):
        others = use.copy()
        others[i] = False
        slope, intercept = line(x[others], y[others])
        out[i] = slope * x[i] + intercept
    return out


def logs(values):
    values = np.asarray(values, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(values > 0, np.log(np.where(values > 0, values, 1)), math.nan)


def heights(xyxy):
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    return xyxy[:, 3] - xyxy[:, 1]


def row_heights(xyxy, fitted, minimum=6):
    """Leave-one-out row fit h = a * bottom + b; NaN where the prediction is not positive."""
    predicted = leave_one_out(np.asarray(xyxy, float).reshape(-1, 4)[:, 3], heights(xyxy), fitted, minimum)
    return np.where(predicted > 0, predicted, math.nan)


def log_heights(xyxy, values, fitted, minimum=6):
    """Leave-one-out fit log h = c - alpha * log v, v the depth or the true depth; the predicted heights."""
    return np.exp(leave_one_out(logs(values), logs(heights(xyxy)), fitted, minimum))


def alpha(xyxy, values, fitted, minimum=6):
    """alpha of log h = c - alpha * log v on all usable fitted boxes; NaN under `minimum`."""
    x, y = logs(values), logs(heights(xyxy))
    use = usable(x, y, fitted)
    return float(-line(x[use], y[use])[0]) if use.sum() >= minimum else math.nan


def spread(xyxy, predicted, fitted):
    """Root mean square of log(h / predicted) over the fitted boxes with a prediction; NaN without one."""
    error = logs(heights(xyxy)) - logs(predicted)
    error = error[np.asarray(fitted, bool) & np.isfinite(error)]
    return float(np.sqrt(np.mean(error ** 2))) if len(error) else math.nan


def order(a, b, minimum=6):
    """Spearman correlation over the pairs where both are finite; NaN under `minimum` pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    use = np.isfinite(a) & np.isfinite(b)
    return spearman(a[use], b[use]) if use.sum() >= minimum else math.nan


def touches_border(xyxy, shape, margin=2):
    """True for xyxy boxes within `margin` pixels of the image border."""
    xyxy, (height, width) = np.asarray(xyxy, float).reshape(-1, 4), shape[:2]
    return ((xyxy[:, 0] <= margin) | (xyxy[:, 1] <= margin) | (xyxy[:, 2] >= width - margin)
            | (xyxy[:, 3] >= height - margin))


def frame_measures(xyxy, depths, shape, true=None, minimum=6, margin=2):
    """Measures of one frame per depth column, the leave-one-out row-fit heights and depth-fit heights per column.

    `depths` is (N, R); `true` the (N,) true depths, NaN where unknown, or None for a frame without truth.
    """
    xyxy, depths = np.asarray(xyxy, float).reshape(-1, 4), np.asarray(depths, float)
    depths = depths.reshape(len(xyxy), -1) if depths.ndim < 2 else depths
    fitted, bottom = ~touches_border(xyxy, shape, margin), -xyxy[:, 3]
    row = row_heights(xyxy, fitted, minimum)
    common = dict(boxes=len(xyxy), fitted=int(fitted.sum()), order_true=math.nan, true_row=math.nan,
                  spread_row=spread(xyxy, row, fitted), spread_true=math.nan)
    if true is not None:
        common.update(true_row=order(true, bottom, minimum),
                      spread_true=spread(xyxy, log_heights(xyxy, true, fitted, minimum), fitted))
    measures, fits = [], []
    for depth in depths.T:
        fits.append(log_heights(xyxy, depth, fitted, minimum))
        measures.append(dict(common, depth_boxes=int(np.isfinite(depth).sum()), order_row=order(depth, bottom, minimum),
                             spread_depth=spread(xyxy, fits[-1], fitted), alpha=alpha(xyxy, depth, fitted, minimum)))
        if true is not None:
            measures[-1]['order_true'] = order(depth, true, minimum)
    return measures, row, fits


def change(start, end, reference, minimum=5):
    """{track: change of L from start to end}; with reference relative minus the median change of the other tracks.

    `start` and `end` map tracks to L; tracks with a finite L at both ends count; relative needs `minimum` others.
    """
    raw = {t: end[t] - start[t] for t in start if t in end and math.isfinite(start[t]) and math.isfinite(end[t])}
    if reference == 'raw':
        return raw
    if reference != 'relative':
        raise ValueError(f'Unknown reference {reference}; known: {REFERENCES}')
    out = {}
    for track, value in raw.items():
        others = [v for t, v in raw.items() if t != track]
        out[track] = value - float(np.median(others)) if len(others) >= minimum else math.nan
    return out


def flow_speed(rx, ry, height, seconds, player_height, gain):
    """The optical flow speed (comp of scripts/evaluate_flow.py) from its stored parts."""
    return speed(np.column_stack([rx, ry]), height, seconds, player_height, gain)


def radial_speed(rx, change, k, height, seconds, player_height):
    """Speed with k pixels per unit of depth change in place of the vertical image movement."""
    return player_height * np.hypot(rx, k * np.asarray(change, float)) / (np.asarray(height, float) * seconds)


def groups(true, true_dx, moving=2.0, sideways=0.5):
    """Masks all, sideways and towards (or away) by the true speed and the share of its pitch x part."""
    true, true_dx = np.asarray(true, float), np.asarray(true_dx, float)
    fast = true >= moving
    with np.errstate(divide='ignore', invalid='ignore'):
        side = np.abs(true_dx) / true >= sideways
    return dict(all=np.ones(len(true), bool), sideways=fast & side, towards=fast & ~side)


def ratio_median(estimate, true):
    use = true > 0
    return float(np.median(estimate[use] / true[use])) if use.any() else math.nan


def speed_measures(estimate, true, true_dx, moving=2.0, sideways=0.5):
    """RMSE, MAE and Spearman, and per group RMSE, median of estimate / true and count."""
    estimate, true = np.asarray(estimate, float), np.asarray(true, float)
    out = dict(n=len(true), rmse=rmse(estimate, true), mae=mae(estimate, true),
               spearman=spearman(estimate, true) if len(true) else math.nan)
    for name, mask in groups(true, true_dx, moving, sideways).items():
        out.update({f'{name}_n': int(mask.sum()), f'{name}_rmse': rmse(estimate[mask], true[mask]),
                    f'{name}_ratio': ratio_median(estimate[mask], true[mask])})
    return out


def steadiness(changes):
    """Median of |exp(change) - 1| over the finite changes, and their count."""
    changes = np.asarray(changes, float)
    changes = changes[np.isfinite(changes)]
    return (float(np.median(np.abs(np.exp(changes) - 1))) if len(changes) else math.nan), len(changes)


def agreement(model, true):
    """Pearson, Spearman and median absolute difference of model and true changes where both are finite, count."""
    model, true = np.asarray(model, float), np.asarray(true, float)
    use = np.isfinite(model) & np.isfinite(true)
    a, b = model[use], true[use]
    return dict(pearson=pearson(a, b), spearman=spearman(a, b) if len(a) else math.nan,
                abs_diff=float(np.median(np.abs(a - b))) if len(a) else math.nan, n=int(use.sum()))


def quantiles(values):
    """Median, 25% and 75% quantile and count of the finite values."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(median=math.nan, q25=math.nan, q75=math.nan, n=0)
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return dict(median=float(median), q25=float(q25), q75=float(q75), n=len(values))


def status(parts):
    """met, missed or not_measured from (value, limit, kind) parts, kind min (>=), max (<=) or below (<)."""
    measured = [(v, limit, kind) for v, limit, kind in parts if v is not None and math.isfinite(v)]
    failed = dict(min=lambda v, x: v < x, max=lambda v, x: v > x, below=lambda v, x: v >= x)
    if any(failed[kind](v, limit) for v, limit, kind in measured):
        return 'missed'
    return 'met' if len(measured) == len(parts) else 'not_measured'
