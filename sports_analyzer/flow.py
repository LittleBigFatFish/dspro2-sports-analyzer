"""Camera movement from sparse optical flow on the background, and player movement without it."""
import cv2
import numpy as np

from .analytics import feet

CAMERA_COLUMNS = ('frame', 'm00', 'm01', 'm02', 'm10', 'm11', 'm12', 'corners', 'tracked', 'inliers',
                  'inlier_share', 'residual_px', 'hist_corr', 'grey_diff', 'cut', 'valid')
MOTION_COLUMNS = ('frame', 'track', 'cls', 'dx_box', 'dy_box', 'dx_cam', 'dy_cam', 'dx_dense', 'dy_dense', 'height',
                  'shot', 'feet_y')
IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], float)


def shrink(image, scale):
    """Grey image resized by `scale` (INTER_AREA); BGR or grey input."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return grey if scale == 1 else cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def background_mask(shape, boxes, scale, settings):
    """255 on background, 0 in the enlarged full-resolution boxes and in a border, at the size of `shape`."""
    height, width = shape[:2]
    mask = np.full((height, width), 255, np.uint8)
    bx, by = int(np.ceil(settings['border'] * width)), int(np.ceil(settings['border'] * height))
    mask[:by], mask[height - by:], mask[:, :bx], mask[:, width - bx:] = 0, 0, 0, 0
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4) * scale:
        gx, gy = settings['grow'] * (x2 - x1), settings['grow'] * (y2 - y1)
        left, top = max(int(np.floor(x1 - gx)), 0), max(int(np.floor(y1 - gy)), 0)
        mask[top:max(int(np.ceil(y2 + gy)), 0), left:max(int(np.ceil(x2 + gx)), 0)] = 0
    return mask


def histogram_correlation(a, b, bins):
    hists = [cv2.calcHist([x], [0], None, [bins], [0, 256]) for x in (a, b)]
    return float(cv2.compareHist(*hists, cv2.HISTCMP_CORREL))


def is_cut(stats, settings):
    """Histogram change, or a weak fit (fewer than min_points kept, or a low inlier share) with a large grey change."""
    cut = settings['cut']
    weak = stats['tracked'] < settings['min_points'] or stats['inlier_share'] < cut['inlier_share']
    return stats['hist_corr'] < cut['min_correlation'] or (weak and stats['grey_diff'] > cut['grey_diff'])


def to_full(matrix, scale):
    """Matrix fitted on frames resized by `scale`, for full-resolution pixels."""
    full = np.array(matrix, float)
    full[:, 2] /= scale
    return full


def follow(previous, current, settings, mask):
    """Corners of `previous` with their position in `current`, kept if they come back within the round-trip limit."""
    c = settings['corners']
    points = cv2.goodFeaturesToTrack(previous, c['max_corners'], c['quality'], c['min_distance'], mask=mask,
                                     blockSize=c['block_size'])
    if points is None:
        return 0, np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    lk = settings['lk']
    options = dict(winSize=(lk['window'], lk['window']), maxLevel=lk['max_level'],
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, lk['iterations'], lk['eps']))
    ahead, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, ahead, None, **options)
    error = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
    keep = (status.ravel() == 1) & (returned.ravel() == 1) & (error <= lk['round_trip'])
    return len(points), points.reshape(-1, 2)[keep], ahead.reshape(-1, 2)[keep]


def camera_motion(previous, current, previous_boxes, current_boxes, settings):
    """Full-resolution 2x3 matrix taking a pixel of `previous` to `current`, and the pair statistics.

    Boxes are full-resolution xyxy of both frames; they and a border are left out. Invalid or cut pairs get the
    identity.
    """
    scale = settings['scale']
    p, c = shrink(previous, scale), shrink(current, scale)
    mask = background_mask(p.shape, [*previous_boxes, *current_boxes], scale, settings['mask'])
    corners, start, end = follow(p, c, settings, mask)
    stats = dict(corners=corners, tracked=len(start), inliers=0, inlier_share=0.0, residual_px=np.nan,
                 hist_corr=histogram_correlation(p, c, settings['cut']['bins']),
                 grey_diff=float(cv2.absdiff(p, c).mean()), cut=0, valid=0)
    matrix = None
    if len(start) >= 2:
        r = settings['ransac']
        matrix, inliers = cv2.estimateAffinePartial2D(start, end, method=cv2.RANSAC,
                                                      ransacReprojThreshold=r['threshold'], maxIters=r['max_iters'],
                                                      confidence=r['confidence'], refineIters=r['refine_iters'])
    if matrix is not None:
        inliers = inliers.ravel().astype(bool)
        predicted = start[inliers] @ matrix[:, :2].T + matrix[:, 2]
        stats.update(inliers=int(inliers.sum()), inlier_share=float(inliers.sum() / len(start)),
                     residual_px=float(np.median(np.linalg.norm(end[inliers] - predicted, axis=1)) / scale)
                     if inliers.any() else np.nan)
    stats['cut'] = int(is_cut(stats, settings))
    stats['valid'] = int(matrix is not None and not stats['cut'] and stats['tracked'] >= settings['min_points']
                         and stats['inlier_share'] >= settings['min_inlier_share'])
    return (to_full(matrix, scale) if stats['valid'] else IDENTITY.copy()), stats


def camera_row(frame, matrix, stats):
    """One CAMERA_COLUMNS row."""
    return np.array([frame, *np.asarray(matrix).ravel(), *(stats[k] for k in CAMERA_COLUMNS[7:])], np.float32)


def apply(matrix, points):
    points = np.asarray(points, float).reshape(-1, 2)
    return points @ np.asarray(matrix, float)[:, :2].T + np.asarray(matrix, float)[:, 2]


def camera_part(matrix, points):
    """Movement the camera alone gives the points: M applied to them, minus them."""
    return apply(matrix, points) - np.asarray(points, float).reshape(-1, 2)


def chain(matrices):
    """One 2x3 matrix for 2x3 matrices applied in the given (time) order."""
    out = np.eye(3)
    for matrix in matrices:
        out = np.vstack([matrix, [0, 0, 1]]) @ out
    return out[:2]


def dense_flow(previous, current, scale, preset):
    """DIS flow from `previous` to `current`, both resized by `scale`; in resized pixels."""
    dis = cv2.DISOpticalFlow_create(getattr(cv2, f'DISOPTICAL_FLOW_PRESET_{preset.upper()}'))
    return dis.calc(shrink(previous, scale), shrink(current, scale), None)


def dense_motion(flow, boxes, matrix, scale, settings):
    """(N, 2) full-resolution median of dense flow minus camera flow over each box core in the previous frame.

    NaN where the core has fewer than min_pixels pixels.
    """
    height, width = flow.shape[:2]
    small = np.array(matrix, float)
    small[:, 2] *= scale
    out = np.full((len(boxes), 2), np.nan)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, float).reshape(-1, 4) * scale):
        (left, right), (top, bottom) = ([int(round(a + f * (b - a))) for f in settings[k]]
                                        for a, b, k in ((x1, x2, 'core_x'), (y1, y2, 'core_y')))
        left, right, top, bottom = max(left, 0), min(right, width), max(top, 0), min(bottom, height)
        if right <= left or bottom <= top or (right - left) * (bottom - top) < settings['min_pixels']:
            continue
        ys, xs = np.mgrid[top:bottom, left:right]
        points = np.column_stack([xs.ravel(), ys.ravel()])
        residual = flow[top:bottom, left:right].reshape(-1, 2) - camera_part(small, points)
        out[i] = np.median(residual, axis=0) / scale
    return out


def motion_rows(frame, previous, current, matrix, shot, flow=None, scale=None, dense=None):
    """MOTION_COLUMNS rows for the tracks boxed in both frames; boxes are rows track, cls, x1, y1, x2, y2.

    The class and height are those of the later frame; dense columns are NaN without a flow field.
    """
    before = {int(r[0]): r for r in np.asarray(previous, float).reshape(-1, 6)}
    after = {int(r[0]): r for r in np.asarray(current, float).reshape(-1, 6)}
    tracks = sorted(set(before) & set(after))
    if not tracks:
        return np.empty((0, len(MOTION_COLUMNS)), np.float32)
    start = np.array([feet(before[t][2:])[0] for t in tracks])
    end = np.array([feet(after[t][2:])[0] for t in tracks])
    vectors = np.full((len(tracks), 2), np.nan)
    if flow is not None:
        vectors = dense_motion(flow, [before[t][2:] for t in tracks], matrix, scale, dense)
    return np.column_stack([np.full(len(tracks), frame), tracks, [after[t][1] for t in tracks], end - start,
                            camera_part(matrix, start), vectors, [after[t][5] - after[t][3] for t in tracks],
                            np.full(len(tracks), shot), end[:, 1]]).astype(np.float32)


def clip_flow(frames, masks, boxes, settings, dense=None):
    """Camera rows, motion rows and (height, width) over (frame, image) pairs of one clip in order, without gaps.

    `masks` maps a frame to the xyxy boxes left out, `boxes` to its rows track, cls, x1, y1, x2, y2; `dense` is the
    dense block, or None for no dense flow.
    """
    camera, motion, previous, shot, scale = [], [], None, 0, settings['scale']
    for frame, image in frames:
        if previous is None:
            shape = image.shape[:2]
        else:
            past, before = previous
            if frame != past + 1 or image.shape[:2] != shape:
                raise ValueError(f'Frame {frame} of size {image.shape[:2]} after frame {past} of size {shape}')
            matrix, stats = camera_motion(before, image, masks.get(past, []), masks.get(frame, []), settings)
            shot += stats['cut']
            flow = dense_flow(before, image, scale, dense['preset']) if dense else None
            camera.append(camera_row(frame, matrix, stats))
            motion.append(motion_rows(frame, boxes.get(past, []), boxes.get(frame, []), matrix, shot, flow, scale,
                                      dense))
        previous = frame, image
    if previous is None:
        raise ValueError('No frames')
    return (np.array(camera, np.float32).reshape(-1, len(CAMERA_COLUMNS)),
            np.concatenate([np.empty((0, len(MOTION_COLUMNS)), np.float32), *motion]), shape)


def windows(first, last, length):
    """Non-overlapping windows (start, end) of `length` frame pairs from the first frame: [1, 26], [26, 51], ..."""
    return [(s, s + length) for s in range(first, last - length + 1, length)]


def by_frame(camera):
    return {int(r[0]): r for r in np.asarray(camera)}


def usable(rows, start, end):
    """Every pair of the window is present, valid and not a cut; `rows` maps the later frame to its camera row."""
    pairs = [rows.get(f) for f in range(start + 1, end + 1)]
    valid, cut = CAMERA_COLUMNS.index('valid'), CAMERA_COLUMNS.index('cut')
    return all(r is not None and r[valid] == 1 and r[cut] == 0 for r in pairs)


def window_matrix(rows, start, end):
    """Chained camera matrix from frame `start` to frame `end`."""
    return chain(rows[f][1:7].reshape(2, 3) for f in range(start + 1, end + 1))


def window_samples(camera, motion, length, first, last):
    """{(track, start): motion rows in frame order} for each track with a row for every pair of a usable window."""
    rows = by_frame(camera)
    tracks = {}
    for row in np.asarray(motion):
        tracks.setdefault(int(row[1]), {})[int(row[0])] = row
    samples = {}
    for start, end in windows(first, last, length):
        if not usable(rows, start, end):
            continue
        for track, frames in tracks.items():
            if all(f in frames for f in range(start + 1, end + 1)):
                samples[track, start] = np.stack([frames[f] for f in range(start + 1, end + 1)])
    return samples


def displacement(start, end, matrix=None):
    """end - M start for (N, 2) feet points; plain end - start without a matrix."""
    start = np.asarray(start, float).reshape(-1, 2)
    return np.asarray(end, float).reshape(-1, 2) - (start if matrix is None else apply(matrix, start))


def speed(vectors, height, seconds, player_height, gain):
    """Metres per second from image displacements: length with the vertical part times `gain`, in player heights."""
    vectors = np.asarray(vectors, float).reshape(-1, 2)
    return np.hypot(vectors[:, 0], gain * vectors[:, 1]) / np.asarray(height, float) * player_height / seconds


def ranks(values):
    """Ranks from 1, ties get their average rank."""
    values = np.asarray(values, float)
    ranked = np.empty(len(values))
    ranked[np.argsort(values, kind='stable')] = np.arange(1, len(values) + 1)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return np.bincount(inverse, ranked)[inverse] / counts[inverse]


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return np.nan
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / scale) if scale > 0 else np.nan


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def rmse(estimate, truth):
    error = np.asarray(estimate, float) - np.asarray(truth, float)
    return float(np.sqrt(np.mean(error ** 2))) if len(error) else np.nan


def mae(estimate, truth):
    error = np.asarray(estimate, float) - np.asarray(truth, float)
    return float(np.mean(np.abs(error))) if len(error) else np.nan


def random_warp(rng, shape, shift, rotation, zoom):
    """2x3 matrix: rotation (degrees) and zoom about the image centre, then a shift, each drawn uniformly."""
    height, width = shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), rng.uniform(-rotation, rotation),
                                     rng.uniform(*zoom))
    matrix[:, 2] += rng.uniform(-shift, shift, 2)
    return matrix


def corner_error(true, estimated, shape):
    """Largest distance between the four image corners mapped by the two matrices."""
    height, width = shape[:2]
    corners = [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]
    return float(np.linalg.norm(apply(true, corners) - apply(estimated, corners), axis=1).max())
