"""One ball position per frame of a clip from the ball boxes of every frame and the camera movement between frames.

Candidates are linked into pieces frame by frame: the last position of a piece is moved with the camera matrix of each
frame pair, and a box joins the piece when it lies within `jump` median player box heights per frame of that point
(so the limit holds for any zoom). A piece survives only if one of its boxes scores `start_score` or more; in a frame
where several pieces have a box, the one with the larger summed score decides. Between two chosen boxes of at most
`max_gap` missing frames, without a camera cut and within the jump limit, the ball is filled on a straight path in
camera-compensated coordinates: the earlier point moved forward and the later one moved back to each frame, blended
by time.
"""
import math

import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def candidates(balls, min_score):
    """{frame: [(x centre, y centre, score)]} of the ball boxes (frame, x1, y1, x2, y2, score) at min_score or more."""
    out = {}
    for frame, x1, y1, x2, y2, score in np.asarray(balls, float).reshape(-1, 6).tolist():
        if score >= min_score:
            out.setdefault(int(frame), []).append(((x1 + x2) / 2, (y1 + y2) / 2, score))
    return out


def camera(rows):
    """Matrices {frame c: 2x3 from c - 1 to c} and the frames c whose pair is a cut, from flow camera rows (frame,
    m00, m01, m02, m10, m11, m12, ..., cut at index 14)."""
    rows = np.asarray(rows, float).reshape(-1, 16)
    return ({int(r[0]): r[1:7].reshape(2, 3) for r in rows}, {int(r[0]) for r in rows if r[14] > 0})


def move(point, matrix):
    return tuple(float(v) for v in matrix @ np.array([point[0], point[1], 1.0]))


def back(point, matrix):
    """Point of frame c moved to frame c - 1 with the inverse of the 2x3 matrix."""
    full = np.vstack([matrix, [0.0, 0.0, 1.0]])
    return tuple(float(v) for v in (np.linalg.inv(full) @ np.array([point[0], point[1], 1.0]))[:2])


def carry(point, start, end, matrices):
    """Point of frame start moved to frame end (forward or back) with the matrices of the frame pairs between."""
    for c in range(start + 1, end + 1):
        point = move(point, matrices.get(c, IDENTITY))
    for c in range(start, end, -1):
        point = back(point, matrices.get(c, IDENTITY))
    return point


def cut_between(start, end, cuts):
    return any(c in cuts for c in range(start + 1, end + 1))


def pieces(found, matrices, cuts, scale, settings):
    """Pieces [[(frame, x, y, score)]] linked frame by frame, nearest pairs first, within the jump limit and max_gap."""
    done, active = [], []
    for frame in range(min(found, default=0), max(found, default=-1) + 1):
        if frame in cuts:
            done += [a['points'] for a in active]
            active = []
        for a in active:
            a['at'] = move(a['at'], matrices.get(frame, IDENTITY))
        done += [a['points'] for a in active if frame - a['points'][-1][0] > settings['max_gap'] + 1]
        active = [a for a in active if frame - a['points'][-1][0] <= settings['max_gap'] + 1]
        boxes = found.get(frame, [])
        limit = settings['jump'] * scale(frame)
        pairs = sorted((math.dist(a['at'], b[:2]), i, j) for i, a in enumerate(active) for j, b in enumerate(boxes)
                       if math.dist(a['at'], b[:2]) <= limit * (frame - a['points'][-1][0]))
        taken, used = set(), set()
        for _, i, j in pairs:
            if i not in taken and j not in used:
                taken.add(i)
                used.add(j)
                active[i]['points'].append((frame, *boxes[j]))
                active[i]['at'] = boxes[j][:2]
        active += [dict(points=[(frame, *b)], at=b[:2]) for j, b in enumerate(boxes) if j not in used]
    return done + [a['points'] for a in active]


def chosen(parts, start_score):
    """{frame: (x, y, score)} of the surviving pieces; in a frame where several have a box, the piece with the larger
    summed score wins."""
    keep = sorted((p for p in parts if max(s for *_, s in p) >= start_score), key=lambda p: -sum(s for *_, s in p))
    out = {}
    for p in keep:
        for f, x, y, s in p:
            out.setdefault(f, (x, y, s))
    return out


def fill(points, matrices, cuts, scale, settings):
    """{frame: dict(position, filled, gap)}: chosen boxes as they are, gaps between two of them filled when short,
    without a cut and within the jump limit."""
    out = {f: dict(position=(x, y), filled=False, gap=0) for f, (x, y, _) in points.items()}
    frames = sorted(points)
    for a, b in zip(frames, frames[1:]):
        gap = b - a - 1
        if not 0 < gap <= settings['max_gap'] or cut_between(a, b, cuts):
            continue
        start, end = points[a][:2], points[b][:2]
        if math.dist(carry(start, a, b, matrices), end) > settings['jump'] * scale(b) * (b - a):
            continue
        for f in range(a + 1, b):
            t = (f - a) / (b - a)
            p, q = carry(start, a, f, matrices), carry(end, b, f, matrices)
            out[f] = dict(position=(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t), filled=True, gap=gap)
    return out


def ball_path(balls, rows, heights, settings):
    """{frame: dict(position, filled, gap)} of a clip from ball boxes (frame, x1, y1, x2, y2, score), flow camera rows
    and {frame: median player box height}; frames without a ball are left out."""
    found = candidates(balls, settings['keep_score'])
    matrices, cuts = camera(rows)
    median = float(np.median(list(heights.values()))) if heights else 100.0
    scale = lambda frame: heights.get(frame, median)
    return fill(chosen(pieces(found, matrices, cuts, scale, settings), settings['start_score']), matrices, cuts,
                scale, settings)


def frame_heights(tracks, classes):
    """{frame: median box height of the tracks of the given classes} from tracking rows (frame, track, cls, xyxy, s)."""
    tracks = np.asarray(tracks, float).reshape(-1, 8)
    use = tracks[np.isin(tracks[:, 2], list(classes))]
    out = {}
    for frame in np.unique(use[:, 0]).astype(int).tolist():
        rows = use[use[:, 0] == frame]
        out[frame] = float(np.median(rows[:, 6] - rows[:, 4]))
    return out
