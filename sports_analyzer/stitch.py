"""Broken tracks of one clip joined into one identity: a piece may continue an earlier piece that ended before it
started when time, position (moved by the camera and its own last movement, in box heights), box height, shirt colour
and team fit; all candidate pairs of a clip are solved at once as an assignment, not greedily."""
from collections import Counter

import cv2
import numpy as np

from .flow import CAMERA_COLUMNS, IDENTITY, apply, by_frame, chain
from .teams import grass_hue, mark_outliers, shirt_feature, track_features

BIG = 1e6


def pieces(tracks, keep, motion=None, last_k=5):
    """{track: piece} of tracks whose most frequent class is in `keep`: first and last frame, end boxes and the mean
    camera-compensated feet movement per frame over its last `last_k` frame pairs (None without motion rows)."""
    out = {}
    ids = tracks[:, 1].astype(int)
    for t in np.unique(ids).tolist():
        rows = tracks[ids == t]
        rows = rows[np.argsort(rows[:, 0], kind='stable')]
        if Counter(rows[:, 2].astype(int).tolist()).most_common(1)[0][0] not in keep:
            continue
        first, last = int(rows[0, 0]), int(rows[-1, 0])
        out[t] = dict(first=first, last=last, start=tuple(rows[0, 3:7]), end=tuple(rows[-1, 3:7]), boxes=len(rows),
                      velocity=None)
    if motion is not None and len(motion):
        for t, p in out.items():
            rows = motion[(motion[:, 1] == t) & (motion[:, 0] > p['last'] - last_k) & (motion[:, 0] <= p['last'])]
            if len(rows):
                p['velocity'] = (float(np.mean(rows[:, 3] - rows[:, 5])), float(np.mean(rows[:, 4] - rows[:, 6])))
    return out


def gap_camera(rows, start, end):
    """Chained camera matrix from frame start to frame end (identity for a missing or invalid pair) and whether a cut
    lies between them; `rows` maps the later frame of a pair to its camera row."""
    valid, cut = CAMERA_COLUMNS.index('valid'), CAMERA_COLUMNS.index('cut')
    found = [rows.get(f) for f in range(start + 1, end + 1)]
    matrices = [r[1:7].reshape(2, 3) if r is not None and r[valid] == 1 else IDENTITY for r in found]
    return chain(matrices), any(r is not None and r[cut] for r in found)


def foot(box):
    return (float(box[0] + box[2]) / 2, float(box[3]))


def height(box):
    return max(float(box[3] - box[1]), 1.0)


def offset(a, b, camera, fps):
    """Distance in box heights of the start of piece b from the end of piece a moved by the camera over the gap and by
    a's own last movement (for at most one second); and whether a cut lies in the gap."""
    matrix, cut = gap_camera(camera, a['last'], b['first'])
    point = apply(matrix, foot(a['end']))[0]
    if a['velocity'] is not None:
        point = point + np.asarray(a['velocity']) * min(b['first'] - a['last'], fps)
    scale = (height(a['end']) + height(b['start'])) / 2
    return float(np.linalg.norm(point - np.asarray(foot(b['start']), float))) / scale, cut


def shirt_gap(features, a, b):
    """L1 distance (0-2) of the shirt features of two tracks, None when one has none."""
    if a not in features or b not in features:
        return None
    return float(np.abs(features[a] - features[b]).sum())


def pair_table(parts, features, teams, camera, fps, longest_s, ratio_limit):
    """Measures of every ordered pair with a gap of 1 frame up to longest_s seconds and a fitting box height:
    gap in frames, distance in box heights, cut in the gap, shirt distance (None if unknown), teams differ."""
    out = []
    for a, pa in parts.items():
        for b, pb in parts.items():
            gap = pb['first'] - pa['last']
            if a == b or gap < 1 or gap > longest_s * fps:
                continue
            ratio = height(pa['end']) / height(pb['start'])
            if max(ratio, 1 / ratio) > ratio_limit:
                continue
            distance, cut = offset(pa, pb, camera, fps)
            out.append(dict(a=a, b=b, gap=gap, distance=distance, cut=cut, shirt=shirt_gap(features, a, b),
                            other_team=a in teams and b in teams and teams[a] != teams[b]))
    return out


def select(table, settings, fps):
    """(earlier, later, cost) of the pairs of a pair_table that may be joined under the settings; cost below 1.

    Never across a camera cut, never across teams; shirt and position within their limits, the position limit grows
    by spread_per_s box heights per second of gap."""
    longest = settings['max_gap_s'] * fps
    out = []
    for r in table:
        if r['cut'] or r['other_team'] or r['gap'] > longest:
            continue
        if r['shirt'] is not None and r['shirt'] > settings['shirt_limit']:
            continue
        allowed = settings['position_limit'] + settings['spread_per_s'] * r['gap'] / fps
        if r['distance'] > allowed:
            continue
        shirt = r['shirt'] / settings['shirt_limit'] if r['shirt'] is not None else 0.5
        out.append((r['a'], r['b'], 0.5 * r['distance'] / allowed + 0.3 * shirt + 0.2 * r['gap'] / longest))
    return out


def candidates(parts, features, teams, camera, fps, settings):
    """(earlier, later, cost) of every pair that may be joined; cost below 1, lower is better."""
    return select(pair_table(parts, features, teams, camera, fps, settings['max_gap_s'], settings['height_ratio']),
                  settings, fps)


def hungarian(cost):
    """Column of each row of a square cost matrix with the least total cost (shortest augmenting paths)."""
    cost = np.asarray(cost, float)
    n = len(cost)
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    p, way = np.zeros(n + 1, int), np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(n + 1, np.inf), np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            current = cost[p[j0] - 1] - u[p[j0]] - v[1:]
            free = ~used[1:]
            better = free & (current < minv[1:])
            minv[1:][better] = current[better]
            way[1:][better] = j0
            ranked = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(ranked)) + 1
            delta = ranked[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    out = np.zeros(n, int)
    out[p[1:] - 1] = np.arange(n)
    return out.tolist()


def components(edges):
    """Groups of candidate pairs that share a piece as predecessor or successor."""
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in edges:
        parent[root(('out', a))] = root(('in', b))
    groups = {}
    for edge in edges:
        groups.setdefault(root(('out', edge[0])), []).append(edge)
    return list(groups.values())


def assign(edges, skip=0.5):
    """Links (earlier, later) with the least total cost, each piece at most one successor and one predecessor; a link
    is made when its cost is below twice `skip`, the cost of leaving both ends unlinked."""
    links = []
    for group in components(edges):
        rows, cols = sorted({a for a, _, _ in group}), sorted({b for _, b, _ in group})
        n, m = len(rows), len(cols)
        cost = np.full((n + m, m + n), BIG)
        for a, b, c in group:
            cost[rows.index(a), cols.index(b)] = c
        cost[np.arange(n), m + np.arange(n)] = skip
        cost[n + np.arange(m), np.arange(m)] = skip
        cost[n:, m:] = 0.0
        for r, c in enumerate(hungarian(cost)[:n]):
            if c < m and cost[r, c] < BIG:
                links.append((rows[r], cols[c]))
    return sorted(links)


def chains(links, ids):
    """{track: stitched id} following the links; the stitched id is the first piece of its chain."""
    before = {b: a for a, b in links}
    out = {}
    for t in ids:
        head = t
        while head in before:
            head = before[head]
        out[t] = head
    return out


def piece_features(parts, tracks, images, feature, step):
    """Shirt feature per piece from its boxes at its first and last frame and every `step`-th frame of the clip;
    `images(frames)` gives {frame: BGR image}."""
    wanted = {}
    for t, p in parts.items():
        for f in {p['first'], p['last']} | {f for f in range(p['first'], p['last'] + 1) if (f - 1) % step == 0}:
            wanted.setdefault(f, set()).add(t)
    rows = {(int(r[0]), int(r[1])): tuple(r[3:7]) for r in tracks if int(r[1]) in parts}
    samples = []
    for f, image in images(sorted(wanted)).items():
        grass = grass_hue(image, feature) if feature.get('grass') else None
        samples += [(t, shirt_feature(image, rows[f, t], feature, grass)) for t in sorted(wanted[f]) if (f, t) in rows]
    return track_features(samples)


def stitch(tracks, camera, motion, images, fps, settings, teams_config, keep):
    """{track: stitched id} for the tracks of class ids `keep` of one clip, the links made and the candidates."""
    parts = pieces(tracks, keep, motion)
    features = piece_features(parts, tracks, images, teams_config['feature'], settings['feature_step'])
    teams, _ = mark_outliers(features, teams_config['outliers']['limit'], teams_config['outliers']['rounds']) \
        if len(features) >= 4 else ({}, set())
    edges = candidates(parts, features, teams, by_frame(camera), fps, settings)
    links = assign(edges)
    return chains(links, parts), links, edges


def relabel(rows, mapping, column=1):
    """Copy of an array with the track column replaced through the mapping (ids not in it stay)."""
    out = np.array(rows, copy=True)
    if len(out):
        out[:, column] = [mapping.get(int(t), int(t)) for t in out[:, column]]
    return out


def read_images(paths):
    """images(frames) for stitch: {frame: BGR image} read from a {frame: path} map."""
    return lambda frames: {f: cv2.imread(str(paths[f])) for f in frames if f in paths}
