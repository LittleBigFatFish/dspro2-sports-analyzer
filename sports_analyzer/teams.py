"""Two teams per clip from shirt colour: hue histograms per track, then a two-group split."""
from collections import defaultdict

import cv2
import numpy as np


def grass_hue(image, settings):
    """Dominant hue of the saturated pixels of a BGR frame (OpenCV hue 0-179), None if there are none."""
    grass = settings['grass']
    small = cv2.resize(image, None, fx=1/grass['scale'], fy=1/grass['scale'], interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hues = hsv[hsv[:, 1] >= grass['saturation'], 0]
    return int(np.bincount(hues, minlength=180).argmax()) if len(hues) else None


def shirt_feature(image, xyxy, settings, grass=None):
    """Hue histogram of the shirt region plus brightness bins for grey pixels; None if too few pixels."""
    x1, y1, x2, y2 = xyxy
    top, bottom = (int(round(y1 + settings[k] * (y2-y1))) for k in ('top', 'bottom'))
    left, right = (int(round(x1 + settings[k] * (x2-x1))) for k in ('left', 'right'))
    crop = image[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)]
    if crop.size == 0:
        return None
    hue, saturation, value = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int).T
    keep = np.ones(len(hue), bool)
    if grass is not None and settings.get('grass'):
        gap = np.abs(hue - grass)
        keep = ~((np.minimum(gap, 180 - gap) <= settings['grass']['hue_window'])
                 & (saturation >= settings['grass']['saturation']))
    if keep.sum() < settings['min_pixels']:
        return None
    colour = keep & (saturation >= settings['min_saturation']) & (value >= settings['min_value'])
    bins, grey_bins = settings['hue_bins'], settings['value_bins']
    counts = np.concatenate([np.bincount(hue[colour] * bins // 180, minlength=bins),
                             np.bincount(value[keep & ~colour] * grey_bins // 256, minlength=grey_bins)])
    return counts / counts.sum()


def track_features(samples):
    """Mean feature per track from (track, feature) pairs; None features are skipped."""
    grouped = defaultdict(list)
    for track, feature in samples:
        if feature is not None:
            grouped[track].append(feature)
    return {track: np.mean(values, axis=0) for track, values in sorted(grouped.items())}


def l1(features, centres):
    return np.abs(features[:, None] - centres[None]).sum(2)


def split_teams(features, iterations=50):
    """Two groups with L1 k-means from a split along the first principal axis; group 0 holds the lowest track."""
    tracks = sorted(features)
    if len(tracks) < 2:
        return {track: 0 for track in tracks}
    values = np.array([features[t] for t in tracks])
    centred = values - values.mean(0)
    labels = (centred @ np.linalg.svd(centred, full_matrices=False)[2][0] > 0).astype(int)
    for _ in range(iterations):
        if labels.min() == labels.max():
            break
        new = l1(values, np.stack([values[labels == k].mean(0) for k in (0, 1)])).argmin(1)
        if (new == labels).all():
            break
        labels = new
    if labels[0] == 1:
        labels = 1 - labels
    return dict(zip(tracks, labels.tolist()))


def assign_nearest(features, assignment, others):
    """Group of the nearer group mean (L1) for tracks left out of the split, e.g. goalkeepers."""
    groups = sorted(set(assignment.values()))
    if not groups or not others:
        return {}
    centres = np.stack([np.mean([features[t] for t, g in assignment.items() if g == k], axis=0) for k in groups])
    tracks = sorted(others)
    nearest = l1(np.array([others[t] for t in tracks]), centres).argmin(1)
    return {track: groups[k] for track, k in zip(tracks, nearest)}


def small_group(assignment, threshold):
    """Share of tracks in the smaller group and whether it is under the threshold."""
    if not assignment:
        return 0.0, True
    share = sum(assignment.values()) / len(assignment)
    share = min(share, 1 - share)
    return share, share < threshold


def mark_outliers(features, limit, rounds=10, min_tracks=4):
    """Split without the tracks farther than `limit` (L1) from the nearer group mean; returns (assignment, outliers).

    Also starts without the smaller group of the first split (referees can form one); the more even result wins.
    """
    tracks = sorted(features)
    first = split_teams(features)
    larger = int(sum(first.values()) * 2 > len(first))
    starts = [tracks, [t for t in tracks if first[t] == larger]]
    results = [trim_split(features, start, limit, rounds, min_tracks) for start in starts[:1 + (len(starts[1]) >= 2)]]
    size = lambda result: (min(sum(result[0].values()), len(result[0]) - sum(result[0].values())), len(result[0]))
    return max(results, key=size)


def trim_split(features, keep, limit, rounds, min_tracks):
    """One run of mark_outliers from the tracks in `keep`."""
    tracks = sorted(features)
    for _ in range(rounds):
        assignment = split_teams({t: features[t] for t in keep})
        if len(set(assignment.values())) < 2:
            break
        centres = np.stack([np.mean([features[t] for t in keep if assignment[t] == k], axis=0) for k in (0, 1)])
        near = l1(np.array([features[t] for t in tracks]), centres).min(1)
        new = [t for t, d in zip(tracks, near) if d <= limit]
        if new == keep or len(new) < min_tracks:
            break
        keep = new
    assignment = split_teams({t: features[t] for t in keep})
    return assignment, [t for t in tracks if t not in assignment]


def frame_positions(boxes):
    """{frame: {track: (x centre, box height)}} from (frame, track, xyxy) triples."""
    positions = defaultdict(dict)
    for frame, track, (x1, y1, x2, y2) in boxes:
        positions[frame][track] = ((x1 + x2) / 2, y2 - y1)
    return dict(positions)


def shared_kit(features, tracks, positions, limit):
    """Tracks seen in a frame with another of `tracks` whose feature is within `limit` (L1): referees, not keepers."""
    frames = {t: {f for f, boxes in positions.items() if t in boxes} for t in tracks}
    return sorted(t for t in tracks if any(s != t and frames[s] & frames[t] and s in features and t in features
                                           and np.abs(features[s] - features[t]).sum() < limit for s in tracks))


def keeper_team(track, positions, assignment, settings):
    """Team of a left-out track at one end of the players: the group on his side over the clip, if also nearer to him.

    None when he is not at one end, the two tests disagree, or his box height does not fit a goalkeeper.
    """
    direction, sides, near, heights = [], [], [], []
    for boxes in positions.values():
        groups = [np.array([boxes[t] for t in boxes if assignment.get(t) == k]).reshape(-1, 2) for k in (0, 1)]
        both = len(groups[0]) and len(groups[1])
        if both:
            direction.append(groups[0][:, 0].mean() - groups[1][:, 0].mean())
        if track not in boxes or len(groups[0]) + len(groups[1]) < settings['min_players']:
            continue
        x, height = boxes[track]
        players = np.concatenate(groups)
        sides.append(2 * np.mean(players[:, 0] < x) - 1)
        heights.append(height / np.median(players[:, 1]))
        if both:
            # +1 when every group 0 player is nearer in x than every group 1 player
            near.append(np.mean(np.sign(np.abs(groups[1][:, 0] - x)[None] - np.abs(groups[0][:, 0] - x)[:, None])))
    if not sides or not near:
        return None
    side = np.median(sides)
    vote = side * np.mean(direction)
    low, high = settings['height']
    if abs(side) < settings['min_side'] or vote * np.mean(near) <= 0 or not low <= np.median(heights) <= high:
        return None
    return int(vote < 0)


def outsider_teams(features, assignment, outliers, positions, settings):
    """Team or None for every left-out track: shared kit gives None, otherwise the keeper rule decides."""
    kit = set(shared_kit(features, outliers, positions, settings['shared_kit']))
    return {t: None if t in kit else keeper_team(t, positions, assignment, settings) for t in outliers}


def score_split(assignment, truth, weights, flip=None):
    """Boxes on the right team under the better group-to-label mapping (or the given flip).

    `truth` maps a track to label 0 or 1 and `weights` to its box count; tracks without a group count as wrong boxes.
    """
    tracks = sorted(truth)
    right = {f: sum(weights[t] for t in tracks if t in assignment and assignment[t] ^ f == truth[t]) for f in (0, 1)}
    if flip is None:
        flip = int(right[1] > right[0])
    wrong = sum(1 for t in tracks if t in assignment and assignment[t] ^ flip != truth[t])
    return dict(boxes=sum(weights[t] for t in tracks), right=right[flip], tracks=len(tracks), tracks_wrong=wrong,
                tracks_unassigned=sum(t not in assignment for t in tracks), flip=flip)
