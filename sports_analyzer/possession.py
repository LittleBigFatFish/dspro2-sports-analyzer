"""Ball possession per team from our tracks and ball boxes, next to the same rule on the annotated boxes of a clip."""
from collections import Counter, defaultdict
import math
import statistics

import numpy as np

from sports_analyzer.analytics import (HOLDER_ROLES, centre, feet, holders, holding, interpolate_ball, known_teams,
                                       nearest, passes, possessions)

TEAM_NAMES = ('left', 'right')
VARIANTS = ('held', 'last_holder')
COUNTS = ('frames', 'annotated_frames', 'annotated_ball_frames', 'annotated_multi_ball_frames', 'ours_ball_frames',
          'ours_ball_frames_filled', 'ball_both_frames', 'ball_inside', 'reference_active_frames', 'ours_active_frames',
          'both_active_frames', 'same_team_frames', 'reference_possessions', 'ours_possessions',
          'ours_team_possessions', 'reference_passes', 'ours_passes', 'reference_turnovers', 'ours_turnovers')
RATIOS = dict(annotated_ball_share=('annotated_ball_frames', 'frames'), ours_ball_share=('ours_ball_frames', 'frames'),
              ours_ball_share_filled=('ours_ball_frames_filled', 'frames'),
              ball_share_inside=('ball_inside', 'ball_both_frames'),
              frame_agreement=('same_team_frames', 'both_active_frames'),
              coverage=('both_active_frames', 'reference_active_frames'),
              pass_count_ratio=('ours_passes', 'reference_passes'),
              turnover_count_ratio=('ours_turnovers', 'reference_turnovers'))
SHARE_COLUMNS = tuple(c for v in VARIANTS for c in (f'reference_{v}_share', f'ours_{v}_share', f'{v}_difference',
                                                    f'constant_{v}_difference'))
PASS_COLUMNS = (*(f'{s}_{t}_passes' for s in ('reference', 'ours') for t in TEAM_NAMES), 'pass_difference',
                'pass_relative_difference', 'pass_judged', 'pass_not_judged_reason')
CLIP_COLUMNS = (*COUNTS, *RATIOS, *SHARE_COLUMNS, 'judged', 'not_judged_reason', *PASS_COLUMNS)


def ratio(a, b):
    return a / b if b else None


def choose_ball(balls, min_score):
    """Highest-scoring ball box per frame at `min_score` or more, {frame: (x1, y1, x2, y2)}; the first wins a tie."""
    chosen, best = {}, {}
    for frame, x1, y1, x2, y2, score in np.asarray(balls, float).reshape(-1, 6).tolist():
        frame = int(frame)
        if score >= min_score and score > best.get(frame, -np.inf):
            chosen[frame], best[frame] = (x1, y1, x2, y2), score
    return chosen


def split_tracks(tracks, split_ids):
    """Tracks whose most frequent class is a split class, as scripts/evaluate_tracked_teams.py picks them."""
    ids = tracks[:, 1].astype(int)
    return {t for t in np.unique(ids).tolist()
            if Counter(tracks[ids == t, 2].astype(int).tolist()).most_common(1)[0][0] in split_ids}


def named_teams(teams, flip):
    """Annotated team name per track from our groups 0 and 1 under the clip's group-to-label flip."""
    return {t: TEAM_NAMES[g ^ flip] for t, g in teams.items() if g is not None}


def track_people(tracks, split, teams):
    """{frame: [(track, team, 'player', xyxy)]} of the split tracks, team None without one; other tracks left out.

    Only players and goalkeepers can hold (analytics.HOLDER_ROLES); a split track without a team still counts as the
    nearest player, a referee-class track never enters. Boxes without area are left out.
    """
    people = defaultdict(list)
    for frame, track, _, x1, y1, x2, y2, _ in np.asarray(tracks, float).reshape(-1, 8).tolist():
        track = int(track)
        if track in split and x2 > x1 and y2 > y1:
            people[int(frame)].append((track, teams.get(track), 'player', (x1, y1, x2, y2)))
    return dict(people)


def annotated_people(truth):
    """Players and goalkeepers with their team (None if not left or right), and every ball as (track, xyxy) per frame.

    `truth` maps a frame to (track, kind, team, xyxy) rows as scripts/evaluate_team_split.py reads them.
    """
    people, balls = defaultdict(list), defaultdict(list)
    for frame, rows in truth.items():
        for track, kind, team, xyxy in rows:
            if xyxy is None:
                continue
            if kind in HOLDER_ROLES:
                people[frame].append((track, team if team in TEAM_NAMES else None, kind, tuple(xyxy)))
            elif kind == 'ball':
                balls[frame].append((track, tuple(xyxy)))
    return dict(people), dict(balls)


def person(track, team, role, xyxy):
    position, height = feet(xyxy)
    return dict(id=track, team=team, role=role, position=position, height=height)


def ball_key(track, xyxy, people):
    """Sort key of an annotated ball: distance to the nearest person in player heights as analytics.nearest measures
    it, then the lower track, which alone decides in a frame without people."""
    distance = nearest(dict(ball=centre(xyxy), players=[person(*p) for p in people]), 'image')[1]
    return math.inf if distance is None else distance, track is None, track or 0


def reference_ball(people, balls):
    """One annotated ball box per frame by ball_key, whatever the order of the annotation file."""
    return {f: min(rows, key=lambda r: ball_key(*r, people.get(f, [])))[1] for f, rows in balls.items()}


def image_frames(numbers, people, balls, period=1):
    """Analytics frames in image mode for the given frame numbers: feet point and box height, ball box centre."""
    return [dict(frame=f, period=period, ball=centre(balls[f]) if f in balls else None,
                 players=[person(*p) for p in people.get(f, [])]) for f in numbers]


def active_teams(owners, segments, teams):
    """Team of the last holder per frame as analytics.holding counts `last_holder`; None without one or a team."""
    active, i = {}, 0
    for frame, period, _ in owners:
        while i < len(segments) and segments[i]['start'] <= frame:
            i += 1
        last = segments[i-1] if i else None
        same = last is not None and period is not None and last['period'] == period
        active[frame] = teams.get(last['player']) if same else None
    return active


def apply_rule(frames, settings, fps):
    """Ball gaps filled, holders, possessions, holder changes and both holding shares in image mode with one analytics
    block."""
    filled = interpolate_ball(frames, settings['ball_gap'], fps)
    owners = holders(filled, settings['radius'], 'image')
    segments = possessions(owners, settings['hold'], fps)
    teams = known_teams(filled)
    return dict(frames=filled, owners=owners, segments=segments, teams=teams, shares=holding(owners, segments, teams),
                active=active_teams(owners, segments, teams), passes=passes(segments, teams, settings['max_gap'], fps))


def segment_rows(result):
    return [dict(player=s['player'], team=result['teams'].get(s['player']), start=s['start'], end=s['end'])
            for s in result['segments']]


def inside(point, xyxy, margin):
    x, y = point
    x1, y1, x2, y2 = xyxy
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


def ball_counts(annotated, chosen, filled, margin):
    """Ball frames annotated (with several balls), ours before and after filling, and our centres inside any annotated
    ball box of the frame grown by `margin`; `annotated` maps a frame to (track, xyxy) rows."""
    both = [f for f in sorted(chosen) if annotated.get(f)]
    return dict(annotated_ball_frames=sum(bool(annotated.get(f['frame'])) for f in filled),
                annotated_multi_ball_frames=sum(len(annotated.get(f['frame'], ())) > 1 for f in filled),
                ours_ball_frames=sum(f['ball'] is not None and not f['interpolated'] for f in filled),
                ours_ball_frames_filled=sum(f['ball'] is not None for f in filled), ball_both_frames=len(both),
                ball_inside=sum(any(inside(centre(chosen[f]), b, margin) for _, b in annotated[f]) for f in both))


def agreement(ours, reference):
    """Frames with an active team in the reference, in ours, in both, and in both with the same team."""
    ref = {f for f, t in reference.items() if t is not None}
    both = {f for f, t in ours.items() if t is not None} & ref
    return dict(reference_active_frames=len(ref), ours_active_frames=sum(t is not None for t in ours.values()),
                both_active_frames=len(both), same_team_frames=sum(ours[f] == reference[f] for f in both))


def team_share(shares, team):
    return shares.get(team, 0.0) if shares else None


def not_judged(row, min_frames):
    """Why a clip does not count for the share target, empty if it does; never without a reference share or with a
    frame the annotation leaves out, which the reference would read as a frame without people."""
    missing = row['frames'] - row['annotated_frames']
    if missing:
        return f'annotations missing in {missing} of {row["frames"]} frames'
    if row['reference_active_frames'] < max(min_frames, 1):
        return f'reference active in {row["reference_active_frames"]} frames, fewer than {min_frames}'
    return '' if row['ours_team_possessions'] else 'no possession of a known team in ours'


def pass_measures(result, side):
    """Passes per team and turnovers of one apply_rule result; transfers (a holder without a team) are left out."""
    found = Counter((t['kind'], t['team']) for t in result['passes'])
    return {f'{side}_passes': sum(found[('pass', t)] for t in TEAM_NAMES),
            f'{side}_turnovers': sum(found[('turnover', t)] for t in TEAM_NAMES),
            **{f'{side}_{t}_passes': found[('pass', t)] for t in TEAM_NAMES}}


def pass_compare(row):
    """Our pass count against the reference: difference, difference over the reference, and why a clip with a judged
    share does not count for the pass target (no pass in the reference)."""
    ours, reference = row['ours_passes'], row['reference_passes']
    reason = row['not_judged_reason'] or ('' if reference else 'no pass in the reference')
    return dict(pass_difference=ours - reference, pass_relative_difference=ratio(abs(ours - reference), reference),
                pass_judged=not reason, pass_not_judged_reason=reason)


def with_ratios(counts):
    return dict(counts, **{k: ratio(counts[a], counts[b]) for k, (a, b) in RATIOS.items()})


def clip_measures(ours, reference, chosen, annotated, labelled, config):
    """One clip row from apply_rule results, our chosen and all annotated ball boxes and the frame numbers with
    annotations (`labelled`); columns as CLIP_COLUMNS."""
    team, constant = config['share_team'], config['targets']['constant']
    row = dict(frames=len(ours['frames']), annotated_frames=sum(f['frame'] in labelled for f in ours['frames']),
               **ball_counts(annotated, chosen, ours['frames'], config['ball_margin_px']),
               **agreement(ours['active'], reference['active']), reference_possessions=len(reference['segments']),
               ours_possessions=len(ours['segments']),
               ours_team_possessions=sum(ours['teams'].get(s['player']) is not None for s in ours['segments']),
               **pass_measures(reference, 'reference'), **pass_measures(ours, 'ours'))
    row = with_ratios(row)
    for v in VARIANTS:
        a, b = team_share(reference['shares'][v], team), team_share(ours['shares'][v], team)
        row.update({f'reference_{v}_share': a, f'ours_{v}_share': b,
                    f'{v}_difference': None if a is None or b is None else abs(a - b),
                    f'constant_{v}_difference': None if a is None else abs(constant - a)})
    reason = not_judged(row, config['min_reference_frames'])
    row.update(judged=not reason, not_judged_reason=reason)
    row.update(pass_compare(row))
    return {k: row[k] for k in CLIP_COLUMNS}


def pooled(rows):
    """Counts summed over clip rows, ratios from the sums."""
    return with_ratios({k: sum(r[k] for r in rows) for k in COUNTS})


def share_summary(rows, targets):
    """Judged clips within the tolerance for ours and for the constant guess, mean and median difference of ours."""
    v, tolerance = targets['variant'], targets['tolerance']
    judged = [r for r in rows if r['judged']]
    gaps = [r[f'{v}_difference'] for r in judged]
    near = lambda values: sum(round(d, 9) <= tolerance for d in values)
    within, guess = near(gaps), near(r[f'constant_{v}_difference'] for r in judged)
    return dict(clips=len(rows), judged=len(judged), not_judged=len(rows) - len(judged),
                share_not_judged=ratio(len(rows) - len(judged), len(rows)), within=within,
                share_within=ratio(within, len(judged)), constant_within=guess,
                constant_share_within=ratio(guess, len(judged)),
                mean_difference=statistics.fmean(gaps) if gaps else None,
                median_difference=statistics.median(gaps) if gaps else None)


def pass_counts_near(counts, references, tolerance):
    """Clips within `tolerance` of the reference count relative to it, and within one pass."""
    pairs = list(zip(counts, references))
    return (sum(round(abs(c - r), 9) <= tolerance * r for c, r in pairs), sum(abs(c - r) <= 1 for c, r in pairs))


def pass_summary(rows, targets):
    """Pass-judged clips with our count within pass_tolerance of the reference count and within one pass, the same
    for the constant guess pass_constant, mean and median of the relative difference, and the summed counts."""
    judged = [r for r in rows if r['pass_judged']]
    gaps, references = [r['pass_relative_difference'] for r in judged], [r['reference_passes'] for r in judged]
    within, one = pass_counts_near([r['ours_passes'] for r in judged], references, targets['pass_tolerance'])
    guess, guess_one = pass_counts_near([targets['pass_constant']] * len(judged), references,
                                        targets['pass_tolerance'])
    return dict(clips=len(rows), judged=len(judged), not_judged=len(rows) - len(judged), within=within,
                share_within=ratio(within, len(judged)), share_within_all=ratio(within, len(rows)),
                within_one=one, share_within_one=ratio(one, len(judged)), constant_within=guess,
                constant_share_within=ratio(guess, len(judged)), constant_within_one=guess_one,
                constant_share_within_one=ratio(guess_one, len(judged)),
                mean_relative_difference=statistics.fmean(gaps) if gaps else None,
                median_relative_difference=statistics.median(gaps) if gaps else None,
                reference_passes=sum(references), ours_passes=sum(r['ours_passes'] for r in judged))


def target_status(summary, targets, complete, use, key='min_clips', share='share_within'):
    """met or missed (summary[share] against targets[key]) only on every clip of a report dataset with the target
    set, otherwise not_measured."""
    if not complete or use != 'report' or targets.get(key) is None:
        return 'not_measured'
    value = summary[share]
    return 'met' if value is not None and value >= targets[key] else 'missed'
