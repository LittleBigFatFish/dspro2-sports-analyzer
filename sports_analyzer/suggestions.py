"""One suggestion for every player of a frame from the rule modules situation, pass_options and movement.

A frame is the pitch-mode frame of sports_analyzer.analytics; players may carry a tag (default P<id>) and a velocity.
Every player gets one kind of KINDS and one short sentence. Rule, first match wins:

1. Referee, team not known or no position: none, the text says why.
2. No holder (no ball, no placed player within the holder radius, or a holder without a known team): the situation
   label of each player, under_pressure (from whom), marked (by whom, how far) or free.
3. Ball holder: under pressure (label under_pressure) with an open option: pass to the best ranked open option; under
   pressure without one: protect; not under pressure: carry_or_pass, naming the best open option.
4. Teammates of the holder: the best ranked open option show, other open options available, blocked lanes open_lane
   (the nearest blocking opponent and a move: the open space move of the situation rules, else lane_open metres
   across the pass line away from the blocker); a teammate without an option gets its label.
5. Opponents of the holder: the nearest to the holder press; then, nearest pairs first and one job each, the nearest
   defender of each free teammate of the holder mark; then defenders within lane_open of the pass line to the best
   ranked option hold_lane; all others keep_shape.

With velocities the movement state is added to every text, and the target of each closing_down pair is told who
closes it down and in how many seconds; the kind stays. Distances are whole metres; directions use the words of the
axes setting (none for pitch positions: "into space"). Links for a drawing: holder to the best open option (pass),
presser to holder (press), marker to the free player (mark).
"""
import math
from pathlib import Path

import yaml

from . import analytics, movement, pass_options
from . import situation as rules

ROOT = Path(__file__).resolve().parents[1]
KINDS = ('pass', 'protect', 'carry_or_pass', 'show', 'available', 'open_lane', 'press', 'mark', 'hold_lane',
         'keep_shape', 'under_pressure', 'marked', 'free', 'none')
CONFIGS = ('situation_config', 'pass_options_config', 'analytics_config', 'movement_config')
SECTORS = (('+x',), ('+x', '+y'), ('+y',), ('-x', '+y'), ('-x',), ('-x', '-y'), ('-y',), ('+x', '-y'))


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}


def settings_from(config, base=ROOT, axes=None):
    """Settings of suggest from a configs/suggestions.yaml dict and the frozen blocks of the configs it names."""
    base = Path(base)
    found, passes, holder, moves = (read_yaml(base / config[k]) for k in CONFIGS)
    rule, chosen = found.get('chosen') or {}, passes.get('chosen') or {}
    if any(rule.get(k) is None for k in rules.RULE_KEYS):
        raise ValueError(f'situation chosen: {list(rules.RULE_KEYS)} must be set')
    if chosen.get('distance_weight') is None or chosen.get('cap') is None:
        raise ValueError('pass options chosen: distance_weight and cap must be set')
    axes = axes or config['axes']
    return dict(situation=rule, holder=holder['pitch'], axes=axes, words=(config.get('words') or {}).get(axes),
                states=config.get('states') or {},
                pass_rule=dict(lane_open=passes['rule']['lane_open'], distance_weight=chosen['distance_weight'],
                               cap=chosen['cap']),
                movement=dict(limits=moves['bands']['limits_kmh'], names=moves['bands']['names'],
                              horizon=moves['next']['horizon_s'], radius=moves['next']['pressure_radius_m']))


def load_settings(base='.', config='configs/suggestions.yaml', axes=None):
    """Settings of suggest from configs/suggestions.yaml under `base`, the repository root."""
    return settings_from(read_yaml(Path(base) / config), base, axes)


def tag(p):
    return p.get('tag') or f'P{p["id"]}'


def metres(distance):
    return f'{int(math.floor(distance + 0.5))} m'


def toward(move, words):
    """Words of the nearest of eight directions of a move (dx, dy); into space without axis words."""
    if not words:
        return 'into space'
    sector = int(round(math.degrees(math.atan2(move[1], move[0])) / 45)) % 8
    return ' and '.join(words[k] for k in SECTORS[sector])


def why_not(p):
    """Why a player gets no suggestion, None when it gets one."""
    if p['role'] not in rules.FIELD:
        return 'referee' if p['role'] == 'referee' else f'role {p["role"]}'
    if p.get('team') is None:
        return 'team not known'
    return 'no position on the ground' if p.get('position') is None else None


def entry(kind, text, partner=None):
    return dict(kind=kind, text=text, partner=partner)


def label_entry(s, people, rule):
    """free, marked or under_pressure of one situation with the opponent it names."""
    near = s['nearest']
    if s['label'] == 'free':
        seen = f', nearest opponent {tag(people[near])} at {metres(s["distance"])}' if near is not None else \
            ', no opponent seen'
        return entry('free', 'free' + seen, near)
    if s['label'] == 'marked':
        return entry('marked', f'marked by {tag(people[near])}, {metres(s["distance"])}', near)
    more = f', {s["pressure"]} opponents within {metres(rule["pressure_m"])}' if s['pressure'] > 1 else ''
    return entry('under_pressure', f'under pressure from {tag(people[near])}, {metres(s["distance"])}{more}', near)


def find_holder(frame, settings, sits, people):
    """Holder id with a known team and placed, else None, and the notes."""
    if frame.get('ball') is None:
        return None, ['no ball']
    who = pass_options.holder(frame, settings['holder'])
    if who is None:
        near, distance = analytics.nearest(frame)
        return None, ['no ball holder: ' + (f'nearest player {tag(people[near])} at {metres(distance)} from the ball'
                                            if near is not None else 'no player placed')]
    if who not in sits:
        return None, [f'ball holder {tag(people[who])} has no known team']
    return who, []


def blockers(start, end, rivals, limit):
    """(distance, id) of the opponents within `limit` metres of the pass start-end, between both, nearest first."""
    found = [(pass_options.lane(start, end, [pass_options.point(p['position'])]), p['id']) for p in rivals]
    return sorted(((d, k) for d, k in found if d < limit), key=lambda r: (r[0], str(r[1])))


def across(start, end, spot, step):
    """Move of `step` metres across the line start-end, to the side away from `spot`."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    nx, ny = -dy / math.hypot(dx, dy), dx / math.hypot(dx, dy)
    sign = -1.0 if (spot[0] - start[0]) * nx + (spot[1] - start[1]) * ny >= 0 else 1.0
    return sign * nx * step, sign * ny * step


def gap(a, b):
    return math.dist(pass_options.point(a['position']), pass_options.point(b['position']))


def holder_entry(who, sits, people, target, ranked):
    s = sits[who]
    near = f'{tag(people[s["nearest"]])} at {metres(s["distance"])}' if s['nearest'] is not None else None
    best = f'{tag(people[target["id"]])}, {metres(target["distance"])}, lane open' if target else None
    if s['label'] == 'under_pressure':
        if target:
            return entry('pass', f'pass to {best} (under pressure from {near})', target['id'])
        why = 'no open pass' if ranked else 'no teammate to pass to'
        return entry('protect', f'protect the ball: under pressure from {near}, {why}', s['nearest'])
    room = f'room to carry (nearest opponent {near})' if near else 'room to carry (no opponent seen)'
    rest = f'or pass to {best}' if target else 'no open pass' if ranked else 'no teammate to pass to'
    return entry('carry_or_pass', f'{room}; {rest}', target and target['id'])


def mate_entry(option, target, me, sits, people, rivals, settings):
    rule, start = settings['pass_rule'], pass_options.point(me['position'])
    length = metres(option['distance'])
    if option is target:
        return entry('show', f'show for the ball: lane from {tag(me)} open, {length}', me['id'])
    if option['open']:
        return entry('available', f'available: lane from {tag(me)} open, {length}', me['id'])
    _, by = blockers(start, option['position'], rivals, rule['lane_open'])[0]
    s = sits[option['id']]
    move = s['space'] if s['step'] else across(start, option['position'], pass_options.point(people[by]['position']),
                                              rule['lane_open'])
    way = toward(move, settings['words'])
    return entry('open_lane', f'lane from {tag(me)} blocked by {tag(people[by])}: move {way}, '
                              f'{metres(math.hypot(*move))}, to open it', by)


def with_ball(frame, settings, who, sits, people):
    """Entries and links of the holder, its teammates and its opponents."""
    rule, me = settings['pass_rule'], people[who]
    ranked = pass_options.options(frame, who, rule)
    target = next((o for o in ranked if o['open']), None)
    rivals = [people[k] for k, s in sits.items() if s['team'] != me['team']]
    out, links = {who: holder_entry(who, sits, people, target, ranked)}, []
    if target:
        links.append((who, target['id'], 'pass'))
    for option in ranked:
        out[option['id']] = mate_entry(option, target, me, sits, people, rivals, settings)
    for k, s in sits.items():
        if k not in out and s['team'] == me['team']:
            out[k] = label_entry(s, people, settings['situation'])
    if rivals:
        presser = min(rivals, key=lambda p: (gap(p, me), str(p['id'])))
        out[presser['id']] = entry('press', f'press {tag(me)}, the ball holder, {metres(gap(presser, me))} away', who)
        links.append((presser['id'], who, 'press'))
    free = [people[k] for k, s in sits.items() if s['team'] == me['team'] and k != who and s['label'] == 'free']
    pairs = sorted(((gap(d, a), d, a) for d in rivals if d['id'] not in out for a in free),
                   key=lambda r: (r[0], str(r[1]['id']), str(r[2]['id'])))
    covered = set()
    for distance, d, a in pairs:
        if d['id'] in out or a['id'] in covered:
            continue
        out[d['id']] = entry('mark', f'mark {tag(a)}, free, {metres(distance)} away', a['id'])
        covered.add(a['id'])
        links.append((d['id'], a['id'], 'mark'))
    if ranked and not ranked[0]['open']:
        best = ranked[0]
        for _, k in blockers(pass_options.point(me['position']), best['position'], rivals, rule['lane_open']):
            if k not in out:
                out[k] = entry('hold_lane', f'hold the lane from {tag(me)} to {tag(people[best["id"]])}', best['id'])
    for d in rivals:
        out.setdefault(d['id'], entry('keep_shape', 'keep the shape'))
    return out, links


def add_movement(frame, settings, out, people):
    """Movement state and closing-down notes appended to the texts; kinds unchanged."""
    if not any(p.get('velocity') is not None for p in frame['players']):
        return
    m = settings['movement']
    for key, state in movement.movement_states(frame, m['limits'], m['names']).items():
        if state is not None and key in out:
            out[key]['text'] += f'; {settings["states"].get(state, state.replace("_", " "))}'
            out[key]['state'] = state
    for item in movement.closing_down(frame, m['horizon'], m['radius']):
        target = out.get(item['target'])
        if target is not None:
            target['text'] += f'; {tag(people[item["presser"]])} closes you down in {item["time_to_reach"]:.1f} s'
            target.setdefault('closed_by', []).append(item['presser'])


def suggest(frame, settings, *, require_opponents=False):
    """{players: {id: dict(kind, text, partner)}, texts: {id: text}, links: [(id, id, kind)], holder, notes}.

    Video can withhold tactical advice when fewer than two teams have positions on the map.
    `settings` from load_settings, or a configs/suggestions.yaml dict, read with the configs it names.
    """
    settings = settings if 'pass_rule' in settings else settings_from(settings)
    people = {p['id']: p for p in frame['players']}
    sits = rules.player_situations(frame, settings['situation'])
    who, notes = find_holder(frame, settings, sits, people)
    out, links = {p['id']: entry('none', why) for p in frame['players'] if (why := why_not(p))}, []
    if require_opponents and sits and len({s['team'] for s in sits.values()}) < 2:
        notes.append('no opponent located on the map')
        out.update({k: entry('none', 'cannot assess pressure or passes without opponents') for k in sits})
    elif who is None:
        out.update({k: label_entry(s, people, settings['situation']) for k, s in sits.items()})
    else:
        found, links = with_ball(frame, settings, who, sits, people)
        out.update(found)
    add_movement(frame, settings, out, people)
    out = {p['id']: out[p['id']] for p in frame['players']}
    return dict(players=out, texts={k: v['text'] for k, v in out.items()}, links=links, holder=who, notes=notes)
