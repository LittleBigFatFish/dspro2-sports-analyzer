"""Video analysis: movement, closing down and one suggestion per player for an uploaded video clip."""
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import tempfile

import streamlit as st

# Streamlit executes this file as a script, so expose the repository package.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sports_analyzer.browser_video import browser_video
from sports_analyzer.clip_pipeline import ClipError, analyse_clip, clip_limits, load_clip_pipeline

LOGGER = logging.getLogger(__name__)
STATES = ('standing_walking', 'jogging', 'running', 'high_speed', 'sprint')
SHOWN_SETTINGS = ('imgsz', 'tracker', 'device', 'fps')
HOW_TO_READ = (
    'Cyan arrow: movement of the last second.',
    'Faint dot: position in one second.',
    'White arrow: best pass.',
    'Black arrow: press.',
    'Dashed pink line: mark.',
    'Orange arrow: closes down.',
    'Yellow box: ball holder.',
    'Map background: the team that reaches each spot first, with movement; grey: contested.',
)
CLIP_LIMITS = (
    'The accuracy numbers in docs/player-suggestions.md were measured with annotated boxes and tracks.',
    'With our own tracker, tracks break and a player can get a new tag.',
    'Movement needs at least 0.4 seconds of track.',
    'How long a link stays on screen is a display setting chosen by eye.',
    'There is no pitch position.',
    'Goalkeepers and striped shirts can land in the wrong team.',
    'The ball is often not found.',
    'Measured on SoccerNet GSR valid: direction 7 degrees off; movement state right in 79 to 80%; '
    'next second 1.28 m off against 1.91 m for "stays"; closing down right in 45% of flagged pairs '
    'against 6% for any pair.',
    'With our own tracks, as on this page (SoccerNet GSR valid): 31% of the flagged pairs are right, '
    'counting every wrong team or wrong player as a miss, against 6% for any pair; '
    '22% of the pairs that really close are found, because not every pair is tracked with movement.',
    'A player tracked for less than one second gets his movement from the time he has (at least 0.4 s); '
    'that speed is rougher.',
    'The coloured space only counts visible players; in one picture it is by distance only.',
)


@st.cache_resource(scope='session', show_spinner=False)
def clip_pipeline():
    # One tracker, flow and rule set per browser session, as for the detectors of the main page.
    return load_clip_pipeline(ROOT, device='cpu')


def tag(value):
    return value if isinstance(value, str) else f'P{value}'


def tag_order(row):
    number = row['tag'][1:]
    return row['team'] or '~', int(number) if number.isdigit() else 0, row['tag']


def run_analysis(data, name, start, seconds):
    """Analyse the upload from a temporary file that is always deleted afterwards."""
    bar = st.progress(0.0, text='Starting …')
    handle, path = tempfile.mkstemp(suffix=Path(name).suffix or '.mp4')

    def progress(fraction, text):
        bar.progress(min(max(fraction, 0.0), 1.0), text=text)

    try:
        with os.fdopen(handle, 'wb') as file:
            file.write(data)
        result = analyse_clip(clip_pipeline(), path, start=start, seconds=seconds, progress=progress)
        if result['codec'] != 'avc1':
            progress(1.0, 'Preparing video for playback')
        video, codec, warning = browser_video(result['video'], result['codec'])
        return dict(result, video=video, codec=codec, playback_warning=warning)
    finally:
        Path(path).unlink(missing_ok=True)
        bar.empty()


def show_moment(moments):
    st.subheader('Moment by moment')
    if not moments:
        st.info('No moment could be analysed in this clip.')
        return
    times = [moment['time'] for moment in moments]
    chosen = st.select_slider('Second in the clip', options=times, format_func=lambda t: f'{t:.0f} s')
    moment = moments[times.index(chosen)]
    holder = 'none found' if moment['holder'] is None else tag(moment['holder'])
    holder_column, people_column, moving_column = st.columns(3)
    holder_column.metric('Ball holder', holder)
    people_column.metric('People', moment['people'])
    moving_column.metric('Moving', moment['moving'])
    st.dataframe([
        {'Tag': row['tag'], 'Team': row['team'], 'Situation': (row['kind'] or '').replace('_', ' '),
         'Recommendation': row['text'], 'Movement state': (row['state'] or 'not known').replace('_', ' ')}
        for row in moment['rows']
    ], hide_index=True)
    closing = [f"{tag(c['by'])} closes down {tag(c['on'])} in {c['seconds']:.1f} s"
               for c in moment['closing']]
    st.write('Closing down: ' + ('; '.join(closing) or 'none at this moment'))
    st.caption(f"Notes: {'; '.join(moment['notes']) or 'nothing missing'}")


def show_possession(report):
    st.subheader('Estimated possession')
    if report is None:
        st.info('Camera cut detected. Select a continuous shot for possession analysis.')
        return
    left, right, coverage = st.columns(3)
    for column, label, key in ((left, 'Left team', 'team_1'), (right, 'Right team', 'team_2')):
        share = report['team_shares'][key]
        column.metric(label, 'N/A' if share is None else f'{share:.1%}')
    coverage.metric('Coverage', f"{report['coverage']:.1%}")
    seconds = report['seconds']
    st.caption(f"Assigned {seconds['team_1'] + seconds['team_2']:.2f} s · "
               f"Free {seconds['free']:.2f} s · Unknown {seconds['unknown']:.2f} s")
    if report['coverage'] == 0:
        st.info('No sustained control could be assigned to a team in this segment. '
                'A ball holder in one frame is insufficient for a team share.')
    st.caption('Free means the accepted ball was beyond the reach of every tracked player. '
               'Unknown means control could not be established.')
    st.caption('Shares use assigned time. Coverage measures assigned time across the entire segment. '
               'Left and right refer to average team positions in this clip.')
    with st.expander('Possession timeline'):
        st.caption('Times are relative to the analysed segment.')
        labels = dict(team_1='Left team', team_2='Right team', unknown='Unknown', free='Free')
        st.dataframe([{'Start (s)': round(row['start_s'], 3), 'End (s)': round(row['end_s'], 3),
                       'State': labels[row['state']]} for row in report['intervals']], hide_index=True)
        st.download_button('Download possession JSON', json.dumps(report, indent=2),
                           file_name='possession.json', mime='application/json', on_click='ignore')


def show_result(result):
    if result.get('playback_warning'):
        st.warning(result['playback_warning'])
    else:
        st.video(result['video'], format='video/mp4')
    st.caption(f"{result['frames']} frames at {result['fps']:.0f} fps, "
               f"{result['seconds_rendered']:.0f} s rendered, codec {result['codec']}")
    st.download_button('Download video', data=result['video'], file_name='football-video-analysis.mp4',
                       mime='video/mp4', on_click='ignore')

    tracks, events, duration = st.columns(3)
    tracks.metric('Player tags', len(result['players']))
    events.metric('Closing-down events', len(result['events']))
    duration.metric('Video analysed', f"{result['seconds_rendered']:g} s")
    st.caption('A player can receive a new tag when tracking breaks.')

    if result.get('warnings'):
        st.warning('Review team assignments and spacing. ' + '. '.join(result['warnings']))

    if 'possession' in result:
        show_possession(result['possession'])

    st.subheader('Movement per player')
    st.caption('Percentages show the share of classified movement samples in each speed band.')
    st.dataframe([
        {'Tag': p['tag'], 'Team': p['team'], 'Role': p['role'], 'Seconds seen': p['seconds_seen'],
         **{state.replace('_', ' ').capitalize(): round(100 * p[state]) for state in STATES},
         'Top state': (p['top_state'] or 'no movement known').replace('_', ' '), 'Closes down': p['closes_down'],
         'Closed down': p['closed_down']}
        for p in sorted(result['players'], key=tag_order)
    ], hide_index=True, column_config={
        state.replace('_', ' ').capitalize(): st.column_config.NumberColumn(format='%d%%')
        for state in STATES
    })

    st.subheader('Closing down')
    if not result['events']:
        st.write('No player was found closing down an opponent in this clip.')
    else:
        st.dataframe([
            {'Time in the clip': f"{e['time']:.1f} s", 'Who': tag(e['by']), 'On whom': tag(e['on']),
             'Seconds to reach': round(e['seconds_to_reach'], 1)}
            for e in result['events']
        ], hide_index=True)

    show_moment(result['moments'])

    with st.expander('Analysis details'):
        st.write(f"Notes: {'; '.join(result['notes']) or 'nothing missing'}")
        seconds = result['seconds']
        track_column, teams_column, flow_column, rules_column = st.columns(4)
        track_column.metric('Tracking', f"{seconds['track']:.0f} s")
        teams_column.metric('Teams', f"{seconds['teams']:.0f} s")
        flow_column.metric('Optical flow', f"{seconds['flow']:.0f} s")
        rules_column.metric('Rules and video', f"{seconds['rules_and_render']:.0f} s")
        st.caption(f"Total {seconds['total']:.0f} s. Settings: "
                   + ' · '.join(f'{key} {value}' for key, value in result['settings'].items()
                                if key in SHOWN_SETTINGS))
    with st.expander('How to read it'):
        st.markdown('\n'.join(f'- {line}' for line in HOW_TO_READ))
    with st.expander('Limits'):
        st.markdown('\n'.join(f'- {line}' for line in CLIP_LIMITS))


def main():
    st.title('Sports Analyzer')
    st.subheader('Video analysis')
    st.write('Track players, review movement and see who closes down an opponent. '
             'Select a moment to explore individual passing and marking options.')

    limits = clip_limits(ROOT)
    with st.sidebar:
        st.header('Video settings')
        start = st.number_input('Start second', min_value=0.0, value=0.0, step=1.0)
        seconds = st.slider('Seconds to analyse', 2, limits['max_seconds'], limits['default_seconds'])
        st.caption('Fine-tuned YOLO26n · ByteTrack · Optical flow · CPU')
        st.caption('Choose a continuous shot for the possession estimate.')

    # The server limit of the launcher caps the upload as well.
    max_mib = min(limits['max_mib'], st.get_option('server.maxUploadSize'))
    uploaded = st.file_uploader('Choose a video clip', type=limits['formats'], max_upload_size=max_mib)
    st.caption(f"{', '.join(f.upper() for f in limits['formats'])} · up to {max_mib} MiB · "
               f"up to {limits['max_seconds']} seconds are analysed")
    if uploaded is None:
        for key in ('clip_upload_id', 'clip_result'):
            st.session_state.pop(key, None)
        st.info('Choose a clip to start the analysis.')
        return

    data = uploaded.getvalue()
    upload_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get('clip_upload_id') != upload_id:
        st.session_state.pop('clip_result', None)
        st.session_state.clip_upload_id = upload_id

    if st.button('Analyse video', type='primary'):
        st.session_state.pop('clip_result', None)
        try:
            result = run_analysis(data, getattr(uploaded, 'name', 'clip.mp4'), float(start), seconds)
            st.session_state.clip_result = dict(result, start=float(start), length=seconds)
        except ClipError as exc:
            st.error(str(exc))
            return
        except Exception:
            LOGGER.exception('Clip analysis failed')
            st.error('Clip analysis failed. See the terminal for details. '
                     'Check the clip and environment, then try again.')
            return

    result = st.session_state.get('clip_result')
    if result is None:
        st.info('Click “Analyse video” to see the result.')
        return
    if (result['start'], result['length']) != (start, seconds):
        st.info('The selected time range has changed. Click “Analyse video” to update the results.')
        return
    st.caption(f"Analysis starts at {result['start']:g} s in the original video.")
    show_result(result)


if __name__ == '__main__':
    main()
