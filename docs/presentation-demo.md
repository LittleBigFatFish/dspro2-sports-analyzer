# Football Analyzer presentation rehearsal

The Streamlit app uses the merged picture and clip pipelines. The Photo page shows estimated pressure, space,
pass options and a space-control map. The Video page shows tracking, movement and closing down. Keep a short
single-shot clip and one still image with clear jerseys, a visible ball and permission to show the footage.

## Local inputs and environment

Run from the repository root using the machine's existing app environment. Streamlit is pinned in
`requirements-app.txt` and ByteTrack's LAP dependency in `requirements-video.txt`. The app runs inference on CPU.
Use the detector checkpoint and its matching training manifest at the paths in `configs/tracking.yaml`.
Keep pretrained `models/yolo26n.pt` for the image detector and `models/yolo26n-depth.pt` for picture suggestions.
The picture and clip pipelines verify model hashes. Check the README for model preparation. On WSL, local symlinks
can point from the configured paths to an existing training checkout. FFmpeg with `libx264` on PATH converts clip
exports to browser-playable H.264 when OpenCV produces `mp4v`.

## Rehearse and open the app

Use an absolute path for each authorized input. In WSL, activate the existing environment first.

```bash
python scripts/rehearse_demo.py --clip /path/to/demo.mp4 --image /path/to/demo.jpg --seconds 4
python -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.maxUploadSize=50 --browser.gatherUsageStats=false
```

On Windows, use `.venv/Scripts/python.exe` in place of `python`. The rehearsal writes a slide, player table,
rendered clip, clip summary and checksums under `outputs/demo/`. Use the rendered clip and slide from a successful
run as a precomputed fallback. Rehearse live uploads in both Streamlit pages on the presenter machine.
Check that the video plays in the browser, the map and player table render, and the clip fits the time budget.
Retain the exact Git commit, prepared inputs and outputs used for the rehearsal.

## Player distances in a photo

Upload the original match photo. Select **Analyse space and pressure** and open **Player distances**.
Compare the same player ID in the image and on the local ground map. Each line connects a player to
their nearest visible opponent. A shared line can represent two choices. The table shows the direction
of each choice and its estimated distance. Both PNG downloads use the same detections as the tactical
overview. No extra model run is needed. With a usable map, the rehearsal also saves
`football-photo-distances.png` and `football-ground-distances.png` for offline use.

The map estimates relative positions from one view. Camera angle, missed players and incorrect team
assignments can change the result. The [photo benchmark](player-suggestions.md#whole-pipeline-with-our-own-detections)
measures matched pairs on sampled SoccerNet GSR frames. The annotated-box benchmark tests the map separately.

## Possession evidence

Select **Video** in the sidebar and choose a continuous shot. Review estimated possession, coverage and the
intervals under **Possession timeline**. The share denominator is assigned time. Coverage uses all source
frames. Left and right correspond to the clip-local team labels. The app suppresses team shares when no
control is assigned and skips possession when a cut is detected. Exported times start at the selected segment.
Use the matching trimmed segment for replay.

Open `app/possession_replay.html` in a modern browser. Select a `possession.json` from the single-shot
baseline and the matching original video. The replay shows each estimated state over time. Seek with the
timeline or scrubber. It recalculates coverage from the exported intervals and displays team shares when
there is assigned time. Compare the displayed duration with the source clip and select the exact matching video.

## What we checked

The original [Hofer export](possession-baseline.md) covered all 383 frames.
It contained 38 free and 345 unknown frames. No team share could be calculated.
In a separate five-second upload from the same recording, the app detected a cut
and skipped possession. Skipping a clip produces no coverage value.

For video we keep the instantaneous ball holder separate from sustained possession.
If fewer than two teams have mapped players, we clear held pass arrows and withhold
pressure and pass advice. The app counts rendered frames with missing team assignments,
a missing opponent or a failed perspective fit. The counts can overlap. Check the
original recording, particularly if the teams wear similar colours.

We introduced this display rule after the benchmark. The published results in
[player suggestions](player-suggestions.md) refer to the original analysis.
See also the [manual depth comparison](wp14-depth-validation.md).
