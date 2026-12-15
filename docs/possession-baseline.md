# Single-shot team possession baseline

We reuse the combined checkpoint, ByteTrack and the existing jersey-based team
split. This first integration estimates team possession for one continuous,
constant-frame-rate clip from a video-format tracking run. Confirm the shot and
frame rate before scoring. Group IDs are local to the clip and must be matched
to the reference teams by shirt appearance before comparing possession.

## Reproduce the run

### Activate the Python environment and run the tests

On the GPU machine, we run from the possession worktree and activate the
existing Python 3.12 CUDA environment from the training worktree. A separate
Git worktree does not contain or activate that environment automatically.

```bash
cd /home/johan/projects/dspro2-possession &&
source /home/johan/projects/dspro2-training/.venv-cuda/bin/activate &&
command -v python &&
python --version
```

Keep using the same terminal, or repeat the activation in a new one. On
another machine, use the path to its own project environment.

```bash
python -m unittest tests.test_analytics tests.test_skillcorner tests.test_skillcorner_eval \
  tests.test_tracking tests.test_team_split_video tests.test_report_table
```

### Reuse or create a tracking run

For a single local clip we use `--video`. This path requires no MultiSports
dataset or annotation file. After activating the environment, set `VIDEO` to
the path of a local, approved single-shot CFR clip. Run the following from
`/home/johan/projects/dspro2-possession`:

```bash
(
  set -e
  : "${VIDEO:?Set VIDEO to the path of the local clip}"
  test -f "$VIDEO" || { printf 'Video not found: %s\n' "$VIDEO" >&2; exit 1; }
  python -m pip install -r requirements-video.txt
  mkdir -p outputs/tracking
  run_root=$(mktemp -d outputs/tracking/local-review.XXXXXX)
  python scripts/run_tracking.py --video "$VIDEO" --output "$run_root"
  run_dir=$(find "$run_root" -mindepth 2 -maxdepth 2 -name manifest.json -printf '%h\n')
  test -f "$run_dir/manifest.json" || { printf 'Tracking manifest not found\n' >&2; exit 1; }
  clip_id=$(python -c 'import json,sys; from pathlib import Path; print(json.loads((Path(sys.argv[1]) / "manifest.json").read_text(encoding="utf-8"))["clips"][0]["clip"])' "$run_dir")
  python scripts/check_team_split_video.py --run "$run_dir" --dataset local_video \
    --possession-clip "$clip_id" --workers 1
)
```

We keep the checkpoint and its original manifest available at the configured
paths, including when we use a local video. The tracking manifest identifies
the local clip as a visual review without ground truth. Compare the resulting
intervals with our separately annotated reference before using the numbers in
the report.

### Prepare the Hofer review clip

OpenCV's FFmpeg backend decoded zero frames from our AV1 WebM on WSL2.
We use an H.264 review copy for both tracking and possession review. With
an FFmpeg build that includes the `libdav1d` decoder and the `libx264` encoder,
run the following beside the downloaded `hofer-c0133.webm`:

```bash
ffmpeg -hide_banner -nostdin -n -xerror -hwaccel none -c:v libdav1d \
  -i hofer-c0133.webm -map 0:v:0 -vf 'fps=60,scale=1920:-2' -an \
  -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p -movflags +faststart \
  hofer-c0133-1080p60.mp4 &&
ffmpeg -hide_banner -nostdin -xerror -i hofer-c0133-1080p60.mp4 \
  -map 0:v:0 -f null -
```

Set `VIDEO` to the resulting MP4. We annotate against this copy and record
its hash in the tracking manifest because transcoding changes the resolution,
frame rate and frame indices. We verified all 383 frames of the 1920 × 1080,
60 FPS review copy by decoding it with FFmpeg. We use this short clip for a
usability check.
For possession accuracy we need a separately annotated clip with observable
possession intervals.

Source: [1. FC Hofer Filmtage vs. Hofer Filmwelt, 24 October 2026](https://commons.wikimedia.org/wiki/File:2026-10-24_2160p120_Fu%C3%9Fballmatch_1._FC_Hofer_Filmtage_vs._Hofer_Filmwelt_a7RVI_C0133FIX.webm),
by PantheraLeo1359531, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The review copy is resized, resampled and has no audio. We keep it outside Git.

### Use an existing dataset run

Reuse a completed tracking run in `outputs/tracking/` with ball boxes and the
original video available. The default review config is for `sportsaction_val`.
For a different configured video dataset, set `dataset` in a local copy of
`configs/teams_video.yaml` and pass that copy with `--config`. Never add private
asset paths or footage to the branch.

If we need a fresh GPU tracking run, first make the checkpoint and its original
run manifest available at the paths in a local copy of `configs/tracking.yaml`.
The tracking script verifies the weights against the training manifest. It also
checks that ByteTrack's `lap` dependency is installed. The unit tests can pass
without `lap`; install the pinned video requirements in the active environment
before asking the CLI to create a new tracking run:

```bash
python -m pip install -r requirements-video.txt &&
python -c 'from importlib.metadata import version; import lap; print("lap", version("lap"))' &&
python scripts/run_tracking.py --config configs/tracking.yaml --datasets sportsaction_val --limit 3
```

If we changed the weight or dataset paths in a local tracking configuration,
pass that file to `--config` instead.

The limit selects the first three configured clips for a smoke run. Use an
existing complete run or adjust the local inputs for the actual review clip.
Read the run path and choose a single-shot clip id from its manifest. In Bash,
set `TRACK_RUN` to that run directory and `CLIP_ID` to its clip id, then run:

```bash
: "${TRACK_RUN:?Set TRACK_RUN to the tracking run directory}"
: "${CLIP_ID:?Set CLIP_ID to the reviewed clip id}"
test -f "$TRACK_RUN/manifest.json" &&
  python scripts/check_team_split_video.py --run "$TRACK_RUN" \
    --possession-clip "$CLIP_ID" --workers 1
```

We report the source FPS separately from the tracking throughput. The output
contains `possession.json`, a team contact sheet and a checksummed manifest.
Interval frame numbers are one-based with exclusive ends. Times are relative
to the first frame of the source clip. Team shares use attributed time as their
denominator and are null if no time was assigned. Coverage uses the full clip.
The export separates explainable free-ball estimates from unknown observations.

## How we review the estimate

- We start with one supported ball candidate per frame. The ball needs a unique
  above-threshold box and corroboration from a nearby centre in an adjacent
  frame. This provisional gate can discard a fast ball or accept a persistent
  false positive. Nearness to player feet and a minimum uninterrupted hold
  time determine estimated possession. A missing ball or an ambiguous team is
  unknown. A supported ball outside the radius of all tracked players is
  estimated as free; missing players can make that estimate wrong.
- On a development clip, we review a false ball candidate, an occlusion and a
  real possession change, then freeze the settings. On a separate check clip,
  we annotate Team 1, Team 2, free and unknown intervals using original source
  time before comparing them to the output.
- We record team assignment on reviewed tracks, possession seconds and shares,
  coverage, error versus the reference and one failure case. The contact sheet
  shows team assignment. A full possession video overlay remains separate.
- We keep approved derived CSV/JSON, manifests, command lines, hashes and
  qualitative notes in the handoff. Restricted video, visualisations that
  reproduce footage, raw datasets and checkpoints stay at the source.

## Hofer smoke-test outcome and confidence ablation

The RTX 5070 run processed all 383 frames at 63.6 processed FPS. Track boxes
with a team label accounted for 73.04% of all predicted track boxes. Review of
frames 20, 192 and 364 showed both kit colours in the predicted groups. The
warning flag checks the group-size imbalance. It did not fire on this clip.

The possession export contains 345 unknown frames, 38 free frames and zero
frames assigned to either team. All 383 states and 54 accepted ball observations
were reproduced from the checksummed tracking export. The longest eligible hold
was two frames on track 4, below the required 18 frames. In frame 20, track 6
has a team label and visibly holds the ball. The detector exported no ball
candidate at confidence 0.10 in frames 19–24. Without an observation, distance
and hold rules cannot assign possession in that frame.

To test the detector floor, run the sweep on the same 1080p60 copy and combined
checkpoint. From the repository root, activate the existing CUDA environment and
set VIDEO to the absolute path of the review copy. Use a new output path:

```bash
training_run="$HOME/projects/dspro2-training/outputs/training/20261122T001834433305Z"
mkdir -p "$PWD/outputs"
output=$(mktemp -d "$PWD/outputs/hofer-confidence.XXXXXX")
python -m scripts.sweep_ball_confidence \
  --video "$VIDEO" \
  --weights "$training_run/weights/best.pt" \
  --weights-manifest "$training_run/manifest.json" \
  --frames 17 23 --ball-centre 20 948 439 16 \
  --output "$output/results"
```


The sweep performs fresh inference at 0.10,
0.05, 0.02 and 0.01. It keeps the tracking configuration's model input size,
class filter, head setting and original batch boundaries. It writes
summary.json, candidates.csv and frame overlays. The approximate manual centre
in frame 20 uses the visible ball by the keeper's gloves. The 16 px tolerance
accounts for partial occlusion and manual placement. At most one candidate
within the tolerance counts as the ball. Extra predictions in that frame count
as false candidates under this criterion. The other six frames contribute
candidate counts. Review their images and provide additional --ball-centre
references before claiming window-wide false-positive counts. Check the 0.10
control against the tracking export if its results shift.

### Measured result

On 10 December 2026 the RTX 5070 sweep used Ultralytics 8.4.177 and PyTorch
2.14.1+cu130. The detector code and config came from clean worktree commit
c1dcda3, with the sweep script loaded from the Windows review checkout.
The combined checkpoint SHA-256 was
477bb7ee23c9c3d110891a02f18fb839eb6a04a1f23d4a25a0a4ff33c8f0dcd5.
The video SHA-256 was
b7a500bc4b2d674d4b0ee435b158ae3e910c9a2e446f744c9d0709a88d26f809.
The three 0.10 boxes exactly matched the original tracking export in
frame, coordinates and score.

| Detector confidence | Ball found in frame 20 | False candidates in frame 20 | False candidates in frames 17–23 | Change versus 0.10 over frames 17–23 |
| ---: | :--- | ---: | ---: | ---: |
| 0.10 | No | 0 | 3 | 0 |
| 0.05 | No | 0 | 6 | +3 |
| 0.02 | No | 1 | 24 | +21 |
| 0.01 | No | 6 | 62 | +59 |

The run summary scored only frame 20. For the window-wide count, a subsequent
visual review followed the same hand-held ball through all seven frames.
Approximate centres in frame order 17–23 were (991, 435), (973, 437),
(958, 434), (948, 439), (945, 439), (932, 444) and (933, 444) pixels. No
prediction contained its frame's reference centre. The closest candidate
centre was about 276 px away at the lowest threshold, well beyond the
16 px matching tolerance. This supports the false candidate count for this
scene.

Keep the baseline thresholds fixed. This clip provides a documented detector
miss and smoke-test evidence for the export, alongside the observed failures
in team separation and possession coverage. Wider video acceptance requires
a separate annotated clip. The Streamlit overlay remains follow-up work.

## GPU and laptop handoff

We prioritise the real-clip possession check, then identify any missing
YOLOv8n / YOLO12n / YOLO26n runs. The shared evaluation and timing entry points
are `scripts/run_model_comparison.py`, `scripts/score_comparison.py` and
`scripts/run_latency.py`. Timo's report configs and `scripts/report_table.py`
can reuse existing predictions. For the architecture comparison, keep the
dataset, image size, class mapping and evaluation protocol matched and report
the head variant. Keep tuning/shared validation separate from independent
evaluation. We leave data-size ablation separate from this comparison.

For the laptop we take portable summaries rather than replaying video
inference: the team/possession JSON, labelled intervals if shareable, the
report table and timing summary, Optical Flow evaluation summaries with
coverage, and WP14 predictions/reference metadata. We record the commit,
settings, provenance and approved location for each artefact. The reported
flow speeds use approximate metre estimates and should retain that label.
