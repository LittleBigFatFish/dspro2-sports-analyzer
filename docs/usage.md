# Football Analyzer walkthrough

[Launch the app](../README.md#3-launch-the-application) and open the local address printed in the
terminal. You can try the sample photo with the standard installation. Player distances, tactical
suggestions and video analysis are part of the [full project demo](installation.md#full-project-demo).

## Try the sample photo

1. In the **Detector** menu, choose **YOLO26n · pretrained**. This also resolves the
   **Combined checkpoint is missing** message on a fresh installation.
2. Select **Choose a photo** and open the image that setup used to check the detector.
   Its path from the repository root is `data/raw/Football-Image-Dataset/images/train/20250710_144746_004987.jpg`.
3. Click **Analyse photo**. Compare **Original** with **Detections** and inspect the confidence
   scores under **Detection details**. The pretrained detector recognises people and sports balls.
4. Raise **Minimum confidence** and click **Analyse photo** again to see which boxes remain.
   Changing the image or settings clears the previous result.
5. Select **Download annotated image** to save the PNG.

The app runs on CPU and binds to localhost. Photos stay in session memory. The app applies EXIF
orientation and places transparent pixels on a white background. Downloads omit the original
image metadata. Stop the server with Ctrl+C when you finish.

## Player distances in a photo

On a prepared demo machine, choose **combined · fine-tuned YOLO26n** and upload a match photo.
Click **Analyse photo**, then **Analyse space and pressure**. Open **Player distances**.
Compare the same player ID in the image and on the local ground map. Each line connects a player to
their nearest visible opponent. A shared line can represent two choices. The table shows the direction
of each choice and its estimated distance. Both PNG downloads use the same detections as the tactical
overview. No extra model run is needed. With a usable map, the rehearsal also saves
`football-photo-distances.png` and `football-ground-distances.png` for offline use.

The map estimates relative positions from one view. Camera angle, missed players and incorrect team
assignments can change the result. The [photo benchmark](player-suggestions.md#whole-pipeline-with-our-own-detections)
measures matched pairs on sampled SoccerNet GSR frames. The annotated-box benchmark tests the map separately.

## How we review a clip

Select **Video** in the sidebar and upload a continuous shot. Set **Start second** to the beginning
of the action and **Seconds to analyse** to 2 for a quick check. Click **Analyse video**.
Review **Movement per player** and **Closing down**, then use **Second in the clip** to inspect
individual suggestions. A player may get a new tag if tracking breaks.

Check shirt colours, missed players and camera changes against the original footage before
relying on an arrow or distance. A player
without a team assignment can still block a passing lane. If fewer than two teams have players on
the map, the app clears previous pass arrows and withholds pass and pressure advice.

### Possession evidence

Open **Possession timeline** to check the intervals behind the estimate. A tactical suggestion describes
one moment. The [app’s possession estimate](possession-baseline.md) requires sustained control.
Coverage is the fraction of all frames assigned to a team. Team shares use only that assigned time.
For example, if the app assigns six seconds of a ten-second clip, coverage is 60% and the shares
divide those six seconds. The [offline benchmark](../README.md#key-findings) credits gaps to the last holder.

Left and right refer to the teams’ average positions in the clip. With zero coverage, both shares
are undefined. A detected camera cut skips possession for the segment. Exported times start at the
selected segment, so use the matching trimmed segment for replay.

Open [the possession replay](../app/possession_replay.html) locally in a modern browser. Select
a `possession.json` from the single-shot baseline and the matching original video.
The replay shows each estimated state over time. Seek with the
timeline or scrubber. It recalculates coverage from the exported intervals and displays team shares when
there is assigned time. Compare the displayed duration with the source clip and select the exact matching video.

## What we checked

The original [Hofer export](possession-baseline.md) covered all 383 frames.
It contained 38 free and 345 unknown frames. No team share could be calculated.
In a separate five-second upload from the same recording, the app detected a cut
and skipped possession. Skipping a clip produces no coverage value.

The app counts rendered frames with missing team assignments, a missing opponent or a failed
perspective fit. The counts can overlap. We introduced the rule for withholding pass and pressure
advice after the benchmark. The published results in
[player suggestions](player-suggestions.md) refer to the original analysis.
See also the [manual depth comparison](wp14-depth-validation.md).

## Rehearse the full demo

Follow the [demo setup instructions](installation.md#full-project-demo) on the presenter’s machine.
Choose a short continuous clip and a photo with clear jerseys and a visible ball. Use footage you
have permission to show. Run the following command from the repository root with absolute input paths.

```bash
.venv/bin/python scripts/rehearse_demo.py --clip /path/to/demo.mp4 --image /path/to/demo.jpg --seconds 4
```

On Windows, replace `.venv/bin/python` with `.venv/Scripts/python.exe`. The rehearsal script writes
a slide, player table, rendered clip, clip summary and checksums under `outputs/demo/`. Keep the
Git commit, inputs and outputs together so you can repeat the rehearsal.

Try both uploads in the app. Check that the map and player table appear, the video plays in the
browser and processing fits the presentation time. Keep the rendered clip and slide available
as a fallback.
