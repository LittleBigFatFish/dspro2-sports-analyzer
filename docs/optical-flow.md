# Optical flow: player movement without the camera

In broadcast footage the camera moves in about three of four frame pairs, so a player's movement in the image is mostly camera movement. This module measures the camera movement with optical flow on the background, takes it out of every player's movement and reports speed and direction per player and per team. It uses OpenCV only: no model, no GPU, no pitch calibration.

The question it answers: does optical flow give usable player and team movement from broadcast video without a pitch calibration, measured against the pitch positions in SoccerNet GSR? The answer is yes, with the limits listed below.

It needs consecutive frames, so it runs on video and on image sequences (SoccerNet, MultiSports). On the still image sets (Football, Soccana) there is no movement to measure; they are only used for a check with a known shift.

## Method

Per pair of consecutive frames, grey, at half size (`sports_analyzer/flow.py`, settings in `configs/flow.yaml`):

1. Every player and referee box is masked, so only background is used.
2. Up to 500 corners (Shi and Tomasi) are followed with pyramidal Lucas-Kanade forward and backward. Points that do not return within 1 px are dropped (forward-backward check).
3. Shift, rotation and zoom of the camera are fitted with RANSAC (`estimateAffinePartial2D`). Fewer than 30 points or under 25% inliers means no estimate for that pair.
4. A pair is flagged as a cut when the grey histograms correlate under 0.5, or when the fit is weak (fewer than 30 points, or under 25% inliers) and the mean grey difference is above 20. Nothing is measured across a cut.
5. Per track, the movement of the feet point (bottom centre of the box) minus the camera part at that point, summed over windows of 1 s inside one shot.
6. Speed in approximate metres per second: `hypot(dx, 3.0 * dy) / mean box height * 1.8 m / seconds`. The fixed player height of 1.8 m replaces a calibration; the vertical weight of 3.0 was chosen on 12 SoccerNet GSR train clips.

A dense variant (DIS flow inside the player box minus the camera part) was built for comparison.

## Run locally

```bash
python scripts/run_flow.py --datasets gsr_valid gsr_test --dense
python scripts/run_flow.py --source tracks --run outputs/tracking/<run>
python scripts/evaluate_flow.py --run outputs/flow/<annotated run> --cuts --synthetic football_val
python scripts/evaluate_flow.py --run outputs/flow/<annotated run> --tracks-run outputs/flow/<tracks run> --datasets gsr_valid
python scripts/show_flow.py --run outputs/flow/<run> --cuts
python scripts/show_flow.py --run outputs/flow/<run> --overlay --videos 5
python scripts/compare_flow_speeds.py --eval outputs/flow_eval/<run>
python -m unittest tests.test_flow tests.test_show_flow tests.test_flow_speeds
```

`run_flow.py` writes `outputs/flow/<UTC>/<dataset>/<clip>.npz` with one row per frame pair (camera matrix, points, inliers, cut, valid) and one row per track and frame pair (box movement, camera part, height, shot). Source `annotated` reads SoccerNet GSR clips with their annotated boxes; source `tracks` reads the clips, detections and tracks of a run of `scripts/run_tracking.py`. Every run folder has a manifest with settings, file hashes and the git state.

On the 8-core CPU used here one worker handles about 19 to 30 frames per second with the sparse path and about 7 with the dense variant on top.

## Results

Settings were chosen on tuning data only (SoccerNet GSR train, Football and Soccana train stills) and fixed before the report runs. Targets were fixed before any run. Sample: player and goalkeeper tracks of SoccerNet GSR in 1 s windows with a pitch position at both ends; true speed is the pitch distance per second. All numbers below are with the annotated boxes unless stated.

| Measure | Target | GSR valid (58 clips, 23,559 samples) | GSR test (49 clips, 17,448 samples) |
|---|---|---|---|
| Samples with an estimate | at least 90% | 99.9% | 99.8% |
| Rank correlation with the true speed | at least 0.60, and 0.20 above no compensation | 0.91 (0.45 without) | 0.91 (0.47 without) |
| Speed error (RMSE) | at most 1.25 m/s, and 0.75 times the constant's error | 0.91 m/s (2.90 without, 1.74 constant) | 1.02 m/s (3.03 without, 1.86 constant) |
| Standing players (true speed under 0.5 m/s), median estimate | at most 0.6 m/s | 0.21 m/s | 0.22 m/s |
| Left or right direction right (true sideways speed 2 m/s or more) | at least 90% | 98.2% (6,981 of 7,112) | 98.1% (5,035 of 5,135) |
| Team mean speed per window, correlation | at least 0.70 | 0.90 | 0.90 |
| More active team named right (true gap 0.5 m/s or more) | at least 70% | 96% (405 of 421) | 96% (309 of 322) |
| Dense flow error against boxes plus camera, same samples | dense adds only if 10% lower | 1.01 against 0.89 m/s | 1.13 against 1.02 m/s |

"Without" is the same movement without camera compensation; "constant" always answers the median true speed of GSR train (1.81 m/s). The targets were judged on GSR valid; GSR test is a second report set.

- **Camera compensation is what makes the estimate usable.** Without it the rank correlation drops from 0.91 to 0.45 and the error triples.
- **Dense flow does not add anything.** Inside the box it is 13% worse than following the box, so it is not used.
- **With our own tracks** (fine-tuned detector and ByteTrack, GSR valid) 80.6% of the samples get an estimate (18,977 of 23,559); a track has to cover the whole second and match the annotated player. On those the error is 0.80 m/s and the rank correlation 0.92. This is not comparable with the 0.91 m/s above, because the samples without an estimate are missing.
- **Known shift on stills:** a known shift, rotation and zoom on 100 Football val images is recovered with a median corner error of 0.03 px (largest 0.09 px; target at most 0.5 px).

### Plausibility against SkillCorner

`scripts/compare_flow_speeds.py` puts the speeds next to those from SkillCorner's measured positions (20 A-League matches, 10 fps, same 1 s definition, players seen by the camera at both window ends).

| Speeds over 1 s | Samples | Median | 90th percentile | 99th percentile | Above 12 m/s |
|---|---|---|---|---|---|
| SkillCorner, measured positions | 1,001,630 | 1.99 m/s | 4.45 | 6.72 | 0.00% |
| GSR valid, true speed | 23,559 | 1.81 m/s | 4.51 | 7.31 | 0.06% |
| GSR valid, our estimate | 23,525 | 1.68 m/s | 4.60 | 7.99 | 0.06% |
| GSR valid, without camera compensation | 23,525 | 2.03 m/s | 6.06 | 13.18 | 1.39% |

The estimate has the scale and shape of measured football speeds; without compensation the tail is far too heavy. This is a plausibility check only: different matches, and whole matches with dead-ball phases against 30 s clips of play.

### Cut flag

| Check | Target | Result |
|---|---|---|
| False alarms on SoccerNet clips, which have no cuts | at most 3 in 36,701 pairs | 0 in 36,701 (GSR test) and 0 in 43,442 (GSR valid) |
| Artificial cuts (last frame of one clip, first of another), 200 per set | at least 95% found | 198 of 200 on each set |
| MultiSports val, every flagged pair checked by eye | at least 90% real | 165 of 182 (90.7%) |

On MultiSports val (132 clips, 79,935 pairs) 182 pairs in 70 clips were flagged. By eye, 135 are hard cuts, 30 lie inside a fade, wipe or dissolve between two shots, and 17 are false alarms in blurred close-ups with few background points. The target is met narrowly and depends on counting wipes as real: 6 of the 30 are pairs where a wipe graphic is still leaving the picture of the new shot.

The flag misses real cuts. Among the 72 most suspicious pairs that were not flagged (lowest histogram correlation, highest grey difference), 15 are hard cuts. So at most 90% of the hard cuts are found (135 of 150), and the true share is unknown. In 14 of these 15 the points that survive the forward-backward check sit on broadcast graphics that do not move (score box, channel logo), mostly in the top 15% of the image, and give a clean "no movement" fit. The SoccerNet checks above do not show this. The cut settings were not tuned on MultiSports; masking the graphics would be the next step.

On MultiSports val 98.6% of the pairs get a camera estimate. There are no speed numbers for MultiSports, because it has no pitch positions.

## Limits

- Metres are approximate. There is no pitch calibration, only a fixed player height and one weight for vertical image movement, both the same everywhere in the image.
- Speeds are averages over one second; sprints and turns inside a second are smoothed.
- The numbers are from SoccerNet GSR only, one kind of broadcast camera. Tuning, main report and second report set come from different games of the same source.
- A real cut that is not flagged gives one wrong pair; tracks usually break there as well, but a window across it can carry a wrong speed.
- SoccerNet frames and MultiSports videos stay local; overlay videos and contact sheets are written to `outputs/` only.

## Credits

- OpenCV (Apache 2 licence from version 4.5.0): Bradski, "The OpenCV Library", Dr. Dobb's Journal of Software Tools, 2000.
- Corners: Shi and Tomasi, "Good Features to Track", CVPR 1994.
- Sparse flow: Lucas and Kanade, "An Iterative Image Registration Technique with an Application to Stereo Vision", IJCAI 1981; pyramidal version: Bouguet, "Pyramidal Implementation of the Lucas Kanade Feature Tracker", Intel Corporation.
- Forward-backward check: Kalal, Mikolajczyk and Matas, "Forward-Backward Error: Automatic Detection of Tracking Failures", ICPR 2010.
- Camera fit: Fischler and Bolles, "Random Sample Consensus", Communications of the ACM 24(6), 1981.
- Dense flow: Kroeger, Timofte, Dai and Van Gool, "Fast Optical Flow Using Dense Inverse Search", ECCV 2016.
- Tracks: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022.
- Data: SoccerNet Game State Reconstruction (Somers et al., CVPR Workshops 2024), MultiSports (Li et al., ICCV 2021), SkillCorner Open Data, Football and Soccana; sources and licences are in the [datasheet](datasheet/datasheet.md). BibTeX entries are in [references.bib](datasheet/references.bib).
