# Player suggestions: from one picture to a sentence for every player

Upload one picture of a match and get, for every player on it, a short statement of the situation: who has the ball, which pass is open, who is free, who should press or mark. A short clip adds the movement state and who closes down whom.

The feature is built from parts that share one data format. Each part was built and checked on its own, first on true positions and then on our own positions. This page lists the parts, how each was checked and what came out.

## How it is built

```
picture -> detector -> team split -> local ground map -> player table
player table -> pressure and space | ball holder | pass options | team picture | movement state* | next second*
all parts -> one suggestion per player -> marked picture, top-down view, table        (* clip only)
```

**Player table.** The frame format of `sports_analyzer/analytics.py` in pitch mode: per player an id, a team, a role, a position in metres, optionally a velocity and the image box; plus the ball. The rules never know where the positions come from: SoccerNet GSR pitch positions, SkillCorner tracking, or our own local ground map.

**Local ground map** (`sports_analyzer/ground.py`). No camera calibration and no pitch lines are used. All person boxes of the picture give a line `height = a * feet row + b`: how tall a player appears at each image row. A player is taken as 1.8 m tall, so the scale at a row is `1.8 / height` metres per pixel, which gives the sideways position directly. The distance from the camera is proportional to `1 / height`; its factor depends on the zoom, which one picture does not tell. It is replaced by one assumption: the median player of the picture stands 57.6 m from the camera. Only distances and directions between the players of one picture mean something; there is no pitch position.

**Rules.**

| Part | Module | What it gives |
|---|---|---|
| Pressure and space | `situation.py` | nearest opponent and its distance; under pressure (opponent within 3 m), marked (within 7 m) or free; the nearest open spot within 5 m |
| Team picture | `situation.py` | unmarked players per team, players of each team within 10 m of the ball, width, depth and spread of each team |
| Ball holder | `analytics.holder` | the player within 1.5 m of the ball |
| Pass options | `pass_options.py` | every teammate of the holder with distance, lane (nearest opponent to the pass line), room (nearest opponent to the receiver), open or blocked, and a score to rank them |
| Movement state | `movement.py` | speed band: standing or walking, jogging, running, high speed, sprint (7, 15, 20, 25 km/h) |
| Next second | `movement.py` | predicted position, closing speed, who closes down whom |
| Suggestion | `suggestions.py` | one kind and one sentence per player |

The thresholds of pressure, marking and the open lane (2 m) are definitions, not tuned values. The pass score is `min(lane, 8) + min(room, 8) - 0.7 * distance`; its two numbers were tuned.

**Suggestion per player**, first match wins:

- Ball holder: under pressure with an open option: pass to it; under pressure without one: protect the ball; otherwise room to carry, or the best open pass.
- Teammates of the holder: the best open option shows for the ball; other open options are available; with a blocked lane, who blocks it and where to move.
- Opponents of the holder: the nearest presses the ball; the nearest defender of each free attacker marks that player; a defender on the best pass line holds it; the others keep the shape.
- No holder found: every player gets free, marked (by whom) or under pressure (from whom).
- With a clip: the movement state is added, and who closes the player down in how many seconds.

## Run locally

```bash
py -3.12 scripts/setup.py app
python scripts/analyze_picture.py --image <picture>
python scripts/analyze_picture.py --redraw outputs/picture/<run>
python scripts/analyze_clip.py --tracking outputs/tracking/<run> --flow outputs/flow/<run> --clip <name> --every 4
python scripts/evaluate_clip.py
python scripts/evaluate_picture_chain.py
python scripts/evaluate_space.py --part passes --tune
python scripts/evaluate_space.py --part passes
python scripts/evaluate_space.py --part map
python scripts/evaluate_ground.py --tune
python scripts/evaluate_ground.py
python scripts/evaluate_situation.py --positions noise
python scripts/evaluate_pass_options.py --tune
python scripts/evaluate_pass_options.py
python scripts/evaluate_movement.py --part bands
python scripts/evaluate_movement.py --part next --datasets gsr_valid gsr_test
python scripts/evaluate_flow_direction.py
python scripts/evaluate_suggestions.py --report
python -m unittest tests.test_ground tests.test_situation tests.test_pass_options tests.test_movement tests.test_suggestions tests.test_picture
```

`analyze_picture.py` needs the GPU environment, the fine-tuned detector weights and `models/yolo26n-depth.pt`. Everything else runs on the CPU. Every run folder has a manifest with settings, file hashes and the git state.

## On the page

The local web app (`py -3.12 scripts/setup.py app`) runs both modes on the CPU. Uploads stay in session memory; a clip is written to a temporary file for the pipeline and deleted right after.

- Picture section, below the detector result of the main page: the button "Analyse space and pressure" gives the slide (marked picture, top-down map, grouped table), a table with one row per player (tag, team, kind, sentence), the notes of the picture and the time of each step. Slide and table can be downloaded.
- Clip page, "Video" in the sidebar: a start second and up to 20 seconds of the uploaded clip are tracked. The page shows the rendered video, the movement per player (share of each speed band, who closes down whom), the closing-down events, and for each second the ball holder, the counts and the sentence and movement state per player. A legend explains the arrows and boxes.

Time on the CPU for 10 seconds of 720p video (250 frames): about one minute in total (54 to 93 s in three runs), of which detecting and tracking takes more than half, the camera movement 5 to 12 s, rules and video 17 to 25 s. The accuracy numbers of this page were measured with annotated boxes and tracks; with the tracker of the page, tracks break, a player can get a new tag, and 19% of the player-frames of the test clip had no movement because their track was younger than one second.

Both use the fine-tuned detector and the frozen settings of the configs; the sidebar settings of the main page do not change them. Each mode names its settings on the page and has a "Limits" expander with the limits of this page in short sentences; the clip page also lists the measured numbers.

## How the checks are set up

- Settings were chosen on tuning data only: 12 SoccerNet GSR train clips and 12 SkillCorner matches. The report sets (GSR valid and test, 8 held-out SkillCorner matches) were run once per part, after the settings were frozen in the config.
- Targets were fixed before the report runs.
- GSR and SkillCorner have true positions and carry the benchmarks. The Football Image Dataset has none; there the pipeline reports how often it can run.

## Results

### Local ground map

Distance between every two people of a frame on the map against the true pitch distance. Boxes are the annotated ones, so this measures the map alone.

| | GSR valid | GSR test |
|---|---|---|
| Frames / pairs | 8,257 / 1,114,029 | 6,769 / 739,691 |
| Median relative error | 0.070 | 0.094 |
| Median absolute error | 1.03 m | 1.27 m |
| Pairs within 20% | 86.5% | 77.7% |
| Pairs lying sideways / into the picture | 0.042 / 0.105 | 0.048 / 0.146 |
| Nearest opponent is the same player | 95.2% | 94.2% |
| With the zoom known per frame (upper limit) | 0.026 | 0.026 |

Targets on GSR valid: relative error at most 0.20, met; nearest opponent at least 70%, met.

Depth model. Taking the distance ratios between players from the YOLO26n depth output instead of the row fit makes the map worse (0.120 against 0.070 on GSR valid). Where the row fit cannot run (fewer than six boxes off the border; 2% of the frames on valid, 6% on test) the depth model is used and is better than each box's own height: 0.148 against 0.273 on valid, 0.120 against 0.174 on test.

### Pressure and space

On true positions (GSR valid, 123,251 players): 30% under pressure, 40% marked, 29% free; the nearest opponent is 4.6 m away (median).

How exact positions must be: true positions with random error added, agreement with the result on the true positions (GSR valid, three repeats).

| Error per coordinate | Same label | Same nearest opponent | Pressure count equal |
|---|---|---|---|
| 0.5 m | 88.9% | 92.2% | 89.7% |
| 1 m | 78.6% | 84.8% | 81.7% |
| 2 m | 62.5% | 72.0% | 71.6% |
| 3 m | 53.8% | 61.0% | 67.7% |

Always saying the most frequent label would be right in 40.5%.

### Pass options

SkillCorner open data, 8 held-out matches, 6,041 real passes. For each pass the 10 teammates are ranked at the moment the pass starts; the hit is the player the pass was aimed at.

| | First choice | In the top 3 |
|---|---|---|
| Rule | 34.9% | 68.4% |
| Nearest teammate first | 25.0% | 61.8% |
| Lane alone | 19.7% | 52.5% |
| Chance | 10.0% | 30.0% |

Targets: top 3 at least 1.5 times chance (2.28 times), met; first choice better than the nearest teammate, met.

The open lane flag: passes whose lane the rule calls open arrive in 91.7% (3,548 of 3,870), those it calls blocked in 62.7% (1,361 of 2,171).

One picture does not show the direction of attack, so the rule does not use it. Adding it would raise the first choice from 34.9% to 35.0%.

### Ball holder

GSR valid, 38,336 frames with one annotated ball: the holder by the image rule (ball within half a box height of the feet point) and by the pitch rule (within 1.5 m) agree in 86.1% of the frames; when both find a holder it is the same player in 92.4%. A holder exists in about 28% of the frames.

### Movement state (clip)

Speed band of the optical flow speed (`docs/optical-flow.md`) against the band of the true speed, one-second windows.

| | GSR valid (22,124) | GSR test (15,805) |
|---|---|---|
| Same band | 80.0% | 79.7% |
| At most one band off | 98.5% | 98.2% |
| Always the most frequent band | 52.8% | 55.1% |

Per band on GSR valid: standing or walking 93%, jogging 72%, running 46%, high speed 41%, sprint 70%. Slow, jogging and sprint are usable; running against high speed is not.

### Next second (clip)

Position one second later on true positions, with the velocity of the last second.

| | GSR valid (99,701) | GSR test (70,429) |
|---|---|---|
| Stays where it is | 1.90 m | 1.76 m |
| Keeps its velocity | 1.31 m | 1.26 m |
| Velocity with a speed error of 0.8 m/s | 1.49 m | 1.45 m |
| and the direction 20 degrees off | 1.64 m | 1.58 m |
| and the direction 45 degrees off | 2.03 m | 1.94 m |

Target: lower than "stays" with the true velocity, met. The speed error of 0.8 m/s is the measured error of the optical flow speed. Who closes down whom: of the opponent pairs the rule flags, 48% are within 3 m one second later, and 42% of the pairs that end up within 3 m are flagged; 6% of all pairs do.

### Our own velocity: optical flow on the ground map (clip)

The camera-compensated movement of a player in the image (`docs/optical-flow.md`) is turned into metres per second on the ground map of the start frame and compared with the true movement of the same second (`scripts/evaluate_flow_direction.py`). Boxes and tracks are the annotated ones.

| | GSR valid | GSR test |
|---|---|---|
| Direction error, players at 2 m/s or more (median) | 7.1 degrees (10,694) | 7.2 degrees (7,301) |
| Within 20 / 45 degrees | 83.7% / 96.3% | 83.1% / 96.1% |
| Direction error of the plain image movement | 12.1 degrees | 12.2 degrees |
| Position after the next second: stays / our velocity | 1.91 m / 1.28 m | 1.81 m / 1.22 m |
| Speed error (RMSE): ground map / optical flow speed / with the row-fit scale | 0.95 / 0.92 / 0.79 m/s | 1.06 / 1.01 / 0.93 m/s |

Targets on GSR valid: direction error at most 20 degrees, met; next second better than "stays", met. The ground map improves the direction, not the speed: its speed is about 0.2 m/s too high on average, and the optical flow speed with the scale from the row fit stays the best speed. Sideways the velocity is off by 0.63 m/s, into the picture by 1.05 m/s.

### Clip mode: who closes down whom, with our own velocity

`sports_analyzer/clip.py` builds the player table for one moment of a clip from stored runs: boxes, tracks and the ball from the tracking run, teams from the shirt colours, positions from the ground map of that frame, and per track the camera-compensated movement of the second before from the optical flow run, turned into a velocity on the map. No model runs. The suggestions then also say the movement state and "Pk closes you down in t s".

Benchmark (`scripts/evaluate_clip.py`): opponent pairs that are 3 to 10 m apart now. The rule flags a pair when the two velocities bring it within 3 m in the next second; truth is whether the pair is within 3 m one second later. Annotated boxes and tracks, our flow and our map.

| | GSR valid (18,153 pairs) | GSR test (12,923 pairs) |
|---|---|---|
| Share of pairs that do end within 3 m | 5.9% | 6.2% |
| Flagged pairs that do, our velocity | 45.4% | 48.4% |
| Pairs found, our velocity | 37.2% | 42.0% |
| Flagged pairs that do, true velocity on our map | 44.7% | 44.4% |
| Flagged pairs that do, true positions and velocities | 46.8% | 52.7% |
| Movement state: same band / at most one off | 79.2% / 98.5% | 79.3% / 97.8% |

Target on GSR valid: flagged pairs at least twice as often right as the share of all pairs, met (7.6 times). Our velocity is as good here as the true one; the limit is the rule itself (a straight line for one second), not the optical flow.

With our own tracks (`scripts/evaluate_clip.py --own-tracks`, GSR valid, stored tracking and flow runs, no model run): the same moments, but our detector, ByteTrack, our team split from shirt colours. Our boxes are matched to the annotated players (IoU at least 0.5). The pair set is every true opponent pair 3 to 10 m apart (19,151 pairs, 1,162 end within 3 m, 6.1%); a pair we do not see or have no movement for is a miss, and a flagged pair outside the set (teammates in truth, no annotated player, other distance) counts as wrong.

| GSR valid, 1,591 moments | Own tracks | Annotated boxes and tracks |
|---|---|---|
| Pairs with both players matched | 89.3% | all |
| ... and both with a velocity | 67.8% | 96.4% |
| ... and in different teams for us | 54.7% | all |
| Flagged pairs | 690 | 1,098 |
| Flagged pairs that are right, every flag counted | 31.3% | 37.2% |
| Flagged pairs that are right, flags inside the pair set | 44.8% | 45.4% |
| Pairs found, of all that close | 18.6% | 35.1% |
| Pairs found, of those we fully see | 37.5% | 37.2% |
| Movement state: same band / no velocity at all | 80.4% / 10.9% | 79.8% / 0.1% |

Target, fixed before the run: with every flag counted, right at least twice as often as the share of all pairs; met (5.2 times). Where our tracker sees both players with movement the rule is as good as with annotated tracks. The loss is coverage: only 55% of the pairs are fully seen, so half of the closing pairs are never candidates. Of the 208 flags outside the pair set, 72 are at another true distance, 46 are teammates in truth, 41 have a box without an annotated player.

Velocity for young tracks. A track younger than one second had no velocity, which cost most of the coverage. On the tuning data a shorter window is still useful: with 0.4 s the position one second later is off by 1.35 m (1.0 s: 1.42 m, "stays": 2.22 m), the direction by 10 degrees instead of 7, the speed by 0.49 instead of 0.31 m/s (`scripts/evaluate_velocity_window.py`, 12 GSR train clips). The shortest window was set to 0.4 s with up to 2 missing frames, and the own-tracks benchmark was run once more with that one change:

| GSR valid, own tracks | Full second only | At least 0.4 s |
|---|---|---|
| Pairs fully seen (matched, velocity, different teams) | 54.7% | 63.7% |
| Players without a velocity | 10.9% | 4.0% |
| Flagged pairs that are right, every flag counted | 31.3% | 30.5% |
| Pairs found, of all that close | 18.6% | 22.0% |
| Movement state, same band | 80.4% | 79.9% (70.8% for the short windows) |

Targets fixed before the run: fully seen pairs at least 60%, flags still right at least twice as often as any pair, more pairs found than before; all met. The clip mode and the page use this setting.

Joining broken tracks (`sports_analyzer/stitch.py`: time, camera-compensated position, box height, shirt colour, team, solved as an assignment) was tried on SoccerNet Tracking train against the annotated identities. Every setting joined the wrong players in 19 to 38% of the joins (limit 5%), so it is not used; it would not have helped the movement either, because a joined gap has no boxes.

Ball through gaps (`sports_analyzer/ball_path.py`, `scripts/evaluate_ball_path.py`). In a clip the ball can be carried through frames where the detector misses it. Frames with the right ball holder, report sets run once:

| | Best box (today) | Interpolated, gaps to 0.5 s | Path, gaps to 25 frames | Interpolated, gaps to 1.0 s |
|---|---|---|---|---|
| GSR valid: right holder / wrong balls | 5,552 / 2,195 | 7,017 / 4,385 | 7,624 / 5,407 | 7,723 / 6,131 |
| SoccerNet Tracking test: right holder / wrong balls | 6,549 / 1,398 | 7,973 / 2,917 | 8,393 / 3,640 | 8,476 / 4,066 |

The path (camera-compensated, with a jump limit) met three of its four targets: right holder +37% and +28%, right minus wrong holders +29% and +22%, better than the 0.5 s interpolation by 6% and 3%. It missed the fourth: wrong balls rose 2.5 and 2.6 times, the limit was 2. A ball filled across 11 to 25 frames is in the right place in 42%, across 1 or 2 frames in over 80%. The path is within 0.3% of plain interpolation over one second, so the camera compensation adds almost nothing. It is not used in the clip mode.

Possession and pass counts over a clip (`sports_analyzer/possession.py`, `scripts/run_possession.py`): the share of time each team is the last ball holder and the passes between teammates, from our tracks, teams and ball boxes, against the same rule on the annotated boxes. Run once on the report sets:

| | Tracking train (tuning) | GSR valid | Tracking test |
|---|---|---|---|
| Clips with the share within 10 points | 55% (29 of 53) | 28% (15 of 54) | 55% (26 of 47) |
| Same for a 50:50 guess | 17% | 22% | 15% |
| Our passes of the reference passes | 91 of 125 | 69 of 120 | 94 of 116 |
| Clips with the pass count within 1 | 74% | 64% | 77% |
| Same for a fixed guess of 2 passes | 70% | 67% | 59% |

Target on GSR valid: share within 10 points in 70% of the clips, missed. On GSR valid the ball box is there in 57% of the frames (train 69%), and a 30 second clip has only 3 to 7 possessions: one missed short possession or one holder with the wrong team is carried on for hundreds of frames. On true positions the same rule works (`scripts/evaluate_skillcorner.py`), so the limit is the ball and single team errors, not the rule. The Video page uses the separate sustained-control estimate described in [the baseline](possession-baseline.md).

Where it runs today from stored runs: GSR valid (58 clips, own tracks) and MultiSports val (132 clips). SoccerNet Tracking needs an optical flow run over its tracks. The Football Image Dataset and Soccana are single pictures (picture mode), SkillCorner has no video.

### Space control map

`sports_analyzer/space.py` colours the ground by the team that is there first. Time of one player to a spot: he keeps his velocity for a reaction time of 0.7 s, then runs straight at 6.5 m/s. A spot belongs to the team whose fastest player needs less time; it is contested when the two teams are within 0.3 s. In one picture there are no velocities, so the map is by distance only. It is drawn behind the top-down view of the slide, the clip slide and the clip video, with the share of the visible space per team.

Check on real passes (`scripts/evaluate_space.py --part passes`, SkillCorner, true positions, velocities from the tracking over the second before). At the moment of a pass the map is read at one spot, and its time margin for the passer's team is scored by how well it separates completed from failed passes (AUC: 0.5 is chance, 1 is perfect). SkillCorner gives no end point of a pass, so four spots are used. The reaction time was tuned on the 12 tune matches; the 8 held-out matches were run once, with the targets fixed before.

| Spot (8 held-out matches, 6,041 passes, 81% completed) | With velocities | By distance only | Difference |
|---|---|---|---|
| Target moved by his own velocity over the flight time (known at the pass) | 0.825 | 0.810 | +0.015 [0.011, 0.019] |
| Target where he really is after the flight time | 0.854 | 0.847 | +0.006 [0.003, 0.010] |
| Target where he stands at the pass | 0.738 | 0.784 | -0.045 [-0.053, -0.039] |
| Target when the next possession starts | 0.868 | 0.856 | +0.012 [0.007, 0.016] |

The flight time is the pass distance divided by 11.1 m/s (the median ball speed of completed tune passes), at most 3 s. The plain baseline, the distance of the nearest opponent to the target at the pass, reaches 0.784.

- Targets, on the first spot: the map with velocities at least as good as by distance, with the whole interval over matches above zero, and more completed passes ending in the passer's own space (88.4% against 79.4%). All met.
- Velocities help where the receiver is heading and hurt where he stands: with velocities the map moves a running player off his own spot.
- The last spot is not a fair test on its own. The time until the next possession knows the outcome (interceptions come early, balls out of play late): that time alone reaches an AUC of 0.75. It is listed because it was the first spot tried.
- Passes into space the map gives to the passer's team arrive in 89%, into the other team's space in 33%, into contested space in 51% (first spot, with velocities).

Check on our own positions (`--part map`): the map from the annotated boxes through our ground map with optical flow velocities against the map from the true positions and velocities, on spots every metre inside the players' bounding box.

| | GSR valid (1,584 moments) | GSR test (1,292 moments) |
|---|---|---|
| Same owner (team, team or contested) | 83.8% | 79.4% |
| Always the team with more players | 41.6% | 41.3% |
| Same owner where neither map says contested | 98.7% | 97.5% |
| Share of the space per team, off by | 0.032 | 0.044 |

Targets on GSR valid: same owner at least 75% and at least 1.5 times the baseline, at least 95% where neither says contested, share off by at most 0.05; all met. Our map is turned onto the true positions before comparing, and boxes and teams are the annotated ones, so this is an upper limit for the page.

### Suggestions on our map against suggestions on true positions

Same rules, once on the true positions and once on the ground map of the annotated boxes.

| | GSR valid | GSR test |
|---|---|---|
| Players compared | 134,052 | 96,741 |
| Same kind of suggestion | 90.4% | 88.6% |
| Most frequent kind | 25.9% | 24.7% |
| Same ball holder, when both find one | 99.6% | 99.3% |
| Same best pass option, when both have a holder | 89.1% | 84.9% |

Frames where the row fit of the ground map cannot run are left out here (634 of 8,700 on valid, 993 of 7,350 on test); the picture pipeline uses the depth model for them. For the directions in the sentences the map is turned onto the true positions first, since one picture has no pitch direction.

### Whole pipeline with our own detections

`scripts/evaluate_picture_chain.py` runs the picture pipeline on every 25th frame of the GSR clips, exactly as for an upload: own detector, team split inside the picture, own ground map. Detected boxes are matched to the annotated ones (IoU at least 0.5) and the result is compared with the same rules on the true positions.

| | GSR valid (1,740 frames) | GSR test (1,470 frames) |
|---|---|---|
| Annotated players with a matched box | 95.0% | 94.7% |
| Detected person boxes without a match | 9.0% | 8.1% |
| Ball found when one is annotated | 54.0% | 64.2% |
| Pictures with a team split | 97.9% | 94.1% |
| Outfield players on the right side | 95.1% | 97.0% |
| Goalkeepers on the right / wrong side | 309 / 627 | 289 / 369 |
| Pair distance error with our boxes (median) | 0.074 | 0.093 |
| Same label (free, marked, under pressure) | 85.9% | 85.3% |
| Same nearest opponent | 79.3% | 81.8% |
| Same kind of suggestion | 68.0% | 71.0% |

Where the label agreement is lost, one true ingredient swapped in at a time:

| Step | GSR valid | GSR test |
|---|---|---|
| Everything ours | 85.9% | 85.3% |
| True teams, our boxes and map | 89.0% | 86.7% |
| Annotated boxes, true teams, our map | 91.2% | 88.6% |
| True positions | 100% | 100% |

The ground map costs the most (9 points on valid), the team split 3, the detected boxes 2. The kind of suggestion loses more than the label because it depends on the ball: in 269 of the 482 valid frames with a true ball holder our pipeline finds none (ball not detected or placed too far away), and then every sentence of the picture switches to the wording without a ball. With the same holder on both sides, the best pass option is the same in 76% (valid) and 67% (test).

Same kind of suggestion, by what the two sides say about the ball holder:

| Ball holder | GSR valid: frames / same kind | GSR test: frames / same kind |
|---|---|---|
| Both find the same player | 209 / 80.9% | 236 / 82.1% |
| Neither finds one | 1,224 / 83.6% | 1,012 / 83.2% |
| Only the true positions | 269 / 0% | 166 / 0% |
| Only our pipeline | 34 / 0% | 44 / 0% |
| Both, different players | 4 / 33.3% | 12 / 55.2% |

Where both sides agree on the ball the sentences agree in 81 to 84%. The 0% rows follow from the rules: with and without a holder the kinds are different sets.

Two changes were tried on the 12 tuning clips only (1,800 frames):

| Tuning clips | Ball found | Wrong ball box | Same holder / truth only | Same kind |
|---|---|---|---|---|
| Ball boxes from confidence 0.25 (as the players) | 68.0% | 99 | 357 / 224 | 71.7% |
| from 0.15 | 72.3% | 127 | 386 / 192 | 73.0% |
| from 0.10 | 73.4% | 154 | 398 / 179 | 73.3% |
| from 0.05 | 74.7% | 202 | 409 / 163 | 73.3% |
| Shirt outliers get no team (limit 0.7 of the track team split) | | | 301 / 282 | 61.2% |

The ball threshold was set to 0.10: the same agreement as 0.05 with fewer wrong boxes. The report sets were then run a second time with this one setting changed (the tables above are the first run, with ball boxes from 0.25):

| | GSR valid: 0.25 / 0.10 | GSR test: 0.25 / 0.10 |
|---|---|---|
| Ball found when one is annotated | 54.0% / 60.2% | 64.2% / 68.4% |
| Wrong ball box | 101 / 197 | 54 / 109 |
| Ball box where none is annotated | 14 / 30 of 122 | 14 / 25 of 114 |
| Same holder / only the true positions | 209 / 269 and 241 / 229 | 236 / 166 and 254 / 144 |
| Same kind of suggestion | 68.0% / 69.6% | 71.0% / 71.6% |
| Same label | 85.9% / 85.9% | 85.3% / 85.3% |

The lower threshold finds more balls and gives 32 (valid) and 18 (test) more frames with the right holder, for about twice as many wrong ball boxes. The agreement of the sentences rises by 1.6 and 0.7 points. Most missing holders are balls the detector does not see at all, or balls in the air. On the 100 Football Image Dataset validation pictures the ball is now found in 86 (before 75) and a holder in 38 (before 32); that set has no truth, so the count does not show the extra balls are right. Giving players with an odd shirt no team fixes the goalkeepers (952 of 1,016 without a team instead of 568 on the wrong side) but also removes 8% of the outfield players, and a player without a team is nobody's opponent; no limit tried was better than the plain split, so it was left out. A narrower goalkeeper rule was tried as well: only a shirt outlier that the keeper rule of the track team split accepts (at one end of the players, box height fits) changes team. It puts 609 instead of 416 goalkeepers on the right side, but only 56% of its candidates are goalkeepers, 375 goalkeepers stay wrong, and the label agreement falls from 86.7% to 86.3%. The rule was made for tracks over a clip; in one picture a single moment decides, and near the goal attackers often stand closer to the goalkeeper than his own defenders. Left out too.

### Whole pipeline on single pictures

Football Image Dataset, 100 validation pictures, own detector and team split: six or more people in 100, ground map in 100, two teams in 100, ball in 86, ball holder in 38 (75 and 32 with ball boxes from 0.25). Without a holder every player still gets free, marked or under pressure.

## Limits

- Only the players in the picture count. "Free" means free among the visible players.
- The space control map counts only visible players too: with three players of one team in the picture it gives most of the space to the other team. With movement a large part of the map is contested (about a third to a half).
- There is no pitch position: no zones, no offside line, no direction of attack, and the rules do not know where the pitch ends.
- The distance into the picture rests on one assumed camera distance. Pictures taken from much nearer or farther are stretched or squeezed along that axis.
- The ball is placed on the ground. A ball in the air lands too far away on the map, and no holder is found.
- The detector has no goalkeeper class, so a goalkeeper is put into one of the two teams by shirt colour. Striped shirts split badly.
- The definitions of pressure, marking and an open lane are ours. There is no annotated "right suggestion"; the checks measure the parts and how much of the result survives our own positions.
- SkillCorner tracking fills in players the camera does not see. With seen players only the rule still beats the nearest teammate (42% against 31% first choice, 6 options on average).
- Movement state and next second need a clip. The direction of the velocity must be right to about 20 degrees for the prediction to beat "stays"; our velocity is, in 84% of the moving players.

## Credits

- Pitch positions: SoccerNet Game State Reconstruction (GSR).
- Tracking and passes: SkillCorner open data.
- Example pictures and coverage: Football Image Dataset by skaczylo, CC BY 4.0.
- Detector and depth model: Ultralytics YOLO26 (AGPL-3.0); depth prototype by Johan Roth (`docs/yolo-depth.md`).
- Speed bands: the physical analyses of the FIFA World Cups 2018 and 2022 (Biology of Sport, "Setting the Benchmark").
- Optical flow sources as in `docs/optical-flow.md`.
