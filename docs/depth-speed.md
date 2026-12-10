# Depth and optical flow: is the depth right, and does it improve the speed?

The depth prototype (`docs/yolo-depth.md`) had no reference depth to check against. SoccerNet GSR gives one: the pitch position of every player. This page checks the YOLO26n depth output against it and tests whether depth makes the optical flow speed (`docs/optical-flow.md`) better.

Two answers:

1. **The depth output is usable for the order of players on broadcasts.** It puts players in the right order of distance (rank correlation 0.97) and is steady over one second (2.5%). Its metres are not usable.
2. **Depth does not improve the speed beyond plain geometry.** The scale from depth lowers the speed error by 13% on GSR valid, but the same scale from the image row of the feet, without any model, lowers it by 14%.

## Method

**Depth per box** (`scripts/run_box_depth.py`, settings in `configs/depth_speed.yaml`). The depth model runs on every fifth frame at 768 px. Per player, goalkeeper and referee box one number is stored: the median depth in the lower middle of the box (25 to 75% of the width, 50 to 90% of the height). No depth maps are kept. On the RTX 2080 a frame takes about 15 ms for the model and about 33 ms with reading and saving.

**True depth.** Per GSR frame a homography is fitted from the raw pitch positions of the feet (metres) to the feet points in the image. Its third component is the distance of a player from the camera along the viewing direction, up to one unknown factor per frame. All measures below are free of that factor, so no camera calibration is needed. The fit is nearly exact (median residual under 0.1 px on the tuning clips). Frames with fewer than six positions have no truth (6.5% on GSR valid, 12.6% on GSR test).

**Measures per frame**, each needing at least six boxes:

- Order: rank correlation of depth and true depth, and of depth and the image row of the feet (lower in the picture is nearer; needs no truth).
- Size: a player twice as far away is half as tall. The height of each box is predicted from the other boxes of the frame, once from their depth (`log h = c - alpha * log d`) and once from their feet row (`h = a * row + b`). The spread is the root mean square of `log(h / predicted)`.
- Steadiness: change of a standing player's depth over one second, relative to the median change of the other players.

**Speed variants**, on the samples of the optical flow report:

| Variant | What changes against the optical flow speed | Depth model |
|---|---|---|
| V0 | nothing | no |
| V1 | box height from the row fit of the other players | no |
| V2 | box height from the depth fit of the other players | yes |
| V3 | vertical image movement replaced by the change of depth | yes |
| V4 | as V3, depth from the row fit | no |
| V5 | as V3, with the true depth | uses the truth |

V1 and V4 are controls: depth has to beat plain geometry, not only today's speed. All choices (box region, the constants of V3 to V5, V2 as the depth variant to judge) were made on the 12 GSR train clips of the optical flow tuning. The report sets were run once.

## Run locally

```bash
python scripts/run_box_depth.py --datasets gsr_train football_train soccana_train
python scripts/evaluate_depth_speed.py --depth outputs/box_depth/<run> --eval outputs/flow_eval/<tuning run> --tune
python scripts/run_box_depth.py --datasets gsr_valid gsr_test sportsaction_val football_val
python scripts/evaluate_depth_speed.py --depth outputs/box_depth/<run> --eval outputs/flow_eval/<report run>
python -m unittest tests.test_depth_speed
```

`run_box_depth.py` needs the GPU environment and `models/yolo26n-depth.pt` (digest in `models/MANIFEST.json`). The evaluation runs on the CPU. Every run folder has a manifest with settings, file hashes and the git state.

## Results

Targets were fixed before any run and are judged on GSR valid (58 clips, 8,700 frames, 22,124 speed samples that every variant has).

| # | Measure | Target | GSR valid | GSR test | Met |
|---|---|---|---|---|---|
| A | Order against the true depth (median per frame) | at least 0.80 | 0.965 | 0.963 | yes |
| B | Size: spread left by depth, against the row fit | at most the row fit | 0.088 against 0.071 | 0.086 against 0.070 | no |
| C | Steadiness of standing players over 1 s | at most 5% | 2.5% | 2.8% | yes |
| D | Speed error of the depth variant (V2) against V0 | at least 10% lower, and lower than V1 and V4 | 0.800 against 0.916 (13% lower), V1 0.787 | 0.939 against 1.011 (7% lower), V1 0.929 | no |

"Usable on broadcasts" needed A and C: met. "Improves the speed" needed D: not met, because the control without a model is better.

**Order.** In 97% of the GSR valid frames the rank correlation with the true depth is 0.8 or more. The feet row alone has 0.999 with the true depth, so on a flat pitch seen from the main camera the row already gives the order; depth is close to it and never better.

**Size.** The true depth leaves a spread of 0.071, the same as the row fit: that is the natural variation of body height and posture. Depth leaves 0.088. The fitted `alpha` is 0.71 instead of 1, so the model stretches distances: a player it sees twice as far away is only 1.6 times as far.

**Steadiness.** 2.5% is within the target, but the true depth of the same players changes by 0.5% and the row fit by 0.8%. Over all players the change of the model's depth agrees only weakly with the true change (correlation 0.40).

**Speed error (RMSE, m/s) on the same samples:**

| Variant | GSR valid | GSR test | GSR valid, towards or away from the camera |
|---|---|---|---|
| V0 optical flow today | 0.916 | 1.011 | 1.479 |
| V1 height from the row fit | 0.787 | 0.929 | 1.464 |
| V2 height from depth | 0.800 | 0.939 | 1.477 |
| V3 depth change | 1.204 | 1.275 | 2.247 |
| V4 row change | 1.194 | 1.294 | 2.166 |
| V5 true depth change | 1.146 | 1.178 | 1.854 |

V3 to V5 are worse than V0 even with the true depth. They replace the vertical image movement by a depth change times one constant; that constant is the focal length in pixels, which changes with the zoom from shot to shot, so one value cannot fit. For players moving towards or away from the camera no variant helps.

**Without pitch positions** only the order against the feet row and the size can be measured:

| Dataset | Frames | Order against the feet row | Spread, depth against row fit |
|---|---|---|---|
| MultiSports val, 20 clips, our own tracks | 2,443 | 0.956 | 0.099 against 0.079 |
| Football val | 100 | 0.975 | 0.085 against 0.078 |
| GSR valid | 8,700 | 0.966 | 0.088 against 0.071 |

The picture is the same on all three. SkillCorner has no images, so depth cannot run on it.

## What follows

- The depth output can be used to order players by distance. It adds nothing that the feet row does not give on a flat pitch.
- A cheap gain for the optical flow speed came out of the control: taking the scale from all players of the frame (row fit) instead of each player's own box lowers the error from 0.92 to 0.79 m/s on GSR valid and from 1.01 to 0.93 on GSR test. It is not built into `flow.py` yet.

## Limits

- Only the smallest depth model (`yolo26n-depth`) at 768 px, with its shipped calibration. The absolute scale was not fitted; on a tuning frame the values were about 3 to 18 where the players are tens of metres away.
- The true depth holds for the feet on the pitch plane. The ball and players in the air are not covered.
- The row fit and the depth fit need at least six boxes off the image border, and the depth change needs five other players, so frames with few players are left out (6% of the GSR valid samples, 9% of GSR test).
- MultiSports and the stills have no pitch positions; their numbers are comparisons with the feet row, not with a truth.
- A fairer form of V3, adding the depth change to the vertical movement instead of replacing it, was tried on the tuning clips only: at most 2% lower error, and the same with the row fit gains more. It was not taken to the report sets.

## Credits

- Depth model: Ultralytics YOLO26 depth (`yolo26n-depth.pt`, release v8.4.0, AGPL-3.0).
- Depth prototype this builds on: Johan Roth, `scripts/run_depth.py` and `sports_analyzer/depth.py`.
- Pitch positions: SoccerNet Game State Reconstruction (GSR).
- Other data: MultiSports (football part), Football Image Dataset, Soccana, as listed in the datasheet.
- Optical flow sources as in `docs/optical-flow.md`.
