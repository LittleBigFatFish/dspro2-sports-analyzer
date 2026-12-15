# Does monocular depth improve player ordering?

We compared YOLO26n depth with the vertical position of the feet on one Hofer clip.
The footpoint rule matched the manual order in one more case out of 89 clear comparisons.
We retain it as the baseline for camera-relative ordering.

## Protocol

We sampled 14 frames from the 60 fps WebM at 0.20 s intervals (frames 48 to 204, 0.80 to 3.40 s).
Each pair of visible player tracks in a frame formed one comparison. An annotator reviewed the
frames with boxes and track IDs, without the predictions, and marked the nearer player or
selected unclear. All 125 comparisons were reviewed. They cover 31 distinct track pairs.

For depth we took the median positive finite value within the central half of each box along
both axes. The smaller median predicted the nearer player. We required at least 16 valid pixels,
50% valid coverage and a minimum region side of eight pixels at model input. For the footpoint
rule the larger bottom-edge y coordinate predicted the nearer player. A clipped bottom edge
or an exact tie in the corresponding method leads to abstention.

## Results

Both methods returned predictions for all 125 comparisons. The annotator could judge 89 (71.2%).
We excluded the 36 unclear cases from both agreement denominators.

| Method | Matches with the manual order | Agreement |
|---|---:|---:|
| YOLO26n depth | 82/89 | 92.1% |
| Box footpoint | 83/89 | 93.3% |

Both methods matched on 79 clear comparisons. Depth alone matched on three, footpoint alone
on four, and both disagreed with the reference on three. The unrounded difference was 1.12
percentage points in favour of footpoint.

Across all pairs the methods agreed with each other 103 times (82.4%). Of their 22 disagreements,
15 had unclear references. Only seven disagreements could therefore distinguish the methods.
Of 11 observed prediction reversals between successive samples, six had clear references at
both ends. The manual order stayed constant in all six (three reversals per method).

## Interpretation

Track 7 appeared in 35 of 89 clear comparisons and in all three shared errors. The affected
frames were 144 (tracks 3 and 7), 180 (7 and 33) and 204 (7 and 48). A visual review could
check identity, occlusion and box placement. We retained all original labels.

Repeated tracks and neighbouring frames make comparisons dependent. A single clip and one
annotator limit generalisation. These results measure agreement on existing tracks with a
clear visual order. Absolute distance, tracking recall and performance on ambiguous pairs
remain open. The [GSR study](depth-speed.md) uses a different sampling region, pitch-based
references and rank correlation, so we report the results separately.

## Reproduce the paired scores

Run from the repository root with the saved scoring archive and the completed CSV.
The command uses the Python standard library and verifies the archived inputs and pair keys.

```bash
python3 scripts/score_wp14_validation.py wp14-scoring.zip --reference reference-filled.csv
```

| Input | SHA-256 |
|---|---|
| Source WebM | `20f3c8c08ff46792cbe78a4e02669ce47e0d9b6226cc1cfd5cc8a2a11f333a6e` |
| Reference | `3f61212b801da589220dca695f502ca66d32f74cc9006d3dc8a122312a6cbaa5` |
| Predictions | `adcd4a2cf28248d9a3cf9c27cb18933f8996cb69c6983ed321ca5fa31184f13b` |
| Run manifest | `37cf93f2c79078ff3268346b20aa60113caee6621824d5b310f5d6b2b1b6bbd0` |
