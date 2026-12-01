# YOLO26 monocular depth prototype

This optional CLI runs a local YOLO26n-depth checkpoint on a still image or a sampled video. It runs independently of tracking and possession.

## Run locally

In an environment with Ultralytics 8.4.177 and OpenCV, supply the path to the official YOLO26n-depth checkpoint and a local source. Replace `--device 0` with `--device cpu` for CPU inference.

```bash
python scripts/run_depth.py "$IMAGE" --model "$WEIGHTS" --device 0
python scripts/run_depth.py "$CLIP" --model "$WEIGHTS" --device 0 --stride 12 --limit 30
python -m unittest discover -s tests -p test_depth.py
```

Each run under `outputs/depth/` has a manifest with the source and checkpoint hashes, frame index, dimensions, frame status and timings. The video timestamp is nominal time from frame index and reported FPS. The float array in `.npy` is the native depth result returned on the decoded source raster with axes `[y, x]`. Still images use EXIF-corrected orientation. Display files use per-frame 2nd and 98th percentiles and retain the original dimensions. The color scale applies within each frame.

Finite positive values are used for display. Invalid pixels are black in the previews and their values remain available in the raw array. The manifest distinguishes partial maps, entirely invalid maps and inference failures. Missing, malformed or wholly invalid maps make the CLI return nonzero.

## Smoke test and limits

- On a local 1920×1080 football still and 30 sampled frames of an 854×480 real football clip, the RTX 5070 returned 31 finite, positive Float32 maps matching the input raster dimensions. The review regenerated the archived visualizations from each raw map and corresponding decoded frame. This checks frame alignment and reproducibility of rendering. No pixel-accurate reference depth was available.
- The video's first prediction call took 2.28 s. For the remaining 29 frames, synchronized prediction-call wall time including the map's copy to CPU was 10.37 ms median and 18.52 ms p90. The median model stage reported by Ultralytics was 8.71 ms. Model construction, video decoding, visualization and disk export were outside the measured prediction calls. These frame timings do not measure end-to-end video throughput.
- Three selected players kept a plausible relative depth order across three samples with camera movement, while their depth estimates varied. The values are model-estimated camera depth in meters. Absolute pitch distances require scene reference data or calibration. Small ball boxes may cover only a few pixels at model input and contain interpolated background or player pixels at original resolution. Ball depth remains exploratory.
- The archived wrong-task smoke rejected a detection checkpoint. The asset-dependent image-inference and Streamlit tests can separately expose an existing missing `pi_heif` dependency after Ultralytics patches PIL. The Depth tests do not depend on Streamlit or that asset check.

The clip smoke used a local rendition of [C0133FIX by PantheraLeo1359531](https://commons.wikimedia.org/wiki/File:2026-10-24_2160p120_Fu%C3%9Fballmatch_1._FC_Hofer_Filmtage_vs._Hofer_Filmwelt_a7RVI_C0133FIX.webm) under CC BY-SA 4.0. Source media, weights and generated outputs are kept locally.
