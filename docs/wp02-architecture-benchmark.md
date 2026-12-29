# WP02 | Pretrained YOLO architecture benchmark

**Completed 10 December 2026.** YOLO26n had the highest pooled ball AP50 and
AP50–95 of the three default variants at both input sizes. YOLO12n achieved
the highest pooled person AP50. YOLOv8n had the lowest median CPU latency
at both sizes. These results describe the released pretrained detectors
and their inference paths. Training recipes and checkpoint differences are
part of the comparison.

## Detection accuracy

The matched cohorts use the same checkpoint release inventory
([models/MANIFEST.json](../models/MANIFEST.json)), input images and audit
run within each dataset, and RTX 2080 device for all three models.
The archives record PyTorch 2.14.1+cu130 and Ultralytics 8.4.177. All
runs used a prediction confidence floor of 0.001. Operating-point
precision and recall use confidence 0.25 and IoU 0.50. AP50–95 averages
AP across IoU thresholds 0.50 to 0.95 in steps of 0.05. The common class
mapping is ball/person and maps player, goalkeeper and referee into
person for this benchmark. The tables use scoring run
20261206T154026738525Z and preserve the reported ignore-region handling.

| View | Games | Frames | Ball annotations | Person annotations | Audit run |
| --- | --- | ---: | ---: | ---: | --- |
| SoccerNet Tracking test, 1 FPS | 7, 8, 11 | 1,470 | 1,368 | 21,216 | 20261103T113334952545Z |
| SoccerNet GSR valid, 1 FPS | 2, 3, 5 | 1,740 | 1,636 | 28,374 | 20261103T132920299005Z |
| Pooled report view | Six games | 3,210 | 3,004 | 49,590 | Both audits |

The manifest's match IDs are disjoint from the project SoccerNet training
games 4 and 6 and validation game 9 in
[the training configuration](../configs/training_set.yaml). WP02 uses these
report views in place of the 631-image WP01 checkpoint-selection view.
The release checkpoints' original pretraining sets were not independently
audited for overlap. The pooled AP is computed from pooled detections
in the scoring export.

### Pooled report view

| Input | Model / variant | Ball AP50 | Ball AP50–95 | Ball precision (%) | Ball recall (%) | Person AP50 | Person AP50–95 | mAP50–95 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | YOLOv8n default | 0.0573 | 0.0168 | 37.19 | 7.49 | 0.7842 | 0.3763 | 0.1966 |
| 640 | YOLO12n default | 0.0706 | 0.0234 | 52.30 | 7.19 | 0.8163 | 0.4031 | 0.2132 |
| 640 | YOLO26n default | 0.0958 | 0.0287 | 41.25 | 14.68 | 0.8073 | 0.3959 | 0.2123 |
| 640 | YOLO26n NMS-free | 0.1064 | 0.0337 | 44.15 | 13.81 | 0.7837 | 0.3821 | 0.2079 |
| 1280 | YOLOv8n default | 0.1732 | 0.0563 | 29.75 | 30.86 | 0.8471 | 0.4671 | 0.2617 |
| 1280 | YOLO12n default | 0.1791 | 0.0607 | 38.57 | 27.93 | 0.8562 | 0.4734 | 0.2671 |
| 1280 | YOLO26n default | 0.2021 | 0.0688 | 29.51 | 32.06 | 0.8539 | 0.4711 | 0.2700 |
| 1280 | YOLO26n NMS-free | 0.2134 | 0.0733 | 33.83 | 30.83 | 0.8472 | 0.4710 | 0.2721 |

### AP50 by source view

| Input | Model / variant | Tracking ball | GSR ball | Tracking person | GSR person |
| ---: | --- | ---: | ---: | ---: | ---: |
| 640 | YOLOv8n default | 0.0625 | 0.0563 | 0.8059 | 0.7665 |
| 640 | YOLO12n default | 0.0739 | 0.0692 | 0.8307 | 0.8041 |
| 640 | YOLO26n default | 0.1014 | 0.0944 | 0.8217 | 0.7973 |
| 640 | YOLO26n NMS-free | 0.1120 | 0.1061 | 0.7965 | 0.7733 |
| 1280 | YOLOv8n default | 0.1717 | 0.1753 | 0.8567 | 0.8401 |
| 1280 | YOLO12n default | 0.1689 | 0.1919 | 0.8619 | 0.8528 |
| 1280 | YOLO26n default | 0.2012 | 0.2053 | 0.8591 | 0.8509 |
| 1280 | YOLO26n NMS-free | 0.1979 | 0.2315 | 0.8556 | 0.8425 |

Every default head gained ball AP50 at 1280. YOLO26n default gained
0.1063 pooled ball AP50 relative to 640. At 1280 the NMS-free variant
had higher pooled ball AP50 and precision than YOLO26n default, with
lower ball recall at the reported operating point and lower person AP50.
Its ball AP50 decreased slightly on Tracking and increased on GSR.
The pooled 1280 ball AP50 intervals overlap for the three default
models (clip bootstrap, 1,000 resamples). The point estimates support
the reported ordering on these views. A paired significance comparison
is outside the evidence available here.

## CPU detector latency

The primary timing run, 20261103T121139897997Z, used one Intel CPU
(family 6, model 158), eight PyTorch threads, Windows 11, PyTorch
2.14.1+cpu and Ultralytics 8.4.177. Each row contains the same ordered
set of 100 Football Image Dataset validation images. Each condition
used five warm-up predictions and confidence 0.25. Timing wraps the
single-image detector call, including image read, preprocessing,
inference, postprocessing and box conversion. It measures detector
latency on still images. GPU latency and full video pipeline throughput
were outside this benchmark. The earlier timing run was excluded
because downloads were active.

| Input | Model / variant | Median (ms) | P90 (ms) |
| ---: | --- | ---: | ---: |
| 640 | YOLOv8n default | 33.74 | 41.00 |
| 640 | YOLO12n default | 44.01 | 47.69 |
| 640 | YOLO26n default | 38.74 | 44.78 |
| 640 | YOLO26n NMS-free | 36.06 | 38.75 |
| 1280 | YOLOv8n default | 86.45 | 94.61 |
| 1280 | YOLO12n default | 156.15 | 192.18 |
| 1280 | YOLO26n default | 92.71 | 116.56 |
| 1280 | YOLO26n NMS-free | 90.56 | 110.67 |

The CPU rows support a timing comparison within this workload and device.
For the football pipeline, retain the provisional fine-tuned detector
selected in WP01. WP02 supports prioritising YOLO26n where ball AP matters
and quantifies the cost of increasing its input size on this CPU.

## Source and verification

Timo Tran's export_wp02.zip has SHA-256
b029b5e7a389319af567655c6e918f0b6fd8fc494fb1cfef13f23fca8b974f6c.
The scoring manifest links all 16 inference manifests by SHA-256. The
checkpoint hashes match the pinned release inventory and the CPU timing
manifest. Per-view comparisons match image-view hashes, audit IDs, device
and score floor. The three default runs within each view share the
recorded comparison module hash. Reported source worktrees were dirty.
The archived accuracy manifests provide historical defaults and omit
some newer per-run fields such as effective precision and head state.

| Input | Model / variant | Tracking run | GSR run |
| ---: | --- | --- | --- |
| 640 | YOLOv8n default | 20261103T113856257487Z | 20261103T140511547033Z |
| 640 | YOLO12n default | 20261103T114112677093Z | 20261103T140657295067Z |
| 640 | YOLO26n default | 20261103T114328469275Z | 20261103T140840892165Z |
| 640 | YOLO26n NMS-free | 20261103T120652223541Z | 20261103T141025725961Z |
| 1280 | YOLOv8n default | 20261103T114004997246Z | 20261103T140606180446Z |
| 1280 | YOLO12n default | 20261103T114227296222Z | 20261103T140752793827Z |
| 1280 | YOLO26n default | 20261103T114439724018Z | 20261103T140935296844Z |
| 1280 | YOLO26n NMS-free | 20261103T120735035479Z | 20261103T141118076158Z |

Median and P90 were recomputed from all 800 timing rows and matched the
manifest. Accuracy values were traced to the scoring CSV and its source
manifests. Recomputing AP independently would require the underlying
predictions and annotations, which the export omits. No model was rerun.
