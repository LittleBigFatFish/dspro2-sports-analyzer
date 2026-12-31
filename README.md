# Football Analyzer

**HSLU · Data Science Project 2 · Autumn 2026**

Johan Roth and Timo Tran

Football Analyzer is a computer vision application that analyses football matches from a single camera.
It combines object detection, player tracking and spatial analysis to help players, coaches and viewers
understand player positioning, movement and tactical opportunities.

Users can upload a match photo or a short video clip to explore team assignments, player distances,
defensive pressure and passing options. The application offers individual tactical suggestions for each
player, such as whom to mark or where to move to receive a pass. Short clips also reveal movement
patterns and support experimental possession estimates.

The project investigates how much meaningful football analysis can be extracted from ordinary match
footage without dedicated tracking equipment.

- [Features](#features)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Architecture](#system-architecture)
- [Repository structure](#repository-structure)
- [Documentation](#documentation-and-reproducibility)
- [Credits](#credits-and-acknowledgements)

## Features

Football Analyzer supports two analysis modes. The [standard setup](#installation)
lets you try photo detection. The [full project demo](docs/installation.md#full-project-demo) adds tactical analysis
and video tracking.

### 📷 Photo analysis

Upload a match photo to explore the options available to each player at a particular moment.

- **Object detection** — Identify players, referees and the ball.
- **Team assignment** — Group players by jersey colour and appearance.
- **Spatial analysis** — Estimate distances between players on a local ground map.
- **Defensive pressure** — See who is free, marked or under pressure.
- **Passing options** — Compare passing lanes and spot opponents who could intercept the ball.
- **Space control** — See which team is closer to each part of the visible playing area.
- **Individual tactical suggestions** — Review whom to mark, where to move or which teammate to pass to.

![Photo analysis showing the ball holder P19, passing lanes, a top-down map and individual suggestions](docs/screenshots/photo-analysis.jpg)

*Earlier photo interface. The yellow box marks P19 as the likely ball holder. Match image from
skaczylo’s [Football Image Dataset](https://github.com/skaczylo/Football-Image-Dataset)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), annotated by Football Analyzer.*

### 🎥 Video analysis

Upload a short clip to follow how players move and how their options change over time.

- **Player tracking** — Follow individual players across frames.
- **Camera motion compensation** — Account for camera movement when estimating how players move.
- **Movement estimation** — Review each player’s speed, direction and time spent walking, jogging or running.
- **Position prediction** — See where a player could be one second later at their current velocity.
- **Closing-down detection** — Identify who is moving to close the gap to an opponent.
- **Possession estimation** — Inspect periods of sustained ball control and how much of the clip the app could assess.
- **Tactical analysis over time** — Select a second in the clip to review individual suggestions.

![Video analysis tables showing movement by player and a timeline of who closes down whom](docs/screenshots/video-analysis.jpg)

*Earlier video interface. The upper table summarises movement by player. The lower table lists
closing-down events and the estimated time to reach each opponent.*

### Understanding the visualisations

| Visual element | Meaning |
| --- | --- |
| Cyan arrow | Recent player movement |
| Faint dot | Predicted position one second ahead |
| White arrow | Recommended pass |
| Black arrow | Pressing recommendation |
| Dashed pink line | Marking recommendation |
| Orange arrow | A player closing down an opponent |
| Yellow box | Estimated ball holder |
| Coloured map background | Estimated team control of space, with contested areas in grey |

The suggestions use visible players, estimated positions and predefined football rules.
Compare them with the original footage using the [clip review guide](docs/usage.md#how-we-review-a-clip).

## Results

We evaluated Football Analyzer across several football datasets to measure how well it detects
players and the ball, assigns teams, estimates movement and analyses tactical situations.

### Key findings

The following results come from the SoccerNet Game State Reconstruction (GSR) validation set.
We evaluated the photo features on 1,740 sampled frames and used separate tests for speed and possession.

| Feature | Result | What we measured |
| --- | ---: | --- |
| Player detection | **95.0%** | Share of annotated players matched by the detector |
| Team assignment | **95.1%** | Share of matched outfield players assigned to the correct team |
| Player distances | **7.4%** | Median relative error in the distance between two players |
| Defensive pressure | **85.9%** | Agreement on whether a player was free, marked or under pressure |
| Nearest opponent | **79.3%** | Share of comparisons that identified the same nearest opponent |
| Tactical suggestions | **69.6%** | Agreement on the type of suggestion for a player using the [final ball detection threshold of 0.10](configs/picture.yaml) |
| Movement estimation | **0.91 m/s** | Root mean square error in player speed using annotated tracks |
| Possession estimation | **27.8%** | Clips with a team possession share within 10 percentage points of the reference (15 of 54) |

For pressure and tactical suggestions, we applied the same rules to estimated and reference
positions. The percentages show how often the results agreed. We did not evaluate whether
following the advice improved play.

The possession result comes from an offline experiment that credited gaps to the last ball holder.
The [video app](docs/possession-baseline.md) uses a different method that requires sustained control.

### Object detection

We compared three pretrained YOLO models and fine-tuned YOLO26n on three combinations of football datasets.

![Ball AP50 ranges from 0.173 for pretrained YOLOv8n to 0.331 for YOLO26n trained on Football and Tracking](docs/ball-ap50.svg)

On six SoccerNet games, fine-tuning YOLO26n on Football and SoccerNet Tracking raised ball
average precision at 50% overlap (AP50) from **0.202 to 0.331**, a **64% relative improvement**.
The model trained on all three sources achieved the highest ball recall at a confidence threshold
of 0.25. Compared with the two-source model, it detected **56 more balls** and produced
**132 more false positives**.

<details>
<summary>Detector evaluation details</summary>

We selected the three-source model on 631 separate validation images. On the six evaluation games,
ball recall rose from 37.0% to 38.8% with Soccana included. Both the size and composition of the
training set changed, so the comparison cannot isolate the effect of Soccana.

The [detector scores](docs/detectors-1280.csv) come from scoring run `20261206T160744119388Z`,
dataset `soccernet_report_games`, group `all`, default variant at 1,280 pixels. The means cover
the ball and person classes. The person class includes referees.

</details>

### Limitations

Missed balls can leave the system unable to identify the ball holder. Incorrect team assignments
can change which passes appear open, and camera movement can distort speed estimates.
Possession estimation remains experimental.

### Detailed evaluation

- [Object detection and architecture comparison](docs/wp02-architecture-benchmark.md)
- [Player tracking and optical flow](docs/optical-flow.md)
- [Depth estimation and validation](docs/wp14-depth-validation.md)
- [Spatial analysis and player suggestions](docs/player-suggestions.md#whole-pipeline-with-our-own-detections)
- [Offline possession benchmark](docs/player-suggestions.md#clip-mode-who-closes-down-whom-with-our-own-velocity) and [video possession estimates](docs/possession-baseline.md)

## Installation

### Prerequisites

- Git
- 64-bit Python 3.12 with `venv` and `pip`
- An internet connection and several GB of free disk space

The default installation runs on CPU. An NVIDIA GPU is optional.

### 1. Clone the repository

```bash
git clone https://github.com/LittleBigFatFish/dspro2-sports-analyzer.git
cd dspro2-sports-analyzer
```

### 2. Set up the environment

**Windows PowerShell**

```powershell
py -3.12 scripts/setup.py
```

**Linux or WSL2**

```bash
python3.12 scripts/setup.py
```

Setup creates a local virtual environment, installs the dependencies, downloads the Football Image
Dataset and verifies the pretrained YOLO26n model. It then runs a sample image through the detector.
Wait for **Ready** before continuing.

### 3. Launch the application

**Windows PowerShell**

```powershell
py -3.12 scripts/setup.py app
```

**Linux or WSL2**

```bash
python3.12 scripts/setup.py app
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) and select **YOLO26n · pretrained** in the
sidebar to [analyse your first photo](#analyse-a-photo).

> **Model availability** — The standard installation supports pretrained object detection.
> Tactical analysis and video tracking require the team's fine-tuned model, available through
> the [supervised project demo](docs/installation.md#full-project-demo).

### Advanced setup

See the [installation guide](docs/installation.md) for GPU setup, JupyterLab, PyCharm and troubleshooting.

## Usage

After [launching the application](#3-launch-the-application), open [http://127.0.0.1:8501](http://127.0.0.1:8501)
in your browser.

### Analyse a photo

1. In the sidebar, select **YOLO26n · pretrained** for the standard installation.
2. Upload a JPEG or PNG. You can use the [sample photo from setup](docs/usage.md#try-the-sample-photo).
3. Adjust **Model input size** and **Minimum confidence**, or keep the defaults.
4. Click **Analyse photo**.
5. Review the detections and download the annotated image as a PNG.

In the full demo, select **Analyse space and pressure** to explore player distances, passing
options and individual tactical suggestions.

### Analyse a video

1. In the [full project demo](docs/installation.md#full-project-demo), select **Video** in the sidebar.
2. Upload a clip. A continuous shot with clearly distinguishable team colours works best.
3. Set **Start second** and **Seconds to analyse**.
4. Click **Analyse video**.
5. Review the annotated clip, player movement and possession estimates. Select a moment to see
   each player’s tactical suggestions.

### Supported inputs

| | Photo | Video |
| --- | --- | --- |
| File formats | JPEG, PNG | MP4, MOV, AVI |
| Maximum file size | 10 MiB | 50 MiB |
| Maximum resolution | 20 megapixels | — |
| Analysis duration | Single frame | Up to 20 seconds |
| Standard installation | Object detection | Requires full demo |
| Full demonstration | All photo features | All video features |

### Privacy

The app processes uploads locally. Photos stay in session memory, and the app deletes temporary
video files after processing.

See the [application walkthrough](docs/usage.md) for examples and guidance on interpreting the results.

## System architecture

The [Streamlit app](app/streamlit_app.py) has two pages. **Analyse photo** uses the detector
selected in the sidebar. **Analyse space and pressure** runs the fine-tuned detector separately
with a depth model. The [Video page](app/pages/video.py) uses tracking and optical flow to
estimate player movement and compensate for camera motion.

```mermaid
flowchart TD
    UI["Streamlit"] --> P["Photo"]
    UI --> V["Video segment"]
    P --> D["Selected detector"]
    D --> O["Annotated photo<br/>and detections"]
    P --> F["Fine-tuned YOLO26n<br/>and depth model"]
    F --> M["Team assignment<br/>and ground map"]
    M --> R["Tactical rules and<br/>space control"]
    R --> S["Tactical overview<br/>and player table"]
    M --> N["Nearest-opponent<br/>distances"]

    V --> Y["Fine-tuned YOLO26n"]
    Y --> T["ByteTrack for players<br/>and referees"]
    Y --> B["Ball detections"]
    T --> C["Optical flow and<br/>camera cut detection"]
    T --> E["Team assignments,<br/>tracks and ball boxes"]
    B --> E
    C --> G["Ground map and<br/>player velocities"]
    E --> G
    G --> A["Tactical rules, space<br/>control and movement"]
    A --> W["Annotated video and<br/>player summaries"]
    E -->|No camera cut| H["Sustained control"]
    H --> L["Possession timeline<br/>and team shares"]

    classDef input fill:#264563,stroke:#264563,color:#fff
    class P,V input
    classDef result fill:#e3f3ee,stroke:#087561,color:#123d35
    class O,S,N,W,L result
```

Both tactical modes apply the same rules to player positions on a local ground map. Video
also uses player velocities. ByteTrack follows players and referees, while the detector
records the ball separately in each frame. The app estimates possession from the tracks,
team assignments and ball detections. It skips that estimate if it detects a camera cut.

## Repository structure

```text
dspro2-sports-analyzer/
├── app/                     Streamlit interface and possession replay
│   ├── streamlit_app.py     Page navigation and photo analysis
│   └── pages/video.py       Video analysis
├── configs/                 YAML settings for pipelines and experiments
├── data/                    Raw and processed datasets (local)
├── docs/                    Guides, benchmarks and project documentation
├── models/                  Tracked model manifest and local weights
├── notebooks/               Exploration and baseline evaluation
├── outputs/                 Run manifests, predictions and reports (local)
├── scripts/                 Data preparation, training, rendering and evaluation
├── sports_analyzer/         Analysis pipelines and shared Python modules
│   └── annotations/         YOLO annotation utilities
├── tests/                   Automated tests
├── BASELINE_SETUP.md        Baseline method and metrics
├── README.md                Project overview
└── requirements-*.txt       Dependencies by environment and feature
```

Setup creates the local dataset and downloads the pretrained detector. Experiments write
results to `outputs/`. Git tracks the [model manifest](models/MANIFEST.json) and excludes
the datasets, model weights and generated results.

### Core modules

Start with the two pipeline modules to follow an upload from input to output.

| Module in [`sports_analyzer/`](sports_analyzer/) | Responsibility |
| --- | --- |
| [`picture_pipeline.py`](sports_analyzer/picture_pipeline.py) | Run tactical photo analysis and prepare the overview, distances and player table |
| [`clip_pipeline.py`](sports_analyzer/clip_pipeline.py) | Analyse an uploaded clip and assemble the video, summaries and possession timeline |
| [`inference.py`](sports_analyzer/inference.py) | Run object detection on images |
| [`tracking.py`](sports_analyzer/tracking.py) | Detect objects in video frames and track people with ByteTrack |
| [`teams.py`](sports_analyzer/teams.py) | Group players by shirt appearance |
| [`flow.py`](sports_analyzer/flow.py) | Estimate camera motion and detect cuts using optical flow |
| [`depth.py`](sports_analyzer/depth.py) | Extract and visualise monocular depth maps |
| [`ground.py`](sports_analyzer/ground.py) | Map image coordinates to estimated ground positions |
| [`movement.py`](sports_analyzer/movement.py) | Classify movement, project positions and identify closing-down pairs |
| [`situation.py`](sports_analyzer/situation.py) | Assess defensive pressure and nearby space |
| [`pass_options.py`](sports_analyzer/pass_options.py) | Evaluate passing lanes and rank receivers |
| [`space.py`](sports_analyzer/space.py) | Estimate which team can reach each location first |
| [`suggestions.py`](sports_analyzer/suggestions.py) | Generate tactical recommendations for individual players |
| [`analytics.py`](sports_analyzer/analytics.py) | Identify ball holders and estimate sustained possession for the video app |
| [`possession.py`](sports_analyzer/possession.py) | Evaluate possession and passes offline using the last ball holder |

## Documentation and reproducibility

The [standard installation](#installation) lets you run both notebooks and try pretrained photo
detection. To reproduce the fine-tuning experiments, start with the [training guide](docs/training.md).

### Project documentation

| Document | What it covers |
| --- | --- |
| [AI Canvas](docs/ai_canvas/ai_canvas.md) · [PDF](docs/ai_canvas/ai_canvas.pdf) | Project objectives, stakeholders and intended use |
| [Dataset datasheet](docs/datasheet/datasheet.md) · [PDF](docs/datasheet/datasheet_draft.pdf) · [LaTeX](docs/datasheet/datasheet_draft.tex) · [Bibliography](docs/datasheet/references.bib) | Sources, composition, licences and limitations of six datasets |
| [Installation guide](docs/installation.md) | CPU and GPU setup, notebooks, demo files and troubleshooting |
| [Application walkthrough](docs/usage.md) | Photo and video examples and how to interpret the results |
| [Baseline methodology](BASELINE_SETUP.md) | Class mapping, detection metrics and run manifests |

### Technical documentation

| Document | What it covers |
| --- | --- |
| [Detector architecture comparison](docs/wp02-architecture-benchmark.md) | Accuracy and latency of pretrained YOLOv8n, YOLO12n and YOLO26n |
| [Detector training](docs/training.md) · [Detector scores](docs/detectors-1280.csv) | Three fine-tuning experiments, checkpoint selection and evaluation on separate games |
| [Optical flow](docs/optical-flow.md) | Camera motion compensation and player speed estimation |
| [Monocular depth](docs/yolo-depth.md) | Estimating depth from a single camera |
| [Depth validation](docs/wp14-depth-validation.md) | Comparing depth and foot position to determine which player is closer |
| [Depth and speed](docs/depth-speed.md) | Testing whether depth improves speed estimates |
| [Player suggestions](docs/player-suggestions.md) | Spatial analysis, passing options, tactical rules and validation |
| [Possession estimation](docs/possession-baseline.md) | Sustained control, possession intervals and coverage |

### Notebooks

[Open JupyterLab or PyCharm](docs/installation.md#open-the-notebooks) after setup.

| Notebook | What to expect |
| --- | --- |
| [01 — Exploration and baseline](notebooks/01_exploration_and_baseline.ipynb) | Inspect seven reproducibly selected training images and run pretrained detection |
| [02 — Dataset preparation](notebooks/02_dataset_preparation.ipynb) | Audit 612 images, explore the labels and evaluate the validation split at two resolutions |

### Reproducing experiments

The [scripts](scripts/) read settings from [YAML configurations](configs/). Each training,
prediction and scoring run writes a timestamped directory under `outputs/`. Keep its
`manifest.json` with the outputs to trace the inputs, settings and code used.

- **Pretrained comparison** — Review the [model settings](configs/model_comparison.yaml)
  and [scoring rules](configs/scoring.yaml).
- **Fine-tuning** — Follow the [training guide](docs/training.md) to build datasets, train
  detectors and compare them with the [published results](#object-detection).
- **Possession and passes** — The [offline experiment](configs/possession.yaml) credits gaps
  to the last ball holder. The [video app](docs/usage.md#possession-evidence) uses sustained control.

Historical configurations point to local files. Repeating those runs requires the corresponding
datasets, audits and model weights. To regenerate tables from saved scores, use the matching
[scoring outputs](docs/training.md#rebuild-the-report-table). Check the
[dataset access conditions](docs/datasheet/datasheet.md#legal-ethical-and-governance) before using restricted data.

### Automated testing

Run the [test suite](tests/) from the repository root with Python’s built-in `unittest` framework.

**Windows PowerShell**

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests
```

**Linux or WSL2**

```bash
.venv/bin/python -m unittest discover -s tests
```

The tests cover [detection](tests/test_inference_image.py), [dataset preparation](tests/test_dataset_preparation.py),
[training](tests/test_training.py), [tracking](tests/test_tracking.py), [spatial analysis](tests/test_space.py),
[tactical suggestions](tests/test_suggestions.py) and the [photo](tests/test_streamlit_app.py)
and [video](tests/test_clip_page.py) interfaces. Dataset preparation tests require a filesystem
that supports hard links.

## Credits and acknowledgements

Football Analyzer was developed by **Johan Roth and Timo Tran** as part of Data Science Project 2
at Lucerne University of Applied Sciences and Arts (HSLU), Autumn 2026.

We would like to thank our supervisor, **Safouane El Ghazouali**, for his guidance and feedback
throughout the project.

This project builds on open-source technologies including [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
[ByteTrack](https://github.com/ifzhang/ByteTrack), [OpenCV](https://github.com/opencv/opencv)
and [Streamlit](https://github.com/streamlit/streamlit).

Dataset sources, licensing conditions and usage restrictions are documented in the
[dataset datasheet](docs/datasheet/datasheet.md).
