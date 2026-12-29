# Sports Analyzer

Johan Roth and Timo Tran · HSLU Data Science Project 2 · Autumn 2026

We built Sports Analyzer for coaches who record matches with one camera and have no tracking provider.
A coach can review player spacing in a photo, follow runs in a short clip and inspect the evidence
behind a possession estimate. Our tests found that missed balls and incorrect team assignments
still make automated match totals unreliable.

[Data sheet](docs/datasheet/datasheet.md) · [AI Canvas](docs/ai_canvas/ai_canvas.md) ·
[Photo and video walkthrough](docs/presentation-demo.md) · [Baseline](BASELINE_SETUP.md)

## Results

![Ball AP50 ranges from 0.173 for pretrained YOLOv8n to 0.331 for YOLO26n trained on Football and Tracking](docs/ball-ap50.svg)

We chose the combined model on 631 validation images. On six separate SoccerNet games, adding Soccana
increased ball recall from 37.0% to 38.8% at confidence 0.25. We gained 56 correct detections and
132 false positives. The training set size and sources changed together.

[Detector scores](docs/detectors-1280.csv) come from scoring run `20261206T160744119388Z`,
dataset `soccernet_report_games`, group `all`, default variant at 1,280 pixels. The means use
ball and person, including referees in person. See the [architecture comparison](docs/wp02-architecture-benchmark.md)
for the split, timing protocol and pretrained runs.

| Question | Observation | Scope |
| --- | --- | --- |
| Does camera compensation help? | Speed RMSE fell from 2.90 to 0.91 m/s. | [GSR validation, annotated tracks](docs/optical-flow.md) |
| Does depth improve near/far ordering? | Depth matched 82 of 89 clear pairs and footpoints matched 83. | [One clip, 36 unclear pairs excluded](docs/wp14-depth-validation.md) |
| Can we estimate possession from our own tracks? | 15 of 54 eligible clips were within ten percentage points. | [GSR validation, same last-holder rule on annotated boxes](docs/player-suggestions.md) |

## How we review a clip

Check the shirt colours, missed players and camera changes before using an arrow or a distance.
The video overlay withholds pass and pressure advice when fewer than two teams have positions on the map.
A player without a team can still block a lane. Verify the footage even when both teams appear.

The [video possession estimate](docs/possession-baseline.md) requires sustained control. A suggestion
describes one moment. Coverage is the fraction of source frames assigned to a team. Team shares use
only that assigned time. Zero coverage leaves both shares undefined. A detected cut skips possession for
the segment. Select a continuous shot and inspect the timeline before drawing conclusions.
The benchmark above credits gaps to the last holder and uses a different denominator.

## From a fresh clone to the first notebook

**Prerequisites:** Git, 64-bit Python 3.12 with venv/pip (Windows: the `py` launcher), internet access and several GB of free disk space. The reference setup uses the CPU; no NVIDIA driver, W&B account, uv or activated environment is required. On Windows choose a short local checkout path, e.g. C:\src, to avoid long-path errors.

**1. Get the project.** In PowerShell:

```powershell
git clone https://github.com/LittleBigFatFish/dspro2-sports-analyzer.git
cd dspro2-sports-analyzer
```

**2. Prepare everything once and open the notebook.** Run the next two commands separately from the project root. Wait for **Ready** before running the second:

```powershell
py -3.12 scripts/setup.py
py -3.12 scripts/setup.py lab
```

On Linux x86-64 and WSL2, use Python 3.12 from your distribution or Python version manager. Setup installs into the project-local `.venv`. Both `app` and `lab` launch through its interpreter.

| Operation | Linux / WSL2 | Windows PowerShell |
| --- | --- | --- |
| CPU setup or switch from CUDA to CPU | `python3.12 scripts/setup.py setup --device cpu` | `py -3.12 scripts/setup.py setup --device cpu` |
| CUDA setup or switch from CPU to CUDA | `python3.12 scripts/setup.py setup --device cuda` | `py -3.12 scripts/setup.py setup --device cuda` |

Running setup without `--device` selects CPU. The CPU pins are `torch==2.14.1+cpu` and `torchvision==0.29.1+cpu`. CUDA selects `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130` from the official PyTorch cu130 index. Repeating setup with the same mode reuses matching wheels. Switching modes replaces the Torch builds in the same `.venv`.

For WSL2, install a [CUDA-capable NVIDIA driver on the Windows host](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl) and check GPU visibility with `nvidia-smi` inside WSL2. The PyTorch wheel supplies the CUDA runtime it uses. A separate CUDA toolkit is unnecessary for this setup. NVIDIA advises against installing a Linux display driver inside WSL2.

Setup checks installed dependencies and verifies the selected device with a tensor calculation and local YOLO26n inference. Expected CUDA output includes `Verified cuda:0`, `torch.version.cuda=13.0`, the GPU name, `tensor check OK` and `YOLO26n smoke inference OK on cuda:0`. CPU output reports `Verified cpu`, `torch.version.cuda=None` and inference on `cpu`.

Runtime verification was performed on WSL2/Linux x86-64 with Python 3.12 and an RTX 5070. The official index also lists the pinned Python 3.12 wheels for Windows x64. Native Windows and native Linux were outside this runtime test.

The setup flag selects the installed PyTorch build. The Streamlit app currently explicitly runs its detector on CPU even in a CUDA environment. The package and hardware verification in setup explicitly use the selected device.

**3. Explore.** JupyterLab opens [02_dataset_preparation.ipynb](notebooks/02_dataset_preparation.ipynb). Select the Python 3 kernel offered by this server and **Kernel > Restart Kernel and Run All Cells**. The first audit should report **612 images: 512 train, 100 validation; 10,136 boxes**. Continue through the class distributions, box sizes and original frames with annotations. Section 6 runs YOLO26n on the validation split at two resolutions and can take longer on a laptop. Generated reports go into `outputs/dataset_preparation/<run>/`. Stop the server with Ctrl+C in its terminal. Later, only the `lab` command is needed.

**PyCharm alternative:** run setup once, open the project, select `.venv\Scripts\python.exe` as interpreter and notebook kernel, then run Notebook 02. For a faster first inference open [Notebook 01](notebooks/01_exploration_and_baseline.ipynb), which selects seven images reproducibly from the original training split and reads their matching labels in place. No sample directories, image copies or manual pairing are needed. Both notebooks use the same raw data; the source train/validation split is preserved.

## Run the app

For a first photo, choose the pretrained detector installed by setup. For the full analysis, install
the video dependency and supply these local files relative to the repository root.

| Path | Source |
| --- | --- |
| `outputs/training/20261122T001834433305Z/weights/best.pt` | Our combined YOLO26n checkpoint |
| `outputs/training/20261122T001834433305Z/manifest.json` | Matching training manifest with the checkpoint hash |
| `models/yolo26n-depth.pt` and `models/Arial.ttf` | Release URLs and SHA-256 values in [the model manifest](models/MANIFEST.json) |

The combined weights and restricted videos are excluded from Git. To use another authorised training
run, set both paths in [tracking.yaml](configs/tracking.yaml). The photo detector override applies
only to object detection. Use FFmpeg with libx264 on PATH for browser playback when OpenCV falls back to mp4v.

| From the project root | Windows PowerShell | Linux or WSL |
| --- | --- | --- |
| Install tracking | `.venv/Scripts/python.exe -m pip install -r requirements-video.txt` | `.venv/bin/python -m pip install -r requirements-video.txt` |
| Start Streamlit | `py -3.12 scripts/setup.py app` | `python3.12 scripts/setup.py app` |
| Run the tests | `.venv/Scripts/python.exe -m unittest discover -s tests` | `.venv/bin/python -m unittest discover -s tests` |

The dataset preparation tests require a filesystem that supports hard links.

### Analyse a photo or video

Open http://127.0.0.1:8501 if the browser does not open automatically. Upload a JPEG
or PNG (up to 10 MiB and 20 megapixels), choose the input size and minimum score,
then click **Analyse photo**. Compare the original and annotated image, inspect
the detections and download the result as PNG. Changing the image or settings
clears the previous result; click analyse again. Stop the server with Ctrl+C.

For an existing CPU environment created before the web app was added, install its
dependencies once, then run the command above:

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-cpu.txt -r requirements-app.txt
```

Photo detection defaults to the fine-tuned checkpoint in `configs/tracking.yaml` on CPU.
Set `FOOTBALL_COMBINED_CHECKPOINT` to override the detector path. Older installations can use
`models/combined.pt` when the training file is absent. The optional pretrained detector uses
`models/yolo26n.pt`. Uploaded images do not require the
training dataset or labels. Images and results are held in session memory; the
app does not save uploads to the repository. EXIF orientation is applied before
inference and transparent pixels are composited on white. Downloads contain no
source metadata. The pretrained model detects general classes such as `person`
and `sports ball`; it does not yet distinguish teams or player/referee roles.

Below the result, **Analyse space and pressure** runs the picture pipeline of
[player suggestions](docs/player-suggestions.md) on the CPU: tactical overview, a table per player and a distance map with nearest visible opponents.
It needs the fine-tuned detector weights named in `configs/tracking.yaml` with their training
manifest and `models/yolo26n-depth.pt`; both are checked against their manifests before loading.

The second page, **Video**, tracks a short uploaded clip on the CPU and shows a rendered
video, movement per player, who closes down whom and the suggestions second by second. Tracking needs
`lap` as pinned in `requirements-video.txt`. Clips up to 50 MiB are accepted and at most 20 seconds are analysed.

This version supports still images and short uploaded clips. Live feeds are a
separate step. The launcher binds to localhost. Each browser session owns its model.

App checks (after installing the dependencies):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_image_io.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_streamlit_app.py -v
```

## What setup prepares

| Local path | Contents |
| --- | --- |
| `.venv/` | PyTorch and Torchvision from the selected PyTorch index (CPU by default, CUDA 13.0 optional), pinned project dependencies, JupyterLab, kernel and Streamlit |
| `data/raw/Football-Image-Dataset/` | Full [Football Image Dataset](https://github.com/skaczylo/Football-Image-Dataset) by skaczylo (CC BY 4.0), including source README and license on download. Revision `264212872f1bfa6a9a3413f298793474da741aec`, as recorded in the datasheet |
| `models/yolo26n.pt` | Pretrained detection weights, verified against the size and SHA-256 in [models/MANIFEST.json](models/MANIFEST.json) before loading |

Setup verifies the reference image and label contents on repeat runs. Existing inputs with different contents are reported rather than replaced. Data, weights and results stay local. The notebooks run inference; this setup does not train a model.

## Beyond the first notebook

- [Baseline method and interpretation](BASELINE_SETUP.md): class mapping, matching, metrics and run manifests.
- [Datasheet (Markdown)](docs/datasheet/datasheet.md) · [PDF](docs/datasheet/datasheet_draft.pdf) · [LaTeX source](docs/datasheet/datasheet_draft.tex) · [BibTeX](docs/datasheet/references.bib): six datasets, provenance, licences and known limitations.
- [Model comparison](configs/model_comparison.yaml) and [scoring](configs/scoring.yaml): separate experiments for YOLOv8n, YOLO12n and YOLO26n. Other datasets, model weights and historical audit/report paths in those configs are **not** prerequisites for either onboarding notebook. Reproducing those experiments requires their inputs and matching audit reports.
- [Training data](configs/training_set.yaml), [training](configs/training.yaml), [detector scoring](configs/report-scoring-common.yaml) and [pass and possession checks](configs/possession.yaml). Historical evaluations need the corresponding authorised data and run manifests.

## If setup stops

- **Python not found:** check `py -3.12 --version`. On Linux check `python3.12 --version`. If setup reports an incomplete or incompatible `.venv`, move it aside before retrying.
- **Download interrupted:** rerun setup with the same device option. Allow access to GitHub and its asset hosts, PyPI and the selected PyTorch package index. The failing command or path is printed; no TLS bypass is needed.
- **Existing data or model differs:** keep a backup and move the reported file/directory aside before rerunning. The bootstrap expects the original dataset and weights, not corrected labels or your own fine-tuned checkpoint.
- **Browser did not open:** use the local URL printed by JupyterLab or Streamlit. For an import error in PyCharm, check that the notebook uses this repository's .venv.
