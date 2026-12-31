# Training and evaluating the football detector

We fine-tuned YOLO26n three times and selected **`combined`** using the same 631 validation
images for every model. The six separate SoccerNet games measure how that choice generalised.

| Training set | Training images | Validation ball AP50 | Six-game ball AP50 | Six-game ball recall |
| --- | ---: | ---: | ---: | ---: |
| `football_only` | 470 | 0.264 | 0.230 | 30.6% |
| `combined_no_soccana` | 5,927 | 0.395 | **0.331** | 37.0% |
| `combined` | 8,006 | **0.413** | 0.315 | **38.8%** |

These figures use 1,280-pixel inputs and the default inference variant. AP50 measures average
precision at an intersection-over-union threshold of 0.50. Recall uses a confidence threshold of
0.25. See the [six-game scores](detectors-1280.csv) for all six models, including the pretrained
baselines, and the [README results](../README.md#results) for the effect on false positives.

## Choose a starting point

- **Try the app** — Follow the [installation instructions](../README.md#installation).
  You can run the pretrained detector without training.
- **Recreate the comparison from saved scores** — [Rebuild the report table](#rebuild-the-report-table).
  This only needs the scoring files and the project environment.
- **Train from prepared sets** — Check the set manifests, then [fine-tune the models](#fine-tune-the-models).
- **Build new sets** — Start with the source data and audits below.

Run commands from the repository root. In the examples, `python` means the project’s Python 3.12
interpreter. After [setup](installation.md), activate it once per terminal.

| Windows PowerShell | Linux or WSL2 |
| --- | --- |
| `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

Alternatively, replace `python` with `.venv/Scripts/python.exe` on Windows or `.venv/bin/python`
on Linux. The training and prediction commands default to GPU 0. Use the
[CUDA setup](installation.md#choose-cpu-or-cuda) for that device or append `--device cpu` to each
training and prediction command.

## Prepare the data

Standard setup supplies the Football Image Dataset and `models/yolo26n.pt`. The other datasets,
historical audits and trained weights stay outside Git. Review the
[datasheet and access conditions](datasheet/datasheet.md#legal-ethical-and-governance) before
using additional sources. SoccerNet requires authorised access. The datasheet records unresolved
permissions for some Soccana sources. Keep restricted footage and derived training sets local.

| Source | Expected local folder | Use in the experiment |
| --- | --- | --- |
| Football Image Dataset | `data/raw/Football-Image-Dataset/` | 470 training images and 42 validation images from the original training split |
| SoccerNet Tracking | `data/raw/sn_tracking_2023/train/` | Games 4 and 6 for training, game 9 for validation |
| Soccana V1 | `data/raw/soccana_v1/` | 2,079 filtered training images in `combined` only |
| SoccerNet Tracking test | `data/raw/sn_tracking_2023/test/` | Report games 7, 8 and 11 |
| SoccerNet GSR validation | `data/raw/sn_gsr_2025/valid/` | Report games 2, 3 and 5 |

The [set configuration](../configs/training_set.yaml) names the original audit directories and
exclusion list. If those inputs already exist, verify that they match the local datasets and skip
to [building the sets](#build-the-training-sets). For a new run, keep copies of the configuration
files under `configs/` and pass their paths with `--config`. All paths inside the YAML files are
relative to the repository root.

### Create the source views and audits

1. Build the one-frame-per-second report views with the [Tracking](../scripts/build_soccernet_view.py)
   and [GSR](../scripts/build_gsr_view.py) scripts. Use a filesystem that supports hard links and
   keep the source and processed folders on the same volume.

   ```bash
   python scripts/build_soccernet_view.py --source data/raw/sn_tracking_2023/test --split test --step 25 --rate 1fps --other-split data/raw/sn_tracking_2023/train
   python scripts/build_gsr_view.py view --source data/raw/sn_gsr_2025/valid --split valid --step 25 --rate 1fps
   ```

2. Run [Notebook 02](../notebooks/02_dataset_preparation.ipynb) for the Football audit. For the
   other sources, run the following Python in the project environment from the repository root.
   The [audit functions](../sports_analyzer/dataset_preparation.py) check the class order against
   each source’s `data.yaml`. Inspect `issues.csv` and `summary.json` in each new directory.

   ```python
   from pathlib import Path
   from sports_analyzer.dataset_preparation import audit_dataset, save_audit

   def audit(folder, names, splits):
       root = Path(folder)
       result = audit_dataset(root, root / "data.yaml", names, splits=splits)
       print(root, save_audit(result, Path("outputs/dataset_preparation")))

   classes = ["ball", "player", "referee"]
   audit("data/raw/soccana_v1", ["Player", "Ball", "Referee"], ("train", "test"))
   audit("data/processed/soccernet/test_1fps", classes, ("test",))
   audit("data/processed/gsr/valid_1fps", classes, ("valid",))
   ```

3. Check Soccana against the original Football validation images and all SoccerNet Tracking test
   frames. Replace `SOCCANA_AUDIT` with the path printed for Soccana.

   ```bash
   python scripts/check_overlap.py --source-audit SOCCANA_AUDIT --reference football_val=data/raw/Football-Image-Dataset/images/val --reference sn_test=data/raw/sn_tracking_2023/test
   ```

4. In a copy named `configs/training_set.local.yaml`, update the `audit_run` paths under
   `sources` and `report_sets`. Use the same Football audit for both. Point
   `sources.soccana.extra_exclusions` to the new [overlap check](../scripts/check_overlap.py)
   output at `outputs/overlap/<run>/exclusions.txt`. Preserve the list format.

### Build the training sets

Run the [set builder](../scripts/build_training_set.py) once to create all three variants.
Omit the config flag if the original paths in `configs/training_set.yaml` already match your inputs.

```bash
python scripts/build_training_set.py --config configs/training_set.local.yaml
```

The builder reads **all configured sources** before applying `--set`. Even `--set football_only`
needs the other inputs for the common validation split and overlap checks. It refuses to overwrite
existing set folders. Reuse verified sets or choose a new `output` and update `sets_root` in the
[training configuration](../configs/training.yaml) accordingly.

The [preparation code](../sports_analyzer/training_set.py) maps labels to `0 ball`, `1 player`
and `2 referee`. Goalkeepers count as players. It samples every fifth frame from games 4 and 6
and every 25th frame from game 9. It excludes Soccana crops, known overlaps and group `v7`,
restores eligible square images to 16:9 and filters near-duplicates against held-out data.

Check `data/processed/training/<set>/manifest.json` against the counts above. All three validation
splits contain **42 Football images and 589 frames from game 9**. The original 100 Football
validation images remain separate. The set folder also contains `data.yaml`, `images.csv`,
`dropped.csv`, images and labels. See `outputs/training_set/<run>/` for the build manifest,
near-duplicate matches and exclusion records.

## Fine-tune the models

Each [training run](../scripts/train_detector.py) starts from the same pretrained YOLO26n
checkpoint, verified against the [model manifest](../models/MANIFEST.json). The recorded runs
used an RTX 5070, 1,280-pixel inputs, 50 epochs, batch size 8, four workers, seed 0 and
deterministic mode. These settings are in [training.yaml](../configs/training.yaml).

```bash
python scripts/train_detector.py --set football_only
python scripts/train_detector.py --set combined_no_soccana
python scripts/train_detector.py --set combined
```

Each command prints a new `outputs/training/<run>/` path. Record the ID for each model. Check that
`manifest.json` reports `status: finished`, `epochs_completed: 50` and a `best_sha256` matching
`weights/best.pt`. Use that checkpoint for evaluation. To resume an unfinished run with its original
dataset and `weights/last.pt`, run `python scripts/train_detector.py --resume RUN_ID` with the
directory name only. The [training code](../sports_analyzer/training.py) checks the set manifest
before resuming.

## Select and evaluate a detector

**Checkpoint selection** happens within each run. Ultralytics evaluates the common validation
split after each epoch and saves `weights/best.pt`. **Model selection** compares those three
checkpoints on the same validation images at 1,280 pixels. Rank by ball AP50. Within 0.01 of
the best score, prefer higher ball recall at confidence 0.25, then fewer training sources.

### Generate predictions

Copy [report-inference.yaml](../configs/report-inference.yaml) to
`configs/report-inference.local.yaml`. Replace the three trained model paths with your own
`weights/best.pt` paths. Update the `audit_run` entries for the two report views. For
`shared_validation`, use the combined set’s `images.csv` as `provenance` and audit its validation
split using the `audit` function and `classes` list from the [audit step](#create-the-source-views-and-audits).

```python
audit("data/processed/training/combined", classes, ("val",))
```

Set `shared_validation.audit_run` to the resulting directory. Run
[prediction](../scripts/run_model_comparison.py) on the validation set first.

```bash
python scripts/run_model_comparison.py --config configs/report-inference.local.yaml --dataset shared_validation --models football_only combined_no_soccana combined --sizes 1280
```

Record the three IDs printed under `outputs/comparison/`. Each folder contains `predictions.json`
and `manifest.json`. Score those IDs using the common configuration below. The original validation
scores selected **combined** by 0.018 AP50 over the two-source model. Freeze the choice before
running the separate report games.

```bash
python scripts/run_model_comparison.py --config configs/report-inference.local.yaml --dataset soccernet_test_1fps --models football_only combined_no_soccana combined --sizes 1280
python scripts/run_model_comparison.py --config configs/report-inference.local.yaml --dataset gsr_valid_1fps --models football_only combined_no_soccana combined --sizes 1280
```

These commands compare the fine-tuned models at the README resolution. To include the three
pretrained baselines, also obtain and verify the YOLOv8n and YOLO12n weights listed in the
[manifest](../models/MANIFEST.json), then omit `--models` and its values. Omit `--sizes 1280`
to evaluate both 640 and 1,280 pixels.

### Score the predictions

Replace `RUN_IDS` with space-separated prediction directory names. For validation, pass the three
validation IDs. For the six-game comparison, pass all six report IDs together so the
[scorer](../scripts/score_comparison.py) can pair both views for each model and size.

```bash
python scripts/score_comparison.py --config configs/report-scoring-common.yaml --runs RUN_IDS
python scripts/score_comparison.py --config configs/report-scoring-football.yaml --runs RUN_IDS
```

The [common scoring rules](../configs/report-scoring-common.yaml) count players and referees
as people so pretrained and fine-tuned models can be compared. The [football scoring rules](../configs/report-scoring-football.yaml)
keep those roles separate and include only the three fine-tuned models. Inference saves detections
from confidence 0.001 for the precision–recall curve. Scoring reports precision and recall at 0.25.

Look in `outputs/scoring/<run>/metrics.csv` and `manifest.json`. The common run also writes
`primary.csv`. Filter for `group=all`, `variant=default`, `imgsz=1280` and either
`dataset=shared_validation` or `dataset=soccernet_report_games`. The latter covers 3,210 frames
and 3,004 labelled balls. The two-source model led on report AP50, while the selected three-source
model found more balls at 0.25 and produced more false positives.

## Rebuild the report table

The [table script](../scripts/report_table.py) reads `metrics.csv` and `manifest.json` from
each scoring directory. With the archived runs in `outputs/scoring/`, the original command is

```bash
python scripts/report_table.py --common 20261206T160744119388Z --football 20261206T160155873633Z
```

For new results, substitute your **scoring** IDs. Omit `--football` if you only ran common scoring.
The script writes `outputs/report_table/<run>/report_table.csv` and a manifest. The original
198-row table also includes other datasets and both image sizes. A run limited to the examples
above produces fewer rows.

To use a new checkpoint in the [full demo](installation.md#full-project-demo), point both
`weights` and `weights_manifest` in [tracking.yaml](../configs/tracking.yaml) to the same training run.
