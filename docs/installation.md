# Installation guide

Start with the [README installation steps](../README.md#installation) to clone the repository
and launch the app. Run all commands below from the repository root.

- [Choose CPU or CUDA](#choose-cpu-or-cuda)
- [Verify the installation](#verify-the-installation)
- [What setup prepares](#what-setup-prepares)
- [Full project demo](#full-project-demo)
- [Open the notebooks](#open-the-notebooks)
- [Troubleshooting](#troubleshooting)

## Choose CPU or CUDA

Use 64-bit Python 3.12 with `venv` and `pip`. On Windows, choose a short checkout path such as
`C:\src` to avoid long-path errors. On Linux x86-64 or WSL2, use Python 3.12 from your distribution
or Python version manager.

The default CPU setup needs no NVIDIA driver, W&B account or uv installation. Both `app` and
`lab` use the interpreter in the project’s `.venv`, so you can leave the environment deactivated.

| Operation | Windows PowerShell | Linux or WSL2 |
| --- | --- | --- |
| Install CPU or switch back to CPU | `py -3.12 scripts/setup.py setup --device cpu` | `python3.12 scripts/setup.py setup --device cpu` |
| Install CUDA or switch to CUDA | `py -3.12 scripts/setup.py setup --device cuda` | `python3.12 scripts/setup.py setup --device cuda` |

For WSL2 GPU support, install a [CUDA-capable NVIDIA driver on the Windows host](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)
and check `nvidia-smi` inside WSL2. Use the Windows host driver and leave Linux display drivers
out of WSL2. The PyTorch wheel supplies the runtime, so a separate CUDA toolkit is unnecessary.

Setup without `--device` selects CPU. Repeating the same mode reuses matching wheels.
Switching modes replaces the PyTorch builds in the same `.venv`.

| Requirements | PyTorch | Torchvision | PyTorch wheel index |
| --- | --- | --- | --- |
| [CPU](../requirements-cpu.txt) | `2.14.1+cpu` | `0.29.1+cpu` | `cpu` |
| [CUDA 13.0](../requirements-cuda.txt) | `2.14.1+cu130` | `0.29.1+cu130` | `cu130` |

The device flag controls the installed builds and setup checks. The Streamlit app runs its
detector on CPU even when the CUDA build is installed.

## Verify the installation

Setup checks dependencies, runs a tensor calculation on the selected device and tests YOLO26n
on a local image. Look for `tensor check OK`, followed by the inference check and **Ready**.

| Mode | Expected output |
| --- | --- |
| CPU | `Verified cpu`, `torch.version.cuda=None`, `YOLO26n smoke inference OK on cpu` |
| CUDA | `Verified cuda:0`, `torch.version.cuda=13.0`, the GPU name and `YOLO26n smoke inference OK on cuda:0` |

The project’s CUDA verification used Python 3.12 on WSL2/Linux x86-64 with an RTX 5070.
We also verified the CPU setup on native Windows with Python 3.12.14.

## What setup prepares

| Local path | Contents |
| --- | --- |
| `.venv/` | PyTorch and Torchvision from the selected PyTorch index (CPU by default, CUDA 13.0 optional), pinned project dependencies, JupyterLab, kernel and Streamlit |
| `data/raw/Football-Image-Dataset/` | Full [Football Image Dataset](https://github.com/skaczylo/Football-Image-Dataset) by skaczylo (CC BY 4.0), including source README and license on download. Revision `264212872f1bfa6a9a3413f298793474da741aec`, as recorded in the datasheet |
| `models/yolo26n.pt` | Pretrained detection weights, verified against the size and SHA-256 in [models/MANIFEST.json](../models/MANIFEST.json) before loading |

On repeat runs, setup checks the reference images and labels. If an input differs, setup reports
the path and leaves the file untouched. Data, weights and results stay local. Both notebooks use
pretrained weights for inference. Training is a separate workflow.

## Full project demo

The full demo is for the project team and our university supervisors. Supervisors can arrange a
walkthrough with Johan Roth or Timo Tran on a prepared project machine. The team keeps the trained
model and its manifest outside Git. The demo runs without the training dataset archive.

**On a project machine**, start with the [standard setup](../README.md#installation). Use the team's combined training run
and keep the following paths relative to the repository root.

| Local file | Where to get it |
| --- | --- |
| `outputs/training/20261122T001834433305Z/weights/best.pt` | Team's combined YOLO26n run, 5,523,973 bytes |
| `outputs/training/20261122T001834433305Z/manifest.json` | Same run, with the SHA-256 for `weights/best.pt` |
| `models/yolo26n-depth.pt` and `models/Arial.ttf` | Download each file from its `source_url` in [the model manifest](../models/MANIFEST.json) and compare its SHA-256 with the listed value |

Install tracking once, then [start Streamlit](../README.md#3-launch-the-application).

| Windows PowerShell | Linux or WSL |
| --- | --- |
| `.venv/Scripts/python.exe -m pip install -r requirements-video.txt` | `.venv/bin/python -m pip install -r requirements-video.txt` |

The tactical photo and video pipelines check the detector against its training manifest when they load.
The tactical photo pipeline also checks the depth model. If verification fails, check that both detector files come
from the same run. For another authorised run, update both `weights` and `weights_manifest` in
[tracking.yaml](../configs/tracking.yaml). The `FOOTBALL_COMBINED_CHECKPOINT` override and legacy
`models/combined.pt` fallback affect photo detection only.

On WSL, the configured paths can point to an existing training checkout through local symlinks.
For browser playback, put FFmpeg with `libx264` on PATH. The app uses it to convert video to
H.264 when OpenCV produces `mp4v`. See the [application walkthrough](usage.md) to try both modes
or [rehearse the demo](usage.md#rehearse-the-full-demo).

## Open the notebooks

After setup, start JupyterLab with `py -3.12 scripts/setup.py lab` on Windows or
`python3.12 scripts/setup.py lab` on Linux or WSL2. For later sessions, repeat only the `lab` command.

1. JupyterLab opens [Notebook 02](../notebooks/02_dataset_preparation.ipynb). Choose the Python 3
   kernel offered by this server, then **Kernel > Restart Kernel and Run All Cells**.
2. Check the first audit for **612 images** (512 training and 100 validation) and **10,136 boxes**.
   Review the class distributions, box sizes and annotated frames.
3. Section 6 runs YOLO26n at two resolutions on the validation split. This step can take longer on
   a laptop. Reports go to `outputs/dataset_preparation/<run>/`. Stop JupyterLab with Ctrl+C.

For a faster first inference, open [Notebook 01](../notebooks/01_exploration_and_baseline.ipynb).
It reproducibly selects seven training images and reads their labels in place. Both notebooks use
the original dataset split. See the [baseline guide](../BASELINE_SETUP.md) for the evaluation method.

### PyCharm

Run setup once, open the project and choose `.venv\Scripts\python.exe` on Windows or
`.venv/bin/python` on Linux as both the interpreter and notebook kernel. Open either notebook
and run all cells.

## Troubleshooting

- **Python not found** — Check `py -3.12 --version` on Windows or `python3.12 --version` on Linux.
  If the Windows launcher cannot find an installed Python 3.12, use its full path in PowerShell,
  for example `& "C:\path\to\python.exe" scripts/setup.py`. Use the same interpreter for `app` and `lab`.
- **Incompatible or incomplete environment** — Check that `.venv` uses Python 3.12 and includes pip.
  If it is incompatible, move it aside and run setup again.
- **Streamlit missing from an older CPU environment** — Run
  `.venv/Scripts/python.exe -m pip install -c requirements-cpu.txt -r requirements-app.txt`
  on Windows. On Linux or WSL2, use `.venv/bin/python` instead.
- **Download interrupted** — Rerun setup with the same device option. Check the reported command
  or path and allow access to GitHub and its asset hosts, PyPI and the selected PyTorch index.
  Keep TLS verification enabled.
- **Existing data or model differs** — Back up the reported file or directory and move it aside
  before retrying. Setup expects the original dataset and pretrained model. Keep corrected labels
  and fine-tuned checkpoints separate.
- **Browser did not open** — Open the local URL printed by JupyterLab or Streamlit. For PyCharm
  import errors, check that the notebook kernel uses this project’s `.venv`.
- **Combined checkpoint is missing** — Choose **YOLO26n · pretrained** in the sidebar for
  [photo detection](../README.md#usage). The [full demo](#full-project-demo)
  uses a private checkpoint.
