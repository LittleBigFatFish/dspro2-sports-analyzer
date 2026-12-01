"""Prepare the project with CPU (default) or CUDA 13.0 (Python 3.12 + Git)."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
NOTEBOOK = "notebooks/02_dataset_preparation.ipynb"
SOURCE = "https://github.com/skaczylo/Football-Image-Dataset.git"
REVISION = "264212872f1bfa6a9a3413f298793474da741aec"
DATA = ROOT / "data/raw/Football-Image-Dataset"
DATA_DIGEST = "fef162344d918cb32a4ecf410c69e7876396712a681ca38b6cd2f4a9e6004a30"


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_data(root):
    # Include relative names and contents; allow Windows text line endings.
    parts = sorted(p.relative_to(root).as_posix() for folder in ("images", "labels")
                   for p in (root / folder).rglob("*") if p.is_file())
    h = hashlib.sha256()
    for name in [*parts, "data.yaml"]:
        content = (root / name).read_bytes()
        if name.endswith((".txt", ".yaml")):
            content = content.replace(b"\r\n", b"\n")
        h.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    if h.hexdigest() != DATA_DIGEST:
        raise ValueError(f"{root}: inputs differ from the reference dataset. "
                         "Keep a backup or move the directory aside and rerun setup.")


def dataset():
    if DATA.exists():
        verify_data(DATA)
        return
    DATA.parent.mkdir(parents=True, exist_ok=True)
    # Fetch only the pinned snapshot. Publish the checkout only after validation.
    with tempfile.TemporaryDirectory(dir=DATA.parent) as work:
        checkout = Path(work) / "files"
        gitdir = Path(work) / "git"
        checkout.mkdir()
        git = ["git", "-c", "core.longpaths=true", "-c", "core.autocrlf=false",
               f"--git-dir={gitdir}", f"--work-tree={checkout}"]
        run(*git, "init", "-q")
        run(*git, "fetch", "--depth=1", SOURCE, REVISION)
        run(*git, "checkout", "--detach", "FETCH_HEAD")
        verify_data(checkout)
        checkout.rename(DATA)


def weights():
    models = ROOT / "models"
    manifest = json.loads((models / "MANIFEST.json").read_text(encoding="utf-8"))
    entry, = [e for e in manifest["files"] if e["file"] == "yolo26n.pt"]
    target = models / entry["file"]

    def verify(p):
        if p.stat().st_size != entry["bytes"] or digest(p) != entry["sha256"]:
            raise ValueError(f"Unexpected model size or SHA-256: {p}. "
                             "Inspect the file; existing weights were not overwritten.")

    if target.exists():
        verify(target)
        return
    with tempfile.TemporaryDirectory(dir=models) as work:
        tmp = Path(work) / target.name
        with urllib.request.urlopen(entry["source_url"], timeout=90) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
        verify(tmp)
        tmp.rename(target)


def torch_requirements(device):
    requirements = ROOT / f"requirements-{device}.txt"
    variant = "cu130" if device == "cuda" else "cpu"
    pins = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        name, separator, build = line.strip().partition("==")
        if name in {"torch", "torchvision"}:
            if not separator or not build.endswith(f"+{variant}") or name in pins:
                raise ValueError(f"Expected one exact {name} pin with +{variant} in {requirements}")
            pins[name] = build
    if pins.keys() != {"torch", "torchvision"}:
        raise ValueError(f"Missing torch/torchvision pins in {requirements}")
    return requirements, variant, pins


def check_venv():
    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"Existing .venv runs Python {sys.version.split()[0]}; use Python 3.12.")
    if Path(sys.prefix).resolve() != ENV.resolve() or sys.prefix == sys.base_prefix:
        raise ValueError(f"{PYTHON} did not start the project virtual environment.")
    version("pip")


def invoke_venv(function, *args):
    # Load this script in the project interpreter without entering the CLI again.
    run(PYTHON, "-c", "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])",
        Path(__file__).resolve(), function, *args)


def environment(device):
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Use Python 3.12 (python3.12, or py -3.12 on Windows).")
    if ENV.is_symlink():
        raise ValueError(f"{ENV} is a symlink. Move it aside to create a project-local environment.")
    if not ENV.exists():
        run(sys.executable, "-m", "venv", ENV)
    if not PYTHON.is_file() or not (ENV / "pyvenv.cfg").is_file():
        raise ValueError(f"Incomplete environment at {ENV}. Move it aside and rerun.")
    try:
        invoke_venv("check_venv")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot use {ENV} as a Python 3.12 environment with pip. "
                         "Move it aside and rerun.") from exc
    requirements, variant, pins = torch_requirements(device)
    run(PYTHON, "-m", "pip", "install", "--index-url",
        f"https://download.pytorch.org/whl/{variant}",
        *(f"{name}=={build}" for name, build in pins.items()))
    run(PYTHON, "-m", "pip", "install", "-c", requirements, "-r", requirements,
        "-r", "requirements-notebook.txt", "-r", "requirements-app.txt")
    run(PYTHON, "-m", "pip", "check")
    invoke_venv("verify_torch", device)


def verify_torch(device):
    _, _, pins = torch_requirements(device)
    try:
        installed = {name: version(name) for name in pins}
        import torch
        import torchvision
    except (ImportError, OSError, RuntimeError, PackageNotFoundError) as exc:
        raise ValueError(f"Cannot import {device} Torch builds in {sys.executable}: {exc}") from exc
    loaded = {"torch": torch.__version__, "torchvision": torchvision.__version__}
    details = (f"torch={loaded['torch']}, torchvision={loaded['torchvision']}, "
               f"torch.version.cuda={torch.version.cuda}")
    if installed != pins or loaded != pins:
        raise ValueError(f"Expected {pins}, installed {installed}, loaded {details}.")
    target = "cuda:0" if device == "cuda" else "cpu"
    gpu = "unavailable"
    try:
        if device == "cuda":
            available = torch.cuda.is_available()
            devices = torch.cuda.device_count()
            details += f", CUDA available={available}, visible devices={devices}"
            if torch.version.cuda != "13.0" or not available or not devices:
                raise RuntimeError("CUDA 13.0 and a visible NVIDIA GPU are required")
            gpu = torch.cuda.get_device_name(0)
        elif torch.version.cuda is not None or torch.backends.cuda.is_built():
            raise RuntimeError("Expected a CPU-only build")
        check = torch.tensor([2.0], device=target).square()
        if device == "cuda":
            torch.cuda.synchronize(0)
        if check.device.type != device or check.item() != 4.0:
            raise RuntimeError(f"unexpected tensor result on {check.device}")
    except (RuntimeError, OSError, AssertionError) as exc:
        hint = (" Check nvidia-smi and GPU access. On WSL2, update the NVIDIA Windows host driver."
                if device == "cuda" else "")
        raise ValueError(f"{device} tensor verification failed ({details}, GPU={gpu}): {exc}.{hint}") from exc
    print(f"Verified {target}: {details}, device={gpu if device == 'cuda' else 'CPU'}, tensor check OK", flush=True)


def smoke_inference(device):
    import ipykernel
    import jupyterlab
    import streamlit
    from ultralytics import YOLO

    frame = DATA / "images/train/20250710_144746_004987.jpg"
    result, = YOLO(str(ROOT / "models/yolo26n.pt")).predict(
        str(frame), device="cpu" if device == "cpu" else 0, imgsz=640, verbose=False)
    if result.boxes is None or result.boxes.data.device.type != device or not len(result.boxes):
        raise ValueError(f"YOLO26n did not return detections on the requested {device} device.")
    print(f"YOLO26n smoke inference OK on {result.boxes.data.device} ({len(result.boxes)} detections).",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="setup", choices=["setup", "lab", "app"])
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        help="PyTorch build for setup (default: cpu)")
    args = parser.parse_args()
    if args.device is not None and args.action != "setup":
        parser.error("--device applies only to setup")
    if args.action == "app":
        if not PYTHON.is_file():
            raise FileNotFoundError("Run setup before opening the app.")
        run(PYTHON, "-c", "import importlib.util, sys; "
            "sys.exit(0 if importlib.util.find_spec('streamlit') else "
            "'Streamlit missing. Run scripts/setup.py to install app dependencies.')")
        run(PYTHON, "-m", "streamlit", "run", "app/streamlit_app.py",
            "--server.address=127.0.0.1", "--server.maxUploadSize=10",
            "--browser.gatherUsageStats=false")
        return
    if args.action == "lab":
        if not PYTHON.is_file():
            raise FileNotFoundError("Run setup before opening JupyterLab.")
        run(PYTHON, "-m", "jupyterlab", NOTEBOOK)
        return
    device = args.device or "cpu"
    environment(device)
    print("Checking the complete football dataset and its original splits ...", flush=True)
    dataset()
    print("Checking YOLO26n against models/MANIFEST.json ...", flush=True)
    weights()
    invoke_venv("smoke_inference", device)
    print("Ready: 512 train + 100 validation images. "
          "Open Notebook 02 with scripts/setup.py lab or the web app with scripts/setup.py app.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Setup failed: {exc}")
