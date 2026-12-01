"""Tests for the bootstrap CLI without downloading dependencies or assets."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("project_setup", ROOT / "scripts/setup.py")
setup = module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class SetupTests(TestCase):
    def test_exact_torch_wheels_and_matching_constraints(self):
        versions = {"torch": "2.14.1", "torchvision": "0.29.1"}
        for mode, variant in (("cpu", "cpu"), ("cuda", "cu130")):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                env = Path(folder)
                python = env / "python"
                python.touch()
                (env / "pyvenv.cfg").touch()
                with (patch.object(setup, "ENV", env), patch.object(setup, "PYTHON", python),
                      patch.object(setup, "run") as run, patch.object(setup, "invoke_venv") as invoke):
                    setup.environment(mode)
                resolved = ROOT / f"requirements-{mode}.txt"
                first, second, check = [call.args for call in run.call_args_list]
                self.assertIn(f"https://download.pytorch.org/whl/{variant}", first)
                self.assertEqual(set(first[-2:]), {f"{name}=={v}+{variant}" for name, v in versions.items()})
                self.assertNotIn("--force-reinstall", first)
                self.assertEqual(second[4:], ("-c", resolved, "-r", resolved,
                                              "-r", "requirements-notebook.txt", "-r", "requirements-app.txt"))
                self.assertEqual(check, (python, "-m", "pip", "check"))
                self.assertEqual([c.args for c in invoke.call_args_list], [("check_venv",), ("verify_torch", mode)])

    def test_incomplete_environment_is_not_overwritten(self):
        with TemporaryDirectory() as folder:
            env = Path(folder)
            with (patch.object(setup, "ENV", env), patch.object(setup, "PYTHON", env / "missing"),
                  patch.object(setup, "run") as run):
                with self.assertRaisesRegex(ValueError, "Incomplete environment"):
                    setup.environment("cuda")
                run.assert_not_called()

    def test_link_to_another_environment_is_not_modified(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "external"
            target.mkdir()
            env = root / ".venv"
            try:
                env.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"Cannot create directory symlinks: {exc}")
            with patch.object(setup, "ENV", env), patch.object(setup, "run") as run:
                with self.assertRaisesRegex(ValueError, "is a symlink"):
                    setup.environment("cpu")
                run.assert_not_called()

    def test_unusable_interpreter_fails_before_installing(self):
        with TemporaryDirectory() as folder:
            env = Path(folder)
            python = env / "python"
            python.touch()
            (env / "pyvenv.cfg").touch()
            with (patch.object(setup, "ENV", env), patch.object(setup, "PYTHON", python),
                  patch.object(setup, "invoke_venv", side_effect=subprocess.CalledProcessError(1, [python])),
                  patch.object(setup, "run") as run):
                with self.assertRaisesRegex(ValueError, "Python 3.12 environment with pip"):
                    setup.environment("cpu")
                run.assert_not_called()

    def test_app_and_lab_use_project_interpreter(self):
        for action, module in (("app", "streamlit"), ("lab", "jupyterlab")):
            with self.subTest(action=action), TemporaryDirectory() as folder:
                python = Path(folder) / "python"
                python.touch()
                with (patch.object(setup, "PYTHON", python),
                      patch.object(setup.sys, "argv", ["setup.py", action]),
                      patch.object(setup, "run") as run):
                    setup.main()
                self.assertEqual(run.call_args.args[:3], (python, "-m", module))

    def test_default_setup_verifies_assets_before_model_smoke(self):
        with (patch.object(setup.sys, "argv", ["setup.py"]), patch.object(setup, "environment") as env,
              patch.object(setup, "dataset") as dataset, patch.object(setup, "weights") as weights,
              patch.object(setup, "invoke_venv") as invoke):
            def smoke(*args):
                env.assert_called_once_with("cpu")
                dataset.assert_called_once_with()
                weights.assert_called_once_with()
                self.assertEqual(args, ("smoke_inference", "cpu"))
            invoke.side_effect = smoke
            setup.main()
        invoke.assert_called_once()

    def test_cuda_failure_identifies_loaded_builds_and_gpu_visibility(self):
        from types import SimpleNamespace
        torch = SimpleNamespace(
            __version__="2.14.1+cu130", version=SimpleNamespace(cuda="13.0"),
            cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        )
        vision = SimpleNamespace(__version__="0.29.1+cu130")
        with (patch.dict(setup.sys.modules, torch=torch, torchvision=vision),
              patch.object(setup, "version", side_effect=lambda name: {
                  "torch": torch.__version__, "torchvision": vision.__version__}[name])):
            with self.assertRaisesRegex(ValueError, r"torch=2\.14\.1\+cu130.*visible devices=0.*Windows host driver"):
                setup.verify_torch("cuda")
