"""Locate, verify and create the isolated SLAy environment.

SLAy (Koukuntla et al., bioRxiv 2025, https://github.com/saikoukunt/SLAy) finds
oversplit units with an autoencoder waveform similarity, a cross-correlogram
structure metric and a refractory-period penalty. It cannot live in the app's
main environment:

* SLAy requires Python ~=3.11, the app env is Python 3.10,
* SLAy pins ``spikeinterface==0.106.0`` and ``torch>=2.9``, while Kilosort keeps
  the app env on its own tested torch build.

So SLAy runs exactly like C4 and phy do: in a sibling environment, launched as a
subprocess (see :mod:`neuropyguin.slay_runner`). This module answers three
questions without importing anything heavy:

1. *Where is the SLAy interpreter?* (:func:`find_slay_python`)
2. *What would it take to create it?* (:func:`find_env_manager`,
   :func:`build_setup_steps`)
3. *Create it now.* (:func:`run_slay_env_setup`, streamed and cancellable)

SLAy is GPL-3.0. It is installed from PyPI into its own environment only and is
never vendored into this repository.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Constants (edit here to move to a newer SLAy release)
# ---------------------------------------------------------------------------

#: The SLAy release this integration was written and tested against. Pinned so
#: every lab machine produces the same merges for the same data.
SLAY_REQUIREMENT = "slay==0.1.0b1"

#: SLAy's own ``requires-python`` is ``~=3.11.0``.
SLAY_PYTHON_VERSION = "3.11"

#: SLAy needs ``torch>=2.9``; the wheel itself comes from a CUDA-specific index.
TORCH_REQUIREMENT = "torch>=2.9"

#: Default name of the environment we create (matches SLAy's README).
SLAY_ENV_NAME = "slay"

#: Environment names recognised when searching existing conda installs.
SLAY_ENV_ALIASES: tuple[str, ...] = ("slay", "neuropyguin-slay", "neuropyguin_slay")

#: Point the app at any interpreter that has SLAy installed.
SLAY_PYTHON_ENV_VAR = "NPG_SLAY_PYTHON"

#: PyTorch wheel indexes. cu128 is the default for NVIDIA GPUs because it is the
#: oldest CUDA build that ships Blackwell (RTX 50xx, sm_120) kernels; Pascal
#: cards (GTX 10xx) need cu126 instead.
TORCH_INDEXES: Dict[str, str] = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu130": "https://download.pytorch.org/whl/cu130",
    "cpu": "https://download.pytorch.org/whl/cpu",
}

#: Human labels for the torch variants (GUI combo boxes, CLI help).
TORCH_VARIANT_LABELS: Dict[str, str] = {
    "cu128": "CUDA 12.8 (RTX 20xx to RTX 50xx, recommended)",
    "cu126": "CUDA 12.6 (GTX 10xx to RTX 40xx)",
    "cu130": "CUDA 13.0 (recent drivers only)",
    "cpu": "CPU only (no NVIDIA GPU, autoencoder trains slowly)",
}

LogCallback = Callable[[str], None]


# ---------------------------------------------------------------------------
# Small path helpers
# ---------------------------------------------------------------------------


def _python_in_prefix(prefix: Path) -> Path:
    """Return the interpreter path inside a conda/micromamba prefix."""
    return prefix / "python.exe" if os.name == "nt" else prefix / "bin" / "python"


def _prefix_of_python(python: str | Path) -> Path:
    """Inverse of :func:`_python_in_prefix` (``.../bin/python`` -> prefix)."""
    path = Path(python)
    return path.parent.parent if path.parent.name == "bin" else path.parent


def _site_packages_dirs(prefix: Path) -> List[Path]:
    """List the site-packages folders a prefix may hold (Windows or POSIX layout)."""
    if os.name == "nt":
        return [prefix / "Lib" / "site-packages"]
    return sorted((prefix / "lib").glob("python3*/site-packages"))


def installed_slay_version(prefix: str | Path) -> str:
    """Return the SLAy version installed in ``prefix`` ("" when absent).

    Reads the wheel's ``dist-info`` folder name, so it costs one directory
    listing instead of a 5 s ``import torch`` in a subprocess.
    """
    for site in _site_packages_dirs(Path(prefix)):
        if not (site / "slay" / "__init__.py").exists():
            continue
        for info in sorted(site.glob("slay-*.dist-info")):
            # slay-0.1.0b1.dist-info -> 0.1.0b1
            return info.name[len("slay-"):-len(".dist-info")]
        return "unknown"
    return ""


def _dedupe(paths: Sequence[Path]) -> List[Path]:
    """Drop duplicate paths while keeping the first occurrence's order."""
    seen: set[str] = set()
    out: List[Path] = []
    for path in paths:
        key = os.path.normcase(os.path.abspath(str(path)))
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


# ---------------------------------------------------------------------------
# Where do environments live on this machine?
# ---------------------------------------------------------------------------


def one_click_install_prefix() -> Optional[Path]:
    """Return the one-click installer prefix when the app runs from it.

    ``install/setup.py`` puts the app env at ``<prefix>/runtime`` and writes
    ``<prefix>/installation.json`` (which records the bundled micromamba).
    """
    runtime = Path(sys.prefix)
    if (runtime.parent / "installation.json").is_file() and runtime.name == "runtime":
        return runtime.parent
    return None


def _conda_base_from_prefix(prefix: Path) -> Optional[Path]:
    """Return the conda base folder that owns ``prefix`` (an env or the base)."""
    if prefix.parent.name.lower() == "envs" and (prefix.parent.parent / "conda-meta").exists():
        return prefix.parent.parent
    if (prefix / "conda-meta").exists() and (prefix / "envs").exists():
        return prefix
    return None


def conda_env_roots(env: Mapping[str, str] | None = None) -> List[Path]:
    """Return every ``envs`` folder worth scanning for a SLAy environment.

    Reuses phy's search (CONDA_EXE, CONDA_PREFIX, ~/.conda/envs, ProgramData)
    and adds the base of the running interpreter, which covers an app launched
    from a desktop shortcut without ``conda activate``.
    """
    env = os.environ if env is None else env
    roots: List[Path] = []
    base = _conda_base_from_prefix(Path(sys.prefix))
    if base is not None:
        roots.append(base / "envs")
    try:
        from .phy_launch import _conda_env_search_roots

        roots.extend(_conda_env_search_roots(env))
    except Exception:  # noqa: BLE001 - discovery must never crash the caller
        roots.append(Path.home() / ".conda" / "envs")
    return _dedupe(roots)


def candidate_env_prefixes(env: Mapping[str, str] | None = None) -> List[Path]:
    """Return candidate SLAy env prefixes, most specific first."""
    candidates: List[Path] = []
    one_click = one_click_install_prefix()
    if one_click is not None:
        candidates.append(one_click / SLAY_ENV_NAME)
    for root in conda_env_roots(env):
        for name in SLAY_ENV_ALIASES:
            candidates.append(root / name)
    return _dedupe(candidates)


def find_slay_python(explicit: str | None = None, env: Mapping[str, str] | None = None) -> Optional[str]:
    """Return an interpreter that has SLAy installed, or None.

    Order: an explicit path (the GUI setting), then ``NPG_SLAY_PYTHON``, then the
    known environment names. An explicit path is trusted as given; discovered
    envs must actually contain the ``slay`` package so a half-built env (for
    example an interrupted setup) is never selected.
    """
    env = os.environ if env is None else env
    for raw in (explicit, env.get(SLAY_PYTHON_ENV_VAR, "")):
        if raw and Path(raw).is_file():
            return str(Path(raw))
    for prefix in candidate_env_prefixes(env):
        python = _python_in_prefix(prefix)
        if python.is_file() and installed_slay_version(prefix):
            return str(python)
    return None


def describe_slay_environment(explicit: str | None = None) -> Dict[str, object]:
    """Return a cheap status summary for the GUI, the CLI and the doctor."""
    python = find_slay_python(explicit)
    if python is None:
        return {
            "found": False,
            "python": "",
            "slay_version": "",
            "message": "SLAy environment not found.",
        }
    version = installed_slay_version(_prefix_of_python(python))
    return {
        "found": True,
        "python": python,
        "slay_version": version,
        "message": f"SLAy {version or '(version unknown)'} at {python}",
    }


# ---------------------------------------------------------------------------
# Creating the environment
# ---------------------------------------------------------------------------


@dataclass
class EnvManager:
    """The tool that will create the environment and where it will put it."""

    kind: str  # "conda" or "micromamba"
    exe: Path
    target_prefix: Path
    extra_env: Dict[str, str] = field(default_factory=dict)


def _conda_executable_candidates(env: Mapping[str, str]) -> List[Path]:
    """Every plausible conda executable, without running any of them."""
    names = ("conda.exe", "conda.bat") if os.name == "nt" else ("conda",)
    found: List[Path] = []
    if env.get("CONDA_EXE"):
        found.append(Path(env["CONDA_EXE"]))
    base = _conda_base_from_prefix(Path(sys.prefix))
    if base is not None:
        for sub in ("Scripts", "condabin", "bin"):
            found.extend(base / sub / name for name in names)
    which = shutil.which("conda", path=env.get("PATH"))
    if which:
        found.append(Path(which))
    return [path for path in _dedupe(found) if path.is_file()]


def find_env_manager(env: Mapping[str, str] | None = None) -> Optional[EnvManager]:
    """Pick micromamba for one-click installs, conda otherwise.

    The target prefix sits next to the app environment so it is found again by
    :func:`find_slay_python` without any configuration.
    """
    env = os.environ if env is None else env
    one_click = one_click_install_prefix()
    if one_click is not None:
        try:
            state = json.loads((one_click / "installation.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            state = {}
        mamba = Path(str(state.get("mamba") or ""))
        if not mamba.is_file():
            mamba = one_click / "bin" / ("micromamba.exe" if os.name == "nt" else "micromamba")
        if mamba.is_file():
            return EnvManager(
                kind="micromamba",
                exe=mamba,
                target_prefix=one_click / SLAY_ENV_NAME,
                extra_env={"MAMBA_ROOT_PREFIX": str(one_click / "mamba")},
            )
    for conda in _conda_executable_candidates(env):
        base = None
        for parent in conda.parents:
            if (parent / "conda-meta").exists():
                base = parent
                break
        if base is None:
            continue
        return EnvManager(kind="conda", exe=conda, target_prefix=base / "envs" / SLAY_ENV_NAME)
    return None


def detect_nvidia_gpu() -> str:
    """Return the first NVIDIA GPU name via ``nvidia-smi`` ("" when none)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001
        return ""
    lines = [line.strip() for line in (out.stdout or "").splitlines() if line.strip()]
    return lines[0] if out.returncode == 0 and lines else ""


def default_torch_variant() -> str:
    """cu128 when an NVIDIA GPU answers, CPU otherwise."""
    return "cu128" if detect_nvidia_gpu() else "cpu"


@dataclass
class SetupStep:
    """One command of the environment setup, with a label for the progress UI."""

    label: str
    command: List[str]
    extra_env: Dict[str, str] = field(default_factory=dict)
    skip_reason: str = ""


#: Code run inside the new env to prove it works and report what it got.
PROBE_CODE = (
    "import json, sys, importlib.metadata as m\n"
    "import torch, spikeinterface, slay\n"
    "cuda = bool(torch.cuda.is_available())\n"
    "print('SLAY_PROBE ' + json.dumps({\n"
    "  'python': sys.version.split()[0],\n"
    "  'slay': m.version('slay'),\n"
    "  'spikeinterface': spikeinterface.__version__,\n"
    "  'torch': torch.__version__,\n"
    "  'cuda_available': cuda,\n"
    "  'device': torch.cuda.get_device_name(0) if cuda else 'cpu',\n"
    "}))\n"
)


def build_setup_steps(manager: EnvManager, torch_variant: str) -> List[SetupStep]:
    """Return the ordered commands that create a working SLAy environment.

    conda-forge is passed explicitly (with ``--override-channels``) so the
    create step never stops on the Anaconda ``defaults`` terms-of-service prompt
    in a non-interactive subprocess.
    """
    if torch_variant not in TORCH_INDEXES:
        raise ValueError(f"Unknown torch variant {torch_variant!r}; choose from {sorted(TORCH_INDEXES)}")
    prefix = manager.target_prefix
    python = str(_python_in_prefix(prefix))
    create = [
        str(manager.exe),
        "create",
        "-y",
        "-p",
        str(prefix),
        "--override-channels",
        "-c",
        "conda-forge",
        f"python={SLAY_PYTHON_VERSION}",
        "pip",
    ]
    if manager.kind == "conda":
        # Keep conda quiet and non-interactive inside a pipe.
        create.insert(2, "--quiet")
    pip = [python, "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
    steps = [
        SetupStep(
            "Create Python 3.11 environment",
            create,
            extra_env=dict(manager.extra_env),
            skip_reason="environment already exists" if _python_in_prefix(prefix).is_file() else "",
        ),
        SetupStep(
            f"Install PyTorch ({torch_variant})",
            [*pip, TORCH_REQUIREMENT, "--index-url", TORCH_INDEXES[torch_variant]],
        ),
        SetupStep(f"Install {SLAY_REQUIREMENT}", [*pip, SLAY_REQUIREMENT]),
        SetupStep("Verify the environment", [python, "-c", PROBE_CODE]),
    ]
    return steps


def _child_env(extra: Mapping[str, str], prefix: Path | None = None) -> Dict[str, str]:
    """Environment for setup/bridge subprocesses: isolated from the user site."""
    env = dict(os.environ)
    env.update(extra)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("PYTHONHOME", None)
    if prefix is not None:
        entries = [prefix, prefix / "Library" / "bin", prefix / "Scripts"] if os.name == "nt" else [prefix / "bin"]
        existing = env.get("PATH", "")
        parts = [str(p) for p in entries if p.exists()]
        if parts:
            env["PATH"] = os.pathsep.join([*parts, existing]) if existing else os.pathsep.join(parts)
    return env


def slay_child_environment(python: str | Path) -> Dict[str, str]:
    """Process environment for running code inside the SLAy env."""
    return _child_env({}, _prefix_of_python(python))


def run_slay_env_setup(
    torch_variant: str | None = None,
    *,
    log_cb: LogCallback | None = None,
    progress_cb: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
    manager: EnvManager | None = None,
) -> Dict[str, object]:
    """Create (or repair) the SLAy environment and return a result dict.

    Every step streams its output through ``log_cb``. Already-completed steps
    are cheap to repeat (pip skips satisfied requirements), so re-running the
    setup is the repair path. Returns ``{"ok", "python", "probe", "error"}``.
    """
    from .processes import tracked_popen, unregister_process

    def say(line: str) -> None:
        if log_cb is not None:
            try:
                log_cb(line)
            except Exception:  # noqa: BLE001
                pass

    manager = manager or find_env_manager()
    if manager is None:
        return {
            "ok": False,
            "python": "",
            "probe": {},
            "error": (
                "No conda or micromamba executable was found. Install Miniconda, or create the env by hand:\n"
                f"  conda create -n {SLAY_ENV_NAME} -c conda-forge python={SLAY_PYTHON_VERSION} -y\n"
                f"  <env>/python -m pip install \"{TORCH_REQUIREMENT}\" --index-url {TORCH_INDEXES['cu128']}\n"
                f"  <env>/python -m pip install {SLAY_REQUIREMENT}\n"
                f"then set {SLAY_PYTHON_ENV_VAR} to that env's python."
            ),
        }
    variant = torch_variant or default_torch_variant()
    steps = build_setup_steps(manager, variant)
    say(f"SLAy setup with {manager.kind} ({manager.exe}) into {manager.target_prefix} [torch: {variant}]")

    probe: Dict[str, object] = {}
    for index, step in enumerate(steps):
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "python": "", "probe": probe, "error": "Setup cancelled."}
        if progress_cb is not None:
            progress_cb(int(100 * index / len(steps)))
        if step.skip_reason:
            say(f"[{index + 1}/{len(steps)}] {step.label}: skipped ({step.skip_reason})")
            continue
        say(f"[{index + 1}/{len(steps)}] {step.label}")
        proc = tracked_popen(
            step.command,
            env=_child_env(step.extra_env, manager.target_prefix),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                if line.startswith("SLAY_PROBE "):
                    try:
                        probe = json.loads(line[len("SLAY_PROBE "):])
                    except ValueError:
                        probe = {}
                say(line)
                if cancel_event is not None and cancel_event.is_set():
                    proc.kill()
                    break
            rc = proc.wait()
        finally:
            unregister_process(proc)
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "python": "", "probe": probe, "error": "Setup cancelled."}
        if rc != 0:
            return {
                "ok": False,
                "python": "",
                "probe": probe,
                "error": f"'{step.label}' failed with exit code {rc}. See the log above.",
            }
    if progress_cb is not None:
        progress_cb(100)
    python = str(_python_in_prefix(manager.target_prefix))
    if probe and variant != "cpu" and not probe.get("cuda_available"):
        say(
            "Warning: PyTorch cannot see a CUDA GPU in the SLAy env. SLAy still works "
            "(L2 similarity is fast; the autoencoder will train on CPU, slowly)."
        )
    say(f"SLAy environment ready: {python}")
    return {"ok": True, "python": python, "probe": probe, "error": None}


def probe_slay_python(python: str, timeout_s: float = 240.0) -> Dict[str, object]:
    """Import SLAy inside ``python`` and report versions and GPU visibility.

    Slow (it imports torch), so the GUI calls it on demand, not on startup.
    """
    try:
        out = subprocess.run(
            [python, "-c", PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=slay_child_environment(python),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    for line in (out.stdout or "").splitlines():
        if line.startswith("SLAY_PROBE "):
            try:
                data = json.loads(line[len("SLAY_PROBE "):])
            except ValueError:
                break
            data["ok"] = True
            return data
    tail = "\n".join((out.stderr or out.stdout or "").strip().splitlines()[-8:])
    return {"ok": False, "error": tail or f"exit code {out.returncode}"}
