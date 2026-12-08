"""Run SLAy auto-merge curation on a Kilosort/phy folder from the main app env.

SLAy (Koukuntla et al. 2025, https://github.com/saikoukunt/SLAy) proposes
groups of units that one neuron was split into. It lives in its own Python 3.11
environment (see :mod:`neuropyguin.slay_env`); this module is the main-env half
of the bridge:

1. read the sort (``params.py``, ``channel_map.npy``, ``channel_positions.npy``,
   the SpikeGLX ``.meta`` gain) and decide which units SLAy should see
   (noise and multi-units are excluded by default, as the SLAy authors advise),
2. launch :mod:`neuropyguin.slay_bridge` in the SLAy env, stream its log, and
   enforce a wall-clock timeout,
3. turn the bridge's matrices into tidy CSVs, a phy column
   (``cluster_slay_group.tsv``), a manifest and summary figures,
4. optionally *apply* the merges the way phy does (new cluster ids written to
   ``spike_clusters.npy``, nothing else touched) with a backup and an undo.

Nothing here modifies the recording. Suggest-only mode does not modify the sort
either: it only adds files under ``<ks_folder>/slay`` plus the phy column.

Duplicate spikes. SLAy's own recipe merges with ``censor_ms = 5/30`` to drop
spikes that two fragments detected twice. Removing spikes would mean rewriting
every per-spike array (``pc_features.npy`` can be many GB), so instead those
duplicates are *relabelled* into a small per-group duplicate cluster marked
``noise``. The merged unit is then free of the artificial refractory violations,
every per-spike file stays aligned, and undo stays trivial.
"""

from __future__ import annotations

import ast
import hashlib
import re
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .slay_env import (
    SLAY_REQUIREMENT,
    find_slay_python,
    installed_slay_version,
    slay_child_environment,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: Folder (inside the Kilosort folder) that holds every SLAy output.
SLAY_DIRNAME = "slay"

#: phy shows any ``cluster_<name>.tsv`` as a column of the cluster view.
SLAY_PHY_COLUMN_FILE = "cluster_slay_group.tsv"
SLAY_PHY_COLUMN = "slay_group"

LogCallback = Callable[[str], None]

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

#: Every user-facing knob with its default. SLAy's own defaults are kept unless
#: noted; the GUI, the CLI and the pipeline all go through
#: :func:`normalize_slay_settings`.
_DEFAULTS: Dict[str, object] = {
    # Waveform similarity: "autoencoder" (SLAy's default, GPU recommended) or
    # "l2" (template L2, fast, more false positives/negatives on some data).
    "similarity_type": "autoencoder",
    # "auto" = SLAy picks k1/k2/threshold from artificial splits of this very
    # recording; "manual" = use the three values below.
    "parameter_mode": "auto",
    "k1": 0.25,
    "k2": 1.0,
    "merge_threshold": 0.5,
    "splitting_probability": 0.4,
    # Candidate gating.
    "max_distance_um": 100.0,
    "similarity_threshold": 0.4,
    "maximum_contamination": 0.15,
    # Cross-correlograms (SLAy recommends 0.5 <= bin <= 2 ms).
    "ccg_window_ms": 100.0,
    "ccg_bin_ms": 1.0,
    # SortingAnalyzer construction.
    "num_channels": 8,
    "max_spikes_per_unit": 500,
    "ms_before": 1.0,
    "ms_after": 2.0,
    "min_spikes": 10,
    # Which units SLAy sees.
    "unit_filter": "exclude_noise_mua",
    "label_source": "auto",
    # Filtering of the in-memory analysis copy (the binary is never modified).
    "preprocess": "auto",
    "bandpass_min_hz": 300.0,
    "bandpass_max_hz": 6000.0,
    # Execution.
    "device": "auto",
    "n_jobs": 0,
    "seed": 0,
    "retrain_autoencoder": False,
    "model_path": "",
    "keep_analyzer": False,
    "timeout_min": 240.0,
    # What to do with the result: "suggest" (review in phy) or "apply".
    "action": "suggest",
    # Duplicate-spike window used when applying (SLAy README: 5/30 ms).
    "censor_ms": 5.0 / 30.0,
}

#: Allowed values for the choice settings, first entry = default.
SLAY_CHOICES: Dict[str, Tuple[str, ...]] = {
    "similarity_type": ("autoencoder", "l2"),
    "parameter_mode": ("auto", "manual"),
    "unit_filter": ("exclude_noise_mua", "good_only", "exclude_noise", "all"),
    "label_source": ("auto", "bombcell", "phy", "kilosort"),
    "preprocess": ("auto", "none", "bandpass", "bandpass_cmr"),
    "device": ("auto", "cuda", "cpu"),
    "action": ("suggest", "apply"),
}

#: Readable labels for the choice values (GUI combos, reports).
SLAY_CHOICE_LABELS: Dict[str, str] = {
    "autoencoder": "Autoencoder (SLAy default)",
    "l2": "Template L2 (fast)",
    "auto": "Automatic",
    "manual": "Manual k1 / k2 / threshold",
    "exclude_noise_mua": "Drop noise + MUA (SLAy advice)",
    "good_only": "Good units only",
    "exclude_noise": "Drop noise only",
    "all": "All clusters",
    "bombcell": "py_bombcell labels",
    "phy": "phy cluster_group.tsv",
    "kilosort": "Kilosort KSLabel",
    "none": "None (already filtered)",
    "bandpass": "Bandpass",
    "bandpass_cmr": "Bandpass + median reference",
    "cuda": "CUDA GPU",
    "cpu": "CPU",
    "suggest": "Suggest merges (review in phy)",
    "apply": "Apply merges (phy-style, undoable)",
}

#: Numeric bounds, so a typo in a JSON config cannot produce nonsense.
_BOUNDS: Dict[str, Tuple[float, float]] = {
    "k1": (0.0, 10.0),
    "k2": (0.0, 10.0),
    "merge_threshold": (0.0, 1.0),
    "splitting_probability": (0.05, 0.9),
    "max_distance_um": (1.0, 5000.0),
    "similarity_threshold": (0.0, 1.0),
    "maximum_contamination": (0.0, 1.0),
    "ccg_window_ms": (10.0, 1000.0),
    "ccg_bin_ms": (0.1, 10.0),
    "num_channels": (2, 64),
    "max_spikes_per_unit": (50, 20000),
    "ms_before": (0.3, 5.0),
    "ms_after": (1.0, 10.0),
    "min_spikes": (2, 100000),
    "bandpass_min_hz": (1.0, 5000.0),
    "bandpass_max_hz": (100.0, 15000.0),
    "n_jobs": (0, 256),
    "seed": (0, 2**31 - 1),
    "timeout_min": (1.0, 7 * 24 * 60.0),
    "censor_ms": (0.0, 2.0),
}

_INT_KEYS = {"num_channels", "max_spikes_per_unit", "min_spikes", "n_jobs", "seed"}
_BOOL_KEYS = {"retrain_autoencoder", "keep_analyzer"}


def slay_default_settings() -> Dict[str, object]:
    """Return a fresh copy of the default SLAy settings."""
    return dict(_DEFAULTS)


def slay_setting_keys() -> List[str]:
    """Return every recognised setting name (CLI ``--set`` validation)."""
    return list(_DEFAULTS)


def _coerce_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def normalize_slay_settings(settings: Optional[Mapping[str, object]] = None) -> Dict[str, object]:
    """Merge ``settings`` over the defaults, coerce types and clamp ranges.

    Unknown keys are dropped; invalid choices fall back to the default so a
    stale QSettings blob can never crash a pipeline run.
    """
    out = slay_default_settings()
    for key, value in dict(settings or {}).items():
        if key not in out or value is None:
            continue
        if key in SLAY_CHOICES:
            text = str(value).strip().lower()
            out[key] = text if text in SLAY_CHOICES[key] else SLAY_CHOICES[key][0]
        elif key in _BOOL_KEYS:
            out[key] = _coerce_bool(value)
        elif key == "model_path":
            out[key] = str(value).strip()
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number):
                continue
            lo, hi = _BOUNDS.get(key, (-math.inf, math.inf))
            number = min(max(number, lo), hi)
            out[key] = int(round(number)) if key in _INT_KEYS else number
    if float(out["bandpass_max_hz"]) <= float(out["bandpass_min_hz"]):
        out["bandpass_max_hz"] = float(out["bandpass_min_hz"]) * 2.0
    return out


def slay_settings_from_json(raw: str | None) -> Dict[str, object]:
    """Parse a stored JSON blob (QSettings) into normalised settings."""
    try:
        parsed = json.loads(raw) if raw else {}
    except ValueError:
        parsed = {}
    return normalize_slay_settings(parsed if isinstance(parsed, dict) else {})


def describe_slay_settings(settings: Mapping[str, object]) -> str:
    """One-line human summary of the settings (step tooltips, logs)."""
    s = normalize_slay_settings(settings)
    params = (
        "auto params"
        if s["parameter_mode"] == "auto"
        else f"k1={s['k1']:g}, k2={s['k2']:g}, thr={s['merge_threshold']:g}"
    )
    return (
        f"{SLAY_CHOICE_LABELS[str(s['similarity_type'])]}, {params}, "
        f"{SLAY_CHOICE_LABELS[str(s['unit_filter'])]}, "
        f"{'apply' if s['action'] == 'apply' else 'suggest only'}"
    )


# ---------------------------------------------------------------------------
# Paths and small readers
# ---------------------------------------------------------------------------


def slay_output_dir(ks_folder: str | Path) -> Path:
    """Folder holding every SLAy output for one Kilosort folder."""
    return Path(ks_folder) / SLAY_DIRNAME


def _say(log_cb: LogCallback | None, line: str) -> None:
    if log_cb is not None:
        try:
            log_cb(line)
        except Exception:  # noqa: BLE001 - a broken log sink must not abort a run
            pass


def read_phy_params(ks_folder: str | Path) -> Dict[str, object]:
    """Parse ``params.py`` literals (``dat_path``, ``n_channels_dat`` ...).

    Uses the AST so ``r'C:\\...'`` strings and lists of paths both work, and
    never executes the file.
    """
    path = Path(ks_folder) / "params.py"
    if not path.is_file():
        raise FileNotFoundError(f"No params.py in {ks_folder}")
    text = path.read_text(encoding="utf-8", errors="ignore")
    out: Dict[str, object] = {}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    out[node.targets[0].id] = ast.literal_eval(node.value)
                except Exception:  # noqa: BLE001
                    continue
        return out
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, raw = line.split("=", 1)
        try:
            out[key.strip()] = ast.literal_eval(raw.strip())
        except Exception:  # noqa: BLE001
            out[key.strip()] = raw.strip().strip("'\"")
    return out


def _resolve_dat_path(ks_folder: Path, raw: object) -> Path:
    """Find the binary the sort was made from (params.py first, then siblings)."""
    values = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    names: List[str] = []
    for value in values:
        if value is None or not str(value).strip():
            continue
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = ks_folder / path
        if path.is_file():
            return path.resolve()
        names.append(path.name)
    for name in names:
        for root in (ks_folder.parent, ks_folder.parent.parent):
            candidate = root / name
            if candidate.is_file():
                return candidate.resolve()
    siblings = sorted(ks_folder.parent.glob("*.ap.bin"))
    if len(siblings) == 1:
        return siblings[0].resolve()
    raise FileNotFoundError(
        f"Could not find the recording binary for {ks_folder} "
        f"(params.py dat_path = {raw!r}). Fix dat_path in params.py."
    )


def _read_meta(meta_path: Path) -> Dict[str, str]:
    """Read a SpikeGLX ``key=value`` meta file ({} when absent)."""
    out: Dict[str, str] = {}
    if not meta_path.is_file():
        return out
    for line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip().lstrip("~")] = value.strip()
    return out


def _meta_for_bin(bin_path: Path) -> Path:
    """``x.ap.bin`` -> ``x.ap.meta`` (falls back to ``x.meta``)."""
    name = bin_path.name
    if name.endswith(".bin"):
        candidate = bin_path.with_name(name[: -len(".bin")] + ".meta")
        if candidate.is_file():
            return candidate
    return bin_path.with_suffix(".meta")


_NP2_PROBE_TYPES = {"21", "24", "2003", "2004", "2013", "2014", "2020", "2021"}


def spikeglx_uv_per_bit(meta: Mapping[str, str]) -> Optional[float]:
    """Return the AP-band microvolts per bit from a SpikeGLX meta (None if unknown).

    ``uV/bit = 1e6 * (Vmax - Vmin) / (2 * Imax) / gain`` (the ecephys formula):
    2.34375 for NP1.0 at gain 500 and about 0.95 for NP2.0 at gain 80.
    The gain comes from ``imChan0apGain`` (also written by this app's Open Ephys
    importer), the NP1 ``imroTbl`` entry, or the fixed NP2 gain of 80.
    """
    try:
        vmax = float(meta["imAiRangeMax"])
        vmin = float(meta.get("imAiRangeMin", -vmax))
        max_int = float(meta.get("imMaxInt", 512))
    except (KeyError, TypeError, ValueError):
        return None
    gain: Optional[float] = None
    try:
        if "imChan0apGain" in meta:
            gain = float(meta["imChan0apGain"])
    except ValueError:
        gain = None
    if gain is None:
        probe_type = str(meta.get("imDatPrb_type", "0")).strip()
        if probe_type in _NP2_PROBE_TYPES:
            gain = 80.0
        else:
            table = str(meta.get("imroTbl", ""))
            entries = [chunk.strip("()") for chunk in table.split(")(")]
            for entry in entries[1:2]:  # first channel entry
                fields = entry.replace(")", "").split()
                if len(fields) >= 6:  # NP1: chan bank ref apgain lfgain apfilt
                    try:
                        gain = float(fields[3])
                    except ValueError:
                        gain = None
    if not gain or gain <= 0 or max_int <= 0:
        return None
    return 1e6 * (vmax - vmin) / (2.0 * max_int) / gain


def _catgt_filtered(meta: Mapping[str, str]) -> bool:
    """True when a CatGT command line recorded in the meta used ``-apfilter``."""
    for key, value in meta.items():
        if "catgt" in key.lower() and "apfilter" in str(value).lower():
            return True
    return False


def decide_preprocess(
    requested: str,
    *,
    meta: Mapping[str, str],
    params: Mapping[str, object],
    hint: Optional[str] = None,
) -> Tuple[str, str]:
    """Choose how the in-memory analysis copy is filtered, with the reason.

    Explicit user choices win. In ``auto``: a pipeline hint (it knows whether
    CatGT ran with ``-apfilter``), then a CatGT command line in the meta, then
    ``hp_filtered`` in params.py. Without any evidence the data are treated as
    raw: bandpass plus a global median reference, which is near-idempotent if
    the data were in fact already filtered and referenced.
    """
    if requested != "auto":
        return requested, "set by the user"
    if hint in {"none", "bandpass", "bandpass_cmr"}:
        return str(hint), "decided by the pipeline (CatGT settings of this run)"
    if _catgt_filtered(meta):
        return "none", "the .meta records a CatGT run with -apfilter"
    if bool(params.get("hp_filtered", False)):
        return "none", "params.py says hp_filtered = True"
    return "bandpass_cmr", "no evidence the binary was filtered, so it is treated as raw"


# ---------------------------------------------------------------------------
# Unit labels and selection
# ---------------------------------------------------------------------------


def _read_label_tsv(path: Path, column_candidates: Sequence[str]) -> Dict[int, str]:
    """Read a phy-style ``cluster_*.tsv`` label file into {cluster_id: label}."""
    if not path.is_file():
        return {}
    try:
        df = pd.read_csv(path, sep="\t")
    except Exception:  # noqa: BLE001
        return {}
    if "cluster_id" not in df.columns:
        return {}
    column = next((c for c in column_candidates if c in df.columns), None)
    if column is None:
        others = [c for c in df.columns if c != "cluster_id"]
        if not others:
            return {}
        column = others[0]
    out: Dict[int, str] = {}
    for cid, label in zip(df["cluster_id"], df[column]):
        try:
            out[int(cid)] = str(label).strip().lower()
        except (TypeError, ValueError):
            continue
    return out


def _normalize_label(label: str) -> str:
    """Map bombcell/phy/KS label spellings onto good / mua / noise / non_soma."""
    try:
        from .pybombcell_integration import normalize_pybombcell_label

        return normalize_pybombcell_label(label)
    except Exception:  # noqa: BLE001
        return str(label).strip().lower()


def load_unit_labels(ks_folder: str | Path, source: str = "auto") -> Tuple[Dict[int, str], str]:
    """Return ``({cluster_id: label}, source_used)``.

    ``auto`` compares py_bombcell (``bombcell_labels.csv``) with phy's
    ``cluster_group.tsv`` and uses the more recently written one, so labels a
    user saved in phy after bombcell ran are respected. KSLabel is the last
    resort. ``source_used`` is ``"none"`` when no labels exist.
    """
    ks = Path(ks_folder)
    bombcell_file = ks / "bombcell_labels.csv"
    phy_file = ks / "cluster_group.tsv"
    ks_file = ks / "cluster_KSLabel.tsv"

    def bombcell() -> Dict[int, str]:
        try:
            from .pybombcell_integration import load_pybombcell_labels

            frame = load_pybombcell_labels(ks)
            return {int(k): str(v) for k, v in frame["bombcell_label"].items()}
        except Exception:  # noqa: BLE001
            return {}

    readers = {
        "bombcell": bombcell,
        "phy": lambda: _read_label_tsv(phy_file, ("group", "KSLabel")),
        "kilosort": lambda: _read_label_tsv(ks_file, ("KSLabel", "group")),
    }
    if source == "auto":
        order = ["bombcell", "phy"]
        if bombcell_file.is_file() and phy_file.is_file() and phy_file.stat().st_mtime > bombcell_file.stat().st_mtime:
            order = ["phy", "bombcell"]
        order.append("kilosort")
    else:
        order = [source]
    for name in order:
        labels = readers.get(name, lambda: {})()
        if labels:
            return {cid: _normalize_label(label) for cid, label in labels.items()}, name
    return {}, "none"


def _keep_label(label: Optional[str], unit_filter: str) -> bool:
    """Decide whether a unit with ``label`` enters SLAy under ``unit_filter``."""
    if unit_filter == "all":
        return True
    if unit_filter == "good_only":
        return label == "good"
    if unit_filter == "exclude_noise":
        return label != "noise"
    # exclude_noise_mua (default): unlabelled and non-somatic units stay in.
    return label not in {"noise", "mua"}


def select_units(ks_folder: str | Path, settings: Mapping[str, object]) -> Dict[str, object]:
    """Pick the clusters SLAy analyses and explain every exclusion."""
    s = normalize_slay_settings(settings)
    ks = Path(ks_folder)
    clusters = np.load(ks / "spike_clusters.npy", mmap_mode="r").ravel()
    ids, counts = np.unique(np.asarray(clusters), return_counts=True)
    labels, source = load_unit_labels(ks, str(s["label_source"]))
    unit_filter = str(s["unit_filter"])
    if source == "none" and unit_filter != "all":
        unit_filter_used = "all"
    else:
        unit_filter_used = unit_filter
    rows = []
    keep: List[int] = []
    for cid, n in zip(ids.tolist(), counts.tolist()):
        label = labels.get(int(cid))
        reason = ""
        if not _keep_label(label, unit_filter_used):
            reason = f"label {label!r}"
        elif n < int(s["min_spikes"]):
            reason = f"only {n} spikes"
        if not reason:
            keep.append(int(cid))
        rows.append({"unit_id": int(cid), "label": label or "", "n_spikes": int(n), "excluded_because": reason})
    return {
        "unit_ids": keep,
        "label_source": source,
        "unit_filter": unit_filter_used,
        "n_clusters": int(ids.size),
        "table": pd.DataFrame(rows),
    }


# ---------------------------------------------------------------------------
# Building the bridge request
# ---------------------------------------------------------------------------


def resolve_recording_spec(
    ks_folder: str | Path,
    settings: Mapping[str, object],
    *,
    preprocess_hint: Optional[str] = None,
) -> Dict[str, object]:
    """Describe the binary and probe geometry exactly as Kilosort saw them."""
    s = normalize_slay_settings(settings)
    ks = Path(ks_folder)
    params = read_phy_params(ks)
    dat = _resolve_dat_path(ks, params.get("dat_path"))
    n_channels = int(params.get("n_channels_dat", 385))
    dtype = str(params.get("dtype", "int16"))
    offset = int(params.get("offset", 0) or 0)
    fs = float(params.get("sample_rate", 30000.0))
    itemsize = np.dtype(dtype).itemsize
    n_samples = int((dat.stat().st_size - offset) // (n_channels * itemsize))

    channel_map = np.load(ks / "channel_map.npy").astype(np.int64).ravel()
    positions = np.load(ks / "channel_positions.npy").astype(np.float64)
    if positions.ndim != 2 or positions.shape[0] != channel_map.size:
        raise ValueError(
            f"channel_positions.npy {positions.shape} does not match channel_map.npy ({channel_map.size} channels)."
        )
    if channel_map.size and int(channel_map.max()) >= n_channels:
        raise ValueError(f"channel_map.npy refers to channel {int(channel_map.max())} but the binary has {n_channels}.")

    meta_path = _meta_for_bin(dat)
    meta = _read_meta(meta_path)
    uv_per_bit = spikeglx_uv_per_bit(meta)
    mode, reason = decide_preprocess(str(s["preprocess"]), meta=meta, params=params, hint=preprocess_hint)

    return {
        "dat_path": str(dat),
        "meta_path": str(meta_path) if meta_path.is_file() else "",
        "n_channels_dat": n_channels,
        "dtype": dtype,
        "offset": offset,
        "sample_rate": fs,
        "n_samples": n_samples,
        "duration_s": n_samples / fs if fs else 0.0,
        "channel_map": channel_map.tolist(),
        "channel_positions": positions[:, :2].tolist(),
        "gain_to_uV": uv_per_bit,
        "preprocess": mode,
        "preprocess_reason": reason,
        "bandpass_hz": [float(s["bandpass_min_hz"]), float(s["bandpass_max_hz"])],
    }


def _check_spike_times(ks: Path, n_samples: int) -> int:
    """Raise when spike times overrun the binary (sorted from another file)."""
    times = np.load(ks / "spike_times.npy", mmap_mode="r").ravel()
    if times.size == 0:
        raise ValueError("spike_times.npy is empty.")
    last = int(np.max(times))
    if last >= n_samples:
        raise ValueError(
            f"Spike times reach sample {last} but the binary only has {n_samples} samples. "
            "params.py points at a different (shorter) recording than the one that was sorted."
        )
    return int(times.size)


def _default_n_jobs() -> int:
    """Half the logical CPUs, at most 8: waveform extraction is I/O bound."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def build_bridge_request(
    ks_folder: str | Path,
    settings: Mapping[str, object],
    *,
    preprocess_hint: Optional[str] = None,
    selection: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """Assemble the JSON request :mod:`neuropyguin.slay_bridge` consumes."""
    s = normalize_slay_settings(settings)
    ks = Path(ks_folder).resolve()
    out_dir = slay_output_dir(ks)
    selection = selection or select_units(ks, s)
    recording = resolve_recording_spec(ks, s, preprocess_hint=preprocess_hint)
    _check_spike_times(ks, int(recording["n_samples"]))
    model_path = str(s["model_path"]) or str(out_dir / "slay_autoencoder.pt")
    return {
        "ks_folder": str(ks),
        "out_dir": str(out_dir),
        "unit_ids": list(selection["unit_ids"]),
        "recording": recording,
        "settings": s,
        "model_path": model_path,
        "n_jobs": int(s["n_jobs"]) or _default_n_jobs(),
        "analyzer_folder": str(out_dir / "sorting_analyzer") if s["keep_analyzer"] else "",
        "metrics_npz": str(out_dir / "slay_metrics.npz"),
        "cards_npz": str(out_dir / "slay_cards.npz"),
    }


# ---------------------------------------------------------------------------
# Subprocess dispatch
# ---------------------------------------------------------------------------


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

#: Bridge phase markers -> coarse step progress. tqdm percentages restart at 0
#: for every sub-task, so they would make a progress bar jump backwards.
_PHASE_PROGRESS: Tuple[Tuple[str, int], ...] = (
    ("[slay] SLAy ", 3),
    ("extensions: random_spikes", 8),
    ("extensions: waveforms", 12),
    ("extensions: noise_levels", 40),
    ("extensions: correlograms", 45),
    ("[slay] metrics:", 50),
    ("automatic parameter selection", 75),
    ("[slay] parameters (", 88),
    ("drawing data for", 92),
    ("merge group(s) found", 96),
)


def slay_progress_from_line(line: str) -> Optional[int]:
    """Map a SLAy log line to a step percentage (None when it is not a marker)."""
    for marker, percent in _PHASE_PROGRESS:
        if marker in line:
            return percent
    return None


class _LogThrottle:
    """Forward log lines, but only every ~2 s for tqdm-style progress bars."""

    def __init__(self, log_cb: LogCallback | None, interval_s: float = 2.0) -> None:
        self.log_cb = log_cb
        self.interval_s = interval_s
        self._last: Dict[str, float] = {}

    def __call__(self, line: str) -> None:
        if "%|" in line or ("it/s]" in line) or ("s/it]" in line):
            key = line.split(":", 1)[0][:40]
            now = time.monotonic()
            done = "100%|" in line
            if not done and now - self._last.get(key, 0.0) < self.interval_s:
                return
            self._last[key] = now
        _say(self.log_cb, line)


def _run_bridge(
    python: str,
    request_path: Path,
    result_path: Path,
    *,
    timeout_s: float,
    log_cb: LogCallback | None,
    cancel_cb: Callable[[], bool] | None,
) -> Tuple[int, List[str], str]:
    """Run the bridge; return (exit code, last log lines, stop reason)."""
    from .processes import tracked_popen, unregister_process

    cmd = [python, "-u", "-W", "ignore", "-m", "neuropyguin.slay_bridge", str(request_path), str(result_path)]
    env = slay_child_environment(python)
    env["PYTHONPATH"] = str(_REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env["TQDM_MININTERVAL"] = "2"
    proc = tracked_popen(
        cmd,
        cwd=str(_REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail: deque[str] = deque(maxlen=40)
    stop_reason = ""
    stop = threading.Event()

    def watchdog() -> None:
        # Enforce the timeout and cancellation even while the child is silent.
        nonlocal stop_reason
        deadline = time.monotonic() + timeout_s
        while not stop.wait(1.0):
            if cancel_cb is not None and cancel_cb():
                stop_reason = "cancelled"
            elif time.monotonic() > deadline:
                stop_reason = f"timed out after {timeout_s / 60:.0f} min"
            else:
                continue
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            return

    guard = threading.Thread(target=watchdog, daemon=True)
    guard.start()
    throttle = _LogThrottle(log_cb)
    try:
        assert proc.stdout is not None
        # Text mode with universal newlines turns tqdm's "\r" into line breaks.
        for raw in proc.stdout:
            # tqdm's nested bars emit cursor-control escapes ("[A"); drop them.
            line = _ANSI_ESCAPE.sub("", raw).rstrip()
            if not line.strip():
                continue
            tail.append(line)
            throttle(line if line.startswith("[slay]") else f"[slay] {line}")
        rc = proc.wait()
    finally:
        stop.set()
        unregister_process(proc)
    return rc, list(tail), stop_reason


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def run_slay_on_folder(
    ks_folder: str | Path,
    settings: Optional[Mapping[str, object]] = None,
    *,
    log_cb: LogCallback | None = None,
    preprocess_hint: Optional[str] = None,
    python: Optional[str] = None,
    cancel_cb: Callable[[], bool] | None = None,
    save_figures: bool = True,
) -> Dict[str, object]:
    """Run SLAy on one Kilosort folder and write every output.

    Returns a payload with ``ok``, ``error``, ``n_merge_groups``, ``merges``,
    the output paths and, when ``action == "apply"``, the apply summary.
    Raises ``RuntimeError`` on failure so pipeline steps are marked failed.
    """
    started = time.monotonic()
    s = normalize_slay_settings(settings)
    ks = Path(ks_folder).resolve()
    if not (ks / "spike_clusters.npy").is_file() or not (ks / "spike_times.npy").is_file():
        raise RuntimeError(f"{ks} is not a Kilosort/phy folder (spike_times.npy / spike_clusters.npy missing).")

    interpreter = find_slay_python(python)
    if interpreter is None:
        raise RuntimeError(
            "SLAy environment not found. Set it up from Curation > SLAy merges > Set up environment, "
            "run 'neuropyguin curate slay-setup', or set NPG_SLAY_PYTHON to a Python 3.11 env "
            f"with '{SLAY_REQUIREMENT}' installed."
        )

    out_dir = slay_output_dir(ks)
    out_dir.mkdir(parents=True, exist_ok=True)
    _say(log_cb, f"SLAy on {ks}")
    _say(log_cb, f"Settings: {describe_slay_settings(s)}")

    selection = select_units(ks, s)
    unit_table: pd.DataFrame = selection["table"]  # type: ignore[assignment]
    n_in = len(selection["unit_ids"])
    _say(
        log_cb,
        f"Units: {n_in} of {selection['n_clusters']} clusters enter SLAy "
        f"(labels from {selection['label_source']}, filter {selection['unit_filter']}).",
    )
    if selection["label_source"] == "none" and str(s["unit_filter"]) != "all":
        _say(log_cb, "Warning: no unit labels found, so noise/MUA could not be excluded. Run py_bombcell first.")

    request = build_bridge_request(ks, s, preprocess_hint=preprocess_hint, selection=selection)
    rec = request["recording"]
    _say(
        log_cb,
        f"Recording: {Path(str(rec['dat_path'])).name}, {len(rec['channel_map'])} channels, "
        f"{float(rec['duration_s']) / 60:.1f} min, "
        f"{('%.4f uV/bit' % rec['gain_to_uV']) if rec['gain_to_uV'] else 'unscaled (no gain in .meta)'}.",
    )
    _say(log_cb, f"Analysis-copy filtering: {rec['preprocess']} ({rec['preprocess_reason']}).")

    request_path = out_dir / "slay_request.json"
    result_path = out_dir / "slay_result.json"
    if result_path.exists():
        result_path.unlink()
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")

    if n_in < 2:
        result: Dict[str, object] = {
            "ok": True,
            "error": None,
            "merges": [],
            "unit_ids": request["unit_ids"],
            "merge_parameters": {},
            "note": "fewer than two units, nothing to merge",
        }
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        rc, tail, stop_reason = _run_bridge(
            interpreter,
            request_path,
            result_path,
            timeout_s=float(s["timeout_min"]) * 60.0,
            log_cb=log_cb,
            cancel_cb=cancel_cb,
        )
        if stop_reason:
            raise RuntimeError(f"SLAy {stop_reason}.")
        if not result_path.is_file():
            raise RuntimeError(f"SLAy produced no result (exit code {rc}). Last output:\n" + "\n".join(tail[-15:]))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result.get("ok"):
            detail = str(result.get("error") or f"exit code {rc}")
            raise RuntimeError(f"SLAy failed: {detail}")

    payload = finalize_slay_outputs(ks, request, result, unit_table, selection, log_cb=log_cb, save_figures=save_figures)
    payload["elapsed_s"] = round(time.monotonic() - started, 1)

    if s["action"] == "apply" and payload["merges"]:
        applied = apply_slay_merges(ks, censor_ms=float(s["censor_ms"]), log_cb=log_cb)
        payload["applied"] = applied
    _write_manifest(ks, payload)
    _say(
        log_cb,
        f"SLAy done in {payload['elapsed_s']:.0f} s: {payload['n_merge_groups']} merge group(s) "
        f"covering {payload['n_units_in_groups']} units. Outputs: {out_dir}",
    )
    return payload


def run_slay_on_folders(
    folders: Sequence[str | Path],
    settings: Optional[Mapping[str, object]] = None,
    *,
    log_cb: LogCallback | None = None,
    python: Optional[str] = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> Dict[str, object]:
    """Run SLAy over several folders; failures are recorded, not raised."""
    results: List[Dict[str, object]] = []
    for folder in folders:
        if cancel_cb is not None and cancel_cb():
            break
        try:
            payload = run_slay_on_folder(folder, settings, log_cb=log_cb, python=python, cancel_cb=cancel_cb)
            results.append(payload)
        except Exception as exc:  # noqa: BLE001
            _say(log_cb, f"SLAy failed on {folder}: {exc}")
            results.append({"ok": False, "ks_folder": str(folder), "error": str(exc)})
    failed = sum(1 for r in results if not r.get("ok"))
    return {"results": results, "summary": {"total": len(results), "failed": failed, "ok": len(results) - failed}}


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _pair_table(
    unit_ids: np.ndarray,
    metrics: Mapping[str, np.ndarray],
    peak_xy: np.ndarray,
    similarity_threshold: float,
    merge_threshold: float,
    max_distance: float,
    group_of: Mapping[int, int],
) -> pd.DataFrame:
    """Every candidate pair (similarity above threshold), best first."""
    sim = np.asarray(metrics["similarity"], dtype=float)
    n = len(unit_ids)
    if n < 2:
        return pd.DataFrame(
            columns=[
                "unit_a", "unit_b", "similarity", "ccg_metric", "refractory_penalty",
                "final_metric", "peak_distance_um", "above_threshold", "within_distance", "merge_group",
            ]
        )
    iu, ju = np.triu_indices(n, k=1)
    keep = sim[iu, ju] >= similarity_threshold
    iu, ju = iu[keep], ju[keep]
    dist = np.linalg.norm(peak_xy[iu] - peak_xy[ju], axis=1) if peak_xy.size else np.full(iu.size, np.nan)
    final = np.asarray(metrics["final_metric"], dtype=float)[iu, ju]
    ga = [group_of.get(int(unit_ids[i]), -1) for i in iu]
    gb = [group_of.get(int(unit_ids[j]), -1) for j in ju]
    frame = pd.DataFrame(
        {
            "unit_a": unit_ids[iu].astype(int),
            "unit_b": unit_ids[ju].astype(int),
            "similarity": sim[iu, ju],
            "ccg_metric": np.asarray(metrics["ccg_metric"], dtype=float)[iu, ju],
            "refractory_penalty": np.asarray(metrics["refractory_penalty"], dtype=float)[iu, ju],
            "final_metric": final,
            "peak_distance_um": dist,
            "above_threshold": final > merge_threshold,
            "within_distance": dist < max_distance,
            "merge_group": [a if a == b and a >= 0 else -1 for a, b in zip(ga, gb)],
        }
    )
    return frame.sort_values("final_metric", ascending=False, kind="stable").reset_index(drop=True)


def _group_table(
    merges: Sequence[Sequence[int]],
    pairs: pd.DataFrame,
    spike_counts: Mapping[int, int],
) -> pd.DataFrame:
    """One row per proposed merge group with within-group metric summaries."""
    rows = []
    for gid, members in enumerate(merges, start=1):
        members = sorted(int(u) for u in members)
        within = pairs[(pairs["merge_group"] == gid)]
        rows.append(
            {
                "group_id": gid,
                "n_units": len(members),
                "unit_ids": ";".join(str(u) for u in members),
                "n_spikes": int(sum(spike_counts.get(u, 0) for u in members)),
                "min_final_metric": float(within["final_metric"].min()) if len(within) else np.nan,
                "mean_final_metric": float(within["final_metric"].mean()) if len(within) else np.nan,
                "mean_similarity": float(within["similarity"].mean()) if len(within) else np.nan,
                "mean_ccg_metric": float(within["ccg_metric"].mean()) if len(within) else np.nan,
                "max_refractory_penalty": float(within["refractory_penalty"].max()) if len(within) else np.nan,
                "max_peak_distance_um": float(within["peak_distance_um"].max()) if len(within) else np.nan,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "group_id", "n_units", "unit_ids", "n_spikes", "min_final_metric", "mean_final_metric",
            "mean_similarity", "mean_ccg_metric", "max_refractory_penalty", "max_peak_distance_um",
        ],
    )


def write_phy_group_column(ks_folder: str | Path, groups: Mapping[int, str]) -> Path:
    """Write ``cluster_slay_group.tsv`` so phy shows the proposals as a column."""
    path = Path(ks_folder) / SLAY_PHY_COLUMN_FILE
    frame = pd.DataFrame(
        {"cluster_id": list(groups.keys()), SLAY_PHY_COLUMN: list(groups.values())}
    ).sort_values("cluster_id")
    frame.to_csv(path, sep="\t", index=False)
    return path


def finalize_slay_outputs(
    ks_folder: Path,
    request: Mapping[str, object],
    result: Mapping[str, object],
    unit_table: pd.DataFrame,
    selection: Mapping[str, object],
    *,
    log_cb: LogCallback | None = None,
    save_figures: bool = True,
) -> Dict[str, object]:
    """Turn the bridge result into CSVs, the phy column, figures and a payload."""
    s = normalize_slay_settings(request.get("settings"))  # type: ignore[arg-type]
    out_dir = slay_output_dir(ks_folder)
    merges = [sorted(int(u) for u in group) for group in (result.get("merges") or [])]
    merges.sort(key=lambda g: (-len(g), g[0]))
    group_of = {unit: gid for gid, group in enumerate(merges, start=1) for unit in group}
    params_used = dict(result.get("merge_parameters") or {})

    metrics_npz = Path(str(request.get("metrics_npz", "")))
    if metrics_npz.is_file():
        with np.load(metrics_npz) as data:
            unit_ids = np.asarray(data["unit_ids"]).astype(int)
            metrics = {k: np.asarray(data[k]) for k in ("similarity", "ccg_metric", "refractory_penalty", "final_metric")}
            peak_xy = np.asarray(data["peak_locations"], dtype=float) if "peak_locations" in data else np.zeros((0, 2))
    else:
        unit_ids = np.asarray(result.get("unit_ids") or [], dtype=int)
        metrics = {k: np.zeros((len(unit_ids), len(unit_ids))) for k in ("similarity", "ccg_metric", "refractory_penalty", "final_metric")}
        peak_xy = np.zeros((0, 2))

    spike_counts = {int(r.unit_id): int(r.n_spikes) for r in unit_table.itertuples()}
    pairs = _pair_table(
        unit_ids,
        metrics,
        peak_xy,
        float(s["similarity_threshold"]),
        float(params_used.get("merge_threshold", s["merge_threshold"])),
        float(s["max_distance_um"]),
        group_of,
    )
    groups = _group_table(merges, pairs, spike_counts)

    units = unit_table.copy()
    units["included"] = units["unit_id"].isin(set(int(u) for u in request.get("unit_ids", [])))
    units["merge_group"] = units["unit_id"].map(lambda u: group_of.get(int(u), -1))
    if peak_xy.size and len(unit_ids):
        loc = {int(u): peak_xy[i] for i, u in enumerate(unit_ids)}
        units["peak_x_um"] = units["unit_id"].map(lambda u: float(loc[u][0]) if u in loc else np.nan)
        units["peak_y_um"] = units["unit_id"].map(lambda u: float(loc[u][1]) if u in loc else np.nan)

    paths = {
        "merge_groups_csv": out_dir / "slay_merge_groups.csv",
        "candidate_pairs_csv": out_dir / "slay_candidate_pairs.csv",
        "units_csv": out_dir / "slay_units.csv",
    }
    groups.to_csv(paths["merge_groups_csv"], index=False, float_format="%.5g")
    pairs.to_csv(paths["candidate_pairs_csv"], index=False, float_format="%.5g")
    units.to_csv(paths["units_csv"], index=False, float_format="%.5g")
    phy_column = write_phy_group_column(ks_folder, {u: f"G{g}" for u, g in group_of.items()})

    figures: List[str] = []
    if save_figures:
        try:
            from .slay_figures import save_slay_figures

            figures = save_slay_figures(out_dir, groups=groups, pairs=pairs, units=units, result=result, request=request)
        except Exception as exc:  # noqa: BLE001 - figures are a convenience
            _say(log_cb, f"Warning: SLAy figures could not be drawn: {exc}")

    n_units_in_groups = int(sum(len(g) for g in merges))
    rec = dict(request.get("recording") or {})
    return {
        "ok": True,
        "error": None,
        "ks_folder": str(ks_folder),
        "out_dir": str(out_dir),
        "finished_at": _now(),
        "merges": merges,
        "n_merge_groups": len(merges),
        "n_units_in_groups": n_units_in_groups,
        "n_units_analyzed": int(len(request.get("unit_ids", []))),
        "n_clusters": int(selection.get("n_clusters", 0)),
        "units_after_merge": int(len(request.get("unit_ids", [])) - n_units_in_groups + len(merges)),
        "label_source": selection.get("label_source"),
        "unit_filter": selection.get("unit_filter"),
        "merge_parameters": params_used,
        "parameters_source": result.get("parameters_source", s["parameter_mode"]),
        "settings": s,
        "preprocess": rec.get("preprocess"),
        "preprocess_reason": rec.get("preprocess_reason"),
        "gain_to_uV": rec.get("gain_to_uV"),
        "device": result.get("device"),
        "versions": result.get("versions", {}),
        "timings_s": result.get("timings_s", {}),
        "model_path": result.get("model_path", request.get("model_path")),
        "note": result.get("note", ""),
        "outputs": {
            **{k: str(v) for k, v in paths.items()},
            "phy_column_tsv": str(phy_column),
            "metrics_npz": str(metrics_npz) if metrics_npz.is_file() else "",
            "figures": figures,
        },
    }


def redraw_slay_figures(ks_folder: str | Path) -> List[str]:
    """Redraw the figures of the last run from the saved CSVs and JSONs."""
    from .slay_figures import save_slay_figures

    out_dir = slay_output_dir(ks_folder)
    request = json.loads((out_dir / "slay_request.json").read_text(encoding="utf-8"))
    result = json.loads((out_dir / "slay_result.json").read_text(encoding="utf-8"))
    return save_slay_figures(
        out_dir,
        groups=pd.read_csv(out_dir / "slay_merge_groups.csv"),
        pairs=pd.read_csv(out_dir / "slay_candidate_pairs.csv"),
        units=pd.read_csv(out_dir / "slay_units.csv"),
        result=result,
        request=request,
    )


def _write_manifest(ks_folder: Path, payload: Mapping[str, object]) -> Path:
    """Persist the run description next to the outputs (JSON-safe)."""
    path = slay_output_dir(ks_folder) / "slay_manifest.json"

    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, Path):
            return str(value)
        return value

    path.write_text(json.dumps(clean(dict(payload)), indent=2), encoding="utf-8")
    return path


def load_slay_manifest(ks_folder: str | Path) -> Dict[str, object]:
    """Return the saved manifest ({} when SLAy never ran here)."""
    path = slay_output_dir(ks_folder) / "slay_manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def load_merge_groups(ks_folder: str | Path) -> List[List[int]]:
    """Read the proposed merge groups back from ``slay_merge_groups.csv``."""
    path = slay_output_dir(ks_folder) / "slay_merge_groups.csv"
    if not path.is_file():
        return []
    frame = pd.read_csv(path)
    groups: List[List[int]] = []
    for raw in frame.get("unit_ids", []):
        members = [int(x) for x in str(raw).split(";") if str(x).strip()]
        if len(members) >= 2:
            groups.append(members)
    return groups


def summarize_slay_results(ks_folder: str | Path) -> Dict[str, object]:
    """Compact status for the GUI, the CLI and the completed-runs list."""
    ks = Path(ks_folder)
    manifest = load_slay_manifest(ks)
    state = load_apply_state(ks)
    groups_csv = slay_output_dir(ks) / "slay_merge_groups.csv"
    return {
        "ks_folder": str(ks),
        "has_results": bool(manifest) and groups_csv.is_file(),
        "finished_at": manifest.get("finished_at", ""),
        "n_merge_groups": int(manifest.get("n_merge_groups", 0) or 0),
        "n_units_in_groups": int(manifest.get("n_units_in_groups", 0) or 0),
        "n_units_analyzed": int(manifest.get("n_units_analyzed", 0) or 0),
        "merge_parameters": manifest.get("merge_parameters", {}),
        "similarity_type": (manifest.get("settings") or {}).get("similarity_type", ""),
        "applied": bool(state),
        "applied_at": state.get("applied_at", ""),
        "out_dir": str(slay_output_dir(ks)),
        "figures": (manifest.get("outputs") or {}).get("figures", []),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Applying and undoing merges (phy-style, relabel only)
# ---------------------------------------------------------------------------

_APPLY_STATE = "slay_apply_state.json"
_APPLIED_CSV = "slay_applied_merges.csv"
_BACKUP_DIR = "backup_before_apply"
#: Files rewritten by apply; each is backed up first when present.
_APPLY_TOUCHED = ("spike_clusters.npy", "cluster_group.tsv", SLAY_PHY_COLUMN_FILE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cluster_values_sha256(path: Path) -> str:
    """Hash the cluster ids stored in ``path``, ignoring their integer dtype.

    The ecephys mean-waveforms step re-saves ``spike_clusters.npy`` as uint32
    for C_Waves (and phy saves int32). Those rewrites keep every id, so they
    must not look like an edit to the Undo guard; a real relabel still does.
    """
    values = np.ascontiguousarray(np.load(path, mmap_mode="r").ravel().astype(np.int64))
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def _clusters_changed_since_apply(clusters_path: Path, state: Mapping[str, object]) -> bool:
    """True when ``spike_clusters.npy`` holds different ids than SLAy wrote.

    Compares cluster ids when the apply record has their hash; older records
    only have the file hash, so those fall back to a byte comparison.
    """
    expected_values = state.get("spike_clusters_values_sha256")
    if expected_values:
        return _cluster_values_sha256(clusters_path) != expected_values
    return _sha256(clusters_path) != state.get("spike_clusters_sha256")


def load_apply_state(ks_folder: str | Path) -> Dict[str, object]:
    """Return the record of applied merges ({} when nothing is applied)."""
    path = slay_output_dir(ks_folder) / _APPLY_STATE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _duplicate_mask(sorted_times: np.ndarray, censor_samples: int) -> np.ndarray:
    """Flag spikes closer than ``censor_samples`` to the previous *kept* spike."""
    dup = np.zeros(sorted_times.size, dtype=bool)
    if censor_samples <= 0 or sorted_times.size < 2:
        return dup
    close = np.flatnonzero(np.diff(sorted_times) < censor_samples) + 1
    if close.size == 0:
        return dup
    last_kept = int(sorted_times[0])
    # Only walk the spikes that could be duplicates; everything else is kept.
    candidates = set(close.tolist())
    for i in range(1, sorted_times.size):
        t = int(sorted_times[i])
        if i in candidates and t - last_kept < censor_samples:
            dup[i] = True
        else:
            last_kept = t
    return dup


def _write_group_labels(ks: Path, updates: Mapping[int, str], removed: Iterable[int]) -> None:
    """Edit ``cluster_group.tsv`` the way phy would after merging."""
    path = ks / "cluster_group.tsv"
    labels = _read_label_tsv(path, ("group",)) if path.is_file() else {}
    for cid in removed:
        labels.pop(int(cid), None)
    labels.update({int(k): v for k, v in updates.items()})
    frame = pd.DataFrame({"cluster_id": list(labels.keys()), "group": list(labels.values())}).sort_values("cluster_id")
    frame.to_csv(path, sep="\t", index=False)


def apply_slay_merges(
    ks_folder: str | Path,
    groups: Optional[Sequence[Sequence[int]]] = None,
    *,
    censor_ms: float = 5.0 / 30.0,
    log_cb: LogCallback | None = None,
) -> Dict[str, object]:
    """Merge each group into a new cluster id, exactly as a phy merge + save.

    * ``spike_clusters.npy``: member spikes get a fresh id (above every template
      and cluster id, so py_bombcell's manual-curation handling recognises it).
    * Spikes closer than ``censor_ms`` to the previous spike of the merged unit
      are relabelled into a per-group duplicate cluster labelled ``noise``.
    * ``cluster_group.tsv``: the merged unit inherits its members' label when
      they agree, otherwise the label of the member with most spikes.
    * Originals go to ``slay/backup_before_apply``; :func:`undo_slay_merges`
      restores them. ``spike_times.npy``, templates, features: untouched.
    """
    ks = Path(ks_folder).resolve()
    out_dir = slay_output_dir(ks)
    if load_apply_state(ks):
        raise RuntimeError("SLAy merges are already applied to this folder. Undo them first.")
    groups = [sorted(set(int(u) for u in g)) for g in (groups if groups is not None else load_merge_groups(ks))]
    groups = [g for g in groups if len(g) >= 2]
    if not groups:
        return {"ok": True, "n_groups": 0, "message": "No merge groups to apply."}
    seen: set[int] = set()
    for g in groups:
        if seen.intersection(g):
            raise ValueError(f"Unit(s) {sorted(seen.intersection(g))} appear in more than one merge group.")
        seen.update(g)

    clusters_path = ks / "spike_clusters.npy"
    clusters = np.load(clusters_path)
    original_dtype = clusters.dtype
    shape = clusters.shape
    clusters = clusters.ravel().astype(np.int64)
    times = np.load(ks / "spike_times.npy", mmap_mode="r").ravel()
    if times.size != clusters.size:
        raise ValueError("spike_times.npy and spike_clusters.npy have different lengths.")
    missing = sorted(seen - set(np.unique(clusters).tolist()))
    if missing:
        raise ValueError(f"Units {missing} no longer exist in spike_clusters.npy (folder changed since SLAy ran).")

    params = read_phy_params(ks)
    fs = float(params.get("sample_rate", 30000.0))
    censor_samples = int(round(float(censor_ms) * fs / 1000.0))

    # New ids must exceed every template id too (phy and py_bombcell rely on it).
    next_id = int(clusters.max()) + 1
    templates_path = ks / "templates.npy"
    if templates_path.is_file():
        next_id = max(next_id, int(np.load(templates_path, mmap_mode="r").shape[0]))
    spike_templates_path = ks / "spike_templates.npy"
    if spike_templates_path.is_file():
        next_id = max(next_id, int(np.max(np.load(spike_templates_path, mmap_mode="r"))) + 1)

    old_labels = _read_label_tsv(ks / "cluster_group.tsv", ("group",))

    # Back up before writing anything.
    backup = out_dir / _BACKUP_DIR
    if backup.exists():
        shutil.rmtree(backup)
    backup.mkdir(parents=True)
    backed_up = []
    for name in _APPLY_TOUCHED:
        src = ks / name
        if src.is_file():
            shutil.copy2(src, backup / name)
            backed_up.append(name)

    new_clusters = clusters.copy()
    label_updates: Dict[int, str] = {}
    column = {}
    rows = []
    for gid, members in enumerate(groups, start=1):
        mask = np.isin(clusters, members)
        idx = np.flatnonzero(mask)
        merged_id = next_id
        next_id += 1
        new_clusters[idx] = merged_id
        order = np.argsort(np.asarray(times[idx]), kind="stable")
        sorted_idx = idx[order]
        dup = _duplicate_mask(np.asarray(times[sorted_idx]).astype(np.int64), censor_samples)
        dup_id = -1
        if dup.any():
            dup_id = next_id
            next_id += 1
            new_clusters[sorted_idx[dup]] = dup_id
            label_updates[dup_id] = "noise"
            column[dup_id] = f"G{gid}-dup"
        member_labels = [old_labels.get(u) for u in members if old_labels.get(u)]
        if member_labels and len(set(member_labels)) == 1:
            label = member_labels[0]
        elif member_labels:
            sizes = {u: int(np.count_nonzero(clusters == u)) for u in members if old_labels.get(u)}
            label = old_labels[max(sizes, key=sizes.get)]
        else:
            label = "unsorted"
        label_updates[merged_id] = label
        column[merged_id] = f"G{gid}"
        rows.append(
            {
                "group_id": gid,
                "new_cluster_id": merged_id,
                "member_ids": ";".join(str(u) for u in members),
                "n_spikes": int(idx.size - int(dup.sum())),
                "n_duplicates": int(dup.sum()),
                "duplicate_cluster_id": dup_id,
                "label": label,
            }
        )

    np.save(clusters_path, new_clusters.astype(np.int64 if next_id > np.iinfo(np.int32).max else original_dtype).reshape(shape))
    _write_group_labels(ks, label_updates, seen)
    write_phy_group_column(ks, column)
    applied = pd.DataFrame(rows)
    applied.to_csv(out_dir / _APPLIED_CSV, index=False)
    state = {
        "applied_at": _now(),
        "groups": [list(map(int, g)) for g in groups],
        "censor_ms": float(censor_ms),
        "censor_samples": censor_samples,
        "backup_dir": str(backup),
        "backed_up": backed_up,
        "spike_clusters_sha256": _sha256(clusters_path),
        "spike_clusters_values_sha256": _cluster_values_sha256(clusters_path),
    }
    (out_dir / _APPLY_STATE).write_text(json.dumps(state, indent=2), encoding="utf-8")

    stale = [
        name
        for name in ("metrics.csv", "waveform_metrics.csv", "bombcell_labels.csv", "cluster_KSLabel.tsv", "cluster_ContamPct.tsv")
        if (ks / name).is_file()
    ]
    n_dups = int(applied["n_duplicates"].sum())
    _say(
        log_cb,
        f"Applied {len(groups)} SLAy merge(s) phy-style: {len(seen)} units -> {len(groups)} units; "
        f"{n_dups} duplicate spike(s) (< {censor_ms:.3f} ms) moved to noise clusters. Backup: {backup}",
    )
    if stale:
        _say(log_cb, "These per-cluster files still describe the pre-merge ids until recomputed: " + ", ".join(stale))
    return {
        "ok": True,
        "n_groups": len(groups),
        "n_units_merged": len(seen),
        "n_duplicates": n_dups,
        "applied_csv": str(out_dir / _APPLIED_CSV),
        "backup_dir": str(backup),
        "stale_files": stale,
    }


def undo_slay_merges(ks_folder: str | Path, *, force: bool = False, log_cb: LogCallback | None = None) -> Dict[str, object]:
    """Restore the files backed up by :func:`apply_slay_merges`.

    Refuses (unless ``force``) when ``spike_clusters.npy`` changed after the
    apply, because that means phy saved further edits that undo would discard.
    """
    ks = Path(ks_folder).resolve()
    out_dir = slay_output_dir(ks)
    state = load_apply_state(ks)
    if not state:
        raise RuntimeError("No applied SLAy merges to undo in this folder.")
    clusters_path = ks / "spike_clusters.npy"
    if not force and clusters_path.is_file() and _clusters_changed_since_apply(clusters_path, state):
        raise RuntimeError(
            "spike_clusters.npy changed after SLAy applied its merges (for example a phy save). "
            "Undoing would discard those later edits; use force to undo anyway."
        )
    backup = Path(str(state.get("backup_dir") or out_dir / _BACKUP_DIR))
    restored = []
    for name in state.get("backed_up", []):
        src = backup / str(name)
        if src.is_file():
            shutil.copy2(src, ks / str(name))
            restored.append(str(name))
    # A file created by apply that did not exist before is removed again.
    for name in _APPLY_TOUCHED:
        if name not in state.get("backed_up", []) and (ks / name).is_file() and name != "spike_clusters.npy":
            (ks / name).unlink()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    applied_csv = out_dir / _APPLIED_CSV
    if applied_csv.is_file():
        applied_csv.rename(out_dir / f"slay_applied_merges.undone_{stamp}.csv")
    (out_dir / _APPLY_STATE).unlink()
    _say(log_cb, f"Undid SLAy merges in {ks}: restored {', '.join(restored) or 'nothing'}.")
    return {"ok": True, "restored": restored}


def refresh_bombcell_after_relabel(ks_folder: str | Path, log_cb: LogCallback | None = None) -> Optional[Dict]:
    """Recompute py_bombcell when its labels describe pre-merge cluster ids.

    Forced (``force_recompute=True``) because the cached manifest only checks the
    settings signature and would otherwise reuse labels for ids that no longer
    exist.
    """
    ks = Path(ks_folder)
    if not (ks / "bombcell_labels.csv").is_file():
        return None
    from .pybombcell_integration import (
        decode_pybombcell_settings_payload,
        load_pybombcell_manifest,
        run_pybombcell_on_folder,
    )

    # Reuse the thresholds of the previous py_bombcell run on this folder, so a
    # merge or an undo never silently relabels units with different settings.
    manifest = load_pybombcell_manifest(ks)
    stored = manifest.get("settings") if isinstance(manifest, dict) else None
    settings = decode_pybombcell_settings_payload(stored) if isinstance(stored, dict) and stored else None
    source = "the previous run's settings" if settings else "default settings (no previous manifest)"
    _say(log_cb, f"Recomputing py_bombcell with {source} so its labels match the new cluster ids...")
    payload = run_pybombcell_on_folder(str(ks), save_plots=True, force_recompute=True, settings=settings)
    _say(log_cb, f"py_bombcell refreshed: {payload.get('n_units', 'NA')} units.")
    return payload


def slay_version_in_use(python: Optional[str] = None) -> str:
    """Version string of the SLAy that would run (for reports)."""
    interpreter = find_slay_python(python)
    if not interpreter:
        return ""
    prefix = Path(interpreter).parent if Path(interpreter).parent.name != "bin" else Path(interpreter).parent.parent
    return installed_slay_version(prefix)
