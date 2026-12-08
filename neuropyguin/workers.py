"""Background worker runnables for the NeuroPyGuiN processing pipeline.

These QRunnable subclasses run long tasks (generic shell pipelines, AP-binary
concatenation, and the ecephys_spike_sorting / Kilosort pipeline) off the GUI
thread and report progress back to the UI through a shared WorkerSignals object.
All signal emission goes through _safe_emit so a deleted receiver during shutdown
or tab switches does not crash the worker.
"""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PySide6 import QtCore
from .ecephys_runtime import ecephys_subprocess_env, ensure_ecephys_on_sys_path
from .ks_output_resolver import archive_output_dir, find_kilosort_output_dir, has_kilosort_output
from .pipeline_order import DEFAULT_STEP_ORDER, runnable_order
from .preprocessing import (
    absolute_path,
    catgt_command_for_input_layout,
    catgt_input_layout,
    catgt_lfp_command_string,
    strip_catgt_extractor_flags,
    strip_ni_catgt_extractor_flags,
)
from .processes import tracked_popen, unregister_process


def _safe_emit(signal, *args) -> None:
    """Emit a Qt signal, ignoring the RuntimeError raised if it is already gone.

    The receiver or source QObject may have been deleted during shutdown or a
    tab switch, in which case emitting would raise; we swallow only that case.
    """
    try:
        signal.emit(*args)
    except RuntimeError:
        # Receiver/source may already be deleted during shutdown/tab switches.
        pass


@dataclass
class PipelineStep:
    """One step of a generic shell pipeline: a label, an on/off flag, and a command template."""

    name: str
    enabled: bool
    command_template: str


class WorkerSignals(QtCore.QObject):
    """Qt signals shared by all workers to report logs, progress, and results to the GUI."""

    log = QtCore.Signal(str)
    progress = QtCore.Signal(int)
    finished = QtCore.Signal(dict)
    error = QtCore.Signal(str)
    stepStarted = QtCore.Signal(str, str)
    stepProgress = QtCore.Signal(str, int)
    stepFinished = QtCore.Signal(str, bool)


class PipelineWorker(QtCore.QRunnable):
    """Run a sequence of enabled shell steps for one job, streaming their output as log lines."""

    def __init__(self, job: Dict[str, str], steps: List[PipelineStep], placeholders: Dict[str, str]) -> None:
        super().__init__()
        self.job = job
        self.steps = steps
        self.placeholders = placeholders
        self.signals = WorkerSignals()

    @QtCore.Slot()
    def run(self) -> None:
        completed = 0
        enabled_steps = [s for s in self.steps if s.enabled]
        total = max(len(enabled_steps), 1)

        for step in self.steps:
            if not step.enabled:
                continue
            cmd = step.command_template.format(**self.placeholders)
            _safe_emit(self.signals.log, f"[{self.job['name']}] {step.name}: {cmd}")
            try:
                proc = tracked_popen(
                    cmd,
                    cwd=self.job["workdir"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    shell=True,
                    bufsize=1,
                )
            except Exception as exc:
                _safe_emit(self.signals.error, f"{self.job['name']} failed to start {step.name}: {exc}")
                _safe_emit(self.signals.finished, {"job": self.job["name"], "ok": False})
                return

            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.rstrip()
                    if line:
                        _safe_emit(self.signals.log, line)

                rc = proc.wait()
            finally:
                unregister_process(proc)
            if rc != 0:
                _safe_emit(self.signals.error, f"{self.job['name']} {step.name} failed (exit={rc})")
                _safe_emit(self.signals.finished, {"job": self.job["name"], "ok": False})
                return

            completed += 1
            _safe_emit(self.signals.progress, int(completed * 100 / total))

        _safe_emit(self.signals.finished, {"job": self.job["name"], "ok": True})


@dataclass
class ConcatenationConfig:
    """Settings for fusing several SpikeGLX AP binaries into one target file."""

    bin_files: List[str]
    meta_files: List[str]
    target_bin: str
    run_name: str
    svd_clean: bool = True
    n_svd_components: int = 5
    batch_seconds: float = 0.5


class ConcatenationWorker(QtCore.QRunnable):
    """Fuse several SpikeGLX AP binaries into one file for joint spike sorting."""

    STEP_KEY = "concatenate"

    def __init__(self, cfg: ConcatenationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.signals = WorkerSignals()

    @QtCore.Slot()
    def run(self) -> None:
        from .preprocessing import concatenate_ap_session

        name = self.cfg.run_name

        def log_cb(line: str) -> None:
            _safe_emit(self.signals.log, f"[{name}] {line}")

        def progress_cb(percent: int) -> None:
            _safe_emit(self.signals.stepProgress, self.STEP_KEY, percent)
            _safe_emit(self.signals.progress, percent)

        _safe_emit(self.signals.stepStarted, self.STEP_KEY, "Concatenate binaries")
        try:
            log_cb(
                f"Concatenating {len(self.cfg.bin_files)} recording(s) into {self.cfg.target_bin}"
            )
            log_cb(
                f"SVD cleaning={'on' if self.cfg.svd_clean else 'off'} "
                f"components={self.cfg.n_svd_components} batch={self.cfg.batch_seconds:g}s"
            )
            result = concatenate_ap_session(
                self.cfg.bin_files,
                self.cfg.meta_files,
                self.cfg.target_bin,
                svd_clean=self.cfg.svd_clean,
                n_svd_components=self.cfg.n_svd_components,
                batch_seconds=self.cfg.batch_seconds,
                progress_cb=progress_cb,
                log_cb=log_cb,
            )
        except Exception as exc:
            tb = traceback.format_exc()
            _safe_emit(self.signals.stepFinished, self.STEP_KEY, False)
            _safe_emit(self.signals.error, f"{name} concatenation failed: {exc}")
            _safe_emit(self.signals.error, tb)
            _safe_emit(self.signals.finished, {"job": name, "ok": False, "concat": True})
            return

        _safe_emit(self.signals.stepFinished, self.STEP_KEY, True)
        log_cb(f"Wrote concatenated bin: {result['target_bin']}")
        log_cb(f"Combined meta: {result['meta_path']}")
        log_cb(f"Split-info map: {result['splitinfo_path']}")
        if result.get("manifest_path"):
            log_cb(f"Concat manifest: {result['manifest_path']}")
        payload: Dict[str, object] = {"job": name, "ok": True, "concat": True}
        payload.update(result)
        _safe_emit(self.signals.finished, payload)


class FunctionWorker(QtCore.QRunnable):
    """Run an arbitrary callable off the GUI thread and report its result or error."""

    def __init__(self, fn, *args, **kwargs) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            out = self.fn(*self.args, **self.kwargs)
        except Exception as exc:
            _safe_emit(self.signals.error, str(exc))
            _safe_emit(self.signals.finished, {"ok": False})
            return
        _safe_emit(self.signals.finished, {"ok": True, "result": out})


@dataclass
class EcephysPipelineConfig:
    """All knobs for one ecephys_spike_sorting run: stage toggles, CatGT/TPrime/Kilosort params, and tool paths."""

    output_root: str
    json_root: str
    mirror_raw_hierarchy_output: bool
    save_catgt_ap_bin: bool
    run_catgt: bool
    run_catgt_extract_only: bool
    run_tprime: bool
    run_kilosort: bool
    run_kilosort_postproc: bool
    run_noise_templates: bool
    run_mean_waveforms: bool
    run_quality_metrics: bool
    run_pybombcell: bool
    ks_ver: str
    gate_string: str
    trigger_string: str
    probe_string: str
    region_name: str
    ni_extract_string: str
    catgt_cmd_string: str
    catgt_output_streams: str
    catgt_lf_lowpass_hz: float
    catgt_lf_downsample: int
    sync_period: float
    tostream_sync_params: str
    ks_th: str
    qm_isi_thresh: float
    catgt_car_mode: str
    catgt_loccar_min_um: float
    catgt_loccar_max_um: float
    ks4_duplicate_spike_ms: float
    ks4_min_template_size_um: float
    c_waves_snr_um: float
    ks4_advanced_params: Dict[str, object]
    catgt_path: str
    tprime_path: str
    cwaves_path: str
    ks4_repo_path: str
    kilosort_output_tmp: str
    # Where processed runs land under output_root: "mirror" (rawData tree),
    # "run_folder" (<output_root>/<run name>) or "exact" (output_root itself).
    # Defaulted so older callers that only set mirror_raw_hierarchy_output still work.
    output_layout: str = "mirror"
    # Optional SLAy auto-merge curation (runs in its own Python 3.11 env, see
    # neuropyguin.slay_runner). Off by default; settings are the normalised
    # dict from slay_runner.normalize_slay_settings (empty = SLAy defaults).
    run_slay: bool = False
    slay_settings: Dict[str, object] = field(default_factory=dict)
    # Explicit SLAy interpreter ("" = discover the env automatically).
    slay_python: str = ""
    # Run order of the steps (see neuropyguin.pipeline_order). The worker
    # normalizes it, so a stale or hand-edited value can never run an
    # impossible order; the default is the historical fixed order.
    step_order: List[str] = field(default_factory=lambda: list(DEFAULT_STEP_ORDER))
    # py_bombcell parameters shared with Curation (empty = bundled defaults).
    pybombcell_settings: Dict[str, object] = field(default_factory=dict)


class EcephysPipelineWorker(QtCore.QRunnable):
    """Drive the full CatGT -> Kilosort -> postprocessing -> TPrime -> bombcell -> SLAy pipeline for one recording."""

    def __init__(self, job: Dict[str, str], cfg: EcephysPipelineConfig) -> None:
        super().__init__()
        self.job = job
        self.cfg = cfg
        self.signals = WorkerSignals()
        self._active_step_key: str | None = None
        self._step_progress_cache: Dict[str, int] = {}

    def _begin_step(self, step_key: str, label: str) -> None:
        self._active_step_key = step_key
        self._step_progress_cache.pop(step_key, None)
        _safe_emit(self.signals.stepStarted, step_key, label)

    def _finish_step(self, step_key: str, ok: bool) -> None:
        if ok:
            _safe_emit(self.signals.stepProgress, step_key, 100)
        _safe_emit(self.signals.stepFinished, step_key, ok)
        if self._active_step_key == step_key:
            self._active_step_key = None

    def _emit_step_progress_from_line(self, line: str) -> None:
        """Scrape a trailing ``NN%`` token from a log line and forward it as step progress.

        Only emits when the value changed, so repeated identical percentages do not spam the UI.
        """
        step_key = self._active_step_key
        if not step_key:
            return
        matches = re.findall(r"(\d{1,3})%", str(line))
        if not matches:
            return
        try:
            percent = int(matches[-1])
        except Exception:
            return
        percent = max(0, min(100, percent))
        if self._step_progress_cache.get(step_key) == percent:
            return
        self._step_progress_cache[step_key] = percent
        _safe_emit(self.signals.stepProgress, step_key, percent)

    def _run_module(self, module_name: str, input_json: Path, output_json: Path, cwd: str) -> List[str]:
        cmd: Sequence[str] = (
            sys.executable,
            "-W",
            "ignore",
            "-m",
            f"ecephys_spike_sorting.modules.{module_name}",
            "--input_json",
            str(input_json),
            "--output_json",
            str(output_json),
        )
        lines: List[str] = []
        _safe_emit(self.signals.log, f"[{self.job['name']}] Running {module_name}")
        proc = tracked_popen(
            cmd,
            cwd=cwd,
            env=ecephys_subprocess_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    lines.append(line)
                    _safe_emit(self.signals.log, line)
                    self._emit_step_progress_from_line(line)
            rc = proc.wait()
        finally:
            unregister_process(proc)
        if rc != 0:
            raise RuntimeError(f"{module_name} exited with code {rc}")
        return lines

    @staticmethod
    def _apply_ks4_overrides(input_json: Path, overrides: Dict[str, object]) -> None:
        if not overrides or not input_json.exists():
            return
        import json

        with input_json.open("r", encoding="utf-8") as f:
            data = json.load(f)
        helper = data.setdefault("ks4_helper_params", {})
        params = helper.setdefault("ks4_params", {})
        for k, v in overrides.items():
            if v is None:
                continue
            params[str(k)] = v
        with input_json.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @staticmethod
    def _meta_for_bin(bin_path: Path) -> Path:
        candidate = Path(str(bin_path).replace(".ap.bin", ".ap.meta"))
        if candidate.exists():
            return candidate
        return bin_path.with_suffix(".meta")

    @staticmethod
    def _trial_triggers(trigger_string: str) -> List[str]:
        vals: List[str] = []
        base = str(trigger_string).strip()
        if base:
            vals.append(base)
        if "," in base:
            first = base.split(",", 1)[0].strip()
            if first:
                vals.append(first)
        else:
            vals.append(f"{base},{base}" if base else "0,0")
        vals.append("0,0")
        vals.append("0")
        out: List[str] = []
        for v in vals:
            if v and v not in out:
                out.append(v)
        return out

    @staticmethod
    def _trial_run_names(run_name: str, bin_file: Path) -> List[str]:
        vals: List[str] = [run_name]
        stem = bin_file.name
        if stem.lower().endswith(".bin"):
            stem = stem[:-4]
        m = re.match(r"(?P<run>.+)_g\d+_t\d+\.imec\d+\.ap$", stem, re.IGNORECASE)
        if m:
            vals.append(m.group("run"))
        for p in [bin_file.parent, bin_file.parent.parent]:
            name = p.name
            if name:
                vals.append(re.sub(r"_g\d+$", "", name))
        out: List[str] = []
        for v in vals:
            vv = str(v).strip()
            if vv and vv not in out:
                out.append(vv)
        return out

    @staticmethod
    def _parse_bin_parts(bin_file: Path) -> Dict[str, str]:
        stem = bin_file.name
        if stem.lower().endswith(".bin"):
            stem = stem[:-4]
        m = re.match(r"(?P<run>.+)_g(?P<gate>\d+)_t(?P<trig>\d+)\.imec(?P<probe>\d+)\.ap$", stem, re.IGNORECASE)
        if not m:
            return {}
        return {
            "run": m.group("run"),
            "gate": m.group("gate"),
            "trig": m.group("trig"),
            "probe": m.group("probe"),
        }

    @staticmethod
    def _trial_dirs(bin_file: Path) -> List[Path]:
        vals = [bin_file.parent]
        cur = bin_file.parent
        for _ in range(5):
            parent = cur.parent
            if parent == cur:
                break
            vals.append(parent)
            cur = parent
        out: List[Path] = []
        for v in vals:
            if v.exists() and v.is_dir() and v not in out:
                out.append(v)
        return out

    @staticmethod
    def _meta_layout_for_trial(
        npx_directory: str,
        run_name: str,
        gate_string: str,
        trigger_string: str,
        probe_string: str,
    ) -> str:
        """Return ``probe_folders`` or ``flat`` when a CatGT input meta exists.

        SpikeGLX can save probe data either below ``<run>_gN_imecP`` or directly
        in ``<run>_gN``. CatGT's ``-prb_fld`` flag is valid only for the former.
        """
        return catgt_input_layout(
            npx_directory, run_name, gate_string, trigger_string, probe_string
        )

    @classmethod
    def _meta_exists_for_trial(
        cls,
        npx_directory: str,
        run_name: str,
        gate_string: str,
        trigger_string: str,
        probe_string: str,
    ) -> bool:
        return bool(
            cls._meta_layout_for_trial(
                npx_directory, run_name, gate_string, trigger_string, probe_string
            )
        )

    @staticmethod
    def _catgt_command_for_layout(command: str, input_layout: str) -> str:
        """Remove only CatGT's input probe-folder flag for flat recordings."""
        return catgt_command_for_input_layout(command, input_layout)

    def _build_catgt_trials(self, run_name: str, bin_file: Path, gate_string: str, trigger_string: str, probe_string: str) -> List[Dict[str, str]]:
        """Enumerate up to 10 candidate (directory, run, gate, trigger, probe) combos to try with CatGT.

        Combinations whose meta file actually exists on disk are preferred; otherwise a
        best-effort fallback list is returned so CatGT can still be attempted.
        """
        dirs = self._trial_dirs(bin_file)
        parts = self._parse_bin_parts(bin_file)
        # Prefer SpikeGLX-standard root folder first: .../<session_root>
        pref_dirs: List[Path] = []
        for d in [bin_file.parent.parent.parent, bin_file.parent.parent, bin_file.parent]:
            if d.exists() and d.is_dir() and d not in pref_dirs:
                pref_dirs.append(d)
        for d in dirs:
            if d not in pref_dirs:
                pref_dirs.append(d)
        dirs = pref_dirs

        runs = self._trial_run_names(run_name, bin_file)
        if parts.get("run"):
            runs = [parts["run"]] + [r for r in runs if r != parts["run"]]

        triggers = self._trial_triggers(trigger_string)
        if parts.get("trig"):
            t_exact = parts["trig"]
            for t in [f"{t_exact},{t_exact}", t_exact]:
                if t not in triggers:
                    triggers.insert(0, t)

        gates = [str(gate_string).strip(), "0"]
        if parts.get("gate") and parts["gate"] not in gates:
            gates.insert(0, parts["gate"])
        gates = [g for i, g in enumerate(gates) if g and g not in gates[:i]]

        probe_vals = [str(probe_string).strip()]
        if parts.get("probe") and parts["probe"] not in probe_vals:
            probe_vals.insert(0, parts["probe"])
        probe_vals = [p for i, p in enumerate(probe_vals) if p and p not in probe_vals[:i]]

        existing_trials: List[Dict[str, str]] = []
        fallback_trials: List[Dict[str, str]] = []
        for d in dirs:
            for rn in runs:
                for gg in gates:
                    for tr in triggers:
                        for pp in probe_vals:
                            trial = {
                                "npx_directory": str(d),
                                "catgt_run_name": rn,
                                "gate_string": gg,
                                "trigger_string": tr,
                                "probe_string": pp,
                            }
                            layout = self._meta_layout_for_trial(str(d), rn, gg, tr, pp)
                            if layout:
                                trial["input_layout"] = layout
                                existing_trials.append(trial)
                            else:
                                fallback_trials.append(trial)
                            if len(existing_trials) >= 10:
                                return existing_trials[:10]
        if existing_trials:
            return existing_trials[:10]
        return fallback_trials[:10]

    @staticmethod
    def _resolve_gate_selection(selection: str, bin_file: Path, run_name: str, fallback_gate: str) -> str:
        """Resolve the UI's current/all/range gate choice into CatGT's numeric range."""
        value = str(selection or "current").strip().lower()
        if value == "current":
            return str(fallback_gate)
        if value != "all":
            return str(selection).strip()
        target = str(run_name).replace(" ", "_").lower()
        found: List[int] = []
        for parent in list(bin_file.parents)[1:6]:
            try:
                children = list(parent.iterdir())
            except OSError:
                continue
            for child in children:
                if not child.is_dir():
                    continue
                match = re.fullmatch(r"(.+)_g(\d+)", child.name, re.IGNORECASE)
                if match and match.group(1).replace(" ", "_").lower() == target:
                    found.append(int(match.group(2)))
        if not found:
            return str(fallback_gate)
        return f"{min(found)},{max(found)}"

    @staticmethod
    def _find_recent_catgt_ap(job_out: Path, trial_start_time: float, probe_string: str) -> Path | None:
        patterns = [f"*.imec{probe_string}.ap.bin", "*.ap.bin"]
        matches: List[Path] = []
        for pat in patterns:
            for p in job_out.rglob(pat):
                if "catgt_" not in str(p).lower():
                    continue
                try:
                    if p.stat().st_mtime >= trial_start_time - 1.0:
                        matches.append(p)
                except Exception:
                    continue
        if not matches:
            return None
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return matches[0]

    @staticmethod
    def _find_recent_catgt_lf(job_out: Path, trial_start_time: float, probe_string: str) -> Path | None:
        """Find an LF binary written by the current CatGT pass."""
        patterns = [f"*.imec{probe_string}.lf.bin", "*.lf.bin"]
        matches: List[Path] = []
        for pattern in patterns:
            for path in job_out.rglob(pattern):
                if "catgt_" not in str(path).lower():
                    continue
                try:
                    if path.stat().st_mtime >= trial_start_time - 1.0:
                        matches.append(path)
                except OSError:
                    continue
        if not matches:
            return None
        matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return matches[0]

    @staticmethod
    def _find_recent_text_outputs(root: Path, trial_start_time: float) -> List[Path]:
        matches: List[Path] = []
        for p in root.rglob("*.txt"):
            try:
                if p.stat().st_mtime >= trial_start_time - 1.0:
                    matches.append(p)
            except Exception:
                continue
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return matches

    @staticmethod
    def _catgt_run_dir(job_out: Path, run_name: str, gate_string: str, trigger_string: str) -> Path:
        gate = str(gate_string).strip().split(",", 1)[0].strip() or "0"
        base_run_name = str(run_name).strip()
        trigger = str(trigger_string).strip().lower()
        if trigger == "cat" or base_run_name.lower().startswith("catgt_"):
            run_dir_name = f"{base_run_name}_g{gate}"
        else:
            run_dir_name = f"catgt_{base_run_name}_g{gate}"
        return job_out / run_dir_name

    def _run_catgt_extract_only_from_raw(
        self,
        create_input_json_fn,
        run_name: str,
        bin_file: Path,
        input_meta: Path,
        job_out: Path,
        ks_tag: str,
        gate_string: str,
        trigger_string: str,
        probe_string: str,
        json_root: Path,
        catgt_cmd_string: str,
        catgt_stream_string: str,
    ) -> Dict[str, str]:
        trials = self._build_catgt_trials(run_name, bin_file, gate_string, trigger_string, probe_string)
        if not trials:
            raise RuntimeError("No valid CatGT extract-only trial combinations found.")
        catgt_dir = self._normalize_tool_dir(self.cfg.catgt_path, ("CatGT",))
        tprime_dir = self._normalize_tool_dir(self.cfg.tprime_path, ("TPrime",))
        cwaves_dir = self._normalize_tool_dir(self.cfg.cwaves_path, ("C_Waves", "C_Waves_win", "C_Waves-win"))
        last_reason = "unknown failure"
        for idx, trial in enumerate(trials, start=1):
            trial_in = json_root / f"{run_name}_catgt-extract-input-trial{idx}.json"
            trial_out = json_root / f"{run_name}_catgt-extract-output-trial{idx}.json"
            _safe_emit(
                self.signals.log,
                f"[{self.job['name']}] CatGT extract-only trial {idx}/10 "
                f"dir={trial['npx_directory']} run={trial['catgt_run_name']} g={trial['gate_string']} t={trial['trigger_string']}",
            )
            trial_cmd_string = self._catgt_command_for_layout(
                catgt_cmd_string, trial.get("input_layout", "")
            )
            if trial_cmd_string != catgt_cmd_string:
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Detected flat SpikeGLX probe layout; "
                    "omitting CatGT input flag -prb_fld.",
                )
            create_input_json_fn(
                str(trial_in),
                npx_directory=trial["npx_directory"],
                continuous_file=str(bin_file),
                input_meta_path=str(input_meta),
                extracted_data_directory=str(job_out),
                # CatGT-only passes do not use the Kilosort output directory, so keep this
                # on an existing folder to avoid creating a stray placeholder sorter folder.
                kilosort_output_directory=str(job_out),
                catGT_run_name=trial["catgt_run_name"],
                gate_string=trial["gate_string"],
                trigger_string=trial["trigger_string"],
                probe_string=trial["probe_string"],
                catGT_stream_string=catgt_stream_string,
                catGT_cmd_string=trial_cmd_string,
                catGT_car_mode="none",
                catGT_loccar_min_um=self.cfg.catgt_loccar_min_um,
                catGT_loccar_max_um=self.cfg.catgt_loccar_max_um,
                ks_ver=self.cfg.ks_ver,
                ks_output_tag=ks_tag,
                ks4_duplicate_spike_ms=self.cfg.ks4_duplicate_spike_ms,
                ks4_min_template_size_um=self.cfg.ks4_min_template_size_um,
                c_Waves_snr_um=self.cfg.c_waves_snr_um,
                external_catgt_path=str(catgt_dir),
                external_tprime_path=str(tprime_dir),
                external_cwaves_path=str(cwaves_dir),
                external_ks4_repo_path=self.cfg.ks4_repo_path,
                external_kilosort_output_tmp=self.cfg.kilosort_output_tmp,
            )
            trial_start = time.time()
            module_failed = False
            try:
                lines = self._run_module("catGT_helper", trial_in, trial_out, self.job["workdir"])
            except RuntimeError as exc:
                module_failed = True
                lines = [str(exc)]
            catgt_run_dir = self._catgt_run_dir(
                job_out,
                trial["catgt_run_name"],
                trial["gate_string"],
                trial["trigger_string"],
            )
            if not module_failed and catgt_run_dir.is_dir():
                fresh_txt = self._find_recent_text_outputs(catgt_run_dir, trial_start)
                if fresh_txt:
                    preview = ", ".join(p.name for p in fresh_txt[:4])
                    extra = "" if len(fresh_txt) <= 4 else f" (+{len(fresh_txt) - 4} more)"
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Extract-only CatGT outputs: {preview}{extra}",
                    )
                else:
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Extract-only CatGT completed in {catgt_run_dir}",
                    )
                return {
                    "catgt_run_dir": str(catgt_run_dir),
                    "source_run_name": trial["catgt_run_name"],
                    "gate_string": trial["gate_string"],
                    "trigger_string": trial["trigger_string"],
                    "probe_string": trial["probe_string"],
                }
            last_reason = self._catgt_failure_reason(lines, job_out)
            _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT extract-only trial {idx} failed: {last_reason}")
        raise RuntimeError(f"CatGT extract-only failed after {len(trials)} trial(s): {last_reason}")

    @staticmethod
    def _catgt_failure_reason(module_lines: List[str], job_out: Path) -> str:
        merged = "\n".join(module_lines)
        fail_patterns = [
            "meta file not found",
            "error",
            "failed",
            "cannot",
            "no such file",
        ]
        lower = merged.lower()
        for pat in fail_patterns:
            if pat in lower:
                return pat
        logs = sorted(job_out.rglob("*_CatGT.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if logs:
            try:
                txt = logs[0].read_text(encoding="utf-8", errors="ignore").lower()
                for pat in fail_patterns:
                    if pat in txt:
                        return f"{pat} (in {logs[0].name})"
            except Exception:
                pass
        return "no CatGT output AP file produced"

    def _resolve_existing_ks_folder(self, requested: Path, job_out: Path, processing_bin: Path, ks_tag: str, probe_string: str) -> Path | None:
        search_roots = [
            job_out,
            job_out.parent,
            Path(self.cfg.output_root),
            processing_bin.parent,
            processing_bin.parent.parent,
            processing_bin.parent.parent.parent,
        ]
        return find_kilosort_output_dir(
            requested,
            ks_tag=ks_tag,
            probe_string=probe_string,
            extra_roots=search_roots,
            max_depth=4,
        )

    @staticmethod
    def _normalize_tool_dir(raw_path: str, executable_stems: Sequence[str]) -> Path:
        text = str(raw_path).strip().strip('"').strip("'")
        if not text:
            return Path()
        path = Path(text).expanduser()
        if path.is_dir():
            return path
        if path.is_file():
            return path.parent
        for stem in executable_stems:
            candidates = [path / stem, path / f"{stem}.exe", path / f"{stem}.bat", path / f"{stem}.cmd"]
            if any(candidate.exists() for candidate in candidates):
                return path
        return path

    @staticmethod
    def _parse_phy_dat_path(params_path: Path) -> object | None:
        if not params_path.exists():
            return None
        text = params_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r"^dat_path\s*=\s*(.+)$", text, flags=re.MULTILINE)
        if not match:
            return None
        raw = match.group(1).strip()
        try:
            return ast.literal_eval(raw)
        except Exception:
            return raw.strip().strip("'").strip('"')

    @classmethod
    def _resolve_processing_bin_for_ks_folder(cls, ks_folder: Path, fallback_bin: Path) -> Path | None:
        raw_value = cls._parse_phy_dat_path(ks_folder / "params.py")
        raw_candidates: List[str] = []
        if isinstance(raw_value, (list, tuple)):
            raw_candidates.extend(str(value).strip() for value in raw_value if str(value).strip())
        elif raw_value is not None and str(raw_value).strip():
            raw_candidates.append(str(raw_value).strip())

        basenames: List[str] = []
        for candidate in raw_candidates:
            path = Path(candidate).expanduser()
            if not path.is_absolute():
                path = absolute_path(ks_folder / path)
            if path.exists():
                return absolute_path(path)
            if path.name and path.name not in basenames:
                basenames.append(path.name)

        if fallback_bin.name and fallback_bin.name not in basenames:
            basenames.append(fallback_bin.name)

        sibling_bins = sorted(ks_folder.parent.glob("*.ap.bin"))
        for name in basenames:
            direct = ks_folder.parent / name
            if direct.exists():
                return absolute_path(direct)
        if len(sibling_bins) == 1:
            return absolute_path(sibling_bins[0])

        search_roots = [ks_folder.parent, ks_folder.parent.parent, ks_folder.parent.parent.parent]
        for root in search_roots:
            if not root.exists():
                continue
            for name in basenames:
                matches = sorted(root.rglob(name))
                if matches:
                    return absolute_path(matches[0])

        if sibling_bins:
            return absolute_path(sibling_bins[0])
        return None

    def _run_catgt_with_retries(
        self,
        create_input_json_fn,
        run_name: str,
        bin_file: Path,
        input_meta: Path,
        job_out: Path,
        ks_tag: str,
        gate_string: str,
        trigger_string: str,
        probe_string: str,
        json_root: Path,
        catgt_cmd_string: str,
        catgt_stream_string: str,
        output_mode: str = "ap",
    ) -> Tuple[Path, Path]:
        trials = self._build_catgt_trials(run_name, bin_file, gate_string, trigger_string, probe_string)
        if not trials:
            raise RuntimeError("No valid CatGT trial combinations found.")
        catgt_dir = self._normalize_tool_dir(self.cfg.catgt_path, ("CatGT",))
        tprime_dir = self._normalize_tool_dir(self.cfg.tprime_path, ("TPrime",))
        cwaves_dir = self._normalize_tool_dir(self.cfg.cwaves_path, ("C_Waves", "C_Waves_win", "C_Waves-win"))
        last_reason = "unknown failure"
        for idx, trial in enumerate(trials, start=1):
            trial_in = json_root / f"{run_name}_catgt-input-trial{idx}.json"
            trial_out = json_root / f"{run_name}_catgt-output-trial{idx}.json"
            _safe_emit(
                self.signals.log,
                f"[{self.job['name']}] CatGT trial {idx}/10 "
                f"dir={trial['npx_directory']} run={trial['catgt_run_name']} g={trial['gate_string']} t={trial['trigger_string']}"
            )
            trial_cmd_string = self._catgt_command_for_layout(
                catgt_cmd_string, trial.get("input_layout", "")
            )
            if trial_cmd_string != catgt_cmd_string:
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Detected flat SpikeGLX probe layout; "
                    "omitting CatGT input flag -prb_fld.",
                )
            create_input_json_fn(
                str(trial_in),
                npx_directory=trial["npx_directory"],
                continuous_file=str(bin_file),
                input_meta_path=str(input_meta),
                extracted_data_directory=str(job_out),
                # CatGT itself does not need a sorter output directory; reusing the existing
                # extracted-data root avoids creating a misleading bare "ks4" folder.
                kilosort_output_directory=str(job_out),
                catGT_run_name=trial["catgt_run_name"],
                gate_string=trial["gate_string"],
                trigger_string=trial["trigger_string"],
                probe_string=trial["probe_string"],
                catGT_stream_string=catgt_stream_string,
                catGT_cmd_string=trial_cmd_string,
                catGT_car_mode=self.cfg.catgt_car_mode,
                catGT_loccar_min_um=self.cfg.catgt_loccar_min_um,
                catGT_loccar_max_um=self.cfg.catgt_loccar_max_um,
                ks_ver=self.cfg.ks_ver,
                ks_output_tag=ks_tag,
                ks4_duplicate_spike_ms=self.cfg.ks4_duplicate_spike_ms,
                ks4_min_template_size_um=self.cfg.ks4_min_template_size_um,
                c_Waves_snr_um=self.cfg.c_waves_snr_um,
                external_catgt_path=str(catgt_dir),
                external_tprime_path=str(tprime_dir),
                external_cwaves_path=str(cwaves_dir),
                external_ks4_repo_path=self.cfg.ks4_repo_path,
                external_kilosort_output_tmp=self.cfg.kilosort_output_tmp,
            )
            trial_start = time.time()
            try:
                lines = self._run_module("catGT_helper", trial_in, trial_out, self.job["workdir"])
            except RuntimeError as exc:
                lines = [str(exc)]
            mode = str(output_mode).lower()
            catgt_ap = self._find_recent_catgt_ap(job_out, trial_start, probe_string)
            catgt_lf = self._find_recent_catgt_lf(job_out, trial_start, probe_string) if mode in {"lfp", "both"} else None
            if mode in {"lfp", "both"} and (
                catgt_lf is None or not self._meta_for_bin(catgt_lf).exists()
            ):
                last_reason = "CatGT did not produce the requested LF binary"
                _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT trial {idx} failed: {last_reason}")
                continue
            if mode == "lfp" and catgt_lf is not None:
                _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT wrote LFP output: {catgt_lf}")
                return bin_file, input_meta
            if catgt_ap is not None and catgt_ap.exists():
                meta_path = self._meta_for_bin(catgt_ap)
                if not meta_path.exists():
                    last_reason = f"CatGT produced AP file but missing meta: {meta_path}"
                    _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT trial {idx} failed: {last_reason}")
                    continue
                _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT succeeded on trial {idx}: {catgt_ap}")
                return catgt_ap, meta_path
            last_reason = self._catgt_failure_reason(lines, job_out)
            _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT trial {idx} failed: {last_reason}")
        raise RuntimeError(f"CatGT failed after {len(trials)} trial(s): {last_reason}")

    def _run_catgt_extract_only(
        self,
        create_input_json_fn,
        processing_bin: Path,
        processing_meta: Path,
        extracted_data_root: Path,
        ks_tag: str,
        session_run_name: str,
        gate_string: str,
        probe_string: str,
        json_root: Path,
        catgt_cmd_string: str,
        catgt_stream_string: str,
        catgt_context: Dict[str, str],
        expect_lf_output: bool = False,
    ) -> None:
        catgt_dir = self._normalize_tool_dir(self.cfg.catgt_path, ("CatGT",))
        tprime_dir = self._normalize_tool_dir(self.cfg.tprime_path, ("TPrime",))
        cwaves_dir = self._normalize_tool_dir(self.cfg.cwaves_path, ("C_Waves", "C_Waves_win", "C_Waves-win"))
        extract_in = json_root / f"{session_run_name}_catgt-extract-only-input.json"
        extract_out = json_root / f"{session_run_name}_catgt-extract-only-output.json"
        _safe_emit(
            self.signals.log,
            f"[{self.job['name']}] Running CatGT extract-only pass on {catgt_context['catgt_run_dir']}",
        )
        create_input_json_fn(
            str(extract_in),
            npx_directory=catgt_context["catgt_dest"],
            continuous_file=str(processing_bin),
            input_meta_path=str(processing_meta),
            extracted_data_directory=str(extracted_data_root),
            # Extract-only reruns should not materialize a placeholder sorter folder.
            kilosort_output_directory=str(processing_bin.parent),
            catGT_run_name=catgt_context["catgt_run_name"],
            gate_string=gate_string,
            trigger_string="cat",
            probe_string=probe_string,
            catGT_stream_string=catgt_stream_string,
            catGT_cmd_string=catgt_cmd_string,
            catGT_car_mode="none",
            catGT_loccar_min_um=self.cfg.catgt_loccar_min_um,
            catGT_loccar_max_um=self.cfg.catgt_loccar_max_um,
            ks_ver=self.cfg.ks_ver,
            ks_output_tag=ks_tag,
            ks4_duplicate_spike_ms=self.cfg.ks4_duplicate_spike_ms,
            ks4_min_template_size_um=self.cfg.ks4_min_template_size_um,
            c_Waves_snr_um=self.cfg.c_waves_snr_um,
            external_catgt_path=str(catgt_dir),
            external_tprime_path=str(tprime_dir),
            external_cwaves_path=str(cwaves_dir),
            external_ks4_repo_path=self.cfg.ks4_repo_path,
            external_kilosort_output_tmp=self.cfg.kilosort_output_tmp,
        )
        trial_start = time.time()
        self._run_module("catGT_helper", extract_in, extract_out, self.job["workdir"])
        output_root = Path(catgt_context["catgt_run_dir"])
        if expect_lf_output:
            fresh_lf = self._find_recent_catgt_lf(output_root, trial_start, probe_string)
            if fresh_lf is None or not self._meta_for_bin(fresh_lf).exists():
                raise RuntimeError("CatGT did not produce a new LF binary from the existing AP output.")
            _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT wrote LFP output: {fresh_lf}")
        else:
            fresh_txt = self._find_recent_text_outputs(output_root, trial_start)
            if not fresh_txt:
                raise RuntimeError("CatGT extract-only pass finished without producing any new text outputs.")
            preview = ", ".join(p.name for p in fresh_txt[:4])
            extra = "" if len(fresh_txt) <= 4 else f" (+{len(fresh_txt) - 4} more)"
            _safe_emit(self.signals.log, f"[{self.job['name']}] Extract-only CatGT outputs: {preview}{extra}")

    def _run_has_ni_stream(self, bin_file: Path) -> bool:
        """Return True if a SpikeGLX nidq stream exists for this run.

        Looks beside the raw probe data for any ``*.nidq.meta``/``*.nidq.bin``.
        With ``-prb_fld`` layout the AP bin lives in ``<run>_gN/<run>_gN_imecK/``
        and the nidq files sit in the gate folder ``<run>_gN/`` (or, for
        ``-no_run_fld`` layouts, the session ``-dir``). Probe-only and
        concatenated runs have no nidq stream and return False.
        """
        probe_dir = bin_file.parent          # <run>_gN_imecK (or gate folder if flat)
        gate_dir = probe_dir.parent          # <run>_gN
        session_dir = gate_dir.parent        # CatGT -dir
        seen: set = set()
        for candidate in (probe_dir, gate_dir, session_dir):
            try:
                resolved = candidate.resolve()
            except Exception:
                resolved = candidate
            if not candidate or resolved in seen or not candidate.is_dir():
                continue
            seen.add(resolved)
            if any(candidate.glob("*.nidq.meta")) or any(candidate.glob("*.nidq.bin")):
                return True
        return False

    def _verify_ni_extractor_outputs(
        self,
        *,
        catgt_run_dir: Path,
        source_run_name: str,
        gate_string: str,
        catgt_cmd_string: str,
    ) -> None:
        from .preprocessing import expected_ni_catgt_output_patterns, has_ni_catgt_extractors

        if not has_ni_catgt_extractors(catgt_cmd_string):
            return
        expected = expected_ni_catgt_output_patterns(catgt_cmd_string, source_run_name, gate_string)
        if not expected:
            return

        found: List[str] = []
        missing: List[str] = []
        for pattern in expected:
            matches = sorted(catgt_run_dir.glob(pattern))
            if matches:
                found.append(matches[0].name)
            else:
                missing.append(Path(pattern).name)

        if missing:
            raise RuntimeError(
                "CatGT finished but some expected NI extractor files are missing in "
                f"{catgt_run_dir}: {', '.join(missing)}"
            )

        preview = ", ".join(found[:6])
        extra = "" if len(found) <= 6 else f" (+{len(found) - 6} more)"
        _safe_emit(self.signals.log, f"[{self.job['name']}] Verified NI extractor outputs: {preview}{extra}")

    def _apply_extractor_labels(
        self,
        *,
        catgt_run_dir: Path,
        source_run_name: str,
        gate_string: str,
        ni_extract_string: str,
    ) -> None:
        from .preprocessing import extractor_label_rename_map

        rename_map = extractor_label_rename_map(ni_extract_string, source_run_name, gate_string)
        if not rename_map:
            return
        copied: List[str] = []
        for original_pattern, labelled_name in rename_map.items():
            matches = sorted(catgt_run_dir.glob(original_pattern))
            for src in matches:
                dest = src.parent / labelled_name
                if dest.exists():
                    continue
                try:
                    import shutil
                    shutil.copy2(str(src), str(dest))
                    copied.append(f"{src.name} -> {dest.name}")
                except Exception as exc:
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Warning: could not copy labelled extractor {src.name}: {exc}",
                    )
        if copied:
            _safe_emit(
                self.signals.log,
                f"[{self.job['name']}] Labelled extractor copies: {', '.join(copied)}",
            )

    @QtCore.Slot()
    def _finalize_openephys_catgt_outputs(self, staged_bin: Path, processing_bin: Path) -> None:
        """Tidy CatGT outputs of an Open Ephys run and keep its sidecars nearby.

        With no SYNC channel declared, CatGT still writes an imec sync-edge file
        for the last AP channel (``*.ap.xd_<N-1>_6_0.txt``); it is neural data,
        not sync, so it is removed to avoid misleading event files. The exported
        ``openephys_events.csv`` and ``openephys_source.json`` are copied beside
        the CatGT bin so they sit next to the Kilosort folder.
        """
        from .openephys import OE_EVENTS_CSV_NAME, OE_PROVENANCE_NAME

        out_dir = processing_bin.parent
        if out_dir.resolve() == staged_bin.parent.resolve():
            return
        for bogus in out_dir.glob("*.ap.xd_*_6_0.txt"):
            try:
                bogus.unlink()
                _safe_emit(self.signals.log, f"[{self.job['name']}] Removed sync-less CatGT edge file {bogus.name}")
            except OSError:
                pass
        for name in (OE_EVENTS_CSV_NAME, OE_PROVENANCE_NAME):
            src = staged_bin.parent / name
            if src.exists():
                try:
                    shutil.copy2(src, out_dir / name)
                except OSError as exc:
                    _safe_emit(self.signals.log, f"[{self.job['name']}] Could not copy {name}: {exc}")

    def run(self) -> None:
        repo = ensure_ecephys_on_sys_path()
        try:
            from ecephys_spike_sorting.scripts.create_input_json import createInputJson
            from .preprocessing import (
                catgt_extract_command_string,
                catgt_extract_stream_selection,
                catgt_stream_string,
                default_kilosort_output_name,
                default_pipeline_ks_output_dir,
                default_pipeline_raw_output_layout,
                expected_ni_catgt_output_patterns,
                is_catgt_processed_bin,
                is_concatenated_run_bin,
                has_ni_catgt_extractors,
                merge_extractors_into_catgt_command,
                normalize_output_layout,
                OUTPUT_LAYOUT_MIRROR,
                parse_catgt_processed_bin_context,
                resolve_labelled_output_context,
                parse_spikeglx_bin_name,
                strip_ni_catgt_extractor_flags,
                validate_spikeglx_ap_bin,
            )
            from .openephys import is_openephys_staged_bin, openephys_catgt_command
        except Exception as exc:
            _safe_emit(self.signals.error, f"Failed importing ecephys_spike_sorting: {exc}")
            _safe_emit(self.signals.error, f"Expected local repo at: {repo}")
            _safe_emit(self.signals.finished, {"job": self.job["name"], "ok": False})
            return

        try:
            output_root = Path(self.cfg.output_root)
            output_root.mkdir(parents=True, exist_ok=True)
            # Per-run intermediate JSONs are co-located inside the run's mirrored
            # processed folder (assigned below, once extracted_data_root is known) so
            # they never pile up loose in the output root. cfg.json_root is kept only
            # as a legacy fallback if that folder cannot be created.
            cfg_json_fallback = Path(self.cfg.json_root) if str(self.cfg.json_root).strip() else output_root

            run_name = self.job["name"]
            bin_file = Path(self.job["bin_file"])
            ok_ap, reason_ap = validate_spikeglx_ap_bin(str(bin_file))
            if not ok_ap:
                raise RuntimeError(f"Input not processable for ecephys spike sorting: {reason_ap}")
            job_gate = self.job.get("gate_string", "0")
            job_trigger = self.job.get("trigger_string", "0,0")
            job_probe = self.job.get("probe_string", "0")
            gate_string = self._resolve_gate_selection(self.cfg.gate_string, bin_file, run_name, job_gate)
            trigger_choice = str(self.cfg.trigger_string or "current").strip().lower()
            trigger_string = job_trigger if trigger_choice == "current" else (
                "start,end" if trigger_choice == "all" else self.cfg.trigger_string
            )
            probe_choice = str(self.cfg.probe_string or "current").strip().lower()
            probe_string = job_probe if probe_choice == "current" else self.cfg.probe_string

            input_meta = Path(str(bin_file).replace(".ap.bin", ".ap.meta"))
            if not input_meta.exists():
                input_meta = bin_file.with_suffix(".meta")
            if not input_meta.exists():
                raise RuntimeError(f"Missing meta file for {bin_file}: expected {input_meta}")

            ks_map = {"2.0": "ks2", "2.5": "ks25", "3.0": "ks3", "4": "ks4"}
            ks_tag = ks_map.get(self.cfg.ks_ver, "ks4")
            catgt_processed_input = is_catgt_processed_bin(str(bin_file))
            catgt_context = parse_catgt_processed_bin_context(str(bin_file)) if catgt_processed_input else {}
            if catgt_context:
                run_name = catgt_context.get("source_run_name") or run_name
                gate_string = catgt_context.get("gate_string") or gate_string
                trigger_string = catgt_context.get("trigger_string") or trigger_string
                probe_string = catgt_context.get("probe_string") or probe_string

            run_catgt_extract_only = self.cfg.run_catgt_extract_only
            output_mode = str(self.cfg.catgt_output_streams).strip().lower()
            if output_mode not in {"ap", "lfp", "both"}:
                output_mode = "ap"
            lfp_existing_reprocess = output_mode in {"lfp", "both"} and catgt_processed_input
            run_catgt_effective = self.cfg.run_catgt and not run_catgt_extract_only and (not catgt_processed_input or lfp_existing_reprocess)
            # Concatenated runs merge several AP sessions into one bin with no nidq stream.
            # TPrime aligns event times to a reference stream via sync edges, which is
            # meaningless once sessions are spliced together (the sync is discontinuous and
            # there is no NI stream to map), so TPrime is disabled by default for these.
            is_concat_run = is_concatenated_run_bin(bin_file)
            # Open Ephys recordings are staged as SpikeGLX-shaped runs whose meta
            # carries an oeSourceDat key (kept by CatGT in its _tcat outputs). They
            # have no imec SYNC channel and no nidq stream: their TTL edges were
            # already exported on the AP clock at staging time, so TPrime and the
            # CatGT extractors have nothing to work on.
            is_openephys_run = is_openephys_staged_bin(bin_file)
            if is_openephys_run and run_catgt_extract_only:
                run_catgt_extract_only = False
                # Extract-only normally replaces the full CatGT pass; with it off,
                # honour the plain CatGT checkbox again.
                run_catgt_effective = self.cfg.run_catgt and (not catgt_processed_input or lfp_existing_reprocess)
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Open Ephys recording; CatGT extract-only is not applicable "
                    "(TTL events were exported to openephys_events.csv when the recording was queued).",
                )
            run_tprime_effective = self.cfg.run_tprime and not is_concat_run and not is_openephys_run
            if self.cfg.run_tprime and is_openephys_run:
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Open Ephys recording; skipping TPrime. TTL edges are already on the "
                    "AP sample clock in openephys_events.csv (use it in Post Processing).",
                )
            if self.cfg.run_tprime and is_concat_run:
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Concatenated run; skipping TPrime alignment "
                    "(no continuous sync / nidq stream to align against).",
                )
            catgt_dir = self._normalize_tool_dir(self.cfg.catgt_path, ("CatGT",))
            tprime_dir = self._normalize_tool_dir(self.cfg.tprime_path, ("TPrime",))
            cwaves_dir = self._normalize_tool_dir(self.cfg.cwaves_path, ("C_Waves", "C_Waves_win", "C_Waves-win"))
            effective_catgt_cmd = merge_extractors_into_catgt_command(
                self.cfg.catgt_cmd_string,
                self.cfg.ni_extract_string,
            )
            if effective_catgt_cmd != self.cfg.catgt_cmd_string:
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Merged extractor field into CatGT command: {effective_catgt_cmd}",
                )

            if is_openephys_run:
                effective_catgt_cmd, oe_notes = openephys_catgt_command(effective_catgt_cmd)
                for note in oe_notes:
                    _safe_emit(self.signals.log, f"[{self.job['name']}] {note}")

            # Probe-only / concatenated runs have no nidq stream. Asking CatGT for the
            # NI stream (-ni) or NI-stream extractors (js=0) makes it abort instantly with
            # "Meta file not found ...nidq.meta". Detect the absence and drop NI extraction
            # gracefully, keeping AP-stream extractors (e.g. the imec sync on word 384).
            effective_ni_extract_string = "" if is_openephys_run else self.cfg.ni_extract_string
            if (
                (run_catgt_effective or run_catgt_extract_only)
                and not catgt_processed_input
                and has_ni_catgt_extractors(effective_catgt_cmd)
                and not self._run_has_ni_stream(bin_file)
            ):
                dropped_ni = expected_ni_catgt_output_patterns(effective_catgt_cmd, run_name, gate_string)
                effective_catgt_cmd = strip_ni_catgt_extractor_flags(effective_catgt_cmd)
                effective_ni_extract_string = ""
                dropped_preview = ", ".join(Path(p).name for p in dropped_ni) if dropped_ni else "NI digital extractors"
                if is_concat_run:
                    reason = "Concatenated run has no nidq stream by design"
                else:
                    reason = "No nidq stream found for this run"
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] {reason}; skipping NI extraction "
                    f"({dropped_preview}). Keeping AP-stream extractors only.",
                )

            if lfp_existing_reprocess:
                effective_catgt_cmd = strip_ni_catgt_extractor_flags(effective_catgt_cmd)
                effective_ni_extract_string = ""
            if output_mode in {"lfp", "both"}:
                effective_catgt_cmd = catgt_lfp_command_string(
                    effective_catgt_cmd,
                    self.cfg.catgt_lf_lowpass_hz,
                    self.cfg.catgt_lf_downsample,
                )
            full_catgt_stream = catgt_stream_string(
                effective_catgt_cmd,
                include_ap=output_mode in {"ap", "both"},
                include_lf=output_mode in {"lfp", "both"},
            )
            extract_only_catgt_cmd = catgt_extract_command_string(
                effective_catgt_cmd,
                save_ap_bin=False,
            )
            extract_only_stream = catgt_extract_stream_selection(
                effective_catgt_cmd,
                effective_ni_extract_string,
                save_ap_bin=False,
            )
            extract_only_save_ap_cmd = catgt_extract_command_string(
                effective_catgt_cmd,
                save_ap_bin=self.cfg.save_catgt_ap_bin,
            )
            extract_only_save_ap_stream = catgt_extract_stream_selection(
                effective_catgt_cmd,
                effective_ni_extract_string,
                save_ap_bin=self.cfg.save_catgt_ap_bin,
            )
            if has_ni_catgt_extractors(effective_catgt_cmd):
                expected_ni = expected_ni_catgt_output_patterns(effective_catgt_cmd, run_name, gate_string)
                if expected_ni:
                    _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT NI extraction enabled; expected NI files: {', '.join(Path(p).name for p in expected_ni)}")

            if (run_catgt_effective or run_catgt_extract_only) and not catgt_dir.is_dir():
                raise RuntimeError(
                    "CatGT executable dir is invalid. Set it to the folder containing CatGT "
                    f"(current value: {self.cfg.catgt_path})"
                )
            if run_tprime_effective and not tprime_dir.is_dir():
                raise RuntimeError(
                    "TPrime executable dir is invalid. Set it to the folder containing TPrime "
                    f"(current value: {self.cfg.tprime_path})"
                )
            if (self.cfg.run_kilosort_postproc or self.cfg.run_mean_waveforms) and not cwaves_dir.is_dir():
                raise RuntimeError(
                    "C_Waves executable dir is invalid. Set it to the folder containing C_Waves "
                    f"(current value: {self.cfg.cwaves_path})"
                )

            if catgt_processed_input:
                extracted_data_root = Path(catgt_context.get("catgt_dest") or bin_file.parent)
                extracted_data_root.mkdir(parents=True, exist_ok=True)
                ks_folder = default_pipeline_ks_output_dir(
                    str(bin_file),
                    ks_tag,
                    probe_string,
                    output_root=output_root,
                    run_name=run_name,
                    mirror_raw_hierarchy=self.cfg.mirror_raw_hierarchy_output,
                    layout=self.cfg.output_layout,
                )
                if not self.cfg.run_kilosort:
                    resolved_local_ks = self._resolve_existing_ks_folder(
                        ks_folder,
                        extracted_data_root,
                        bin_file,
                        ks_tag,
                        probe_string,
                    )
                    if resolved_local_ks is not None:
                        ks_folder = resolved_local_ks
                if self.cfg.run_catgt and not run_catgt_extract_only:
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Input already appears CatGT-processed; skipping CatGT and using local KS area near {bin_file.parent}.",
                    )
            else:
                extracted_data_root, ks_folder = default_pipeline_raw_output_layout(
                    str(bin_file),
                    output_root,
                    ks_tag,
                    probe_string,
                    run_name=run_name,
                    mirror_raw_hierarchy=self.cfg.mirror_raw_hierarchy_output,
                    layout=self.cfg.output_layout,
                )
                extracted_data_root.mkdir(parents=True, exist_ok=True)
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Output layout "
                    f"({normalize_output_layout(self.cfg.output_layout, self.cfg.mirror_raw_hierarchy_output)}): "
                    f"{extracted_data_root}",
                )

            # Co-locate every per-run pipeline JSON inside the run's processed folder
            # instead of dumping them flat in the output/JSON root.
            json_root = extracted_data_root / "pipeline_json"
            try:
                json_root.mkdir(parents=True, exist_ok=True)
            except Exception:
                json_root = cfg_json_fallback
                json_root.mkdir(parents=True, exist_ok=True)
            _safe_emit(self.signals.log, f"[{self.job['name']}] Pipeline JSON dir: {json_root}")

            module_steps: List[Tuple[str, str, str]] = []
            if self.cfg.run_kilosort:
                module_steps.append(
                    (
                        "kilosort",
                        "Kilosort",
                        "ks4_helper" if self.cfg.ks_ver == "4" else "kilosort_helper",
                    )
                )
            if self.cfg.run_kilosort_postproc:
                module_steps.append(("kilosort_postproc", "Kilosort Postprocessing", "kilosort_postprocessing"))
            if self.cfg.run_noise_templates:
                module_steps.append(("noise_templates", "Noise Templates", "noise_templates"))
            if self.cfg.run_mean_waveforms:
                module_steps.append(("mean_waveforms", "Mean Waveforms", "mean_waveforms"))
            if self.cfg.run_quality_metrics:
                module_steps.append(("quality_metrics", "Quality Metrics", "quality_metrics"))

            done = 0
            step_warnings: List[Dict[str, str]] = []
            total = max(len(module_steps) + int(run_catgt_effective or run_catgt_extract_only) + int(run_tprime_effective) + int(self.cfg.run_pybombcell) + int(self.cfg.run_slay), 1)

            def execute_step(step_key: str, step_label: str, fn, *, required: bool = True) -> bool:
                nonlocal done
                self._begin_step(step_key, step_label)
                try:
                    fn()
                except Exception as exc:
                    self._finish_step(step_key, False)
                    if required:
                        raise
                    warning = f"{step_label} failed and was skipped: {exc}"
                    step_warnings.append({"step": step_key, "message": str(exc)})
                    _safe_emit(self.signals.log, f"[{self.job['name']}] Warning: {warning}")
                    _safe_emit(self.signals.log, traceback.format_exc())
                    return False
                else:
                    self._finish_step(step_key, True)
                    return True
                finally:
                    done += 1
                    _safe_emit(self.signals.progress, int(done * 100 / total))

            module_in = json_root / f"{run_name}_modules-input.json"
            module_out = json_root / f"{run_name}_modules-output.json"
            tprime_in = json_root / f"{run_name}_tprime-input.json"
            tprime_out = json_root / f"{run_name}_tprime-output.json"

            processing_bin = bin_file
            processing_meta = input_meta

            if run_catgt_effective:
                def _run_catgt_step() -> None:
                    nonlocal processing_bin, processing_meta, catgt_context, ks_folder
                    if lfp_existing_reprocess:
                        if not catgt_context:
                            raise RuntimeError("Could not resolve the existing CatGT folder for LFP extraction.")
                        existing_lfp_cmd = strip_catgt_extractor_flags(effective_catgt_cmd)
                        existing_lfp_stream = catgt_stream_string(
                            existing_lfp_cmd,
                            include_ap=False,
                            include_lf=True,
                        )
                        _safe_emit(
                            self.signals.log,
                            f"[{self.job['name']}] CatGT stream selection for existing AP input: {existing_lfp_stream}",
                        )
                        self._run_catgt_extract_only(
                            create_input_json_fn=createInputJson,
                            processing_bin=processing_bin,
                            processing_meta=processing_meta,
                            extracted_data_root=extracted_data_root,
                            ks_tag=ks_tag,
                            session_run_name=run_name,
                            gate_string=gate_string,
                            probe_string=probe_string,
                            json_root=json_root,
                            catgt_cmd_string=existing_lfp_cmd,
                            catgt_stream_string=existing_lfp_stream,
                            catgt_context=catgt_context,
                            expect_lf_output=True,
                        )
                        _safe_emit(
                            self.signals.log,
                            f"[{self.job['name']}] Kept existing AP input for downstream Kilosort: {processing_bin}",
                        )
                        return
                    _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT stream selection: {full_catgt_stream}")
                    processing_bin, processing_meta = self._run_catgt_with_retries(
                        create_input_json_fn=createInputJson,
                        run_name=run_name,
                        bin_file=bin_file,
                        input_meta=input_meta,
                        job_out=extracted_data_root,
                        ks_tag=ks_tag,
                        gate_string=gate_string,
                        trigger_string=trigger_string,
                        probe_string=probe_string,
                        json_root=json_root,
                        catgt_cmd_string=effective_catgt_cmd,
                        catgt_stream_string=full_catgt_stream,
                        output_mode=output_mode,
                    )
                    catgt_output_context = parse_catgt_processed_bin_context(str(processing_bin))
                    if catgt_output_context:
                        catgt_context = catgt_output_context
                        self._verify_ni_extractor_outputs(
                            catgt_run_dir=Path(catgt_output_context["catgt_run_dir"]),
                            source_run_name=catgt_output_context["source_run_name"],
                            gate_string=catgt_output_context["gate_string"],
                            catgt_cmd_string=effective_catgt_cmd,
                        )
                        self._apply_extractor_labels(
                            catgt_run_dir=Path(catgt_output_context["catgt_run_dir"]),
                            source_run_name=catgt_output_context["source_run_name"],
                            gate_string=catgt_output_context["gate_string"],
                            ni_extract_string=effective_ni_extract_string,
                        )
                    ks_folder = default_pipeline_ks_output_dir(
                        str(processing_bin),
                        ks_tag,
                        probe_string,
                        output_root=output_root,
                        run_name=run_name,
                        store_next_to_bin=True,
                    )
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Using KS folder next to CatGT output: {ks_folder}",
                    )

                execute_step("catgt", "CatGT", _run_catgt_step)
                if is_openephys_run:
                    self._finalize_openephys_catgt_outputs(bin_file, processing_bin)
            elif run_catgt_extract_only:
                def _run_catgt_extract_only_step() -> None:
                    nonlocal catgt_context, processing_bin, processing_meta, ks_folder
                    active_extract_stream = extract_only_save_ap_stream if (self.cfg.save_catgt_ap_bin and not catgt_processed_input) else extract_only_stream
                    _safe_emit(self.signals.log, f"[{self.job['name']}] CatGT extract-only stream selection: {active_extract_stream}")
                    if catgt_processed_input:
                        if "-ni" in extract_only_stream.split():
                            raise RuntimeError(
                                "CatGT NI extract-only requires the raw session input, not a *_tcat.imecX.ap.bin file. "
                                "The NI stream lives at the run root and CatGT output folders usually contain only the "
                                "generated *.nidq.x*/bf* text files, not a reusable *_tcat.nidq.bin. Queue the raw "
                                "*_gX_tY.imecX.ap.bin file for NI extraction or TPrime alignment."
                            )
                        if not catgt_context:
                            raise RuntimeError("CatGT extract-only mode could not resolve the existing CatGT output layout.")
                        self._run_catgt_extract_only(
                            create_input_json_fn=createInputJson,
                            processing_bin=processing_bin,
                            processing_meta=processing_meta,
                            extracted_data_root=extracted_data_root,
                            ks_tag=ks_tag,
                            session_run_name=run_name,
                            gate_string=gate_string,
                            probe_string=probe_string,
                            json_root=json_root,
                            catgt_cmd_string=extract_only_catgt_cmd,
                            catgt_stream_string=extract_only_stream,
                            catgt_context=catgt_context,
                        )
                        self._verify_ni_extractor_outputs(
                            catgt_run_dir=Path(catgt_context["catgt_run_dir"]),
                            source_run_name=catgt_context["source_run_name"],
                            gate_string=catgt_context["gate_string"],
                            catgt_cmd_string=effective_catgt_cmd,
                        )
                        self._apply_extractor_labels(
                            catgt_run_dir=Path(catgt_context["catgt_run_dir"]),
                            source_run_name=catgt_context["source_run_name"],
                            gate_string=catgt_context["gate_string"],
                            ni_extract_string=effective_ni_extract_string,
                        )
                    else:
                        if self.cfg.save_catgt_ap_bin:
                            _safe_emit(
                                self.signals.log,
                                f"[{self.job['name']}] Extract-only AP save enabled; running full CatGT AP processing so a *_tcat.imec{probe_string}.ap.bin is kept in the CatGT folder.",
                            )
                            processing_bin, processing_meta = self._run_catgt_with_retries(
                                create_input_json_fn=createInputJson,
                                run_name=run_name,
                                bin_file=bin_file,
                                input_meta=input_meta,
                                job_out=extracted_data_root,
                                ks_tag=ks_tag,
                                gate_string=gate_string,
                                trigger_string=trigger_string,
                                probe_string=probe_string,
                                json_root=json_root,
                                catgt_cmd_string=extract_only_save_ap_cmd,
                                catgt_stream_string=extract_only_save_ap_stream,
                            )
                            catgt_output_context = parse_catgt_processed_bin_context(str(processing_bin))
                            if catgt_output_context:
                                catgt_context = catgt_output_context
                                self._verify_ni_extractor_outputs(
                                    catgt_run_dir=Path(catgt_output_context["catgt_run_dir"]),
                                    source_run_name=catgt_output_context["source_run_name"],
                                    gate_string=catgt_output_context["gate_string"],
                                    catgt_cmd_string=effective_catgt_cmd,
                                )
                                self._apply_extractor_labels(
                                    catgt_run_dir=Path(catgt_output_context["catgt_run_dir"]),
                                    source_run_name=catgt_output_context["source_run_name"],
                                    gate_string=catgt_output_context["gate_string"],
                                    ni_extract_string=effective_ni_extract_string,
                                )
                            ks_folder = default_pipeline_ks_output_dir(
                                str(processing_bin),
                                ks_tag,
                                probe_string,
                                output_root=output_root,
                                run_name=run_name,
                                store_next_to_bin=True,
                            )
                            _safe_emit(
                                self.signals.log,
                                f"[{self.job['name']}] Saved CatGT AP output: {processing_bin}",
                            )
                        else:
                            _safe_emit(
                                self.signals.log,
                                f"[{self.job['name']}] Running CatGT extract-only from raw AP input: {bin_file}",
                            )
                            extract_context = self._run_catgt_extract_only_from_raw(
                                create_input_json_fn=createInputJson,
                                run_name=run_name,
                                bin_file=bin_file,
                                input_meta=input_meta,
                                job_out=extracted_data_root,
                                ks_tag=ks_tag,
                                gate_string=gate_string,
                                trigger_string=trigger_string,
                                probe_string=probe_string,
                                json_root=json_root,
                                catgt_cmd_string=extract_only_catgt_cmd,
                                catgt_stream_string=extract_only_stream,
                            )
                            if extract_context:
                                catgt_context = extract_context
                                self._verify_ni_extractor_outputs(
                                    catgt_run_dir=Path(extract_context["catgt_run_dir"]),
                                    source_run_name=extract_context["source_run_name"],
                                    gate_string=extract_context["gate_string"],
                                    catgt_cmd_string=effective_catgt_cmd,
                                )
                                self._apply_extractor_labels(
                                    catgt_run_dir=Path(extract_context["catgt_run_dir"]),
                                    source_run_name=extract_context["source_run_name"],
                                    gate_string=extract_context["gate_string"],
                                    ni_extract_string=effective_ni_extract_string,
                                )

                execute_step("catgt_extract_only", "CatGT extract-only", _run_catgt_extract_only_step)

            if self.cfg.run_kilosort:
                archived_ks = archive_output_dir(ks_folder)
                if archived_ks is not None:
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Archived existing KS folder {ks_folder} -> {archived_ks}",
                    )

            needs_existing_ks = (
                self.cfg.run_kilosort_postproc
                or self.cfg.run_noise_templates
                or self.cfg.run_mean_waveforms
                or self.cfg.run_quality_metrics
                or run_tprime_effective
                or self.cfg.run_pybombcell
                or self.cfg.run_slay
            ) and not self.cfg.run_kilosort
            if needs_existing_ks:
                requested_ks_folder = ks_folder
                # When mirrored hierarchy is active the default flat ks_folder
                # (output_root/run_name/ks_tag) is far from the real location
                # inside extracted_data_root.  Use the mirrored root as the
                # resolver hint so parent-walking starts in the right area.
                mirrored_layout = (
                    normalize_output_layout(
                        self.cfg.output_layout, self.cfg.mirror_raw_hierarchy_output
                    )
                    == OUTPUT_LAYOUT_MIRROR
                )
                resolver_hint = (
                    extracted_data_root / default_kilosort_output_name(ks_tag, probe_string)
                    if mirrored_layout
                    else ks_folder
                )
                resolved_ks = self._resolve_existing_ks_folder(
                    resolver_hint,
                    extracted_data_root,
                    processing_bin,
                    ks_tag,
                    probe_string,
                )
                if resolved_ks is None or not has_kilosort_output(resolved_ks):
                    raise RuntimeError(
                        f"No valid {ks_tag} output folder found for downstream processing near "
                        f"{extracted_data_root.parent} or {processing_bin.parent}."
                    )
                ks_folder = resolved_ks
                if ks_folder != requested_ks_folder:
                    _safe_emit(self.signals.log, f"[{self.job['name']}] Resolved existing KS folder: {ks_folder}")
                resolved_processing_bin = self._resolve_processing_bin_for_ks_folder(ks_folder, processing_bin)
                if resolved_processing_bin is not None:
                    expected_identity = parse_spikeglx_bin_name(str(processing_bin))
                    resolved_identity = parse_spikeglx_bin_name(str(resolved_processing_bin))
                    expected_run = str(expected_identity.get("run_name") or run_name)
                    expected_gate = str(expected_identity.get("gate_string") or gate_string)
                    expected_probe = str(expected_identity.get("probe_string") or probe_string)
                    resolved_run = str(resolved_identity.get("run_name") or "")
                    resolved_gate = str(resolved_identity.get("gate_string") or "")
                    resolved_probe = str(resolved_identity.get("probe_string") or "")
                    if (
                        (resolved_run and resolved_run != expected_run)
                        or (resolved_gate and resolved_gate != expected_gate)
                        or (resolved_probe and resolved_probe != expected_probe)
                    ):
                        raise RuntimeError(
                            f"Resolved existing {ks_tag} folder {ks_folder} belongs to "
                            f"{resolved_run or '?'} g{resolved_gate or '?'} imec{resolved_probe or '?'} "
                            f"instead of the queued recording {expected_run} g{expected_gate} imec{expected_probe}."
                        )
                if resolved_processing_bin is not None and resolved_processing_bin != processing_bin:
                    processing_bin = resolved_processing_bin
                    processing_meta = self._meta_for_bin(processing_bin)
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Using AP bin from resolved KS folder: {processing_bin}",
                    )

            createInputJson(
                str(module_in),
                npx_directory=str(processing_bin.parent),
                continuous_file=str(processing_bin),
                input_meta_path=str(processing_meta),
                extracted_data_directory=str(extracted_data_root),
                kilosort_output_directory=str(ks_folder),
                catGT_run_name=run_name,
                gate_string=gate_string,
                trigger_string=trigger_string,
                probe_string=probe_string,
                ks_ver=self.cfg.ks_ver,
                ks_Th=self.cfg.ks_th,
                qm_isi_thresh=self.cfg.qm_isi_thresh,
                ks_output_tag=ks_tag,
                catGT_car_mode=self.cfg.catgt_car_mode,
                catGT_loccar_min_um=self.cfg.catgt_loccar_min_um,
                catGT_loccar_max_um=self.cfg.catgt_loccar_max_um,
                ks4_duplicate_spike_ms=self.cfg.ks4_duplicate_spike_ms,
                ks4_min_template_size_um=self.cfg.ks4_min_template_size_um,
                c_Waves_snr_um=self.cfg.c_waves_snr_um,
                external_catgt_path=str(catgt_dir),
                external_tprime_path=str(tprime_dir),
                external_cwaves_path=str(cwaves_dir),
                external_ks4_repo_path=self.cfg.ks4_repo_path,
                external_kilosort_output_tmp=self.cfg.kilosort_output_tmp,
            )
            if self.cfg.ks_ver == "4":
                # The binary layout (channel count, sample rate) is a property of the
                # file and is read from its meta by the KS4 helper. A saved advanced
                # override (the dialog defaults n_chan_bin to 385) must never replace
                # it, or 384-channel Open Ephys / channel-subset recordings would be
                # read with the wrong stride.
                ks4_overrides = dict(self.cfg.ks4_advanced_params or {})
                for layout_key in ("n_chan_bin", "fs"):
                    if ks4_overrides.pop(layout_key, None) is not None:
                        _safe_emit(
                            self.signals.log,
                            f"[{self.job['name']}] Ignoring KS4 advanced '{layout_key}' override; "
                            f"using the value from {processing_meta.name}.",
                        )
                self._apply_ks4_overrides(module_in, ks4_overrides)

            # ---- Steps after CatGT, in the user's run order -------------------
            # Every enabled step registers (label, callable, required) in
            # ``runners``; the loop at the end runs them in the normalized
            # ``step_order`` (Kilosort and its postprocessing are locked first,
            # see neuropyguin.pipeline_order). Only Kilosort is required: a
            # failure there stops the run, any later failure is logged and skipped.
            runners: Dict[str, Tuple[str, object, bool]] = {}
            for step_key, step_label, module_name in module_steps:
                runners[step_key] = (
                    step_label,
                    lambda module_name=module_name: self._run_module(module_name, module_in, module_out, self.job["workdir"]),
                    step_key == "kilosort",
                )

            # Shared between the py_bombcell and SLAy steps, whichever runs first:
            # "merged" is set once SLAy rewrote spike_clusters.npy in this run, and
            # "bombcell_later" says py_bombcell is still to come after SLAy.
            slay_state = {"merged": False, "bombcell_later": False}

            if run_tprime_effective:
                def _run_tprime_step() -> None:
                    createInputJson(
                        str(tprime_in),
                        npx_directory=str(processing_bin.parent),
                        continuous_file=str(processing_bin),
                        input_meta_path=str(processing_meta),
                        extracted_data_directory=str(extracted_data_root),
                        kilosort_output_directory=str(ks_folder),
                        catGT_run_name=run_name,
                        gate_string=gate_string,
                        trigger_string=trigger_string,
                        probe_string=probe_string,
                        tPrime_ni_ex_list=re.sub(r"\[[^\]]*\]", "", effective_ni_extract_string),
                        sync_period=self.cfg.sync_period,
                        toStream_sync_params=self.cfg.tostream_sync_params,
                        ks_output_tag=ks_tag,
                        external_catgt_path=str(catgt_dir),
                        external_tprime_path=str(tprime_dir),
                        external_cwaves_path=str(cwaves_dir),
                        external_ks4_repo_path=self.cfg.ks4_repo_path,
                        external_kilosort_output_tmp=self.cfg.kilosort_output_tmp,
                    )
                    self._run_module("tPrime_helper", tprime_in, tprime_out, self.job["workdir"])
                    tprime_context = resolve_labelled_output_context(str(processing_bin), catgt_context)
                    if tprime_context:
                        self._apply_extractor_labels(
                            catgt_run_dir=Path(tprime_context["catgt_run_dir"]),
                            source_run_name=tprime_context["source_run_name"],
                            gate_string=tprime_context["gate_string"],
                            ni_extract_string=effective_ni_extract_string,
                        )

                runners["tprime"] = ("TPrime", _run_tprime_step, False)

            if self.cfg.run_pybombcell:
                from .pybombcell_integration import run_pybombcell_on_folder

                def _run_pybombcell_step() -> None:
                    ks_folder_str = str(ks_folder)
                    # Saved metrics describe the pre-merge cluster ids after a SLAy
                    # merge, so reusing them would label clusters that no longer exist.
                    force = bool(slay_state["merged"])
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] Running py_bombcell on {ks_folder_str}"
                        + (" (recomputing: SLAy merged clusters earlier in this run)" if force else ""),
                    )
                    payload = run_pybombcell_on_folder(
                        ks_folder_str,
                        save_plots=True,
                        force_recompute=force,
                        settings=dict(self.cfg.pybombcell_settings or {}) or None,
                    )
                    _safe_emit(
                        self.signals.log,
                        f"[{self.job['name']}] py_bombcell done: units={payload.get('n_units', 'NA')} "
                        f"metrics={payload.get('metrics_csv', '')}"
                    )

                runners["pybombcell"] = ("py_bombcell", _run_pybombcell_step, False)

            if self.cfg.run_slay:
                from .slay_runner import (
                    normalize_slay_settings,
                    read_phy_params,
                    refresh_bombcell_after_relabel,
                    run_slay_on_folder,
                    slay_progress_from_line,
                )

                def _slay_filter_hint() -> str | None:
                    """'none' when this run's CatGT pass high-passed the binary KS sorted."""
                    if not (run_catgt_effective and "-apfilter" in effective_catgt_cmd.lower()):
                        return None
                    try:
                        dat_path = str(read_phy_params(ks_folder).get("dat_path", ""))
                    except Exception:
                        return None
                    return "none" if "_tcat" in Path(dat_path).name else None

                def _slay_log(line: str) -> None:
                    _safe_emit(self.signals.log, f"[{self.job['name']}] {line}")
                    percent = slay_progress_from_line(line)
                    if percent is not None:
                        _safe_emit(self.signals.stepProgress, "slay", percent)

                def _run_slay_step() -> None:
                    payload = run_slay_on_folder(
                        str(ks_folder),
                        normalize_slay_settings(self.cfg.slay_settings),
                        log_cb=_slay_log,
                        preprocess_hint=_slay_filter_hint(),
                        python=self.cfg.slay_python or None,
                    )
                    applied = payload.get("applied") or {}
                    if int(applied.get("n_groups", 0) or 0) > 0:
                        slay_state["merged"] = True
                        if slay_state["bombcell_later"]:
                            # The py_bombcell step still to come recomputes on the
                            # merged ids; refreshing here would do the work twice.
                            _slay_log("py_bombcell runs later in this pipeline and will label the merged clusters.")
                        else:
                            # py_bombcell labels describe the pre-merge ids; recompute them.
                            refresh_bombcell_after_relabel(str(ks_folder), log_cb=_slay_log)

                runners["slay"] = ("SLAy auto-merge", _run_slay_step, False)

            # Run everything that registered, in the normalized user order.
            run_order = runnable_order(self.cfg.step_order, {key: True for key in runners})
            slay_state["bombcell_later"] = (
                "slay" in run_order
                and "pybombcell" in run_order
                and run_order.index("pybombcell") > run_order.index("slay")
            )
            if run_order:
                _safe_emit(
                    self.signals.log,
                    f"[{self.job['name']}] Run order: " + " > ".join(runners[key][0] for key in run_order),
                )
            for step_key in run_order:
                step_label, step_fn, step_required = runners[step_key]
                execute_step(step_key, step_label, step_fn, required=step_required)

            _safe_emit(
                self.signals.finished,
                {
                    "job": self.job["name"],
                    "ok": True,
                    "ks_folder": str(ks_folder.resolve()),
                    "warnings": step_warnings,
                },
            )
        except Exception as exc:
            tb = traceback.format_exc()
            if self._active_step_key:
                self._finish_step(self._active_step_key, False)
            _safe_emit(self.signals.error, f"{self.job['name']} failed: {exc}")
            _safe_emit(self.signals.error, tb)
            _safe_emit(self.signals.finished, {"job": self.job["name"], "ok": False})


def ensure_job_dirs(output_root: Path, run_name: str) -> Dict[str, Path]:
    """Create the per-run output folder and return the standard CatGT/TPrime/KS JSON paths inside it."""
    job_root = output_root / run_name
    job_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "root": job_root,
        "catgt_input": job_root / "catgt-input.json",
        "catgt_output": job_root / "catgt-output.json",
        "tprime_input": job_root / "tprime-input.json",
        "tprime_output": job_root / "tprime-output.json",
        "ks_input": job_root / "ks4-input.json",
        "ks_output": job_root / "ks4-output.json",
    }
    return paths
