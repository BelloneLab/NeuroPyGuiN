"""``neuropyguin curate ...`` - everything the Curation tab can do.

Launching phy on a sorted folder (with the bundled plugins installed and the
cluster groups synced first), running py_bombcell quality metrics over one or
many folders, reading back saved results, the lightweight threshold-based
labeller, opening the BombCell review GUI, and SLAy (automatic detection of
oversplit units: run, apply, undo, summary, settings and environment setup).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from ._common import (
    CommandError,
    Reporter,
    format_table,
    load_json_file,
    open_in_file_manager,
    resolve_ks_folder,
    run_with_reporter,
    write_json_file,
)


def _resolve_folders(paths: List[str], reporter: Reporter) -> List[Path]:
    """Resolve every input path to a Kilosort output folder, skipping bad ones."""
    folders: List[Path] = []
    for raw in paths:
        try:
            folders.append(resolve_ks_folder(raw))
        except CommandError as exc:
            reporter.warn(str(exc))
    if not folders:
        raise CommandError("None of the given paths resolved to a Kilosort output folder.")
    return folders


# ---------------------------------------------------------------------------
# phy
# ---------------------------------------------------------------------------


def cmd_phy(args, reporter: Reporter) -> int:
    """Launch phy's template GUI on a curated folder.

    Reproduces the Curation tab's launch sequence: install the NeuroPyGuiN phy
    plugins (short-ISI split and the gamepad curation plugin), conservatively
    sync ``cluster_group.tsv`` from the best available label source, then start
    ``phy template-gui`` with the environment phy needs.
    """
    import subprocess

    from ..bombcell_core import sync_phy_cluster_group
    from ..phy_integration import ensure_phy_short_isi_plugin
    from ..phy_launch import phy_child_environment, resolve_phy_executable

    folder = resolve_ks_folder(args.ks_folder)
    params = folder / "params.py"
    if not params.exists():
        raise CommandError(f"Missing params.py in {folder}")

    if not args.no_plugin:
        try:
            status = ensure_phy_short_isi_plugin()
            if status.get("plugin_updated") or status.get("config_updated"):
                reporter.log("Phy plugin ready: added the 'Split short ISI' context-menu action.")
            if status.get("gamepad_plugin_updated"):
                reporter.log("Phy gamepad plugin ready: controller curation enabled.")
        except Exception as exc:  # noqa: BLE001 - plugin problems must not block phy
            reporter.warn(f"Could not install the NeuroPyGuiN phy plugin: {exc}")

    if not args.no_sync:
        sync = sync_phy_cluster_group(folder, force=False)
        if sync.get("updated"):
            reporter.log(
                f"Updated cluster_group.tsv from {sync.get('source', 'labels')} "
                f"({sync.get('n_units', 0)} units)."
            )

    program = resolve_phy_executable(os.environ)
    command = [program, "template-gui", str(params)]
    child_env = phy_child_environment(os.environ, program)
    reporter.log("Launching: " + " ".join(command))

    if args.print_command:
        reporter.emit({"program": program, "args": command[1:], "cwd": str(folder)})
        return 0

    try:
        process = subprocess.Popen(command, cwd=str(folder), env=child_env)
    except OSError as exc:
        raise CommandError(f"Failed to start phy ({program}): {exc}") from exc

    if args.wait:
        code = process.wait()
        reporter.emit({"pid": process.pid, "exit_code": code, "ks_folder": str(folder)})
        return int(code)

    reporter.emit(
        {"pid": process.pid, "ks_folder": str(folder), "detached": True},
        text=[f"phy started (pid {process.pid}) on {folder}"],
    )
    return 0


# ---------------------------------------------------------------------------
# py_bombcell
# ---------------------------------------------------------------------------


def _bombcell_settings(args) -> Dict[str, Any] | None:
    """Load py_bombcell settings from ``--settings`` and/or ``--set name=value``."""
    from ..pybombcell_integration import normalize_pybombcell_settings, pybombcell_setting_keys

    if not args.settings and not args.set:
        return None

    import json

    values: Dict[str, Any] = {}
    if args.settings:
        values.update(load_json_file(args.settings))
    for item in args.set or []:
        if "=" not in item:
            raise CommandError(f"--set expects name=value, got {item!r}")
        name, _, raw = item.partition("=")
        try:
            values[name.strip()] = json.loads(raw)
        except ValueError:
            values[name.strip()] = raw

    known = set(pybombcell_setting_keys())
    unknown = sorted(set(values) - known)
    if unknown:
        raise CommandError(
            "Unknown py_bombcell settings: "
            + ", ".join(unknown)
            + ". Run 'neuropyguin curate bombcell-settings' to list valid keys."
        )
    return normalize_pybombcell_settings(values)


def cmd_bombcell(args, reporter: Reporter) -> int:
    """Run (or reuse) py_bombcell quality metrics over one or more folders."""
    from ..pybombcell_integration import run_pybombcell_on_folders

    folders = _resolve_folders(args.ks_folders, reporter)
    settings = _bombcell_settings(args)

    reporter.log(f"Running py_bombcell on {len(folders)} folder(s).")
    if args.extract_raw:
        reporter.log("Raw waveform extraction is on; metrics will be recomputed.")

    payload = run_pybombcell_on_folders(
        [str(f) for f in folders],
        save_plots=not args.no_plots,
        force_recompute=args.force,
        settings=settings,
        extract_raw=args.extract_raw,
    )

    results = payload.get("results") or []
    rows = [
        {
            "status": "ok" if not entry.get("error") else "failed",
            "folder": entry.get("ks_folder", ""),
            "units": entry.get("n_units", ""),
            "good": (entry.get("counts") or {}).get("good", ""),
            "detail": entry.get("error", entry.get("mode", "")),
        }
        for entry in results
    ]
    reporter.emit(payload, text=format_table(rows, ["status", "units", "good", "folder", "detail"]))

    summary = payload.get("summary") or {}
    return 1 if int(summary.get("failed", 0) or 0) else 0


def cmd_bombcell_settings(args, reporter: Reporter) -> int:
    """Print the default py_bombcell parameters and the keys ``--set`` accepts."""
    from ..pybombcell_integration import pybombcell_default_settings

    defaults = pybombcell_default_settings()
    if args.save:
        reporter.log(f"Wrote {write_json_file(args.save, defaults)}")
    reporter.emit(defaults)
    return 0


def cmd_bombcell_summary(args, reporter: Reporter) -> int:
    """Report the py_bombcell results already saved next to a Kilosort folder."""
    from ..pybombcell_integration import summarize_saved_pybombcell_results

    folder = resolve_ks_folder(args.ks_folder)
    summary = summarize_saved_pybombcell_results(folder)
    if args.brief:
        summary.pop("manifest", None)
    reporter.emit(summary)
    return 0


def cmd_bombcell_labels(args, reporter: Reporter) -> int:
    """Print the saved py_bombcell unit labels as a table or CSV."""
    from ..pybombcell_integration import load_pybombcell_labels

    folder = resolve_ks_folder(args.ks_folder)
    frame = load_pybombcell_labels(folder)
    if frame.empty:
        raise CommandError(f"No py_bombcell labels found in {folder}. Run 'curate bombcell' first.")

    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path)
        reporter.log(f"Wrote {out_path}")

    label_column = next((c for c in frame.columns if "label" in str(c).lower()), frame.columns[0])
    counts = frame[label_column].astype(str).value_counts().to_dict()
    rows = [
        {"unit": int(idx), "label": str(row[label_column])}
        for idx, row in frame.head(args.limit).iterrows()
    ]
    reporter.emit(
        {"ks_folder": str(folder), "n_units": int(len(frame)), "counts": counts, "units": rows},
        text=[
            f"{len(frame)} unit(s) in {folder}",
            "counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
            "",
            *format_table(rows, ["unit", "label"]),
        ],
    )
    return 0


def cmd_bombcell_gui(args, reporter: Reporter) -> int:
    """Open the interactive BombCell review GUI for a Kilosort folder."""
    from ..pybombcell_integration import launch_pybombcell_gui

    folder = resolve_ks_folder(args.ks_folder)
    result = launch_pybombcell_gui(folder)
    reporter.emit(result)
    return 0 if not result.get("error") else 1


def cmd_figures(args, reporter: Reporter) -> int:
    """Locate (and optionally open) the py_bombcell figure folder."""
    folder = resolve_ks_folder(args.ks_folder)
    plots_dir = folder / "bombcell" / "plots"
    if not plots_dir.is_dir():
        raise CommandError(f"No py_bombcell plots found at {plots_dir}. Run 'curate bombcell' first.")
    images = sorted(p.name for p in plots_dir.iterdir() if p.is_file())
    if args.open:
        open_in_file_manager(plots_dir)
    reporter.emit(
        {"plots_dir": str(plots_dir), "count": len(images), "files": images},
        text=[str(plots_dir), *[f"  {name}" for name in images]],
    )
    return 0


# ---------------------------------------------------------------------------
# Lightweight threshold labelling (bombcell_core)
# ---------------------------------------------------------------------------


def cmd_label(args, reporter: Reporter) -> int:
    """Label units good / noise / mua / non_soma from an existing metrics.csv.

    This is the fast threshold-based labeller (``bombcell_core``), not the full
    py_bombcell run. It writes ``bombcell_labels.csv`` and force-syncs the phy
    ``cluster_group.tsv`` so the labels show up immediately in phy.
    """
    from ..bombcell_core import run_bombcell_on_folder_with_thresholds

    folder = resolve_ks_folder(args.ks_folder)
    thresholds = load_json_file(args.thresholds) if args.thresholds else None
    result = run_bombcell_on_folder_with_thresholds(str(folder), thresholds=thresholds)
    reporter.emit(
        result,
        text=[
            f"Labelled {result['n_units']} unit(s) -> {result['output']}",
            "counts: " + ", ".join(f"{k}={v}" for k, v in sorted(result["counts"].items())),
        ],
    )
    return 0


def cmd_thresholds(args, reporter: Reporter) -> int:
    """Print the default thresholds used by ``curate label``."""
    from ..bombcell_core import bombcell_get_default_thresholds

    thresholds = bombcell_get_default_thresholds()
    if args.save:
        reporter.log(f"Wrote {write_json_file(args.save, thresholds)}")
    reporter.emit(thresholds)
    return 0


def cmd_sync_phy(args, reporter: Reporter) -> int:
    """Write a phy ``cluster_group.tsv`` from the best available label source."""
    from ..bombcell_core import sync_phy_cluster_group

    folder = resolve_ks_folder(args.ks_folder)
    result = sync_phy_cluster_group(folder, force=args.force)
    reporter.emit(result)
    return 0


def cmd_plugin(args, reporter: Reporter) -> int:
    """Install or refresh the bundled phy plugins without launching phy."""
    from ..phy_integration import ensure_phy_short_isi_plugin

    status = ensure_phy_short_isi_plugin(Path(args.phy_home).expanduser() if args.phy_home else None)
    reporter.emit(status)
    return 0


# ---------------------------------------------------------------------------
# Parser wiring
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SLAy (automatic detection of oversplit units)
# ---------------------------------------------------------------------------


def _slay_settings(args) -> Dict[str, Any]:
    """Resolve SLAy settings: defaults < GUI settings < --settings file < --set < --apply.

    Unknown names fail loudly, so a typo never silently runs the defaults.
    """
    import json

    from ..slay_runner import normalize_slay_settings, slay_setting_keys, slay_settings_from_json

    values: Dict[str, Any] = {}
    if not getattr(args, "no_saved_settings", False):
        from ._common import open_settings, setting_str

        values.update(slay_settings_from_json(setting_str(open_settings(), "slay/settings_json", "")))
    overrides: Dict[str, Any] = {}
    if getattr(args, "settings", None):
        overrides.update(load_json_file(args.settings))
    for item in getattr(args, "set", None) or []:
        if "=" not in item:
            raise CommandError(f"--set expects name=value, got {item!r}")
        name, _, raw = item.partition("=")
        try:
            overrides[name.strip()] = json.loads(raw)
        except ValueError:
            overrides[name.strip()] = raw
    unknown = sorted(set(overrides) - set(slay_setting_keys()))
    if unknown:
        raise CommandError(
            "Unknown SLAy settings: " + ", ".join(unknown)
            + ". Run 'neuropyguin curate slay-settings' to list valid keys."
        )
    values.update(overrides)
    if getattr(args, "apply", False):
        values["action"] = "apply"
    return normalize_slay_settings(values)


def _slay_python(args) -> str | None:
    """Interpreter from --python, else the one chosen in the GUI, else discovery."""
    if getattr(args, "python", None):
        return str(args.python)
    if getattr(args, "no_saved_settings", False):
        return None
    from ._common import open_settings, setting_str

    return setting_str(open_settings(), "slay/python", "") or None


def cmd_slay(args, reporter: Reporter) -> int:
    """Run SLAy on one or more Kilosort folders (suggest, or apply with --apply)."""
    from ..slay_runner import describe_slay_settings, refresh_bombcell_after_relabel, run_slay_on_folder

    folders = _resolve_folders(args.ks_folders, reporter)
    settings = _slay_settings(args)
    python = _slay_python(args)
    reporter.log(f"SLAy on {len(folders)} folder(s): {describe_slay_settings(settings)}")

    results: List[Dict[str, Any]] = []
    for folder in folders:
        try:
            payload = run_slay_on_folder(str(folder), settings, log_cb=reporter.log, python=python)
        except Exception as exc:  # noqa: BLE001 - one failure must not stop the batch
            reporter.warn(f"SLAy failed on {folder}: {exc}")
            results.append({"ok": False, "ks_folder": str(folder), "error": str(exc)})
            continue
        applied = payload.get("applied") or {}
        if applied.get("n_groups") and not args.no_bombcell_refresh:
            try:
                refresh_bombcell_after_relabel(str(folder), log_cb=reporter.log)
            except Exception as exc:  # noqa: BLE001
                reporter.warn(f"py_bombcell refresh failed on {folder}: {exc}")
        payload.pop("settings", None)
        results.append(payload)

    rows = [
        {
            "status": "ok" if r.get("ok") else "failed",
            "groups": r.get("n_merge_groups", ""),
            "units": r.get("n_units_in_groups", ""),
            "applied": "yes" if r.get("applied") else ("" if not r.get("ok") else "no"),
            "folder": r.get("ks_folder", ""),
            "detail": r.get("error") or r.get("note") or "",
        }
        for r in results
    ]
    failed = sum(1 for r in results if not r.get("ok"))
    reporter.emit(
        {"results": results, "summary": {"total": len(results), "failed": failed}},
        text=format_table(rows, ["status", "groups", "units", "applied", "folder", "detail"]),
    )
    return 1 if failed else 0


def cmd_slay_apply(args, reporter: Reporter) -> int:
    """Apply saved SLAy proposals (all, or the chosen group ids) like a phy merge."""
    import pandas as pd

    from ..slay_runner import apply_slay_merges, refresh_bombcell_after_relabel, slay_output_dir

    folder = resolve_ks_folder(args.ks_folder)
    table = slay_output_dir(folder) / "slay_merge_groups.csv"
    if not table.is_file():
        raise CommandError(f"No SLAy proposals in {folder}. Run 'neuropyguin curate slay' first.")
    frame = pd.read_csv(table)
    by_id = {
        int(row.group_id): [int(u) for u in str(row.unit_ids).split(";") if u.strip()]
        for row in frame.itertuples()
    }
    if args.groups:
        wanted = [int(x) for x in str(args.groups).replace("G", "").replace("g", "").split(",") if x.strip()]
        missing = [g for g in wanted if g not in by_id]
        if missing:
            raise CommandError(f"Unknown group id(s): {missing}. Available: {sorted(by_id)}")
        groups = [by_id[g] for g in wanted]
    else:
        groups = list(by_id.values())
    if not groups:
        reporter.log("No merge groups to apply.")
        reporter.emit({"ok": True, "n_groups": 0})
        return 0
    censor_ms = float(args.censor_ms) if args.censor_ms is not None else float(_slay_settings(args)["censor_ms"])
    result = run_with_reporter(
        reporter,
        f"Applying {len(groups)} SLAy merge group(s) in {folder}",
        lambda: apply_slay_merges(str(folder), groups, censor_ms=censor_ms, log_cb=reporter.log),
    )
    if not args.no_bombcell_refresh:
        try:
            refresh_bombcell_after_relabel(str(folder), log_cb=reporter.log)
        except Exception as exc:  # noqa: BLE001
            reporter.warn(f"py_bombcell refresh failed: {exc}")
    reporter.emit(result)
    return 0


def cmd_slay_undo(args, reporter: Reporter) -> int:
    """Restore the files saved before ``slay-apply`` (or an apply-mode run)."""
    from ..slay_runner import refresh_bombcell_after_relabel, undo_slay_merges

    folder = resolve_ks_folder(args.ks_folder)
    result = run_with_reporter(
        reporter,
        f"Undoing SLAy merges in {folder}",
        lambda: undo_slay_merges(str(folder), force=args.force, log_cb=reporter.log),
    )
    if not args.no_bombcell_refresh:
        try:
            refresh_bombcell_after_relabel(str(folder), log_cb=reporter.log)
        except Exception as exc:  # noqa: BLE001
            reporter.warn(f"py_bombcell refresh failed: {exc}")
    reporter.emit(result)
    return 0


def cmd_slay_summary(args, reporter: Reporter) -> int:
    """Report saved SLAy results: run parameters and the proposed merge groups."""
    import pandas as pd

    from ..slay_runner import slay_output_dir, summarize_slay_results

    folder = resolve_ks_folder(args.ks_folder)
    summary = summarize_slay_results(folder)
    if not summary["has_results"]:
        raise CommandError(f"No SLAy results in {folder}.")
    if args.brief:
        summary.pop("manifest", None)
    table = slay_output_dir(folder) / "slay_merge_groups.csv"
    frame = pd.read_csv(table) if table.is_file() else pd.DataFrame()
    summary["groups"] = frame.to_dict(orient="records")
    params = summary.get("merge_parameters") or {}
    text = [
        f"Folder      : {folder}",
        f"Run         : {summary['finished_at']} ({summary.get('similarity_type', '?')} similarity)",
        f"Parameters  : k1={params.get('k1', '?')}, k2={params.get('k2', '?')}, "
        f"threshold={params.get('merge_threshold', '?')}",
        f"Proposals   : {summary['n_merge_groups']} group(s), {summary['n_units_in_groups']} of "
        f"{summary['n_units_analyzed']} units",
        f"Applied     : {summary['applied_at'] or 'no'}",
        "",
    ]
    rows = [
        {
            "group": f"G{int(r['group_id'])}",
            "units": str(r["unit_ids"]).replace(";", "+"),
            "spikes": r["n_spikes"],
            "score": f"{float(r['min_final_metric']):.2f}",
            "similarity": f"{float(r['mean_similarity']):.2f}",
            "ccg": f"{float(r['mean_ccg_metric']):.2f}",
            "refractory": f"{float(r['max_refractory_penalty']):.2f}",
        }
        for r in summary["groups"]
    ]
    text += format_table(rows, ["group", "units", "spikes", "score", "similarity", "ccg", "refractory"])
    reporter.emit(summary, text=text)
    return 0


def cmd_slay_settings(args, reporter: Reporter) -> int:
    """Print the effective SLAy settings and the accepted choices."""
    from ..slay_runner import SLAY_CHOICES, slay_default_settings

    effective = _slay_settings(args) if not args.defaults else slay_default_settings()
    if args.save:
        reporter.log(f"Wrote {write_json_file(args.save, effective)}")
    payload = {"settings": effective, "choices": {k: list(v) for k, v in SLAY_CHOICES.items()}}
    reporter.emit(payload)
    return 0


def cmd_slay_setup(args, reporter: Reporter) -> int:
    """Create, repair or check the separate SLAy Python environment."""
    import threading

    from ..slay_env import describe_slay_environment, probe_slay_python, run_slay_env_setup

    if args.check:
        status = describe_slay_environment(_slay_python(args))
        if status["found"]:
            reporter.log(f"Probing {status['python']} (imports torch)...")
            status["probe"] = probe_slay_python(str(status["python"]))
        reporter.emit(status)
        return 0 if status["found"] and (status.get("probe") or {}).get("ok") else 1

    cancel = threading.Event()
    try:
        result = run_slay_env_setup(args.torch, log_cb=reporter.log, cancel_event=cancel)
    except KeyboardInterrupt:
        cancel.set()
        raise CommandError("SLAy setup interrupted.")
    reporter.emit(result)
    return 0 if result.get("ok") else 1


def register(subparsers) -> None:
    """Attach the ``curate`` command group to the top level parser."""
    group = subparsers.add_parser(
        "curate",
        help="Phy, py_bombcell and unit labelling for sorted folders.",
        description="Curation tab equivalents: launch phy, run py_bombcell quality metrics, "
        "read saved labels, and apply the threshold-based labeller.",
    )
    commands = group.add_subparsers(dest="command", required=True)

    p = commands.add_parser("phy", help="Launch phy's template GUI on a sorted folder.")
    p.add_argument("ks_folder", help="Kilosort output folder (or a parent of it).")
    p.add_argument("--wait", action="store_true", help="Block until phy exits and forward its status.")
    p.add_argument("--no-plugin", action="store_true", help="Do not install the NeuroPyGuiN phy plugins.")
    p.add_argument("--no-sync", action="store_true", help="Do not refresh cluster_group.tsv first.")
    p.add_argument("--print-command", action="store_true", help="Print the phy command instead of running it.")
    p.set_defaults(func=cmd_phy)

    p = commands.add_parser("bombcell", help="Run py_bombcell quality metrics on one or more folders.")
    p.add_argument("ks_folders", nargs="+", help="One or more Kilosort output folders.")
    p.add_argument("--force", action="store_true", help="Recompute even when cached metrics match.")
    p.add_argument("--extract-raw", action="store_true", help="Extract raw waveforms for SNR (slower).")
    p.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    p.add_argument("--settings", metavar="PATH", help="JSON file with py_bombcell parameter overrides.")
    p.add_argument("--set", action="append", metavar="NAME=VALUE", help="Single parameter override. Repeatable.")
    p.set_defaults(func=cmd_bombcell)

    p = commands.add_parser("bombcell-settings", help="Show the default py_bombcell parameters.")
    p.add_argument("--save", metavar="PATH", help="Write the defaults to a JSON file.")
    p.set_defaults(func=cmd_bombcell_settings)

    p = commands.add_parser("bombcell-summary", help="Report saved py_bombcell results for a folder.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--brief", action="store_true", help="Omit the full manifest from the output.")
    p.set_defaults(func=cmd_bombcell_summary)

    p = commands.add_parser("bombcell-gui", help="Open the interactive BombCell review GUI.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.set_defaults(func=cmd_bombcell_gui)

    p = commands.add_parser("labels", help="Print the saved py_bombcell unit labels.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--limit", type=int, default=25, help="Rows to show in text mode (default: 25).")
    p.add_argument("--output", metavar="PATH", help="Write the full label table to a CSV file.")
    p.set_defaults(func=cmd_bombcell_labels)

    p = commands.add_parser("figures", help="Locate the py_bombcell figure folder.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--open", action="store_true", help="Also open the folder in the file manager.")
    p.set_defaults(func=cmd_figures)

    p = commands.add_parser("label", help="Label units from metrics.csv using min/max thresholds.")
    p.add_argument("ks_folder", help="Kilosort output folder containing metrics.csv.")
    p.add_argument("--thresholds", metavar="PATH", help="JSON file with threshold overrides.")
    p.set_defaults(func=cmd_label)

    p = commands.add_parser("thresholds", help="Show the default labelling thresholds.")
    p.add_argument("--save", metavar="PATH", help="Write the thresholds to a JSON file.")
    p.set_defaults(func=cmd_thresholds)

    p = commands.add_parser("sync-phy", help="Write cluster_group.tsv from the best label source.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--force", action="store_true", help="Overwrite an existing cluster_group.tsv.")
    p.set_defaults(func=cmd_sync_phy)

    p = commands.add_parser("install-phy-plugin", help="Install or refresh the bundled phy plugins.")
    p.add_argument("--phy-home", help="Override the phy home directory.")
    p.set_defaults(func=cmd_plugin)

    # -- SLAy -----------------------------------------------------------------
    def slay_settings_args(parser) -> None:
        parser.add_argument("--settings", metavar="PATH", help="JSON file with SLAy setting overrides.")
        parser.add_argument("--set", action="append", metavar="NAME=VALUE", help="Single setting override. Repeatable.")
        parser.add_argument(
            "--no-saved-settings", action="store_true", help="Ignore the SLAy settings saved by the GUI."
        )

    p = commands.add_parser(
        "slay",
        help="Detect oversplit units with SLAy and propose (or apply) merges.",
        description="Runs SLAy in its own Python environment. Writes slay/ outputs (CSV, figures, manifest) "
        "and a slay_group column for phy. Nothing is relabelled unless --apply (or action=apply) is given.",
    )
    p.add_argument("ks_folders", nargs="+", help="One or more Kilosort output folders.")
    slay_settings_args(p)
    p.add_argument("--apply", action="store_true", help="Apply the merges after the run (backup first, undoable).")
    p.add_argument("--python", help="Python executable of the SLAy environment.")
    p.add_argument("--no-bombcell-refresh", action="store_true", help="Do not recompute py_bombcell after applying.")
    p.set_defaults(func=cmd_slay)

    p = commands.add_parser("slay-apply", help="Apply saved SLAy proposals like a phy merge.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--groups", help="Comma-separated group ids to apply (default: all), e.g. 1,3 or G1,G3.")
    p.add_argument("--censor-ms", type=float, help="Duplicate-spike window inside merged units (ms).")
    slay_settings_args(p)
    p.add_argument("--no-bombcell-refresh", action="store_true", help="Do not recompute py_bombcell afterwards.")
    p.set_defaults(func=cmd_slay_apply)

    p = commands.add_parser("slay-undo", help="Restore the files saved before SLAy merges were applied.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--force", action="store_true", help="Undo even if phy saved edits after the apply.")
    p.add_argument("--no-bombcell-refresh", action="store_true", help="Do not recompute py_bombcell afterwards.")
    p.set_defaults(func=cmd_slay_undo)

    p = commands.add_parser("slay-summary", help="Report saved SLAy results for a folder.")
    p.add_argument("ks_folder", help="Kilosort output folder.")
    p.add_argument("--brief", action="store_true", help="Omit the full manifest from the output.")
    p.set_defaults(func=cmd_slay_summary)

    p = commands.add_parser("slay-settings", help="Show the effective SLAy settings and valid choices.")
    slay_settings_args(p)
    p.add_argument("--defaults", action="store_true", help="Show SLAy's defaults instead of the effective values.")
    p.add_argument("--save", metavar="PATH", help="Write the settings to a JSON file (usable with --settings).")
    p.set_defaults(func=cmd_slay_settings)

    p = commands.add_parser("slay-setup", help="Create, repair or check the SLAy Python environment.")
    p.add_argument(
        "--torch",
        choices=["cu128", "cu126", "cu130", "cpu"],
        help="PyTorch build (default: cu128 when an NVIDIA GPU answers, else cpu).",
    )
    p.add_argument("--check", action="store_true", help="Only report whether a working environment exists.")
    p.add_argument("--python", help="Python executable to check instead of discovery.")
    p.set_defaults(func=cmd_slay_setup)
