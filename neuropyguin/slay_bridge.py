"""SLAy worker, executed inside the isolated SLAy environment (Python 3.11).

Launched by :mod:`neuropyguin.slay_runner` as::

    <slay-env>/python -u -m neuropyguin.slay_bridge <request.json> <result.json>

It must stay self-contained: it imports nothing else from ``neuropyguin`` (the
main package pulls Qt, which the SLAy env does not have). Everything it needs
about the sort arrives in ``request.json``; everything it learns leaves in
``result.json`` plus two ``.npz`` files. The recording and the Kilosort folder
are only read, never written.

Steps
-----
1. Rebuild the recording exactly as Kilosort saw it: the raw binary, the
   ``channel_map`` subset, the probe positions and (when known) the uV gain.
   Optionally bandpass / median-reference an *in-memory* analysis copy.
2. Build the sorting from ``spike_times.npy`` / ``spike_clusters.npy`` for the
   selected units only (noise and MUA are excluded upstream by default).
3. Create a sparse SortingAnalyzer (closest channels, as SLAy requires) and
   compute random_spikes, waveforms, templates, noise_levels, correlograms.
4. Run SLAy's pipeline (similarity, CCG metric, refractory penalty, automatic
   or manual merge parameters, greedy multi-way grouping). This replicates
   ``slay.compute_slay_merges`` step for step with SLAy's own functions, so the
   automatic-parameter diagnostics (fraction merged vs recall) can be saved.
5. Save the pairwise matrices and per-group review data (dense templates on
   shared channels, auto/cross-correlograms).

Every failure is caught and written to ``result.json`` as ``error`` so the
caller can report it instead of guessing from an exit code.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path


def _log(message: str) -> None:
    """Print a progress line the runner forwards to the GUI log."""
    print(message, flush=True)


def _json_default(value):
    """Make numpy scalars/arrays JSON serialisable."""
    import numpy as np

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_result(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


# ---------------------------------------------------------------------------
# Recording, sorting, analyzer
# ---------------------------------------------------------------------------


def build_recording(spec: dict):
    """Return the SpikeInterface recording Kilosort sorted, plus its provenance."""
    import numpy as np
    import spikeinterface.core as sc

    gain = spec.get("gain_to_uV")
    recording = sc.read_binary(
        spec["dat_path"],
        sampling_frequency=float(spec["sample_rate"]),
        dtype=str(spec["dtype"]),
        num_channels=int(spec["n_channels_dat"]),
        file_offset=int(spec.get("offset", 0) or 0),
        gain_to_uV=float(gain) if gain else None,
        offset_to_uV=0.0 if gain else None,
        is_filtered=spec.get("preprocess") == "none",
    )
    channel_map = np.asarray(spec["channel_map"], dtype=int)
    all_ids = recording.get_channel_ids()
    recording = recording.select_channels(channel_ids=all_ids[channel_map])
    positions = np.asarray(spec["channel_positions"], dtype=float)[:, :2]
    recording.set_dummy_probe_from_locations(positions, shape="square", shape_params={"width": 12})

    mode = spec.get("preprocess", "none")
    if mode in {"bandpass", "bandpass_cmr"}:
        import spikeinterface.preprocessing as spre

        lo, hi = spec.get("bandpass_hz", [300.0, 6000.0])
        hi = min(float(hi), 0.45 * float(spec["sample_rate"]))
        recording = spre.bandpass_filter(recording, freq_min=float(lo), freq_max=hi)
        if mode == "bandpass_cmr":
            recording = spre.common_reference(recording, reference="global", operator="median")
    return recording


def build_sorting(ks_folder: Path, unit_ids, sampling_frequency: float):
    """Return a NumpySorting with only ``unit_ids`` and their spike counts."""
    import numpy as np
    import spikeinterface.core as sc

    times = np.load(ks_folder / "spike_times.npy").ravel().astype(np.int64)
    clusters = np.load(ks_folder / "spike_clusters.npy").ravel().astype(np.int64)
    if times.size != clusters.size:
        raise ValueError("spike_times.npy and spike_clusters.npy differ in length.")
    wanted = np.asarray(sorted(int(u) for u in unit_ids), dtype=np.int64)
    keep = np.isin(clusters, wanted)
    times, clusters = times[keep], clusters[keep]
    order = np.argsort(times, kind="stable")
    times, clusters = times[order], clusters[order]
    present = np.unique(clusters)
    sorting = sc.NumpySorting.from_samples_and_labels([times], [clusters], sampling_frequency, unit_ids=present)
    counts = {int(u): int(n) for u, n in zip(*np.unique(clusters, return_counts=True))}
    return sorting, counts


def build_analyzer(recording, sorting, request: dict, settings: dict):
    """Create the sparse analyzer and compute every extension SLAy reads."""
    import spikeinterface.core as sc

    folder = request.get("analyzer_folder") or None
    analyzer = sc.create_sorting_analyzer(
        sorting,
        recording,
        format="binary_folder" if folder else "memory",
        folder=folder,
        sparse=True,
        sparsity_kwargs={"method": "closest_channels", "num_channels": int(settings["num_channels"])},
        return_in_uV=bool(request["recording"].get("gain_to_uV")),
        overwrite=True,
        seed=int(settings["seed"]),
    )
    _log("[slay] extensions: random_spikes")
    analyzer.compute(
        "random_spikes",
        method="uniform",
        max_spikes_per_unit=int(settings["max_spikes_per_unit"]),
        seed=int(settings["seed"]),
    )
    _log("[slay] extensions: waveforms + templates (reads the binary)")
    analyzer.compute("waveforms", ms_before=float(settings["ms_before"]), ms_after=float(settings["ms_after"]))
    analyzer.compute("templates", ms_before=float(settings["ms_before"]), ms_after=float(settings["ms_after"]))
    _log("[slay] extensions: noise_levels")
    analyzer.compute("noise_levels", random_slices_kwargs={"seed": int(settings["seed"])})
    _log("[slay] extensions: correlograms")
    analyzer.compute(
        "correlograms",
        window_ms=float(settings["ccg_window_ms"]),
        bin_ms=float(settings["ccg_bin_ms"]),
    )
    return analyzer


def peak_locations(analyzer):
    """Peak channel position per unit, with SLAy's own definition (template ptp)."""
    import numpy as np

    templates = analyzer.get_extension("templates").get_templates()
    ptp = np.max(templates, axis=1) - np.min(templates, axis=1)
    peak = np.argmax(ptp, axis=1)
    return analyzer.get_channel_locations()[peak], ptp.max(axis=1)


# ---------------------------------------------------------------------------
# SLAy proper
# ---------------------------------------------------------------------------


def run_slay(analyzer, request: dict, settings: dict) -> dict:
    """Run SLAy and return merges, matrices and parameter diagnostics.

    Mirrors ``slay.compute_slay_merges`` (pinned 0.1.0b1): compute the three
    metric matrices, choose parameters (auto or manual), combine, group.
    """
    import numpy as np
    from slay import AE, autoselect_merge_parameters, compute_final_metric, find_merges, train_autoencoder
    from slay.algorithm import _compute_slay_metrics

    similarity_type = str(settings["similarity_type"])
    autoencoder_params = {"num_channels": int(settings["num_channels"])}
    correlogram_params = {"window_ms": float(settings["ccg_window_ms"]), "bin_ms": float(settings["ccg_bin_ms"])}
    model_path = str(request["model_path"])
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    reused_model = (
        similarity_type == "autoencoder"
        and Path(model_path).is_file()
        and not bool(settings["retrain_autoencoder"])
    )
    timings = {}

    t0 = time.monotonic()
    _log(
        "[slay] metrics: "
        + ("reusing autoencoder " + model_path if reused_model else f"{similarity_type} similarity")
    )
    similarity, ccg_metric, refractory_penalty = _compute_slay_metrics(
        analyzer,
        autoencoder_params,
        AE,
        train_autoencoder,
        float(settings["similarity_threshold"]),
        bool(settings["retrain_autoencoder"]),
        model_path,
        correlogram_params,
        float(settings["maximum_contamination"]),
        similarity_type,
    )
    timings["metrics"] = round(time.monotonic() - t0, 2)

    diagnostics = {}
    manual = {
        "k1": float(settings["k1"]),
        "k2": float(settings["k2"]),
        "merge_threshold": float(settings["merge_threshold"]),
    }
    if settings["parameter_mode"] == "auto":
        n_splittable = sum(
            1 for u in analyzer.unit_ids if len(analyzer.sorting.get_unit_spike_train(u)) >= 1000
        )
        if n_splittable < 4:
            params = manual
            source = (
                f"manual fallback: automatic selection needs units with >= 1000 spikes "
                f"(found {n_splittable}, need 4)"
            )
            _log(f"[slay] warning: {source}")
        else:
            t1 = time.monotonic()
            _log(f"[slay] automatic parameter selection on artificial splits ({n_splittable} splittable units)")
            try:
                chosen, combos, _split_analyzer, split_ids, split_types = autoselect_merge_parameters(
                    analyzer,
                    float(settings["splitting_probability"]),
                    similarity_type,
                    AE,
                    autoencoder_params,
                    model_path,
                    float(settings["similarity_threshold"]),
                    correlogram_params,
                    float(settings["maximum_contamination"]),
                )
                params = {k: float(chosen[k]) for k in ("k1", "k2", "merge_threshold")}
                source = "auto"
                diagnostics = {
                    "n_artificial_splits": len(split_ids),
                    "split_types": {str(k): str(v) for k, v in split_types.items()},
                    "parameter_grid": [
                        {k: float(v) for k, v in combo.items() if isinstance(v, (int, float, np.floating))}
                        for combo in combos
                    ],
                }
            except Exception as exc:  # noqa: BLE001 - keep the run, report the fallback
                params = manual
                source = f"manual fallback: automatic selection failed ({exc})"
                _log(f"[slay] warning: {source}")
            timings["autoselect"] = round(time.monotonic() - t1, 2)
    else:
        params = manual
        source = "manual"
    _log(f"[slay] parameters ({source}): k1={params['k1']:g} k2={params['k2']:g} threshold={params['merge_threshold']:g}")

    final_metric = compute_final_metric(similarity, ccg_metric, refractory_penalty, params)
    merges = find_merges(
        analyzer, final_metric, params["merge_threshold"], max_distance=float(settings["max_distance_um"])
    )
    return {
        "merges": [[int(u) for u in group] for group in merges],
        "matrices": {
            "similarity": np.asarray(similarity, dtype=np.float32),
            "ccg_metric": np.asarray(ccg_metric, dtype=np.float32),
            "refractory_penalty": np.asarray(refractory_penalty, dtype=np.float32),
            "final_metric": np.asarray(final_metric, dtype=np.float32),
        },
        "merge_parameters": params,
        "parameters_source": source,
        "diagnostics": diagnostics,
        "timings": timings,
        "reused_model": reused_model,
    }


# ---------------------------------------------------------------------------
# Review cards (data for the per-group figures)
# ---------------------------------------------------------------------------


def save_cards(path: Path, analyzer, recording, merges, settings: dict, n_card_channels: int = 8) -> None:
    """Save, per merge group, dense member templates on shared channels + CCGs.

    Templates come straight from the (analysis-copy) traces at up to 150 random
    spikes per member, read on the channels nearest the group centroid, so every
    member is drawn on the same channels even when their sparse masks differ.
    """
    import numpy as np

    rng = np.random.default_rng(int(settings["seed"]))
    unit_ids = list(analyzer.unit_ids)
    index_of = {int(u): i for i, u in enumerate(unit_ids)}
    locations = analyzer.get_channel_locations()
    peaks, _ = peak_locations(analyzer)
    fs = recording.get_sampling_frequency()
    nbefore = int(round(float(settings["ms_before"]) * fs / 1000))
    nafter = int(round(float(settings["ms_after"]) * fs / 1000))
    n_total = recording.get_num_samples()
    channel_ids = recording.get_channel_ids()
    in_uV = recording.has_scaleable_traces()

    ccg_ext = analyzer.get_extension("correlograms")
    ccgs, bins = ccg_ext.get_data()
    arrays = {"ccg_bins_ms": np.asarray(bins, dtype=np.float32), "n_groups": np.asarray(len(merges))}
    for gid, group in enumerate(merges, start=1):
        members = sorted(int(u) for u in group)  # same order as the CSV / titles
        idx = [index_of[u] for u in members]
        centroid = peaks[idx].mean(axis=0)
        order = np.argsort(np.linalg.norm(locations - centroid, axis=1))[:n_card_channels]
        order = order[np.lexsort((locations[order, 0], locations[order, 1]))]
        templates = np.zeros((len(members), nbefore + nafter, len(order)), dtype=np.float32)
        for m, unit in enumerate(members):
            train = analyzer.sorting.get_unit_spike_train(unit)
            train = train[(train >= nbefore) & (train < n_total - nafter)]
            if train.size == 0:
                continue
            pick = np.sort(rng.choice(train, size=min(150, train.size), replace=False))
            acc = np.zeros((nbefore + nafter, len(order)), dtype=np.float64)
            for t in pick:
                acc += recording.get_traces(
                    start_frame=int(t - nbefore),
                    end_frame=int(t + nafter),
                    channel_ids=channel_ids[order],
                    return_in_uV=in_uV,
                )
            templates[m] = (acc / pick.size).astype(np.float32)
        arrays[f"g{gid}_units"] = np.asarray(members, dtype=np.int64)
        arrays[f"g{gid}_templates"] = templates
        arrays[f"g{gid}_channel_xy"] = locations[order].astype(np.float32)
        arrays[f"g{gid}_ccg"] = ccgs[np.ix_(idx, idx)].astype(np.float32)
    arrays["templates_in_uV"] = np.asarray(bool(in_uV))
    np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for package in ("slay", "spikeinterface", "torch", "numpy", "scikit-learn"):
        try:
            out[package] = md.version(package)
        except Exception:  # noqa: BLE001
            out[package] = "?"
    return out


def main(argv) -> int:
    if len(argv) != 3:
        print("usage: python -m neuropyguin.slay_bridge <request.json> <result.json>", file=sys.stderr)
        return 2
    request_path, result_path = Path(argv[1]), Path(argv[2])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    settings = request["settings"]
    result = {"ok": False, "error": None, "traceback": None}
    started = time.monotonic()
    try:
        # Device must be decided before torch is imported anywhere.
        if settings.get("device") == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import numpy as np
        import torch
        import spikeinterface.core as sc

        if settings.get("device") == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch sees no GPU in the SLAy environment.")
        seed = int(settings.get("seed", 0))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        result["device"] = device
        result["versions"] = _versions()
        _log(f"[slay] SLAy {result['versions']['slay']} | SpikeInterface {result['versions']['spikeinterface']} | device {device}")

        sc.set_global_job_kwargs(n_jobs=int(request.get("n_jobs", 1)), chunk_duration="1s", progress_bar=True)
        timings = {}

        t = time.monotonic()
        recording = build_recording(request["recording"])
        sorting, spike_counts = build_sorting(
            Path(request["ks_folder"]), request["unit_ids"], recording.get_sampling_frequency()
        )
        _log(f"[slay] {sorting.get_num_units()} units, {sum(spike_counts.values())} spikes, {recording.get_num_channels()} channels")
        analyzer = build_analyzer(recording, sorting, request, settings)
        timings["analyzer"] = round(time.monotonic() - t, 2)

        slay_out = run_slay(analyzer, request, settings)
        timings.update(slay_out["timings"])

        peaks, amplitude = peak_locations(analyzer)
        np.savez_compressed(
            request["metrics_npz"],
            unit_ids=np.asarray(analyzer.unit_ids, dtype=np.int64),
            peak_locations=np.asarray(peaks, dtype=np.float32),
            peak_amplitude=np.asarray(amplitude, dtype=np.float32),
            **slay_out["matrices"],
        )
        t = time.monotonic()
        if slay_out["merges"]:
            _log(f"[slay] drawing data for {len(slay_out['merges'])} merge group(s)")
            save_cards(Path(request["cards_npz"]), analyzer, recording, slay_out["merges"], settings)
        elif Path(request["cards_npz"]).exists():
            Path(request["cards_npz"]).unlink()
        timings["cards"] = round(time.monotonic() - t, 2)
        timings["total"] = round(time.monotonic() - started, 2)

        result.update(
            {
                "ok": True,
                "merges": slay_out["merges"],
                "merge_parameters": slay_out["merge_parameters"],
                "parameters_source": slay_out["parameters_source"],
                "diagnostics": slay_out["diagnostics"],
                "reused_model": slay_out["reused_model"],
                "model_path": request["model_path"] if settings["similarity_type"] == "autoencoder" else "",
                "unit_ids": [int(u) for u in analyzer.unit_ids],
                "spike_counts": spike_counts,
                "timings_s": timings,
            }
        )
        _log(f"[slay] {len(slay_out['merges'])} merge group(s) found in {timings['total']:.0f} s")
    except Exception as exc:  # noqa: BLE001 - always report, never die silently
        result["ok"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        print(result["traceback"], flush=True)
    _write_result(result_path, result)
    return 0 if result["ok"] else 1


# The guard matters on Windows: SpikeInterface's process pool uses "spawn",
# which re-imports this module in every worker.
if __name__ == "__main__":
    sys.exit(main(sys.argv))
