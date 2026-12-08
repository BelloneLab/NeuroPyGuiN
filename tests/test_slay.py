"""Tests for the SLAy integration (runner, env discovery, figures, CLI, GUI page).

Everything here runs without the SLAy environment: the SLAy-side work is
replaced by small hand-made result files. The one end-to-end test that really
runs SLAy is opt-in (``NPG_SLAY_INTEGRATION=1``) because it needs the separate
Python 3.11 environment and takes a few minutes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuropyguin import slay_env as se
from neuropyguin import slay_runner as sr

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _make_ks(tmp_path: Path, clusters, times, *, fs: float = 30000.0, labels=None, n_templates=None) -> Path:
    """Write the smallest phy folder the runner functions need."""
    ks = tmp_path / "ks"
    ks.mkdir()
    clusters = np.asarray(clusters, dtype=np.int32)
    np.save(ks / "spike_times.npy", np.asarray(times, dtype=np.uint64))
    np.save(ks / "spike_clusters.npy", clusters)
    np.save(ks / "spike_templates.npy", clusters.copy())
    n_templates = n_templates or int(clusters.max()) + 1
    np.save(ks / "templates.npy", np.zeros((n_templates, 4, 2), dtype=np.float32))
    (ks / "params.py").write_text(
        "dat_path = 'rec.imec0.ap.bin'\nn_channels_dat = 2\ndtype = 'int16'\noffset = 0\n"
        f"sample_rate = {fs}\nhp_filtered = False\n",
        encoding="utf-8",
    )
    if labels:
        rows = "".join(f"{cid}\t{lab}\n" for cid, lab in sorted(labels.items()))
        (ks / "cluster_group.tsv").write_text("cluster_id\tgroup\n" + rows, encoding="utf-8")
    return ks


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_normalize_settings_clamps_coerces_and_drops_unknown() -> None:
    s = sr.normalize_slay_settings(
        {
            "merge_threshold": 7,  # above the [0, 1] bound
            "num_channels": "12.6",  # int key given as text
            "similarity_type": "L2",  # case-insensitive choice
            "action": "delete-everything",  # invalid choice -> default
            "keep_analyzer": "yes",
            "not_a_setting": 1,
            "k1": float("nan"),  # non-finite -> keep default
        }
    )
    assert s["merge_threshold"] == 1.0
    assert s["num_channels"] == 13 and isinstance(s["num_channels"], int)
    assert s["similarity_type"] == "l2"
    assert s["action"] == "suggest"
    assert s["keep_analyzer"] is True
    assert "not_a_setting" not in s
    assert s["k1"] == sr.slay_default_settings()["k1"]


def test_bandpass_band_is_kept_ordered() -> None:
    s = sr.normalize_slay_settings({"bandpass_min_hz": 3000, "bandpass_max_hz": 1000})
    assert s["bandpass_max_hz"] > s["bandpass_min_hz"]


def test_corrupt_settings_blob_gives_defaults() -> None:
    assert sr.slay_settings_from_json("{not json") == sr.slay_default_settings()
    assert sr.slay_settings_from_json("[1, 2]") == sr.slay_default_settings()


# --------------------------------------------------------------------------- #
# Readers and decisions
# --------------------------------------------------------------------------- #


def test_read_phy_params_never_executes_and_keeps_raw_paths(tmp_path: Path) -> None:
    (tmp_path / "params.py").write_text(
        "dat_path = r'C:\\data\\run_g0_t0.imec0.ap.bin'\n"
        "n_channels_dat = 385\n"
        "import os\n"
        "os.remove('should_never_run')\n"
        "hp_filtered = True\n",
        encoding="utf-8",
    )
    params = sr.read_phy_params(tmp_path)
    assert params["dat_path"] == r"C:\data\run_g0_t0.imec0.ap.bin"
    assert params["n_channels_dat"] == 385
    assert params["hp_filtered"] is True


def test_spikeglx_uv_per_bit_for_np1_np2_and_explicit_gain() -> None:
    np1 = {
        "imAiRangeMax": "0.6",
        "imAiRangeMin": "-0.6",
        "imMaxInt": "512",
        "imDatPrb_type": "0",
        "imroTbl": "(0,384)(0 0 0 500 250 1)(1 0 0 500 250 1)",
    }
    assert sr.spikeglx_uv_per_bit(np1) == pytest.approx(2.34375)
    np2 = {"imAiRangeMax": "0.62", "imAiRangeMin": "-0.62", "imMaxInt": "8192", "imDatPrb_type": "21"}
    assert sr.spikeglx_uv_per_bit(np2) == pytest.approx(1e6 * 1.24 / (2 * 8192) / 80)
    explicit = dict(np1, imChan0apGain="1000")
    assert sr.spikeglx_uv_per_bit(explicit) == pytest.approx(2.34375 / 2)
    assert sr.spikeglx_uv_per_bit({}) is None


def test_decide_preprocess_evidence_order() -> None:
    raw = {"hp_filtered": False}
    assert sr.decide_preprocess("bandpass", meta={}, params=raw)[0] == "bandpass"
    assert sr.decide_preprocess("auto", meta={}, params=raw, hint="none")[0] == "none"
    catgt_meta = {"catGTCmdline0": "CatGT -apfilter=butter,12,300,10000"}
    assert sr.decide_preprocess("auto", meta=catgt_meta, params=raw)[0] == "none"
    assert sr.decide_preprocess("auto", meta={}, params={"hp_filtered": True})[0] == "none"
    choice, reason = sr.decide_preprocess("auto", meta={}, params=raw)
    assert choice == "bandpass_cmr" and "raw" in reason


def test_select_units_explains_every_exclusion(tmp_path: Path) -> None:
    clusters = [0] * 20 + [1] * 20 + [2] * 20 + [3] * 3 + [4] * 20
    times = np.arange(len(clusters)) * 100
    ks = _make_ks(tmp_path, clusters, times, labels={0: "good", 1: "noise", 2: "mua", 3: "good", 4: "good"})
    sel = sr.select_units(ks, {"unit_filter": "exclude_noise_mua", "label_source": "phy", "min_spikes": 10})
    assert sel["unit_ids"] == [0, 4]
    reasons = dict(zip(sel["table"]["unit_id"], sel["table"]["excluded_because"]))
    assert "noise" in reasons[1] and "mua" in reasons[2] and "3 spikes" in reasons[3]
    assert sel["label_source"] == "phy"


def test_select_units_without_labels_keeps_everything(tmp_path: Path) -> None:
    ks = _make_ks(tmp_path, [0] * 15 + [1] * 15, np.arange(30) * 50)
    sel = sr.select_units(ks, {"unit_filter": "good_only"})
    assert sel["label_source"] == "none" and sel["unit_filter"] == "all"
    assert sel["unit_ids"] == [0, 1]


def test_progress_markers_map_to_increasing_percentages() -> None:
    lines = ["[slay] SLAy 0.1.0b1", "[slay] metrics: 12 units", "[slay] 3 merge group(s) found"]
    values = [sr.slay_progress_from_line(line) for line in lines]
    assert values == sorted(values) and None not in values
    assert sr.slay_progress_from_line("unrelated chatter") is None


# --------------------------------------------------------------------------- #
# Applying and undoing merges
# --------------------------------------------------------------------------- #


def test_duplicate_mask_compares_with_the_last_kept_spike() -> None:
    times = np.array([0, 2, 3, 10, 11, 20])
    mask = sr._duplicate_mask(times, 5)
    assert mask.tolist() == [False, True, True, False, True, False]
    assert not sr._duplicate_mask(times, 0).any()


def _apply_fixture(tmp_path: Path) -> Path:
    # Units 0 and 1 are one neuron; one spike of unit 1 lands 2 samples after a
    # spike of unit 0 (a double detection at 30 kHz with a 5-sample window).
    t0 = np.arange(0, 3000, 300)
    t1 = np.arange(150, 3000, 300)
    t1[0] = t0[1] + 2
    t2 = np.arange(75, 3000, 300)
    times = np.concatenate([t0, t1, t2])
    clusters = np.concatenate([np.zeros(t0.size), np.ones(t1.size), np.full(t2.size, 2)]).astype(int)
    order = np.argsort(times, kind="stable")
    return _make_ks(
        tmp_path, clusters[order], times[order], labels={0: "good", 1: "good", 2: "mua"}, n_templates=10
    )


def test_apply_relabels_like_phy_and_undo_restores_bytes(tmp_path: Path) -> None:
    ks = _apply_fixture(tmp_path)
    before = {name: _sha(ks / name) for name in ("spike_clusters.npy", "cluster_group.tsv", "spike_times.npy")}
    n_unit0 = int(np.count_nonzero(np.load(ks / "spike_clusters.npy") == 0))
    n_unit1 = int(np.count_nonzero(np.load(ks / "spike_clusters.npy") == 1))

    result = sr.apply_slay_merges(ks, [[1, 0]], censor_ms=5 / 30)
    assert result["ok"] and result["n_groups"] == 1 and result["n_duplicates"] == 1

    clusters = np.load(ks / "spike_clusters.npy")
    applied = pd.read_csv(ks / "slay" / "slay_applied_merges.csv").iloc[0]
    merged, dup = int(applied["new_cluster_id"]), int(applied["duplicate_cluster_id"])
    assert merged >= 10  # above every template id, as phy and py_bombcell require
    assert not np.isin(clusters, [0, 1]).any()
    assert np.count_nonzero(clusters == merged) == n_unit0 + n_unit1 - 1
    assert np.count_nonzero(clusters == dup) == 1
    assert np.count_nonzero(clusters == 2) == 10  # bystander untouched
    labels = pd.read_csv(ks / "cluster_group.tsv", sep="\t").set_index("cluster_id")["group"].to_dict()
    assert labels[merged] == "good" and labels[dup] == "noise" and 0 not in labels and labels[2] == "mua"
    assert _sha(ks / "spike_times.npy") == before["spike_times.npy"]  # never rewritten

    with pytest.raises(RuntimeError):
        sr.apply_slay_merges(ks, [[0, 1]])  # already applied

    sr.undo_slay_merges(ks)
    for name in ("spike_clusters.npy", "cluster_group.tsv"):
        assert _sha(ks / name) == before[name]
    assert not sr.load_apply_state(ks)


def test_undo_refuses_after_a_later_phy_save_unless_forced(tmp_path: Path) -> None:
    ks = _apply_fixture(tmp_path)
    original = _sha(ks / "spike_clusters.npy")
    sr.apply_slay_merges(ks, [[0, 1]])
    clusters = np.load(ks / "spike_clusters.npy")
    clusters[0] = 99  # simulate a phy edit saved after the apply
    np.save(ks / "spike_clusters.npy", clusters)
    with pytest.raises(RuntimeError, match="changed after"):
        sr.undo_slay_merges(ks)
    sr.undo_slay_merges(ks, force=True)
    assert _sha(ks / "spike_clusters.npy") == original


def test_undo_accepts_a_dtype_only_rewrite_by_mean_waveforms(tmp_path: Path) -> None:
    """Mean Waveforms re-saves spike_clusters.npy as uint32 for C_Waves.

    When SLAy runs before it (a reordered pipeline), that rewrite keeps every
    cluster id, so Undo must still work without force.
    """
    ks = _apply_fixture(tmp_path)
    original = _sha(ks / "spike_clusters.npy")
    sr.apply_slay_merges(ks, [[0, 1]])
    clusters = np.load(ks / "spike_clusters.npy")
    np.save(ks / "spike_clusters.npy", clusters.astype(np.uint32 if clusters.dtype != np.uint32 else np.int64))
    sr.undo_slay_merges(ks)  # same ids, different bytes: allowed
    assert _sha(ks / "spike_clusters.npy") == original


def test_apply_rejects_overlapping_or_vanished_units(tmp_path: Path) -> None:
    ks = _apply_fixture(tmp_path)
    with pytest.raises(ValueError, match="more than one"):
        sr.apply_slay_merges(ks, [[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="no longer exist"):
        sr.apply_slay_merges(ks, [[0, 42]])
    assert not (ks / "slay" / "slay_apply_state.json").exists()


# --------------------------------------------------------------------------- #
# Outputs and figures from a hand-made SLAy result
# --------------------------------------------------------------------------- #


def _fake_run(tmp_path: Path) -> Path:
    """Write what the bridge would produce for 4 units (2 merges), then finalize."""
    clusters = np.repeat([0, 1, 2, 3], 40)
    times = np.sort(np.random.default_rng(0).choice(10**6, clusters.size, replace=False))
    ks = _make_ks(tmp_path, clusters, times, labels={0: "good", 1: "good", 2: "good", 3: "good"})
    out = sr.slay_output_dir(ks)
    out.mkdir()
    sim = np.array([[1, 0.95, 0.2, 0.1], [0.95, 1, 0.3, 0.1], [0.2, 0.3, 1, 0.9], [0.1, 0.1, 0.9, 1]])
    final = np.array([[0, 0.9, 0.1, 0.0], [0.9, 0, 0.1, 0.0], [0.1, 0.1, 0, 0.7], [0.0, 0.0, 0.7, 0]])
    np.savez(
        out / "slay_metrics.npz",
        unit_ids=np.arange(4),
        peak_locations=np.array([[0, 0], [0, 20], [16, 200], [16, 220]], dtype=float),
        similarity=sim,
        ccg_metric=final,
        refractory_penalty=np.zeros((4, 4)),
        final_metric=final,
    )
    # The bridge numbers groups in its own order: g1 = {2, 3}, g2 = {0, 1}.
    n_samples, n_ch, n_bins = 30, 8, 21
    xy = np.stack([np.repeat([0.0, 32.0], 4), np.tile(np.arange(4) * 20.0, 2)], axis=1).astype(np.float32)
    wave = -np.exp(-((np.arange(n_samples) - 10) ** 2) / 8.0)
    cards = {"ccg_bins_ms": np.linspace(-50, 50, n_bins), "n_groups": np.asarray(2), "templates_in_uV": np.asarray(True)}
    for gid, members in ((1, [2, 3]), (2, [0, 1])):
        cards[f"g{gid}_units"] = np.asarray(members)
        cards[f"g{gid}_templates"] = np.stack([np.outer(wave, np.linspace(1, 0.2, n_ch)) * 60] * 2).astype(np.float32)
        cards[f"g{gid}_channel_xy"] = xy
        cards[f"g{gid}_ccg"] = np.random.default_rng(gid).poisson(5, (2, 2, n_bins)).astype(np.float32)
    np.savez(out / "slay_cards.npz", **cards)
    request = {
        "settings": sr.normalize_slay_settings({"parameter_mode": "manual", "similarity_type": "l2"}),
        "unit_ids": [0, 1, 2, 3],
        "metrics_npz": str(out / "slay_metrics.npz"),
        "cards_npz": str(out / "slay_cards.npz"),
        "recording": {"preprocess": "none", "preprocess_reason": "test", "gain_to_uV": 0.195},
    }
    result = {
        "ok": True,
        "merges": [[2, 3], [0, 1]],
        "unit_ids": [0, 1, 2, 3],
        "merge_parameters": {"k1": 0.25, "k2": 1.0, "merge_threshold": 0.5},
        "parameters_source": "manual",
    }
    (out / "slay_request.json").write_text(json.dumps(request), encoding="utf-8")
    (out / "slay_result.json").write_text(json.dumps(result), encoding="utf-8")
    selection = sr.select_units(ks, request["settings"])
    payload = sr.finalize_slay_outputs(ks, request, result, selection["table"], selection)
    sr._write_manifest(ks, payload)
    return ks


def test_finalize_writes_tables_phy_column_and_figures(tmp_path: Path) -> None:
    ks = _fake_run(tmp_path)
    out = sr.slay_output_dir(ks)
    groups = pd.read_csv(out / "slay_merge_groups.csv")
    assert groups["unit_ids"].tolist() == ["0;1", "2;3"]  # re-sorted, G1 = units 0 + 1
    column = pd.read_csv(ks / sr.SLAY_PHY_COLUMN_FILE, sep="\t").set_index("cluster_id")[sr.SLAY_PHY_COLUMN]
    assert column.to_dict() == {0: "G1", 1: "G1", 2: "G2", 3: "G2"}
    pairs = pd.read_csv(out / "slay_candidate_pairs.csv")
    assert pairs.iloc[0][["unit_a", "unit_b"]].tolist() == [0, 1]  # best pair first
    for ext in ("pdf", "png", "svg"):
        assert (out / "figures" / f"slay_summary.{ext}").is_file()
    assert (out / "figures" / "slay_merge_cards.pdf").is_file()
    from neuropyguin.slay_figures import merge_card_png

    for gid in (1, 2):  # one readable card per group for the GUI preview
        assert merge_card_png(out / "figures", gid).is_file()
    summary = sr.summarize_slay_results(ks)
    assert summary["has_results"] and summary["n_merge_groups"] == 2 and not summary["applied"]
    assert sr.load_merge_groups(ks) == [[0, 1], [2, 3]]


def test_summary_figure_draws_the_automatic_parameter_panel(tmp_path: Path) -> None:
    """Automatic parameters (the default) add a grid panel; it must draw."""
    from neuropyguin.slay_figures import save_slay_figures

    ks = _fake_run(tmp_path)
    out = sr.slay_output_dir(ks)
    grid = [
        {"k1": k1, "k2": 1.0, "merge_threshold": thr, "percent_merged": pm, "recall": rc}
        for k1, thr, pm, rc in ((0.25, 0.4, 0.05, 0.6), (0.25, 0.5, 0.03, 0.4), (0.5, 0.4, 0.08, 0.7))
    ]
    result = {
        "merge_parameters": {"k1": 0.25, "k2": 1.0, "merge_threshold": 0.4},
        "parameters_source": "auto",
        "diagnostics": {"parameter_grid": grid},
    }
    figures_out = tmp_path / "auto_figs"
    figures_out.mkdir()
    written = save_slay_figures(
        figures_out,
        groups=pd.read_csv(out / "slay_merge_groups.csv"),
        pairs=pd.read_csv(out / "slay_candidate_pairs.csv"),
        units=pd.read_csv(out / "slay_units.csv"),
        result=result,
        request={"settings": {}},
    )
    assert any(str(path).endswith("slay_summary.png") for path in written)


def test_merge_card_pages_match_cards_by_unit_set(tmp_path: Path) -> None:
    from neuropyguin.slay_figures import merge_card_pages

    ks = _fake_run(tmp_path)
    out = sr.slay_output_dir(ks)
    groups = pd.read_csv(out / "slay_merge_groups.csv")
    assert merge_card_pages(out / "slay_cards.npz", groups) == {1: 1, 2: 1}
    assert merge_card_pages(out / "missing.npz", groups) == {}


def test_apply_uses_saved_proposals_by_default(tmp_path: Path) -> None:
    ks = _fake_run(tmp_path)
    result = sr.apply_slay_merges(ks)
    assert result["n_groups"] == 2 and result["n_units_merged"] == 4
    assert sr.summarize_slay_results(ks)["applied"]


# --------------------------------------------------------------------------- #
# Environment discovery
# --------------------------------------------------------------------------- #


def _fake_env(prefix: Path, version: str = "0.1.0b1") -> Path:
    python = se._python_in_prefix(prefix)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    site = se._site_packages_dirs(prefix)[0] if os.name == "nt" else prefix / "lib" / "python3.11" / "site-packages"
    (site / "slay").mkdir(parents=True)
    (site / "slay" / "__init__.py").write_text("", encoding="utf-8")
    (site / f"slay-{version}.dist-info").mkdir()
    return python


def test_installed_version_is_read_from_dist_info(tmp_path: Path) -> None:
    _fake_env(tmp_path / "env")
    assert se.installed_slay_version(tmp_path / "env") == "0.1.0b1"
    assert se.installed_slay_version(tmp_path / "nothing") == ""


def test_find_slay_python_order(tmp_path: Path, monkeypatch) -> None:
    python = _fake_env(tmp_path / "envs" / "slay")
    explicit = tmp_path / "chosen" / "python.exe"
    explicit.parent.mkdir()
    explicit.write_bytes(b"")
    monkeypatch.setattr(se, "candidate_env_prefixes", lambda env=None: [tmp_path / "envs" / "slay"])
    # Explicit path wins, then the environment variable, then discovery.
    assert se.find_slay_python(str(explicit), env={}) == str(explicit)
    assert se.find_slay_python(None, env={se.SLAY_PYTHON_ENV_VAR: str(explicit)}) == str(explicit)
    assert se.find_slay_python(None, env={}) == str(python)
    # A half-built env (python but no slay package) is never selected.
    monkeypatch.setattr(se, "candidate_env_prefixes", lambda env=None: [tmp_path / "empty"])
    se._python_in_prefix(tmp_path / "empty").parent.mkdir(parents=True, exist_ok=True)
    se._python_in_prefix(tmp_path / "empty").write_bytes(b"")
    assert se.find_slay_python(None, env={}) is None


def test_setup_steps_pin_slay_and_the_torch_index(tmp_path: Path) -> None:
    manager = se.EnvManager("conda", Path("conda.exe"), tmp_path / "slay", {})
    steps = se.build_setup_steps(manager, "cu126")
    flat = [" ".join(step.command) for step in steps]
    assert any(se.SLAY_REQUIREMENT in cmd for cmd in flat)
    assert any(se.TORCH_INDEXES["cu126"] in cmd for cmd in flat)
    assert any("python=3.11" in cmd for cmd in flat)
    with pytest.raises(ValueError):
        se.build_setup_steps(manager, "rocm")


# --------------------------------------------------------------------------- #
# Pipeline and CLI wiring
# --------------------------------------------------------------------------- #


def test_slay_is_an_opt_in_pipeline_step() -> None:
    from neuropyguin.cli.pipeline_config import PIPELINE_STEPS, STEP_LABELS, default_pipeline_settings

    assert PIPELINE_STEPS[-1] == "slay" and "slay" in STEP_LABELS
    assert default_pipeline_settings()["run_slay"] is False


def test_cli_slay_param_overrides_and_validation(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("PySide6")
    import argparse

    from neuropyguin.cli._common import CommandError
    from neuropyguin.cli.pipeline_config import build_pipeline_config, validate_config_for_run

    def ns(**kw):
        base = {"no_saved_settings": True, "output_root": str(tmp_path)}
        base.update(kw)
        return argparse.Namespace(**base)

    cfg = build_pipeline_config(ns(steps="slay", slay_param=["action=apply", "k1=0.5"], slay_python="py.exe"))
    assert cfg.run_slay and cfg.slay_settings == {"action": "apply", "k1": 0.5} and cfg.slay_python == "py.exe"
    with pytest.raises(CommandError, match="Unknown SLAy setting"):
        build_pipeline_config(ns(slay_param=["k3=1"]))

    monkeypatch.setattr(se, "describe_slay_environment", lambda explicit=None: {"found": False})
    assert any("SLAy" in p for p in validate_config_for_run(cfg))
    monkeypatch.setattr(se, "describe_slay_environment", lambda explicit=None: {"found": True})
    assert not any("SLAy" in p for p in validate_config_for_run(cfg))


def test_cli_slay_summary_and_apply(tmp_path: Path, capsys) -> None:
    pytest.importorskip("PySide6")
    from neuropyguin.cli.parser import main

    ks = _fake_run(tmp_path)
    for name in ("amplitudes.npy", "channel_map.npy", "channel_positions.npy", "whitening_mat_inv.npy"):
        np.save(ks / name, np.zeros(2))  # files the KS folder resolver requires
    assert main(["--json", "curate", "slay-summary", str(ks), "--brief"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_merge_groups"] == 2 and len(payload["groups"]) == 2
    code = main(
        ["--json", "curate", "slay-apply", str(ks), "--groups", "G2", "--no-bombcell-refresh", "--no-saved-settings"]
    )
    assert code == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["n_groups"] == 1 and applied["n_units_merged"] == 2
    assert main(["--json", "curate", "slay-undo", str(ks), "--no-bombcell-refresh"]) == 0


# --------------------------------------------------------------------------- #
# GUI page (offscreen)
# --------------------------------------------------------------------------- #


def test_slay_panel_loads_results_offscreen(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets

    from neuropyguin.slay_panel import SlayPanel

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ks = _fake_run(tmp_path)
    store = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    panel = SlayPanel(QtCore.QThreadPool(), store, folders_provider=lambda: [str(ks)])
    panel.set_current_folder(str(ks))
    assert panel.table.rowCount() == 2
    assert panel._checked_groups() == [[0, 1], [2, 3]]
    assert panel.btn_apply.isEnabled() and not panel.btn_undo.isEnabled()
    # Editing the embedded form persists to the shared settings key.
    panel.form.set_values(sr.normalize_slay_settings({"similarity_type": "l2"}))
    panel._on_settings_changed()
    assert "l2" in str(store.value("slay/settings_json"))
    panel.deleteLater()
    app.processEvents()


def _wait_for(panel, app, pool, timeout_ms: int = 20000) -> None:
    """Let the pool finish and deliver the queued signals to the GUI thread."""
    import time

    pool.waitForDone(timeout_ms)
    deadline = time.monotonic() + timeout_ms / 1000
    while panel.is_busy() and time.monotonic() < deadline:
        app.processEvents()
    app.processEvents()


def test_slay_panel_apply_and_undo_run_on_workers(tmp_path: Path, monkeypatch) -> None:
    """Apply/Undo go through the thread pool; their callbacks must run on the GUI thread."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets

    from neuropyguin.slay_panel import SlayPanel

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    ks = _fake_run(tmp_path)
    original = _sha(ks / "spike_clusters.npy")
    store = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    pool = QtCore.QThreadPool()
    relabelled: list = []
    panel = SlayPanel(pool, store, folders_provider=lambda: [str(ks)], on_relabel=relabelled.append)
    panel.set_current_folder(str(ks))

    threads = []
    for name in ("_on_apply_done", "_on_undo_done"):
        original_cb = getattr(panel, name)

        def wrapped(payload, _cb=original_cb):
            threads.append(QtCore.QThread.currentThread() == app.thread())
            _cb(payload)

        monkeypatch.setattr(panel, name, wrapped)

    panel._apply_checked()
    _wait_for(panel, app, pool)
    assert sr.summarize_slay_results(ks)["applied"]
    assert panel.btn_undo.isEnabled() and not panel.btn_apply.isEnabled()

    panel._undo()
    _wait_for(panel, app, pool)
    assert not sr.summarize_slay_results(ks)["applied"]
    assert _sha(ks / "spike_clusters.npy") == original
    assert threads == [True, True]
    assert relabelled == [str(ks), str(ks)]
    panel.deleteLater()
    app.processEvents()


# --------------------------------------------------------------------------- #
# Opt-in end-to-end run on synthetic ground truth
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(os.environ.get("NPG_SLAY_INTEGRATION") != "1", reason="set NPG_SLAY_INTEGRATION=1 to run SLAy")
def test_slay_recovers_random_splits_on_synthetic_data(tmp_path: Path) -> None:
    python = se.find_slay_python()
    if python is None:
        pytest.skip("no SLAy environment")
    subprocess.run(
        [python, "-I", str(REPO_ROOT / "tools" / "slay_synthetic.py"), "--out", str(tmp_path), "--duration", "120"],
        check=True,
    )
    truth = json.loads((tmp_path / "ground_truth.json").read_text(encoding="utf-8"))
    payload = sr.run_slay_on_folder(
        tmp_path / "ks",
        {"similarity_type": "l2", "parameter_mode": "manual", "unit_filter": "all"},
        python=python,
        save_figures=False,
    )
    proposed = {frozenset(g) for g in payload["merges"]}
    random_splits = {frozenset(s["fragments"]) for s in truth["splits"] if s["kind"] == "random"}
    fragments_of = {u: s["neuron"] for s in truth["splits"] for u in s["fragments"]}
    assert random_splits <= proposed
    for group in proposed:  # every proposal joins fragments of one true neuron
        assert len({fragments_of.get(u, u) for u in group}) == 1
