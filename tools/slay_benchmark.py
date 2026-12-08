"""Benchmark SLAy against the no-merge baseline on synthetic ground truth.

What it does
------------
1. Generates ``len(SEEDS)`` synthetic recordings with ``tools/slay_synthetic.py``
   (run inside the SLAy environment). Each has ``NUM_UNITS`` neurons, of which
   some are deliberately oversplit: *random* splits (spikes of one neuron dealt
   to two ids, the classic Kilosort duplicate) and *temporal* splits (a drift-
   like cut: everything after 40-60 % of the session gets a new id).
2. Runs every method in ``METHODS`` through the real NeuroPyGuiN runner
   (:func:`neuropyguin.slay_runner.run_slay_on_folder`) on a copy of the sort.
   The baseline is the pipeline *without* SLAy: no merges at all.
3. Scores each proposal against the ground truth:

   * **recall per split type**: a split counts as recovered when both of its
     fragments end up in the same proposed merge group;
   * **precision**: of all unit pairs joined by the proposals, the fraction
     that really are fragments of one neuron;
   * **false merges**: pairs joined although they are different neurons;
   * **unit-count error**: units after merging minus true neurons.

Statistics
----------
Recall and precision are binomial proportions pooled over seeds, reported with
Wilson 95 % intervals (assumption: splits are independent trials, which holds
because every split is drawn independently by the generator). For each method,
recall on random versus temporal splits is compared with Fisher's exact test
(two-sided, no large-sample assumption, valid for the small counts here).
With only a few seeds there are no per-seed significance tests; the per-seed
values are written out so the spread is visible.

Outputs (in ``--out``)
----------------------
``benchmark_runs.csv`` (one row per seed x method), ``benchmark_summary.csv``
(pooled proportions with intervals), ``benchmark_stats.csv`` (Fisher tests),
``benchmark_missed_splits.csv`` (why each missed split was missed),
``benchmark_figure.{pdf,png,svg}`` and the generated data under ``data/``.
Re-running with the same ``--out`` reuses finished runs and only redraws.

Usage (main NeuroPyGuiN environment)::

    python tools/slay_benchmark.py --out D:/slay_benchmark
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Parameters (edit here)
# ---------------------------------------------------------------------------
SEEDS = (7, 11, 23)  # one synthetic recording per seed
DURATION_S = 180.0  # seconds per recording
NUM_UNITS = 24  # true neurons per recording
N_RANDOM_SPLITS = 3  # duplicate-style splits per recording
N_TEMPORAL_SPLITS = 2  # drift-style splits per recording

#: Methods compared. ``None`` = baseline (pipeline without SLAy).
METHODS: Dict[str, Optional[Dict[str, object]]] = {
    "Baseline (no SLAy)": None,
    "L2, manual": {"similarity_type": "l2", "parameter_mode": "manual"},
    "L2, automatic": {"similarity_type": "l2", "parameter_mode": "auto"},
    "Autoencoder, automatic": {"similarity_type": "autoencoder", "parameter_mode": "auto"},
}
#: Short two-line tick labels for the figure (keyed by METHODS name).
SHORT_LABELS: Dict[str, str] = {
    "Baseline (no SLAy)": "No\nSLAy",
    "L2, manual": "L2\nmanual",
    "L2, automatic": "L2\nauto",
    "Autoencoder, automatic": "AE\nauto",
}
#: Settings shared by every SLAy run (all synthetic units are labelled good).
COMMON_SETTINGS: Dict[str, object] = {"unit_filter": "all", "seed": 0}

# Figure style: the same palette and text inks as the SLAy report figures.
FIG_WIDTH_IN = 7.2
FIG_HEIGHT_IN = 2.6
FIG_FORMATS = ("pdf", "png", "svg")
COLOR_RANDOM = "#257de0"  # palette slot 1
COLOR_TEMPORAL = "#f47230"  # palette slot 2
COLOR_FALSE = "#b8b8b8"  # neutral
INK = "#191919"
INK_2 = "#666666"
BAR_WIDTH = 0.18  # thin bars


# ---------------------------------------------------------------------------
# Data generation and runs
# ---------------------------------------------------------------------------


def _slugify(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def generate(seed: int, folder: Path, python: str) -> Dict[str, object]:
    """Create (or reuse) one synthetic recording and return its ground truth."""
    truth_path = folder / "ground_truth.json"
    if not truth_path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [
            python, "-I", str(REPO_ROOT / "tools" / "slay_synthetic.py"),
            "--out", str(folder),
            "--seed", str(seed),
            "--duration", str(DURATION_S),
            "--num-units", str(NUM_UNITS),
            "--n-random-splits", str(N_RANDOM_SPLITS),
            "--n-temporal-splits", str(N_TEMPORAL_SPLITS),
        ]
        print(f"[bench] generating seed {seed} ...", flush=True)
        subprocess.run(cmd, check=True)
    return json.loads(truth_path.read_text(encoding="utf-8"))


def run_method(ks_source: Path, run_dir: Path, settings: Optional[Mapping[str, object]], python: str) -> Dict[str, object]:
    """Run one method on a private copy of the sort (reused when finished)."""
    from neuropyguin.slay_runner import load_slay_manifest, run_slay_on_folder

    if settings is None:
        return {"merges": [], "elapsed_s": 0.0, "merge_parameters": {}, "parameters_source": "none"}
    ks = run_dir / "ks"
    manifest = load_slay_manifest(ks) if ks.is_dir() else {}
    if manifest.get("finished_at"):
        return manifest
    if ks.exists():
        shutil.rmtree(ks)
    ignore = shutil.ignore_patterns("slay", "cluster_slay_group.tsv")
    shutil.copytree(ks_source, ks, ignore=ignore)
    # The runner times itself (elapsed_s) and writes the manifest reused above.
    return run_slay_on_folder(
        ks,
        {**COMMON_SETTINGS, **settings},
        log_cb=lambda line: print(line, flush=True),
        python=python,
        save_figures=False,
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score(merges: Sequence[Sequence[int]], truth: Mapping[str, object]) -> Dict[str, object]:
    """Compare proposed merge groups with the ground-truth splits."""
    splits = list(truth["splits"])  # type: ignore[index]
    neuron_of: Dict[int, int] = {}
    for split in splits:
        for unit in split["fragments"]:
            neuron_of[int(unit)] = int(split["neuron"])
    group_of = {int(u): gid for gid, group in enumerate(merges) for u in group}

    def recovered(split) -> bool:
        a, b = (int(u) for u in split["fragments"])
        return a in group_of and group_of.get(a) == group_of.get(b)

    pairs = [(int(a), int(b)) for group in merges for a, b in combinations(sorted(group), 2)]
    correct = sum(1 for a, b in pairs if neuron_of.get(a, a) == neuron_of.get(b, b))
    n_clusters = int(truth.get("n_clusters", 0))
    units_after = n_clusters - sum(len(g) for g in merges) + len(merges)
    out: Dict[str, object] = {
        "n_groups": len(merges),
        "n_proposed_pairs": len(pairs),
        "n_correct_pairs": correct,
        "n_false_pairs": len(pairs) - correct,
        "units_before": n_clusters,
        "units_after": units_after,
        "true_neurons": NUM_UNITS,
        "unit_count_error": units_after - NUM_UNITS,
    }
    for kind in ("random", "temporal"):
        of_kind = [s for s in splits if s["kind"] == kind]
        out[f"{kind}_total"] = len(of_kind)
        out[f"{kind}_recovered"] = sum(1 for s in of_kind if recovered(s))
    return out


def missed_splits(merges: Sequence[Sequence[int]], truth: Mapping[str, object], metrics_npz: Path) -> List[Dict[str, object]]:
    """Explain every split a method missed, from the run's own pair metrics.

    Reports the fragments' template peak amplitudes (uV), their peak-channel
    distance and the four SLAy pair metrics, so a miss can be told apart from
    an impossible case (for example a neuron whose spikes sit below the noise).
    """
    group_of = {int(u): gid for gid, group in enumerate(merges) for u in group}
    rows: List[Dict[str, object]] = []
    data = np.load(metrics_npz) if metrics_npz.is_file() else None
    ids = [int(u) for u in data["unit_ids"]] if data is not None else []
    for split in truth["splits"]:  # type: ignore[index]
        a, b = (int(u) for u in split["fragments"])
        if a in group_of and group_of.get(a) == group_of.get(b):
            continue
        row: Dict[str, object] = {"neuron": int(split["neuron"]), "kind": split["kind"], "unit_a": a, "unit_b": b}
        if data is not None and a in ids and b in ids:
            i, j = ids.index(a), ids.index(b)
            row["peak_amp_a_uV"] = float(data["peak_amplitude"][i])
            row["peak_amp_b_uV"] = float(data["peak_amplitude"][j])
            row["median_unit_amp_uV"] = float(np.median(data["peak_amplitude"]))
            row["peak_distance_um"] = float(np.linalg.norm(data["peak_locations"][i] - data["peak_locations"][j]))
            for key in ("similarity", "ccg_metric", "refractory_penalty", "final_metric"):
                row[key] = float(data[key][i, j])
        rows.append(row)
    return rows


def wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Proportion with its Wilson score interval (NaNs when ``total`` is 0)."""
    if total <= 0:
        return math.nan, math.nan, math.nan
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def summarize(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool runs per method: recall per split type, precision, Fisher tests."""
    from scipy.stats import fisher_exact

    rows, stats = [], []
    for method, block in runs.groupby("method", sort=False):
        for kind in ("random", "temporal"):
            k, n = int(block[f"{kind}_recovered"].sum()), int(block[f"{kind}_total"].sum())
            p, lo, hi = wilson(k, n)
            rows.append({"method": method, "measure": f"recall_{kind}", "successes": k, "trials": n,
                         "estimate": p, "ci95_low": lo, "ci95_high": hi})
        k, n = int(block["n_correct_pairs"].sum()), int(block["n_proposed_pairs"].sum())
        p, lo, hi = wilson(k, n)
        rows.append({"method": method, "measure": "precision", "successes": k, "trials": n,
                     "estimate": p, "ci95_low": lo, "ci95_high": hi})
        rows.append({"method": method, "measure": "false_pairs_total", "successes": int(block["n_false_pairs"].sum()),
                     "trials": len(block), "estimate": float(block["n_false_pairs"].mean()),
                     "ci95_low": math.nan, "ci95_high": math.nan})
        requested = (METHODS.get(str(method)) or {}).get("parameter_mode")
        if requested == "auto":
            # Automatic mode silently falls back to manual values on unsuitable data.
            n_auto = int((block["parameters_source"].astype(str) == "auto").sum())
            rows.append({"method": method, "measure": "auto_parameters_used", "successes": n_auto,
                         "trials": len(block), "estimate": n_auto / max(1, len(block)),
                         "ci95_low": math.nan, "ci95_high": math.nan})
        rows.append({"method": method, "measure": "elapsed_s_mean", "successes": math.nan, "trials": len(block),
                     "estimate": float(block["elapsed_s"].mean()), "ci95_low": float(block["elapsed_s"].min()),
                     "ci95_high": float(block["elapsed_s"].max())})
        kr, nr = int(block["random_recovered"].sum()), int(block["random_total"].sum())
        kt, nt = int(block["temporal_recovered"].sum()), int(block["temporal_total"].sum())
        # The baseline proposes nothing, so testing it would only report p = 1.
        if METHODS.get(str(method)) is not None and nr and nt:
            table = [[kr, nr - kr], [kt, nt - kt]]
            _, pvalue = fisher_exact(table, alternative="two-sided")
            stats.append({
                "method": method, "test": "Fisher exact, recall random vs temporal (two-sided)",
                "random_recovered": kr, "random_total": nr, "temporal_recovered": kt, "temporal_total": nt,
                "p_value": float(pvalue),
                "assumption": "independent splits (drawn independently by the generator)",
            })
    return pd.DataFrame(rows), pd.DataFrame(stats)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def draw(runs: pd.DataFrame, summary: pd.DataFrame, stats: pd.DataFrame, out: Path) -> List[Path]:
    """Three compact panels: recall by split type, false merges, runtime."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from neuropyguin.slay_figures import RC

    methods = list(dict.fromkeys(runs["method"]))
    x = np.arange(len(methods))
    est = summary.set_index(["method", "measure"])
    with rc_context(RC):
        fig = Figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=200, facecolor="white")
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.1, 1.0], left=0.07, right=0.99, top=0.74, bottom=0.27, wspace=0.42)

        # A: recall per split type, thin bars with Wilson whiskers and counts.
        ax = fig.add_subplot(grid[0])
        for offset, kind, color in ((-0.11, "random", COLOR_RANDOM), (0.11, "temporal", COLOR_TEMPORAL)):
            vals = [est.loc[(m, f"recall_{kind}")] for m in methods]
            heights = [v["estimate"] for v in vals]
            err = np.array([[v["estimate"] - v["ci95_low"] for v in vals], [v["ci95_high"] - v["estimate"] for v in vals]])
            ax.bar(x + offset, heights, BAR_WIDTH, color=color, label=f"{kind} splits", zorder=2)
            ax.errorbar(x + offset, heights, yerr=err, fmt="none", ecolor=INK_2, elinewidth=0.6, capsize=1.5, zorder=3)
            for xi, v in zip(x + offset, vals):
                ax.text(xi, min(1.0, v["ci95_high"]) + 0.04, f"{int(v['successes'])}/{int(v['trials'])}",
                        ha="center", va="bottom", fontsize=5.5, color=INK_2)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel("Splits recovered (recall)")
        ax.set_title("A  Recall by split type", loc="left")
        ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02), handlelength=1.0, columnspacing=0.8)

        # B: false merges (pairs of different neurons joined), pooled over seeds.
        bx = fig.add_subplot(grid[1])
        false_total = [int(runs.loc[runs["method"] == m, "n_false_pairs"].sum()) for m in methods]
        bx.bar(x, false_total, BAR_WIDTH * 1.4, color=COLOR_FALSE, zorder=2)
        top = max(1, max(false_total))
        for xi, m, value in zip(x, methods, false_total):
            prec = est.loc[(m, "precision")]
            label = f"{value}" if math.isnan(prec["estimate"]) else f"{value}\nP={prec['estimate']:.2f}"
            bx.text(xi, value + top * 0.04, label, ha="center", va="bottom", fontsize=5.5, color=INK_2)
        bx.set_ylim(0, top * 1.6 + 0.5)
        bx.yaxis.get_major_locator().set_params(integer=True)
        bx.set_ylabel("False merges (pairs)")
        bx.set_title("B  False merges", loc="left")

        # C: wall time per run (dots = seeds, line = mean); baseline costs nothing.
        cx = fig.add_subplot(grid[2])
        for xi, m in zip(x, methods):
            values = runs.loc[runs["method"] == m, "elapsed_s"].to_numpy(dtype=float)
            jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.zeros(1)
            cx.scatter(xi + jitter, values, s=9, color=COLOR_RANDOM, edgecolor="white", linewidth=0.5, zorder=3)
            cx.hlines(values.mean(), xi - 0.18, xi + 0.18, color=INK, linewidth=0.9, zorder=4)
        cx.set_ylim(bottom=0)
        cx.set_ylabel("Wall time per run (s)")
        cx.set_title("C  Runtime", loc="left")

        for axis in (ax, bx, cx):
            axis.set_xticks(x)
            axis.set_xticklabels([SHORT_LABELS.get(m, m.replace(", ", "\n")) for m in methods], fontsize=6)
            axis.grid(axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)

        n_seeds = runs["seed"].nunique()
        fig.text(0.07, 0.95, "SLAy on synthetic ground truth vs the pipeline without SLAy", fontsize=8,
                 fontweight="bold", color=INK, va="top")
        detail = (f"{n_seeds} recordings x {NUM_UNITS} neurons, {N_RANDOM_SPLITS} random + {N_TEMPORAL_SPLITS} "
                  f"temporal splits each. Whiskers: Wilson 95 % CI; p: Fisher exact test, random vs temporal recall.")
        fig.text(0.07, 0.885, detail, fontsize=6.2, color=INK_2, va="top")
        # Abbreviation key as a footer, so the header line never runs off the page.
        fig.text(0.07, 0.03, "P: precision of the proposed pairs. AE: autoencoder similarity; "
                 "auto: SLAy chooses k1, k2 and the threshold from the data.", fontsize=5.6, color=INK_2, va="bottom")
        # Per-method Fisher p (random vs temporal recall) under each pair of bars.
        p_by_method = dict(zip(stats.get("method", []), stats.get("p_value", [])))
        for xi, m in zip(x, methods):
            if m in p_by_method:
                ax.text(xi, -0.25, f"p = {p_by_method[m]:.2g}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=5.3, color=INK_2)
        paths = []
        for ext in FIG_FORMATS:
            path = out / f"benchmark_figure.{ext}"
            fig.savefig(path, facecolor="white")
            paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="Benchmark folder (created; reused on re-runs).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--python", help="SLAy environment python (default: discovery).")
    args = parser.parse_args(argv)

    from neuropyguin.slay_env import find_slay_python

    python = find_slay_python(args.python)
    if python is None:
        print("No SLAy environment found; run 'neuropyguin curate slay-setup' first.", file=sys.stderr)
        return 2
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    records = []
    misses = []
    for seed in args.seeds:
        data = out / "data" / f"seed_{seed}"
        truth = generate(seed, data, python)
        for method, settings in METHODS.items():
            print(f"[bench] seed {seed}: {method}", flush=True)
            run_dir = out / "runs" / f"seed_{seed}" / _slugify(method)
            payload = run_method(data / "ks", run_dir, settings, python)
            params = payload.get("merge_parameters") or {}
            if settings is not None:
                for row in missed_splits(payload.get("merges") or [], truth, run_dir / "ks" / "slay" / "slay_metrics.npz"):
                    misses.append({"seed": seed, "method": method, **row})
            records.append({
                "seed": seed,
                "method": method,
                **score(payload.get("merges") or [], truth),
                "elapsed_s": float(payload.get("elapsed_s") or 0.0),
                "k1": params.get("k1"),
                "k2": params.get("k2"),
                "merge_threshold": params.get("merge_threshold"),
                "parameters_source": payload.get("parameters_source", ""),
                "merges": json.dumps(payload.get("merges") or []),
            })

    runs = pd.DataFrame(records)
    summary, stats = summarize(runs)
    runs.to_csv(out / "benchmark_runs.csv", index=False)
    summary.to_csv(out / "benchmark_summary.csv", index=False, float_format="%.4g")
    stats.to_csv(out / "benchmark_stats.csv", index=False, float_format="%.4g")
    pd.DataFrame(misses).to_csv(out / "benchmark_missed_splits.csv", index=False, float_format="%.4g")
    for path in draw(runs, summary, stats, out):
        print(f"[bench] wrote {path}")
    print(summary.to_string(index=False))
    if not stats.empty:
        print(stats[["method", "random_recovered", "random_total", "temporal_recovered", "temporal_total", "p_value"]]
              .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
