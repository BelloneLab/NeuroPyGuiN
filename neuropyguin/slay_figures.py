"""Figures for a SLAy run: one summary figure and per-group review cards.

Everything is drawn with matplotlib's object API on an Agg canvas (no pyplot
state), so it is safe to call from worker threads. Each figure is written as
PDF, PNG and SVG next to the CSVs, in ``<ks_folder>/slay/figures``.

Summary (``slay_summary``):
    A. Final SLAy metric of every candidate pair, with the merge threshold.
    B. Waveform similarity against the CCG metric, merged pairs highlighted.
    C. Automatic parameter choice (fraction of units merged vs recall of the
       artificial splits, chosen point marked) or, with manual parameters,
       the size of each proposed merge group.

Review cards (``slay_merge_cards``, one row per merge group):
    left, member templates on the shared channels, laid out like the probe;
    right, auto-correlograms (diagonal) and cross-correlograms (off-diagonal).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Style (edit here)
# ---------------------------------------------------------------------------
#: Categorical slots 1-3 of the validated reference palette (all-pairs safe),
#: then the remaining slots for rare groups of more than three units.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"  # primary text
INK_2 = "#666666"  # secondary text, axes
NEUTRAL = "#b8b8b8"  # rejected / context marks
GRID = "#e6e6e6"
MERGED = SERIES[1]  # orange: proposed merges
CANDIDATE = SERIES[0]  # blue: candidates
FORMATS = ("pdf", "png", "svg")
DPI = 200
GROUPS_PER_PAGE = 3
CARDS_SUBDIR = "cards"  # single-group PNGs for the GUI preview
MAX_MEMBERS_DRAWN = 4

RC = {
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": INK_2,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}


def _new_figure(width: float, height: float):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _save(fig, folder: Path, stem: str) -> List[str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in FORMATS:
        path = folder / f"{stem}.{ext}"
        fig.savefig(path, dpi=DPI, facecolor="white")
        paths.append(str(path))
    return paths


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom")


def _grid(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _panel_metric_hist(ax, pairs: pd.DataFrame, threshold: float) -> None:
    values = pairs["final_metric"].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    lo = min(-1.0, float(values.min()) if values.size else -1.0)
    edges = np.linspace(lo, 1.0, 31)
    counts, _ = np.histogram(values, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.82  # thin bars with a visible gap
    colors = [MERGED if c > threshold else NEUTRAL for c in centers]
    ax.bar(centers, counts, width=width, color=colors, linewidth=0)
    ax.axvline(threshold, color=INK, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(threshold, 1.0, f" threshold {threshold:.2f}", transform=ax.get_xaxis_transform(),
            fontsize=6.5, color=INK, va="top", ha="left" if threshold < 0.6 else "right")
    above = int(np.count_nonzero(values > threshold))
    ax.set_xlabel("final SLAy metric")
    ax.set_ylabel("pairs")
    # The count lives in the title so it can never collide with a tall bar.
    ax.set_title(f"Candidate pairs (n = {values.size}, {above} above)", loc="left")
    ax.yaxis.get_major_locator().set_params(integer=True)
    _grid(ax)


def _panel_scatter(ax, pairs: pd.DataFrame) -> None:
    merged = pairs["merge_group"].to_numpy() >= 0
    x = pairs["similarity"].to_numpy(dtype=float)
    y = pairs["ccg_metric"].to_numpy(dtype=float)
    ax.scatter(x[~merged], y[~merged], s=14, color=NEUTRAL, linewidths=0.6, edgecolors="white", label="not merged", zorder=2)
    ax.scatter(x[merged], y[merged], s=22, color=MERGED, linewidths=0.8, edgecolors="white", label="proposed merge", zorder=3)
    ax.set_xlabel("waveform similarity")
    ax.set_ylabel("CCG metric")
    ax.set_title("Evidence per pair", loc="left")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    _grid(ax)


def _panel_autoselect(ax, grid: Sequence[Mapping[str, float]], chosen: Mapping[str, float]) -> None:
    frame = pd.DataFrame(list(grid))
    x = frame["percent_merged"].to_numpy(dtype=float)
    y = frame["recall"].to_numpy(dtype=float)
    ax.scatter(x, y, s=12, color=CANDIDATE, alpha=0.55, linewidths=0, zorder=2, label="parameter grid")
    # np.isclose returns a plain array (not a Series) for a column, so combine
    # with np.asarray rather than .to_numpy().
    pick = np.asarray(
        np.isclose(frame["k1"].to_numpy(dtype=float), float(chosen.get("k1", np.nan)))
        & np.isclose(frame["k2"].to_numpy(dtype=float), float(chosen.get("k2", np.nan)))
        & np.isclose(frame["merge_threshold"].to_numpy(dtype=float), float(chosen.get("merge_threshold", np.nan))),
        dtype=bool,
    )
    # SLAy can report no score (NaN) for the grid point it finally chose; a
    # NaN dot would be invisible yet still listed in the legend, so say it.
    scored = pick & np.isfinite(x) & np.isfinite(y)
    if scored.any():
        ax.scatter(x[scored], y[scored], s=40, color=MERGED, edgecolors="white", linewidths=1.0, zorder=3, label="selected")
    elif chosen:
        ax.text(
            0.03,
            0.88,
            "selected: k1 {k1:g}, k2 {k2:g}\nthreshold {thr:g}\n(no grid score from SLAy)".format(
                k1=float(chosen.get("k1", np.nan)),
                k2=float(chosen.get("k2", np.nan)),
                thr=float(chosen.get("merge_threshold", np.nan)),
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.8,
            color=INK_2,
        )
    lim = max(1e-6, float(np.nanmax(np.r_[x, y, 0.0])))
    ax.plot([0, lim], [0, lim], color=INK_2, linewidth=0.6, linestyle=(0, (2, 2)), zorder=1)
    ax.set_xlabel("fraction of units merged")
    ax.set_ylabel("recall of artificial splits")
    ax.set_title("Automatic parameter choice", loc="left")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    _grid(ax)


def _panel_group_sizes(ax, groups: pd.DataFrame) -> None:
    if groups.empty:
        ax.text(0.5, 0.5, "no merge groups", transform=ax.transAxes, ha="center", va="center", color=INK_2)
        ax.set_axis_off()
        return
    sizes = groups["n_units"].value_counts().sort_index()
    ax.bar(sizes.index.astype(int), sizes.values, width=0.22, color=MERGED, linewidth=0)
    ax.set_xticks(sizes.index.astype(int))
    ax.set_xlim(sizes.index.min() - 1, sizes.index.max() + 1)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("units per merge group")
    ax.set_ylabel("groups")
    ax.set_title("Merge group sizes", loc="left")
    _grid(ax)


def save_summary_figure(
    folder: Path,
    groups: pd.DataFrame,
    pairs: pd.DataFrame,
    units: pd.DataFrame,
    result: Mapping[str, object],
    request: Mapping[str, object],
) -> List[str]:
    """Draw the three-panel summary and return the written file paths."""
    from matplotlib import rc_context

    settings = dict(request.get("settings") or {})
    params = dict(result.get("merge_parameters") or {})
    threshold = float(params.get("merge_threshold", settings.get("merge_threshold", 0.5)))
    diagnostics = dict(result.get("diagnostics") or {})
    with rc_context(RC):
        fig = _new_figure(7.4, 2.75)
        axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.42, "left": 0.07, "right": 0.985, "bottom": 0.17, "top": 0.78})
        if len(pairs):
            _panel_metric_hist(axes[0], pairs, threshold)
            _panel_scatter(axes[1], pairs)
        else:
            for ax in axes[:2]:
                ax.text(0.5, 0.5, "no candidate pairs", transform=ax.transAxes, ha="center", color=INK_2)
                ax.set_axis_off()
        if diagnostics.get("parameter_grid"):
            _panel_autoselect(axes[2], diagnostics["parameter_grid"], params)
        else:
            _panel_group_sizes(axes[2], groups)
        for ax, letter in zip(axes, "ABC"):
            _panel_label(ax, letter)
        n_in = int(units["included"].sum()) if "included" in units else len(units)
        n_grouped = int(groups["n_units"].sum()) if len(groups) else 0
        source = str(result.get("parameters_source", ""))
        headline = (
            f"SLAy: {n_in} units analysed, {len(groups)} merge group(s) covering {n_grouped} units "
            f"({n_in} -> {n_in - n_grouped + len(groups)} units)"
        )
        detail = (
            f"{settings.get('similarity_type', '')} similarity; k1 = {params.get('k1', float('nan')):.3g}, "
            f"k2 = {params.get('k2', float('nan')):.3g}, threshold = {threshold:.3g} "
            f"({'automatic' if source == 'auto' else source}); max distance {settings.get('max_distance_um', '')} um"
        )
        fig.text(0.07, 0.965, headline, fontsize=8.5, fontweight="bold", color=INK, va="top")
        fig.text(0.07, 0.895, detail, fontsize=6.5, color=INK_2, va="top")
        return _save(fig, folder, "slay_summary")


# ---------------------------------------------------------------------------
# Review cards
# ---------------------------------------------------------------------------


def _draw_templates(ax, templates: np.ndarray, channel_xy: np.ndarray, units: Sequence[int], in_uv: bool) -> None:
    """Overlay member templates, each channel drawn at its probe position."""
    n_units, n_samples, n_ch = templates.shape
    xs = np.unique(np.round(channel_xy[:, 0], 1))
    ys = np.unique(np.round(channel_xy[:, 1], 1))
    dx = float(np.min(np.diff(xs))) if xs.size > 1 else 30.0
    dy = float(np.min(np.diff(ys))) if ys.size > 1 else 20.0
    peak = float(np.nanmax(np.abs(templates))) or 1.0
    t = np.linspace(-0.42, 0.42, n_samples) * dx
    scale = 0.9 * dy * 2 / peak
    for m in range(n_units):
        color = SERIES[m % len(SERIES)]
        for c in range(n_ch):
            ax.plot(channel_xy[c, 0] + t, channel_xy[c, 1] + templates[m, :, c] * scale,
                    color=color, linewidth=1.0, alpha=0.95, solid_capstyle="round")
    # Real vertical extent of the drawn traces, so nothing below overlaps them.
    trace_y = channel_xy[None, None, :, 1] + templates * scale
    low, high = float(np.nanmin(trace_y)), float(np.nanmax(trace_y))
    left = float(channel_xy[:, 0].min()) - 0.6 * dx
    right = float(channel_xy[:, 0].max()) + 0.6 * dx
    # Scale bar in its own strip to the left of the traces.
    bar_value = _nice(peak / 2)
    x0 = left - 0.15 * dx
    ax.plot([x0, x0], [low, low + bar_value * scale], color=INK, linewidth=1.0, solid_capstyle="butt")
    ax.text(x0 - 0.08 * dx, low + 0.5 * bar_value * scale, f"{bar_value:g} {'uV' if in_uv else 'a.u.'}",
            fontsize=6, color=INK_2, va="center", ha="right", rotation=90)
    ax.set_xlim(x0 - 0.55 * dx, right)
    ax.set_ylim(low - 0.15 * dy, high + 0.15 * dy)
    # Identity is carried by the line colour, named in the legend.
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], color=SERIES[m % len(SERIES)], linewidth=1.6) for m in range(n_units)]
    ax.legend(handles, [f"unit {u}" for u in units], loc="upper left", bbox_to_anchor=(1.0, 1.0),
              handlelength=1.4, borderaxespad=0.0, labelcolor=INK)
    ax.set_axis_off()


def _nice(value: float) -> float:
    if value <= 0 or not np.isfinite(value):
        return 1.0
    exp = 10 ** np.floor(np.log10(value))
    for step in (1, 2, 5, 10):
        if step * exp >= value:
            return float(step * exp)
    return float(10 * exp)


def _draw_ccg_grid(fig, spec, ccg: np.ndarray, bins_ms: np.ndarray, units: Sequence[int]) -> None:
    """n x n correlogram grid: ACGs on the diagonal, CCGs elsewhere."""
    n = ccg.shape[0]
    centers = 0.5 * (bins_ms[:-1] + bins_ms[1:]) if bins_ms.size == ccg.shape[-1] + 1 else bins_ms
    width = (centers[1] - centers[0]) * 0.8 if centers.size > 1 else 1.0
    inner = spec.subgridspec(n, n, wspace=0.18, hspace=0.32)
    for i in range(n):
        for j in range(n):
            ax = fig.add_subplot(inner[i, j])
            color = SERIES[i % len(SERIES)] if i == j else INK_2
            ax.bar(centers, ccg[i, j], width=width, color=color, linewidth=0)
            ax.axvline(0, color=INK_2, linewidth=0.4, linestyle=(0, (1, 2)))
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            if i == n - 1:
                ax.set_xlabel("lag (ms)", fontsize=6)
            else:
                ax.set_xticklabels([])
            if i == 0:
                ax.set_title(f"unit {units[j]}", fontsize=6.5, color=INK, loc="center", fontweight="normal")
            if j == 0:
                ax.set_ylabel(f"unit {units[i]}", fontsize=6.5, color=INK, rotation=90, labelpad=2)


def _card_keys(npz_files: Sequence[str], unit_sets: Mapping[str, np.ndarray], groups: pd.DataFrame) -> Dict[int, str]:
    """Map each merge group id to its card entry in the npz.

    The bridge numbers groups in its own order while the runner re-sorts them,
    so entries are matched on the *set of member units*, never on the index.
    """
    card_key = {}
    for name in npz_files:
        if name.startswith("g") and name.endswith("_units"):
            card_key[frozenset(int(u) for u in unit_sets[name])] = name[: -len("_units")]
    keys: Dict[int, str] = {}
    for row in groups.itertuples():
        members = frozenset(int(u) for u in str(row.unit_ids).split(";") if u.strip())
        if members in card_key:
            keys[int(row.group_id)] = card_key[members]
    return keys


def merge_card_pages(cards_npz: Path, groups: pd.DataFrame) -> Dict[int, int]:
    """Return ``{group_id: page number}`` of the saved merge-card pages.

    Used by the GUI to show the card page that contains a selected group,
    with exactly the pagination :func:`save_merge_cards` used.
    """
    cards_npz = Path(cards_npz)
    if not cards_npz.is_file() or groups.empty:
        return {}
    with np.load(cards_npz) as data:
        names = list(data.files)
        units = {n: np.asarray(data[n]) for n in names if n.startswith("g") and n.endswith("_units")}
    gids = sorted(_card_keys(names, units, groups))
    return {gid: index // GROUPS_PER_PAGE + 1 for index, gid in enumerate(gids)}


def merge_card_png(figures_dir: Path, group_id: int) -> Path:
    """Path of the single-group card PNG the GUI previews."""
    return Path(figures_dir) / CARDS_SUBDIR / f"slay_card_G{int(group_id):03d}.png"


def _draw_group_card(fig, spec, data, key: str, info, bins: np.ndarray, in_uv: bool, gid: int) -> None:
    """Draw one merge group (waveforms on the probe + CCG grid) into ``spec``."""
    units = [int(u) for u in data[f"{key}_units"]]
    templates = np.asarray(data[f"{key}_templates"], dtype=float)
    ccg = np.asarray(data[f"{key}_ccg"], dtype=float)
    if len(units) > MAX_MEMBERS_DRAWN:
        units, templates, ccg = units[:MAX_MEMBERS_DRAWN], templates[:MAX_MEMBERS_DRAWN], ccg[:MAX_MEMBERS_DRAWN, :MAX_MEMBERS_DRAWN]
    cell = spec.subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.42)
    ax = fig.add_subplot(cell[0])
    _draw_templates(ax, templates, np.asarray(data[f"{key}_channel_xy"], dtype=float), units, in_uv)
    ax.set_title(
        f"G{gid}  units {' + '.join(str(u) for u in str(info.unit_ids).split(';'))}",
        loc="left", fontsize=7.5, color=INK,
    )
    ax.text(
        0.0, -0.04,
        f"final {info.min_final_metric:.2f} | similarity {info.mean_similarity:.2f} | "
        f"CCG {info.mean_ccg_metric:.2f} | refractory {info.max_refractory_penalty:.2f} | "
        f"{int(info.n_spikes)} spikes",
        transform=ax.transAxes, fontsize=6, color=INK_2, va="top",
    )
    _draw_ccg_grid(fig, cell[1], ccg, bins, units)


def save_merge_cards(folder: Path, cards_npz: Path, groups: pd.DataFrame) -> List[str]:
    """Draw one row per merge group, three groups per page, plus one PNG per group.

    The paged PDF/PNG/SVG are for reading and sharing; the single-group PNGs
    (``cards/slay_card_GNNN.png``) are what the Curation page previews, large
    enough to read on screen.
    """
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages

    if not cards_npz.is_file() or groups.empty:
        return []
    data = np.load(cards_npz)
    bins = np.asarray(data["ccg_bins_ms"], dtype=float)
    in_uv = bool(data["templates_in_uV"]) if "templates_in_uV" in data else False
    group_rows = {int(r.group_id): r for r in groups.itertuples()}
    keys = _card_keys(list(data.files), data, groups)
    gids = sorted(keys)
    pages = [gids[i : i + GROUPS_PER_PAGE] for i in range(0, len(gids), GROUPS_PER_PAGE)]
    paths: List[str] = []
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / "slay_merge_cards.pdf"
    with rc_context(RC), PdfPages(pdf_path) as pdf:
        for page_index, page in enumerate(pages, start=1):
            fig = _new_figure(7.4, 2.9 * len(page) + 0.55)
            outer = fig.add_gridspec(len(page), 1, left=0.04, right=0.98, top=1 - 0.62 / fig.get_figheight(), bottom=0.05, hspace=0.5)
            for row, gid in enumerate(page):
                _draw_group_card(fig, outer[row], data, keys[gid], group_rows[gid], bins, in_uv, gid)
            fig.text(0.04, 1 - 0.1 / fig.get_figheight(), f"SLAy merge review, page {page_index}/{len(pages)}",
                     fontsize=8, fontweight="bold", color=INK, va="top")
            pdf.savefig(fig, facecolor="white")
            for ext in ("png", "svg"):
                path = folder / f"slay_merge_cards_p{page_index:02d}.{ext}"
                fig.savefig(path, dpi=DPI, facecolor="white")
                paths.append(str(path))
        for gid in gids:
            fig = _new_figure(7.4, 3.1)
            outer = fig.add_gridspec(1, 1, left=0.04, right=0.98, top=0.9, bottom=0.08)
            _draw_group_card(fig, outer[0], data, keys[gid], group_rows[gid], bins, in_uv, gid)
            path = merge_card_png(folder, gid)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=DPI, facecolor="white")
            paths.append(str(path))
    return [str(pdf_path), *paths]


def save_slay_figures(
    out_dir: Path,
    *,
    groups: pd.DataFrame,
    pairs: pd.DataFrame,
    units: pd.DataFrame,
    result: Mapping[str, object],
    request: Mapping[str, object],
) -> List[str]:
    """Write every SLAy figure and return the list of files."""
    folder = Path(out_dir) / "figures"
    paths = save_summary_figure(folder, groups, pairs, units, result, request)
    cards = Path(str(request.get("cards_npz", "")))
    paths += save_merge_cards(folder, cards, groups)
    return paths
