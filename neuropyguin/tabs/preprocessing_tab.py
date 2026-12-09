"""Preprocessing tab for the NeuroPyGuiN GUI.

Builds the queue-based SpikeGLX/Kilosort preprocessing UI: a drop-and-scan run
queue, the per-step configuration form, optional multi-session concatenation,
and a completed-runs history. Pipeline execution itself is delegated to the
worker classes in ``..workers``; this module only wires the widgets, persists
settings via ``QSettings``, and reflects worker progress in the step panel.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List
import json
import math
import re

from PySide6 import QtCore, QtGui, QtWidgets

from ..preprocessing import (
    OUTPUT_LAYOUT_EXACT,
    OUTPUT_LAYOUT_MIRROR,
    OUTPUT_LAYOUT_RUN_FOLDER,
    build_concat_run_name,
    completed_run_target_folders,
    default_concat_run_layout,
    default_kilosort_output_name,
    default_pipeline_raw_output_layout,
    discover_completed_runs,
    discover_bin_files,
    find_meta_for_bin,
    is_concatenated_run_bin,
    mirrored_concat_base_dir,
    normalize_output_layout,
    parse_spikeglx_bin_name,
    validate_concat_inputs,
    validate_spikeglx_ap_bin,
)
from ..flow_layout import FlowLayout
from ..openephys import discover_openephys_recordings, is_openephys_staged_bin, stage_openephys_recording
from ..pipeline_order import format_step_order, runnable_order
from ..pipeline_step_cards import MirroredField, PipelineStepBoard, StepCardSpec, StepSettingsDialog
from ..side_nav import SideNavStack
from ..slay_env import describe_slay_environment
from ..slay_settings_dialog import (
    SlaySettingsDialog,
    load_slay_settings,
    save_slay_settings,
    stored_slay_python,
)
from ..string_builders import (
    CatGTSetupDialog,
    build_catgt_command_preview,
)
from ..tool_install_dialog import ToolInstallProgressDialog, ToolMaintenanceDialog, ToolStatus
from ..tool_installer import (
    NATIVE_TOOLS,
    default_tool_paths,
    detected_os,
    install_missing_tools as install_missing_preprocessing_tools,
    installed_kilosort_path,
    installed_kilosort_version,
    missing_tools,
    native_tool_is_installed,
    tool_display_name,
)
from ..workers import (
    ConcatenationConfig,
    ConcatenationWorker,
    EcephysPipelineConfig,
    EcephysPipelineWorker,
)


# Output-layout choices offered in Settings > Tool and outputs, in display order.
# The first entry is the historical (and still recommended) mirrored layout.
OUTPUT_LAYOUT_CHOICES = (
    ("Mirror rawData hierarchy (<session>/spike_sorting)", OUTPUT_LAYOUT_MIRROR),
    ("One folder per run (<Output root>/<run name>)", OUTPUT_LAYOUT_RUN_FOLDER),
    ("Output root itself (no extra folders)", OUTPUT_LAYOUT_EXACT),
)


class ToolInstallSignals(QtCore.QObject):
    """Signals emitted by the background external-tool installer."""

    log = QtCore.Signal(str)
    # (label, fraction): overall completion in [0, 1], or a negative value while a
    # step (a pip install) has no measurable progress.
    progress = QtCore.Signal(str, float)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class ToolInstallWorker(QtCore.QRunnable):
    """Download and configure missing preprocessing tools without blocking Qt."""

    def __init__(
        self,
        project_root: Path,
        paths: Dict[str, str],
        requested: List[str],
        force: bool = False,
    ) -> None:
        super().__init__()
        self.project_root = project_root
        self.paths = dict(paths)
        self.requested = list(requested)
        self.force = bool(force)
        self.signals = ToolInstallSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            installed = install_missing_preprocessing_tools(
                self.project_root,
                self.paths,
                requested=self.requested,
                report=self.signals.log.emit,
                progress=lambda label, fraction: self.signals.progress.emit(str(label), float(fraction)),
                force=self.force,
            )
        except Exception as exc:
            self.signals.failed.emit(str(exc))
            return
        self.signals.finished.emit(installed)


class BinDropList(QtWidgets.QListWidget):
    """List widget that accepts file drops and re-emits them as local paths.

    Dropped URLs are filtered to local files and forwarded via ``filesDropped``
    so the owning tab can validate and queue SpikeGLX AP bins.
    """

    filesDropped = QtCore.Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DropOnly)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if event.mimeData().hasUrls():
            files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            self.filesDropped.emit(files)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    # Quick-start steps painted in the empty drop zone: (title, detail).
    _EMPTY_STEPS = (
        ("Add recordings", "Drop SpikeGLX *.imecX.ap.bin files or Open Ephys recording folders here, or use Add recordings."),
        ("Choose the pipeline", "Open Settings on the left to pick CatGT, Kilosort, metrics and output folders."),
        ("Run the queue", "Press Run queue, follow progress in Log, then open finished runs from Completed."),
    )

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 (Qt API)
        """Draw the list normally, plus a quick-start guide while it is empty."""
        super().paintEvent(event)
        if self.count() > 0:
            return
        painter = QtGui.QPainter(self.viewport())
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_empty_state(painter, self.viewport().rect())
        painter.end()

    def _paint_empty_state(self, painter: QtGui.QPainter, area: QtCore.QRect) -> None:
        """Paint a centred drop icon, a headline and three numbered steps.

        Colors come from the widget palette so the guide follows the light and
        dark themes. The block scales down gracefully: the column width is
        capped at 620 px and shrinks with the viewport, and the icon is
        omitted when the viewport is too short to fit everything.
        """
        pal = self.palette()
        accent = pal.color(QtGui.QPalette.Highlight)
        text = pal.color(QtGui.QPalette.Text)
        muted = QtGui.QColor(text)
        muted.setAlphaF(0.62)

        col_w = min(620, max(260, area.width() - 48))
        text_w = col_w - 40
        fm = QtGui.QFontMetrics(self.font())
        # Measure each wrapped step so nothing overlaps or is cut off.
        detail_hs = [
            fm.boundingRect(QtCore.QRect(0, 0, text_w, 10_000), QtCore.Qt.TextWordWrap, d).height()
            for _, d in self._EMPTY_STEPS
        ]
        step_hs = [max(30, 22 + h) + 12 for h in detail_hs]
        icon_d = 56
        title_h = 30
        sub_h = 22
        steps_h = sum(step_hs)
        block_h = icon_d + 16 + title_h + sub_h + 22 + steps_h
        # On short viewports drop the icon first so the steps stay readable.
        show_icon = block_h <= area.height() - 24
        if not show_icon:
            block_h -= icon_d + 16
        x0 = area.center().x() - col_w // 2
        y = max(area.top() + 12, area.center().y() - block_h // 2)

        if show_icon:
            self._paint_drop_icon(painter, QtCore.QPointF(area.center().x(), y + icon_d / 2), icon_d, accent)
            y += icon_d + 16
        self._paint_text_block(painter, x0, y, col_w, title_h, sub_h, step_hs, text, muted, accent)

    @staticmethod
    def _paint_drop_icon(painter: QtGui.QPainter, c: QtCore.QPointF, icon_d: int, accent: QtGui.QColor) -> None:
        """Tinted disc of diameter ``icon_d`` centred at ``c`` with a down arrow into a tray."""
        disc = QtCore.QRectF(c.x() - icon_d / 2, c.y() - icon_d / 2, icon_d, icon_d)
        tint = QtGui.QColor(accent)
        tint.setAlphaF(0.12)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(tint)
        painter.drawEllipse(disc)
        pen = QtGui.QPen(accent, 3, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawLine(QtCore.QPointF(c.x(), c.y() - 16), QtCore.QPointF(c.x(), c.y() + 4))
        painter.drawPolyline(
            QtGui.QPolygonF(
                [QtCore.QPointF(c.x() - 8, c.y() - 4), QtCore.QPointF(c.x(), c.y() + 4), QtCore.QPointF(c.x() + 8, c.y() - 4)]
            )
        )
        painter.drawPolyline(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(c.x() - 14, c.y() + 6),
                    QtCore.QPointF(c.x() - 14, c.y() + 14),
                    QtCore.QPointF(c.x() + 14, c.y() + 14),
                    QtCore.QPointF(c.x() + 14, c.y() + 6),
                ]
            )
        )

    def _paint_text_block(
        self,
        painter: QtGui.QPainter,
        x0: int,
        y: int,
        col_w: int,
        title_h: int,
        sub_h: int,
        step_hs: list,
        text: QtGui.QColor,
        muted: QtGui.QColor,
        accent: QtGui.QColor,
    ) -> None:
        """Headline, subtitle and numbered steps, starting at ``y``."""
        pal = self.palette()
        # Headline and one-line subtitle.
        font = QtGui.QFont(self.font())
        # The app stylesheet sizes fonts in px, so scale whichever unit is set.
        if font.pixelSize() > 0:
            font.setPixelSize(round(font.pixelSize() * 1.35))
        else:
            font.setPointSizeF(font.pointSizeF() * 1.35)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(text)
        painter.drawText(QtCore.QRect(x0, y, col_w, title_h), QtCore.Qt.AlignCenter, "Drop SpikeGLX or Open Ephys recordings here")
        y += title_h
        font = QtGui.QFont(self.font())
        painter.setFont(font)
        painter.setPen(muted)
        painter.drawText(
            QtCore.QRect(x0, y, col_w, sub_h), QtCore.Qt.AlignCenter, "Three steps from raw recordings to sorted units"
        )
        y += sub_h + 22

        # Numbered steps: accent badge, bold title, wrapped muted detail.
        badge_font = QtGui.QFont(self.font())
        badge_font.setBold(True)
        title_font = QtGui.QFont(self.font())
        title_font.setBold(True)
        for i, ((title, detail), step_h) in enumerate(zip(self._EMPTY_STEPS, step_hs), start=1):
            badge = QtCore.QRectF(x0, y + 2, 26, 26)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(accent)
            painter.drawEllipse(badge)
            painter.setFont(badge_font)
            painter.setPen(pal.color(QtGui.QPalette.HighlightedText))
            painter.drawText(badge, QtCore.Qt.AlignCenter, str(i))
            tx = x0 + 40
            painter.setFont(title_font)
            painter.setPen(text)
            painter.drawText(QtCore.QRect(tx, y, col_w - 40, 20), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, title)
            painter.setFont(self.font())
            painter.setPen(muted)
            painter.drawText(
                QtCore.QRect(tx, y + 20, col_w - 40, step_h - 22),
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap,
                detail,
            )
            y += step_h


class StepStatusItem(QtWidgets.QWidget):
    """One pipeline step row in the live status panel.

    Shows a title, an icon (animated while running), a percent label, and a
    progress bar. The ``set_*`` methods switch between the pending, running,
    progressing, finished, and failed visual states.
    """

    _ASSET_ROOT = Path(__file__).resolve().parents[1] / "assets"
    _OK_ICON = _ASSET_ROOT / "ok-icon.png"
    _LOADING_ICON = _ASSET_ROOT / "loading-icon.gif"
    _FAILED_ICON = _ASSET_ROOT / "failed.gif"

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._movie: QtGui.QMovie | None = None
        self._title = title
        self.setProperty("stepStatusItem", True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.icon_label = QtWidgets.QLabel()
        self.icon_label.setFixedSize(18, 18)
        self.icon_label.setScaledContents(True)
        self.icon_label.setAlignment(QtCore.Qt.AlignCenter)
        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setObjectName("StepStatusTitle")
        self.percent_label = QtWidgets.QLabel("Pending")
        self.percent_label.setObjectName("StepStatusPercent")
        header.addWidget(self.icon_label, 0)
        header.addWidget(self.title_label, 1)
        header.addWidget(self.percent_label, 0)
        layout.addLayout(header)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setProperty("stepProgress", True)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress, 0)
        self.set_pending()

    def _clear_movie(self) -> None:
        if self._movie is not None:
            self._movie.stop()
        self._movie = None
        self.icon_label.clear()

    def _set_icon_pixmap(self, path: Path) -> None:
        self._clear_movie()
        pixmap = QtGui.QPixmap(str(path))
        if not pixmap.isNull():
            self.icon_label.setPixmap(pixmap.scaled(18, 18, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def _set_icon_movie(self, path: Path) -> None:
        self._clear_movie()
        movie = QtGui.QMovie(str(path))
        if not movie.isValid():
            return
        movie.setScaledSize(QtCore.QSize(18, 18))
        self.icon_label.setMovie(movie)
        movie.start()
        self._movie = movie

    def set_pending(self) -> None:
        self._clear_movie()
        self.percent_label.setText("Pending")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

    def set_running(self) -> None:
        self._set_icon_movie(self._LOADING_ICON)
        self.percent_label.setText("Running")
        self.progress.setRange(0, 0)

    def set_progress(self, percent: int) -> None:
        percent = max(0, min(100, int(percent)))
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 100)
        self.progress.setValue(percent)
        self.percent_label.setText(f"{percent}%")
        if percent < 100 and self._movie is None:
            self._set_icon_movie(self._LOADING_ICON)

    def set_finished(self) -> None:
        self._set_icon_pixmap(self._OK_ICON)
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.percent_label.setText("100%")

    def set_failed(self) -> None:
        self._set_icon_movie(self._FAILED_ICON)
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 100)
        self.percent_label.setText("Failed")


class Ks4AdvancedDialog(QtWidgets.QDialog):
    """Form dialog for the advanced Kilosort 4 parameters.

    Builds one editor per entry in ``PARAM_SPECS`` (grouped by ``PARAM_GROUPS``)
    and exposes the edited values via ``values()``. Blank float fields default to
    the spec default, with NaN defaults mapped to ``None`` to request auto-estimation.
    """

    PARAM_SPECS = [
        ("n_chan_bin", int, 385, "Total channels in the binary file (including non-ephys channels)."),
        ("batch_size", int, 60000, "Number of samples per sorting batch."),
        ("Th_universal", float, 9.0, "Universal spike detection threshold. Lower to detect more units."),
        ("Th_learned", float, 8.0, "Learned-template threshold. Lower if neurons disappear/reappear over time."),
        ("Th_single_ch", float, 8.0, "Single-channel threshold in PCA projection space."),
        ("nblocks", int, 5, "Drift correction blocks: 0=off, 1=rigid, >1=non-rigid."),
        ("tmin", float, 0.0, "Start time (s) included in sorting."),
        ("tmax", float, -1.0, "End time (s). Use -1 for full session (equivalent to inf)."),
        ("nt", int, 61, "Number of time samples in waveform representation."),
        ("dmin", float, float("nan"), "Vertical spacing for universal templates (um); use NaN to auto-estimate."),
        ("dminx", float, 32.0, "Lateral spacing for universal templates (um)."),
        ("min_template_size", float, 10.0, "Minimum Gaussian template size (um)."),
        ("nearest_chans", int, 10, "Nearest channels for local maxima during detection."),
        ("nearest_templates", int, 150, "Nearest templates for local maxima during detection."),
        ("template_sizes", int, 7, "Number of template sizes tested."),
        ("templates_from_data", bool, True, "If true, initialize templates from data."),
        ("whitening_range", int, 32, "Channels used for whitening each channel."),
        ("sig_interp", float, 20.0, "Sigma (um) for drift interpolation."),
        ("ccg_threshold", float, 0.1, "CCG refractory-violation threshold for split/merge."),
        ("acg_threshold", float, 0.25, "ACG refractory-violation threshold for unit quality."),
        ("template_seed", int, 1, "Seed for template initialization."),
        ("cluster_seed", int, 1, "Seed for clustering."),
    ]
    PARAM_GROUPS = [
        (
            "Input and timing",
            "Input and timing",
            "Core data-shape and time-window values for the sorter.",
            ["n_chan_bin", "batch_size", "tmin", "tmax", "nt"],
        ),
        (
            "Detection",
            "Detection",
            "Thresholds and nearest-neighbor settings that control spike detection sensitivity.",
            ["Th_universal", "Th_learned", "Th_single_ch", "nearest_chans", "nearest_templates"],
        ),
        (
            "Templates and drift",
            "Templates and drift",
            "Template geometry and drift-correction parameters.",
            ["nblocks", "dmin", "dminx", "min_template_size", "template_sizes", "templates_from_data", "whitening_range", "sig_interp"],
        ),
        (
            "Quality and seeds",
            "Quality and seeds",
            "Split/merge quality thresholds and reproducibility seeds.",
            ["ccg_threshold", "acg_threshold", "template_seed", "cluster_seed"],
        ),
    ]

    def __init__(self, values: Dict[str, object], parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("compactDialog", True)
        self.setWindowTitle("Advanced KS4 Parameters")
        self.resize(960, 700)
        main = QtWidgets.QVBoxLayout(self)
        self._editors: Dict[str, QtWidgets.QWidget] = {}

        note = QtWidgets.QLabel("Only parameters supported by current ks4_helper schema are shown here.")
        note.setObjectName("SectionHint")
        note.setWordWrap(True)
        main.addWidget(note)

        sections = SideNavStack(
            "Sections",
            "Edit one KS4 parameter group at a time instead of scrolling through a long form.",
        )
        main.addWidget(sections, 1)

        spec_by_key = {key: (key, typ, default, desc) for key, typ, default, desc in self.PARAM_SPECS}

        def _editor_for_spec(key: str, typ, default, desc: str) -> QtWidgets.QWidget:
            val = values.get(key, default)
            editor: QtWidgets.QWidget
            if typ is bool:
                w = QtWidgets.QCheckBox()
                w.setChecked(bool(val))
                editor = w
            else:
                w = QtWidgets.QLineEdit(str(val))
                editor = w
            help_btn = QtWidgets.QToolButton()
            help_btn.setText("?")
            help_btn.setToolTip(desc)
            help_btn.setAutoRaise(True)
            help_btn.setProperty("helpButton", True)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(editor, 1)
            row.addWidget(help_btn, 0)
            wrap = QtWidgets.QWidget()
            wrap.setLayout(row)
            self._editors[key] = editor
            return wrap

        for label, title, subtitle, keys in self.PARAM_GROUPS:
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.setSpacing(12)
            box = QtWidgets.QGroupBox(title)
            box.setProperty("settingsSection", True)
            box_layout = QtWidgets.QVBoxLayout(box)
            box_layout.setSpacing(10)
            hint = QtWidgets.QLabel(subtitle)
            hint.setObjectName("SectionHint")
            hint.setWordWrap(True)
            box_layout.addWidget(hint)
            form = QtWidgets.QFormLayout()
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
            form.setFormAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
            form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            form.setHorizontalSpacing(14)
            form.setVerticalSpacing(10)
            for key in keys:
                _key, typ, default, desc = spec_by_key[key]
                form.addRow(key, _editor_for_spec(key, typ, default, desc))
            box_layout.addLayout(form)
            page_layout.addWidget(box)
            page_layout.addStretch(1)
            sections.add_page(label, page)

        sections.setCurrentIndex(0)
        self.sections = sections

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        main.addWidget(btns)

    def values(self) -> Dict[str, object]:
        """Collect the edited parameters, coercing each field to its spec type.

        Empty fields fall back to the spec default (NaN float defaults become
        ``None``). For floats, ``inf`` maps to ``-1.0`` (full session) and
        ``nan``/``none``/``auto`` map to ``None``. Unparsable input keeps the default.
        """
        out: Dict[str, object] = {}
        for key, typ, default, _desc in self.PARAM_SPECS:
            ed = self._editors[key]
            if typ is bool and isinstance(ed, QtWidgets.QCheckBox):
                out[key] = bool(ed.isChecked())
                continue
            txt = ed.text().strip() if isinstance(ed, QtWidgets.QLineEdit) else ""
            if txt == "":
                if isinstance(default, float) and math.isnan(default):
                    out[key] = None
                else:
                    out[key] = default
                continue
            try:
                if typ is int:
                    out[key] = int(float(txt))
                elif typ is float:
                    if txt.lower() in {"inf", "np.inf"}:
                        out[key] = -1.0
                    elif txt.lower() in {"nan", "none", "auto"}:
                        out[key] = None
                    else:
                        out[key] = float(txt)
                else:
                    out[key] = txt
            except Exception:
                out[key] = default
        return out


class ConcatenateDialog(QtWidgets.QDialog):
    """Configure a multi-session concatenation for joint spike sorting."""

    def __init__(
        self,
        source_runs: List[str],
        default_run_name: str,
        defaults: Dict[str, object],
        dest_resolver: Callable[[str], str],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("compactDialog", True)
        self.setWindowTitle("Concatenate recordings for joint spike sorting")
        self.resize(680, 540)
        # Resolves a combined run name to the destination folder under the
        # Output root from settings; the output location is not user-editable.
        self._dest_resolver = dest_resolver

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(12)

        intro = QtWidgets.QLabel(
            "Fuse the selected AP recordings into one binary so Kilosort sorts them together and "
            "assigns the same unit identities across sessions. The original recordings are left "
            "untouched, and a split-info map is saved so sorted spikes can be separated back into "
            "each session afterward. Concatenation follows the order listed below (queue order)."
        )
        intro.setObjectName("SectionHint")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        order_label = QtWidgets.QLabel("Concatenation order")
        order_label.setObjectName("FieldTitle")
        layout.addWidget(order_label)
        order_list = QtWidgets.QListWidget()
        order_list.setAlternatingRowColors(True)
        order_list.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        order_list.setMaximumHeight(150)
        for idx, run in enumerate(source_runs, start=1):
            order_list.addItem(f"{idx}. {run}")
        layout.addWidget(order_list)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self.ed_run = QtWidgets.QLineEdit(default_run_name)
        # Output location is derived from the Output root in settings and follows
        # the combined run name; shown read-only so the user can see where it lands.
        self.lbl_dest = QtWidgets.QLineEdit(self._dest_resolver(default_run_name))
        self.lbl_dest.setReadOnly(True)
        self.lbl_dest.setProperty("role", "ghost")
        self.lbl_dest.setToolTip(
            "Derived from the Output root in Settings and the combined run name. "
            "Change the Output root in the preprocessing Settings to move it."
        )

        self.ck_svd = QtWidgets.QCheckBox("Remove shared SVD components (artifact cleaning)")
        self.ck_svd.setChecked(bool(defaults.get("svd_clean", True)))
        self.ck_svd.setToolTip(
            "Removes the leading shared spatial components of the AP channel block batch by batch, "
            "matching the legacy MATLAB concatenateAndCleanBinaries denoising. Turn off for a plain "
            "raw concatenation when CatGT filtering will run afterward."
        )
        self.sp_comp = QtWidgets.QSpinBox()
        self.sp_comp.setRange(0, 50)
        self.sp_comp.setValue(int(defaults.get("n_svd_components", 5)))
        self.sp_batch = QtWidgets.QDoubleSpinBox()
        self.sp_batch.setRange(0.05, 10.0)
        self.sp_batch.setDecimals(2)
        self.sp_batch.setSingleStep(0.1)
        self.sp_batch.setValue(float(defaults.get("batch_seconds", 0.5)))

        self.ck_extract_ni = QtWidgets.QCheckBox(
            "Also queue NI event extraction (CatGT extract-only) for each source session"
        )
        self.ck_extract_ni.setChecked(bool(defaults.get("extract_ni", True)))
        self.ck_extract_ni.setToolTip(
            "Queues each original session for a CatGT extract-only pass so its NI digital/analog "
            "event files are produced. The joint sort is done on the fused file, while events stay "
            "per session; the curation 'Split concat → sessions' step then attaches each session's "
            "events to its split spike trains. The source sessions are switched to events-only in "
            "the queue so they are not sorted again individually."
        )

        form.addRow("Combined run name", self.ed_run)
        form.addRow("Output folder", self.lbl_dest)
        form.addRow("", self.ck_svd)
        form.addRow("SVD components to remove", self.sp_comp)
        form.addRow("SVD batch length (s)", self.sp_batch)
        form.addRow("", self.ck_extract_ni)
        layout.addLayout(form)

        note = QtWidgets.QLabel(
            "A new SpikeGLX-style run folder is created under the Output root from Settings "
            "(mirroring the raw hierarchy), named after the combined run, so every downstream "
            "preprocessing step (CatGT, Kilosort, metrics) treats the fused file like an ordinary "
            "recording."
        )
        note.setObjectName("SectionHint")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        btns.button(QtWidgets.QDialogButtonBox.Ok).setText("Concatenate")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self.ed_run.textChanged.connect(self._refresh_dest)
        self.ck_svd.toggled.connect(self.sp_comp.setEnabled)
        self.ck_svd.toggled.connect(self.sp_batch.setEnabled)
        self.sp_comp.setEnabled(self.ck_svd.isChecked())
        self.sp_batch.setEnabled(self.ck_svd.isChecked())

    def _refresh_dest(self, run_name: str) -> None:
        """Update the read-only destination preview as the run name is edited."""
        self.lbl_dest.setText(self._dest_resolver(run_name.strip()))

    def values(self) -> Dict[str, object]:
        return {
            "run_name": self.ed_run.text().strip(),
            "svd_clean": self.ck_svd.isChecked(),
            "n_svd_components": int(self.sp_comp.value()),
            "batch_seconds": float(self.sp_batch.value()),
            "extract_ni": self.ck_extract_ni.isChecked(),
        }


class PreprocessingTab(QtWidgets.QWidget):
    """Main preprocessing tab: queue, settings, run control, and history.

    Owns the run queue and raw-run catalog, the per-step configuration widgets,
    and the completed-runs list. Submits jobs to the shared thread pool through
    ``EcephysPipelineWorker`` (and ``ConcatenationWorker`` for fused runs), and
    emits the ``open*Requested`` signals so the host window can switch tabs.
    """

    openCurationRequested = QtCore.Signal(list)
    openPostProcessingRequested = QtCore.Signal(str)
    openHistologyRequested = QtCore.Signal(str)
    saveSettingsFileRequested = QtCore.Signal()
    loadSettingsFileRequested = QtCore.Signal()
    _OK_ICON = Path(__file__).resolve().parents[1] / "assets" / "ok-icon.png"

    def __init__(self, thread_pool: QtCore.QThreadPool) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.pool = thread_pool
        self.settings = QtCore.QSettings("NeuroPyGuiN", "NeuroPyGuiN")
        self._settings_sync_timer = QtCore.QTimer(self)
        self._settings_sync_timer.setSingleShot(True)
        self._settings_sync_timer.setInterval(200)
        self._settings_sync_timer.timeout.connect(self.settings.sync)
        self._restoring_settings = False
        self.jobs: List[Dict[str, str]] = []
        self._raw_run_catalog: Dict[str, Dict[str, str]] = {}
        self.completed_runs: List[Dict[str, object]] = []
        self._queue: List[Dict[str, str]] = []
        self._running = False
        self._queue_cfg: EcephysPipelineConfig | None = None
        self._concatenating = False
        self._pending_concat_ni_extract: List[str] = []
        self._ks4_adv_params: Dict[str, object] = {}
        self._catgt_probe_count = 1
        self._catgt_probe_ids = "0"
        self._active_run_context: Dict[str, object] | None = None
        self._tool_install_worker: ToolInstallWorker | None = None
        self._tool_install_dialog: ToolInstallProgressDialog | None = None

        self._build_ui()
        self._restore_settings()
        self._refresh_tool_status()
        QtCore.QTimer.singleShot(900, self._offer_missing_tools)

    def _build_ui(self) -> None:
        main = QtWidgets.QVBoxLayout(self)
        main.setContentsMargins(18, 16, 18, 18)
        main.setSpacing(14)
        def help_button(text: str) -> QtWidgets.QToolButton:
            q = QtWidgets.QToolButton()
            q.setText("?")
            q.setAutoRaise(True)
            q.setToolTip(text)
            q.setProperty("helpButton", True)
            return q

        def with_help(widget: QtWidgets.QWidget, text: str) -> QtWidgets.QWidget:
            q = help_button(text)
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(widget, 1)
            row.addWidget(q, 0)
            host = QtWidgets.QWidget()
            host.setLayout(row)
            return host

        def make_field(title: str, widget: QtWidgets.QWidget, text: str) -> QtWidgets.QWidget:
            title_label = QtWidgets.QLabel(title)
            title_label.setObjectName("FieldTitle")
            title_label.setWordWrap(True)
            header = QtWidgets.QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(6)
            header.addWidget(title_label, 1)
            header.addWidget(help_button(text), 0)
            layout = QtWidgets.QVBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)
            layout.addLayout(header)
            layout.addWidget(widget, 0)
            host = QtWidgets.QWidget()
            host.setLayout(layout)
            return host

        def make_section(title: str, subtitle: str) -> tuple[QtWidgets.QGroupBox, QtWidgets.QGridLayout]:
            box = QtWidgets.QGroupBox(title)
            box.setProperty("settingsSection", True)
            layout = QtWidgets.QVBoxLayout(box)
            layout.setSpacing(10)
            hint = QtWidgets.QLabel(subtitle)
            hint.setObjectName("SectionHint")
            hint.setWordWrap(True)
            layout.addWidget(hint)
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(10)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            layout.addLayout(grid)
            return box, grid

        self.btn_add_recordings = QtWidgets.QPushButton()
        self.btn_add_recordings.setText("Add recordings")
        self.btn_add_recordings.setProperty("role", "secondary")
        self.menu_add_recordings = QtWidgets.QMenu(self.btn_add_recordings)
        self.act_add_files = self.menu_add_recordings.addAction("Add recording files (SpikeGLX / Open Ephys)...")
        self.act_add_folder = self.menu_add_recordings.addAction("Add folder...")
        self.act_scan_raw_root = self.menu_add_recordings.addAction("Scan raw data folder...")
        self.menu_add_recordings.addSeparator()
        self.menu_recent_files = self.menu_add_recordings.addMenu("Recent AP files")
        self.menu_recent_folders = self.menu_add_recordings.addMenu("Recent folders")
        self.act_clear_queue = QtGui.QAction("Clear queue and discovered runs", self)
        self.menu_recent_files.aboutToShow.connect(
            lambda: self._populate_recent_menu(self.menu_recent_files, "recent_files", "AP file")
        )
        self.menu_recent_folders.aboutToShow.connect(
            lambda: self._populate_recent_menu(self.menu_recent_folders, "recent_folders", "folder")
        )
        self.btn_add_recordings.setMenu(self.menu_add_recordings)
        self.act_add_files.triggered.connect(self._open_add_files)
        self.act_add_folder.triggered.connect(self._open_add_folder)
        self.act_scan_raw_root.triggered.connect(self._open_scan_raw_root)
        self.act_clear_queue.triggered.connect(self._clear)
        self.cb_queue_filter = QtWidgets.QComboBox()
        self.cb_queue_filter.addItem("Non-processed", "non_processed")
        self.cb_queue_filter.addItem("All runs", "all")
        self.btn_concat = QtWidgets.QPushButton("Concatenate selected")
        self.btn_remove = QtWidgets.QPushButton("Remove selected")
        self.btn_run = QtWidgets.QPushButton("Run queue")
        self.btn_concat.setProperty("role", "secondary")
        self.btn_concat.setEnabled(False)
        self.btn_concat.setVisible(False)
        self.btn_concat.setToolTip(
            "Fuse 2+ selected AP recordings into a single binary so Kilosort sorts them jointly and "
            "tracks the same units across sessions. Produces a new queued run plus a split-info map "
            "for separating spikes per session afterward."
        )
        self.btn_remove.setProperty("role", "ghost")
        self.btn_remove.setVisible(False)
        self.btn_run.setProperty("role", "primary")
        self.btn_add_recordings.setToolTip(
            "Add AP files or folders, scan a raw data folder, or reopen a recent location."
        )
        self.btn_run.setToolTip("Process all queued recordings with the pipeline chosen in Settings.")
        self.cb_queue_filter.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cb_queue_filter.setToolTip("Show only runs that still need processing, or every known raw run.")

        def make_cluster(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
            """Group related controls so they stay together when the toolbar wraps."""
            host = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            for w in widgets:
                # Never let Qt squeeze a control below its label width.
                w.ensurePolished()
                w.setMinimumWidth(w.sizeHint().width())
                row.addWidget(w)
            return host

        filter_label = QtWidgets.QLabel("Show")
        filter_label.setObjectName("FieldTitle")
        # FlowLayout wraps whole clusters onto a new row instead of clipping text
        # when the window is narrower than the full toolbar.
        toolbar = QtWidgets.QWidget()
        top = FlowLayout(toolbar, h_spacing=14, v_spacing=8)
        top.addWidget(make_cluster(self.btn_add_recordings))
        top.addWidget(make_cluster(filter_label, self.cb_queue_filter))
        top.addWidget(make_cluster(self.btn_concat, self.btn_remove, self.btn_run))

        self.list_jobs = BinDropList()
        self.list_jobs.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list_jobs.setToolTip(
            "Drop SpikeGLX AP files (*.imecX.ap.bin) or Open Ephys recordings "
            "(a session / Record Node folder, structure.oebin, or continuous.dat)"
        )
        self.list_jobs.setProperty("dropZone", True)
        self.list_jobs.setAlternatingRowColors(True)
        self.list_jobs.setSpacing(4)
        self.list_jobs.setMinimumHeight(220)
        self.list_jobs.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.list_jobs.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)

        config = QtWidgets.QGroupBox("Integrated ecephys spike sorting preprocessing")
        config.setProperty("settingsSection", True)
        config.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        config_layout = QtWidgets.QVBoxLayout(config)
        config_layout.setSpacing(12)

        self.ck_catgt = QtWidgets.QCheckBox("CatGT")
        self.ck_catgt_extract_only = QtWidgets.QCheckBox("CatGT extract-only")
        self.ck_save_catgt_ap_bin = QtWidgets.QCheckBox("Save CatGT AP bin")
        self.ck_tprime = QtWidgets.QCheckBox("TPrime")
        self.ck_ks = QtWidgets.QCheckBox("Kilosort")
        self.ck_post = QtWidgets.QCheckBox("Kilosort Postprocessing")
        self.ck_noise = QtWidgets.QCheckBox("Noise Templates")
        self.ck_wvf = QtWidgets.QCheckBox("Mean Waveforms")
        self.ck_qm = QtWidgets.QCheckBox("Quality Metrics")
        self.ck_pybomb = QtWidgets.QCheckBox("py_bombcell")
        self.ck_slay = QtWidgets.QCheckBox("SLAy auto-merge")
        self.ck_slay.setToolTip(
            "Optional curation step: SLAy (Koukuntla et al. 2025) finds units that one neuron was split "
            "into, from waveform similarity and cross-correlograms. It runs where you place it in the list "
            "(Noise Templates must come before it) and in its own Python 3.11 environment (set it up once "
            "in Curation > SLAy merges). By default it only suggests merges (CSV, figures and a "
            "'slay_group' column in phy); applying them is opt-in and undoable."
        )

        self.ck_catgt.setChecked(True)
        self.ck_ks.setChecked(True)
        self.ck_post.setChecked(True)
        self.ck_wvf.setChecked(True)
        self.ck_qm.setChecked(True)
        self.ck_pybomb.setChecked(True)
        self.ck_catgt_extract_only.setToolTip(
            "Run a CatGT extract-only pass to regenerate XA/XD/XIA/XID event text files without repeating filtering "
            "or gfix. Queue the raw *.imecX.ap.bin input for NI extraction or TPrime alignment because the NI "
            "stream lives at the run root; existing *_tcat inputs are only suitable for probe/AP-only reruns. "
            "Neural band output settings apply to the regular CatGT pass, not this event-only mode."
        )
        self.ck_save_catgt_ap_bin.setToolTip(
            "When enabled, raw-input CatGT extract-only reruns keep a real *_tcat.imecX.ap.bin in the CatGT folder "
            "by running the full CatGT AP-processing path. Disable this to regenerate only the extractor text files."
        )

        # One reorderable card per step: the cards host the checkboxes above,
        # so persistence and the run config keep reading the same widgets.
        self.step_board = PipelineStepBoard(self._step_card_specs())

        self.cb_ks_ver = QtWidgets.QComboBox()
        self.cb_ks_ver.addItems(["4", "3.0", "2.5", "2.0"])
        self.btn_adv_ks4 = QtWidgets.QPushButton("Advanced sorting parameters")
        self.btn_adv_ks4.setProperty("role", "secondary")

        self.ed_gate = QtWidgets.QLineEdit("current")
        self.ed_trigger = QtWidgets.QLineEdit("current")
        self.ed_probe = QtWidgets.QLineEdit("current")
        for hidden_selector in [self.ed_gate, self.ed_trigger, self.ed_probe]:
            hidden_selector.setVisible(False)
        self.ed_region = QtWidgets.QLineEdit("default")
        self.ed_ks_th = QtWidgets.QLineEdit("[8,9]")
        self.ed_ks_th.setVisible(False)
        self.sp_ks_th_universal = QtWidgets.QDoubleSpinBox()
        self.sp_ks_th_universal.setRange(0.1, 50.0)
        self.sp_ks_th_universal.setDecimals(1)
        self.sp_ks_th_universal.setValue(8.0)
        self.sp_ks_th_learned = QtWidgets.QDoubleSpinBox()
        self.sp_ks_th_learned.setRange(0.1, 50.0)
        self.sp_ks_th_learned.setDecimals(1)
        self.sp_ks_th_learned.setValue(9.0)
        self.sp_ks4_batch_size = QtWidgets.QSpinBox()
        self.sp_ks4_batch_size.setRange(10000, 240000)
        self.sp_ks4_batch_size.setSingleStep(10000)
        self.sp_ks4_batch_size.setValue(60000)
        self.sp_ks4_nblocks = QtWidgets.QSpinBox()
        self.sp_ks4_nblocks.setRange(0, 20)
        self.sp_ks4_nblocks.setValue(5)
        self.sp_ks4_tmin = QtWidgets.QDoubleSpinBox()
        self.sp_ks4_tmin.setRange(0.0, 86400.0)
        self.sp_ks4_tmin.setDecimals(1)
        self.sp_ks4_tmin.setSuffix(" s")
        self.sp_ks4_tmax = QtWidgets.QDoubleSpinBox()
        self.sp_ks4_tmax.setRange(-1.0, 86400.0)
        self.sp_ks4_tmax.setDecimals(1)
        self.sp_ks4_tmax.setSuffix(" s")
        self.sp_ks4_tmax.setValue(-1.0)
        self.ed_qm_isi = QtWidgets.QDoubleSpinBox()
        self.ed_qm_isi.setRange(0.0001, 0.01)
        self.ed_qm_isi.setDecimals(4)
        self.ed_qm_isi.setValue(0.002)
        self.ed_sync_period = QtWidgets.QDoubleSpinBox()
        self.ed_sync_period.setRange(0.1, 10.0)
        self.ed_sync_period.setValue(1.0)
        self.ed_sync_period.setDecimals(3)

        self.ed_ni_extract = QtWidgets.QLineEdit("-xd=0,0,8,7,0 -xd=0,0,8,5,0 -xd=0,0,8,6,0 -xd=0,0,8,3,0")
        self.ed_tostream = QtWidgets.QLineEdit("imec0")
        self.ed_ni_extract.setReadOnly(True)
        self.ed_tostream.setReadOnly(True)
        self.ed_catgt_cmd = QtWidgets.QLineEdit("-prb_fld -out_prb_fld -apfilter=butter,12,300,10000 -gfix=0.4,0.10,0.02")
        self.ed_catgt_cmd.setReadOnly(True)
        self.cb_catgt_output_streams = QtWidgets.QComboBox()
        self.cb_catgt_output_streams.addItem("AP", "ap")
        self.cb_catgt_output_streams.addItem("LFP", "lfp")
        self.cb_catgt_output_streams.addItem("AP + LFP", "both")
        self.cb_catgt_output_streams.setToolTip(
            "Choose which probe bands CatGT writes. LFP can be generated from full-band AP data, "
            "including an existing CatGT AP output."
        )
        self.sp_catgt_lf_lowpass = QtWidgets.QDoubleSpinBox()
        self.sp_catgt_lf_lowpass.setRange(1.0, 1000.0)
        self.sp_catgt_lf_lowpass.setDecimals(1)
        self.sp_catgt_lf_lowpass.setValue(300.0)
        self.sp_catgt_lf_downsample = QtWidgets.QComboBox()
        self.sp_catgt_lf_downsample.addItems(["2", "3", "4", "5", "6", "10", "12", "15", "20", "25", "30"])
        self.sp_catgt_lf_downsample.setCurrentText("12")
        self.lbl_catgt_summary = QtWidgets.QLabel()
        self.lbl_catgt_summary.setObjectName("SectionHint")
        self.lbl_catgt_summary.setWordWrap(True)
        self.txt_catgt_preview = QtWidgets.QPlainTextEdit()
        self.txt_catgt_preview.setReadOnly(True)
        self.txt_catgt_preview.setLineWrapMode(QtWidgets.QPlainTextEdit.WidgetWidth)
        self.txt_catgt_preview.setFixedHeight(94)
        self.txt_catgt_preview.setFont(QtGui.QFont("Consolas", 9))
        self.btn_configure_catgt = QtWidgets.QPushButton("Configure CatGT…")
        self.btn_configure_catgt.setProperty("role", "secondary")
        self.btn_configure_catgt.setToolTip(
            "Choose gates, triggers, probe, AP/LFP filtering, event extraction, and synchronization in one guided window."
        )
        self.btn_build_catgt = self.btn_configure_catgt
        self.cb_catgt_car_mode = QtWidgets.QComboBox()
        self.cb_catgt_car_mode.addItems(["gbldmx", "gblcar", "loccar", "none"])
        self.sp_loccar_min = QtWidgets.QDoubleSpinBox()
        self.sp_loccar_min.setRange(1.0, 500.0)
        self.sp_loccar_min.setValue(40.0)
        self.sp_loccar_max = QtWidgets.QDoubleSpinBox()
        self.sp_loccar_max.setRange(1.0, 1000.0)
        self.sp_loccar_max.setValue(160.0)
        for generated_control in [
            self.cb_catgt_output_streams,
            self.sp_catgt_lf_lowpass,
            self.sp_catgt_lf_downsample,
            self.cb_catgt_car_mode,
            self.sp_loccar_min,
            self.sp_loccar_max,
        ]:
            generated_control.setVisible(False)
        self.sp_ks4_dup_ms = QtWidgets.QDoubleSpinBox()
        self.sp_ks4_dup_ms.setDecimals(3)
        self.sp_ks4_dup_ms.setRange(0.01, 2.0)
        self.sp_ks4_dup_ms.setValue(0.25)
        self.sp_ks4_min_template = QtWidgets.QDoubleSpinBox()
        self.sp_ks4_min_template.setRange(1.0, 100.0)
        self.sp_ks4_min_template.setValue(10.0)
        self.sp_cwaves_um = QtWidgets.QDoubleSpinBox()
        self.sp_cwaves_um.setRange(10.0, 400.0)
        self.sp_cwaves_um.setValue(160.0)

        project_root = Path(__file__).resolve().parents[2]
        platform_tool_paths = default_tool_paths(project_root)
        self.ed_catgt_path = QtWidgets.QLineEdit(platform_tool_paths.get("catgt", ""))
        self.ed_tprime_path = QtWidgets.QLineEdit(platform_tool_paths.get("tprime", ""))
        self.ed_cwaves_path = QtWidgets.QLineEdit(platform_tool_paths.get("cwaves", ""))
        self.ed_ks4_repo = QtWidgets.QLineEdit(platform_tool_paths["kilosort"])
        self.ed_ks_tmp = QtWidgets.QLineEdit(str((Path.cwd() / "kilosort_datatemp").resolve()))

        btn_catgt_path = QtWidgets.QPushButton("Browse")
        btn_tprime_path = QtWidgets.QPushButton("Browse")
        btn_cwaves_path = QtWidgets.QPushButton("Browse")
        btn_ks4_repo = QtWidgets.QPushButton("Browse")
        btn_ks_tmp = QtWidgets.QPushButton("Browse")
        for btn in [btn_catgt_path, btn_tprime_path, btn_cwaves_path, btn_ks4_repo, btn_ks_tmp]:
            btn.setProperty("role", "ghost")

        row_catgt_path = QtWidgets.QHBoxLayout(); row_catgt_path.setContentsMargins(0, 0, 0, 0)
        row_tprime_path = QtWidgets.QHBoxLayout(); row_tprime_path.setContentsMargins(0, 0, 0, 0)
        row_cwaves_path = QtWidgets.QHBoxLayout(); row_cwaves_path.setContentsMargins(0, 0, 0, 0)
        row_ks4_repo = QtWidgets.QHBoxLayout(); row_ks4_repo.setContentsMargins(0, 0, 0, 0)
        row_ks_tmp = QtWidgets.QHBoxLayout(); row_ks_tmp.setContentsMargins(0, 0, 0, 0)
        for row, ed, btn in [
            (row_catgt_path, self.ed_catgt_path, btn_catgt_path),
            (row_tprime_path, self.ed_tprime_path, btn_tprime_path),
            (row_cwaves_path, self.ed_cwaves_path, btn_cwaves_path),
            (row_ks4_repo, self.ed_ks4_repo, btn_ks4_repo),
            (row_ks_tmp, self.ed_ks_tmp, btn_ks_tmp),
        ]:
            row.addWidget(ed, 1)
            row.addWidget(btn, 0)
        wrap_catgt_path = QtWidgets.QWidget(); wrap_catgt_path.setLayout(row_catgt_path)
        wrap_tprime_path = QtWidgets.QWidget(); wrap_tprime_path.setLayout(row_tprime_path)
        wrap_cwaves_path = QtWidgets.QWidget(); wrap_cwaves_path.setLayout(row_cwaves_path)
        wrap_ks4_repo = QtWidgets.QWidget(); wrap_ks4_repo.setLayout(row_ks4_repo)
        wrap_ks_tmp = QtWidgets.QWidget(); wrap_ks_tmp.setLayout(row_ks_tmp)

        row_catgt_setup = QtWidgets.QHBoxLayout()
        row_catgt_setup.setContentsMargins(0, 0, 0, 0)
        row_catgt_setup.addWidget(self.lbl_catgt_summary, 1)
        row_catgt_setup.addWidget(self.btn_configure_catgt, 0)
        wrap_catgt_setup = QtWidgets.QWidget()
        wrap_catgt_setup.setLayout(row_catgt_setup)

        row_catgt_cmd = QtWidgets.QHBoxLayout()
        row_catgt_cmd.setContentsMargins(0, 0, 0, 0)
        row_catgt_cmd.addWidget(self.ed_catgt_cmd, 1)
        wrap_catgt_cmd = QtWidgets.QWidget()
        wrap_catgt_cmd.setLayout(row_catgt_cmd)

        self.ed_output = QtWidgets.QLineEdit(str((Path.cwd() / "NeuroPyGuiN_output").resolve()))

        # Where a run is written under the Output root. Mirroring stays the default
        # (it keeps batches organised like rawData), but it is a choice now: users
        # who just want their results in the folder they picked can say so.
        self.cb_output_layout = QtWidgets.QComboBox()
        for label, mode in OUTPUT_LAYOUT_CHOICES:
            self.cb_output_layout.addItem(label, mode)
        self.cb_output_layout.setToolTip(
            "Mirror rawData hierarchy: <Output root>/<project>/<animal>/[<experiment>]/<session>/"
            "spike_sorting/, matching the raw tree (recommended for batches).\n"
            "One folder per run: <Output root>/<run name>/.\n"
            "Output root itself: results are written straight into the folder above, with no "
            "extra levels. Queue more than one run and they share that folder."
        )
        self.lbl_output_preview = QtWidgets.QLabel()
        self.lbl_output_preview.setObjectName("SectionHint")
        self.lbl_output_preview.setWordWrap(True)
        layout_col = QtWidgets.QVBoxLayout()
        layout_col.setContentsMargins(0, 0, 0, 0)
        layout_col.setSpacing(4)
        layout_col.addWidget(self.cb_output_layout)
        layout_col.addWidget(self.lbl_output_preview)
        output_layout_wrap = QtWidgets.QWidget()
        output_layout_wrap.setLayout(layout_col)
        self._output_layout_wrap = output_layout_wrap

        btn_output = QtWidgets.QPushButton("Browse")
        btn_output.setProperty("role", "ghost")
        out_row = QtWidgets.QHBoxLayout()
        out_row.setContentsMargins(0, 0, 0, 0)
        out_row.addWidget(self.ed_output)
        out_row.addWidget(btn_output)
        out_wrap = QtWidgets.QWidget()
        out_wrap.setLayout(out_row)

        self.ed_json = QtWidgets.QLineEdit(str((Path.cwd() / "NeuroPyGuiN_json").resolve()))
        btn_json = QtWidgets.QPushButton("Browse")
        btn_json.setProperty("role", "ghost")
        json_row = QtWidgets.QHBoxLayout()
        json_row.setContentsMargins(0, 0, 0, 0)
        json_row.addWidget(self.ed_json)
        json_row.addWidget(btn_json)
        json_wrap = QtWidgets.QWidget()
        json_wrap.setLayout(json_row)

        steps_box = QtWidgets.QGroupBox("Pipeline steps")
        steps_box.setProperty("settingsSection", True)
        steps_layout = QtWidgets.QVBoxLayout(steps_box)
        steps_hint = QtWidgets.QLabel(
            "Tick the steps to run for every queued recording. Drag a card by its handle (or use the "
            "arrows) to set the order the steps after sorting run in; Esc cancels a drag. Locked steps keep their place because every later step reads "
            "their output. The gear opens a step's settings."
        )
        steps_hint.setObjectName("SectionHint")
        steps_hint.setWordWrap(True)
        steps_layout.addWidget(steps_hint)
        steps_layout.addWidget(self.step_board)
        config_layout.addWidget(steps_box)

        settings_columns = QtWidgets.QHBoxLayout()
        settings_columns.setSpacing(14)
        left_column = QtWidgets.QVBoxLayout()
        left_column.setSpacing(12)
        right_column = QtWidgets.QVBoxLayout()
        right_column.setSpacing(12)

        acquisition_box, acquisition_grid = make_section(
            "Run metadata",
            "Optional anatomy label carried into output metadata. CatGT run and probe choices are grouped in CatGT setup.",
        )
        acquisition_grid.addWidget(
            make_field("Region", self.ed_region, "Optional region label used in metadata outputs."),
            0,
            0,
            1,
            2,
        )

        metrics_box, metrics_grid = make_section(
            "Sorting and metrics",
            "Set the main Kilosort detection, drift, and timing controls here. Less common KS4 values remain in Advanced sorting parameters.",
        )
        sorter_row = QtWidgets.QHBoxLayout()
        sorter_row.setContentsMargins(0, 0, 0, 0)
        sorter_row.addWidget(self.cb_ks_ver, 1)
        sorter_row.addWidget(self.btn_adv_ks4, 0)
        sorter_wrap = QtWidgets.QWidget()
        sorter_wrap.setLayout(sorter_row)
        metrics_grid.addWidget(
            make_field("Kilosort version and advanced controls", sorter_wrap, "Choose the sorter backend or open all supported KS4 parameters."),
            0,
            0,
            1,
            2,
        )
        metrics_grid.addWidget(
            make_field("Universal detection threshold", self.sp_ks_th_universal, "Lower thresholds detect more spikes and may increase false detections."),
            1,
            0,
        )
        metrics_grid.addWidget(
            make_field("Learned-template threshold", self.sp_ks_th_learned, "Controls detection around learned templates; lower values can recover weaker units."),
            1,
            1,
        )
        metrics_grid.addWidget(
            make_field("Batch size (samples)", self.sp_ks4_batch_size, "Samples processed in each Kilosort4 batch. Larger batches use more GPU memory."),
            2,
            0,
        )
        metrics_grid.addWidget(
            make_field("Drift correction blocks", self.sp_ks4_nblocks, "0 disables drift correction, 1 uses rigid correction, larger values allow non-rigid correction."),
            2,
            1,
        )
        time_window = QtWidgets.QWidget()
        time_row = QtWidgets.QHBoxLayout(time_window)
        time_row.setContentsMargins(0, 0, 0, 0)
        time_row.addWidget(self.sp_ks4_tmin)
        time_row.addWidget(QtWidgets.QLabel("to"))
        time_row.addWidget(self.sp_ks4_tmax)
        metrics_grid.addWidget(
            make_field("Sort time window", time_window, "Choose the start and end in seconds. End time -1 means the full recording."),
            3,
            0,
            1,
            2,
        )
        metrics_grid.addWidget(
            make_field(
                "Quality metrics ISI thresh (s)",
                self.ed_qm_isi,
                "Refractory-violation threshold used in the quality metrics module.",
            ),
            4,
            0,
        )
        metrics_grid.addWidget(
            make_field(
                "KS4 duplicate spike ms",
                self.sp_ks4_dup_ms,
                "Remove same-unit spikes within this interval as likely duplicates.",
            ),
            4,
            1,
        )
        metrics_grid.addWidget(
            make_field(
                "KS4 min template size (um)",
                self.sp_ks4_min_template,
                "Smallest Gaussian spatial envelope width for templates.",
            ),
            5,
            0,
        )
        metrics_grid.addWidget(
            make_field(
                "C_Waves SNR radius (um)",
                self.sp_cwaves_um,
                "Radius used for waveform SNR calculations.",
            ),
            5,
            1,
        )

        sync_box, sync_grid = make_section(
            "Sync and CatGT",
            "CatGT selection, filtering, and event extraction are configured together. TPrime sync period stays here.",
        )
        sync_grid.addWidget(
            make_field("TPrime sync period", self.ed_sync_period, "Period (s) for synchronization pulses in TPrime."),
            0,
            0,
        )
        sync_grid.addWidget(
            make_field(
                "TPrime toStream",
                self.ed_tostream,
                "Reference stream in TPrime nomenclature, for example ni, imec0, or obx0.",
            ),
            0,
            1,
        )
        sync_grid.addWidget(
            make_field("CatGT setup", wrap_catgt_setup, "Choose which gates, triggers, and probe to process. Set AP/LFP output, filters, reference, event extraction, and sync in the guided setup."),
            1,
            0,
            1,
            2,
        )
        sync_grid.addWidget(
            make_field("CatGT flags", wrap_catgt_cmd, "Generated CatGT filtering and processing options."),
            2,
            0,
            1,
            2,
        )
        sync_grid.addWidget(
            make_field("Event extractors", self.ed_ni_extract, "CatGT digital and analog event extractor flags used for event files and TPrime alignment."),
            3,
            0,
            1,
            2,
        )
        sync_grid.addWidget(
            make_field("Full CatGT command preview", self.txt_catgt_preview, "Preview includes run selection, output bands, reference mode, filters, and event flags."),
            4,
            0,
            1,
            2,
        )

        paths_box, paths_grid = make_section(
            "Tool and output paths",
            "Executable folders and output roots used by the preprocessing pipeline.",
        )
        paths_grid.addWidget(
            make_field(
                "CatGT executable dir",
                wrap_catgt_path,
                "Path to the CatGT folder containing the CatGT executable.",
            ),
            0,
            0,
        )
        paths_grid.addWidget(
            make_field(
                "TPrime executable dir",
                wrap_tprime_path,
                "Path to the TPrime folder containing the TPrime executable.",
            ),
            0,
            1,
        )
        paths_grid.addWidget(
            make_field(
                "C_Waves executable dir",
                wrap_cwaves_path,
                "Path to the C_Waves folder containing the C_Waves executable.",
            ),
            1,
            0,
        )
        paths_grid.addWidget(
            make_field(
                "KS4 repository dir",
                wrap_ks4_repo,
                "Path to the installed Kilosort Python package used by the Kilosort4 helper.",
            ),
            1,
            1,
        )
        self.lbl_tool_status = QtWidgets.QLabel()
        self.lbl_tool_status.setObjectName("SectionHint")
        self.lbl_tool_status.setWordWrap(True)
        self.btn_install_tools = QtWidgets.QPushButton("Install missing tools")
        self.btn_install_tools.setProperty("role", "secondary")
        self.btn_install_tools.setToolTip(
            "Review CatGT, TPrime, C_Waves, and Kilosort4: see what is installed and where, "
            "re-check it, install what is missing, or reinstall a tool that misbehaves. Native "
            "packages come from the official SpikeGLX site for Windows or Linux; Kilosort4 goes "
            "into the active Python environment."
        )
        tool_install_row = QtWidgets.QHBoxLayout()
        tool_install_row.setContentsMargins(0, 0, 0, 0)
        tool_install_row.setSpacing(10)
        tool_install_row.addWidget(self.lbl_tool_status, 1)
        tool_install_row.addWidget(self.btn_install_tools, 0)
        tool_install_wrap = QtWidgets.QWidget()
        tool_install_wrap.setLayout(tool_install_row)
        paths_grid.addWidget(tool_install_wrap, 2, 0, 1, 2)
        paths_grid.addWidget(
            make_field(
                "Kilosort temp dir",
                wrap_ks_tmp,
                "Temporary fast directory used by sorting helpers.",
            ),
            3,
            0,
            1,
            2,
        )
        paths_grid.addWidget(
            make_field("Output root", out_wrap, "Root folder where per-run outputs are saved."),
            4,
            0,
            1,
            2,
        )
        paths_grid.addWidget(
            make_field(
                "Output layout",
                self._output_layout_wrap,
                "Choose where each run is written under the Output root: mirror the rawData tree "
                "into <session>/spike_sorting (the default), give every run its own folder "
                "(<Output root>/<run name>), or write straight into the Output root you picked. "
                "The CatGT run folder and the Kilosort output always live inside that folder.",
            ),
            5,
            0,
        )
        paths_grid.addWidget(
            make_field(
                "CatGT extract-only AP output",
                self.ck_save_catgt_ap_bin,
                "Keep a *_tcat.imecX.ap.bin and matching .meta in the CatGT probe folder when CatGT extract-only "
                "is used on raw AP input. This reruns the full CatGT AP processing instead of generating only text "
                "extractor outputs.",
            ),
            5,
            1,
            1,
            1,
        )
        paths_grid.addWidget(
            make_field("JSON root", json_wrap, "Folder where generated pipeline JSON files are stored."),
            6,
            0,
            1,
            2,
        )

        left_column.addWidget(acquisition_box)
        left_column.addWidget(metrics_box)
        left_column.addStretch(1)
        right_column.addWidget(sync_box)
        right_column.addWidget(paths_box)
        right_column.addStretch(1)

        settings_columns.addLayout(left_column, 1)
        settings_columns.addLayout(right_column, 1)
        config_layout.addLayout(settings_columns)

        queue_box = QtWidgets.QGroupBox("Queue")
        queue_box.setProperty("heroCard", True)
        queue_layout = QtWidgets.QVBoxLayout(queue_box)
        queue_layout.setSpacing(10)
        queue_hint = QtWidgets.QLabel(
            "Queue SpikeGLX (*.imecX.ap.bin) or Open Ephys Neuropixels recordings for spike sorting. Drag files "
            "or folders into the area below, or use Add recordings. Open Ephys streams are staged under the "
            "output root as SpikeGLX-named runs (hard link, no data copy)."
        )
        queue_hint.setObjectName("SectionHint")
        queue_hint.setWordWrap(True)
        self.lbl_queue_summary = QtWidgets.QLabel()
        self.lbl_queue_summary.setObjectName("QueueSummary")
        self.lbl_queue_summary.setWordWrap(True)
        queue_layout.addWidget(queue_hint)
        queue_layout.addWidget(toolbar)
        queue_layout.addWidget(self.list_jobs, 1)
        queue_layout.addWidget(self.lbl_queue_summary)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setProperty("footerProgress", True)
        self.progress.setToolTip("Progress reflects the currently active preprocessing task.")

        self.btn_copy_log = QtWidgets.QPushButton("Copy log")
        self.btn_copy_log.setProperty("role", "secondary")

        done_box = QtWidgets.QGroupBox("Completed runs")
        done_box.setProperty("settingsSection", True)
        done_layout = QtWidgets.QVBoxLayout(done_box)
        done_layout.setSpacing(8)
        done_hint = QtWidgets.QLabel(
            "Finished runs stay in history until Clear History. You can also scan an existing processed-data root to import completed runs. Double-click opens curation, and right-click exposes more actions."
        )
        done_hint.setObjectName("SectionHint")
        done_hint.setWordWrap(True)
        done_layout.addWidget(done_hint)
        self.list_completed = QtWidgets.QListWidget()
        self.list_completed.setAlternatingRowColors(True)
        self.list_completed.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list_completed.setSpacing(4)
        self.list_completed.setMinimumHeight(220)
        self.list_completed.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.list_completed.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        done_layout.addWidget(self.list_completed, 1)
        done_row = QtWidgets.QHBoxLayout()
        self.btn_scan_completed_root = QtWidgets.QPushButton("Scan processed root")
        self.btn_scan_completed_root.setProperty("role", "ghost")
        self.btn_to_curation = QtWidgets.QPushButton("To Curation")
        self.btn_to_curation.setProperty("role", "secondary")
        self.btn_to_histology = QtWidgets.QPushButton("To Histology")
        self.btn_to_histology.setProperty("role", "secondary")
        self.btn_to_histology.setToolTip(
            "Set up a histology session from the selected sorted run "
            "(auto-fills the Kilosort, ephys, and histology folders)."
        )
        done_row.addWidget(self.btn_scan_completed_root, 0)
        done_row.addStretch(1)
        done_row.addWidget(self.btn_to_curation)
        done_row.addWidget(self.btn_to_histology)
        done_layout.addLayout(done_row)

        log_box = QtWidgets.QGroupBox("Pipeline log")
        log_box.setProperty("settingsSection", True)
        log_layout = QtWidgets.QVBoxLayout(log_box)
        log_layout.setSpacing(8)
        log_header = QtWidgets.QHBoxLayout()
        log_hint = QtWidgets.QLabel("Live output from the preprocessing worker.")
        log_hint.setObjectName("SectionHint")
        log_hint.setWordWrap(True)
        log_header.addWidget(log_hint, 1)
        log_header.addWidget(self.btn_copy_log, 0)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(10000)
        self.log.setProperty("logView", True)
        self.log.setPlaceholderText("Pipeline output will appear here.")
        self.log.setMinimumHeight(220)
        self.log.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        log_body = QtWidgets.QHBoxLayout()
        log_body.setSpacing(12)
        log_body.addWidget(self.log, 3)

        step_status_panel = QtWidgets.QWidget()
        step_status_panel.setProperty("stepStatusCard", True)
        step_status_panel.setMinimumWidth(320)
        step_status_panel.setMaximumWidth(420)
        step_status_layout = QtWidgets.QVBoxLayout(step_status_panel)
        step_status_layout.setContentsMargins(14, 14, 14, 14)
        step_status_layout.setSpacing(10)
        step_status_title = QtWidgets.QLabel("Current run")
        step_status_title.setObjectName("FieldTitle")
        self.lbl_active_run_name = QtWidgets.QLabel("No active run")
        self.lbl_active_run_name.setObjectName("StepStatusRunName")
        self.lbl_active_run_name.setWordWrap(True)
        step_status_hint = QtWidgets.QLabel(
            "Each enabled preprocessing step is tracked here while the worker writes detailed output on the left."
        )
        step_status_hint.setObjectName("SectionHint")
        step_status_hint.setWordWrap(True)
        step_status_layout.addWidget(step_status_title, 0)
        step_status_layout.addWidget(self.lbl_active_run_name, 0)
        step_status_layout.addWidget(step_status_hint, 0)

        self.step_status_scroll = QtWidgets.QScrollArea()
        self.step_status_scroll.setWidgetResizable(True)
        self.step_status_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.step_status_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.step_status_host = QtWidgets.QWidget()
        self.step_status_host_layout = QtWidgets.QVBoxLayout(self.step_status_host)
        self.step_status_host_layout.setContentsMargins(0, 0, 0, 0)
        self.step_status_host_layout.setSpacing(8)
        self.step_status_scroll.setWidget(self.step_status_host)
        step_status_layout.addWidget(self.step_status_scroll, 1)
        log_body.addWidget(step_status_panel, 1)
        self._step_widgets: Dict[str, StepStatusItem] = {}
        self._clear_step_status_panel()
        log_layout.addLayout(log_header)
        log_layout.addLayout(log_body, 1)

        for box in [queue_box, done_box, log_box]:
            box.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        settings_page = QtWidgets.QWidget()
        settings_page_layout = QtWidgets.QVBoxLayout(settings_page)
        settings_page_layout.setContentsMargins(0, 0, 0, 0)
        settings_page_layout.setSpacing(12)
        settings_hint = QtWidgets.QLabel(
            "Only the selected settings section is shown so the central panel can stay dense and readable. "
            "Save As Default updates the next-launch defaults, while the file buttons export or import a full app preset."
        )
        settings_hint.setObjectName("SectionHint")
        settings_hint.setWordWrap(True)
        settings_page_layout.addWidget(settings_hint)

        params_sections = SideNavStack(
            "Sections",
            "Switch between pipeline steps, sorter setup, synchronization, and output paths.",
        )
        settings_page_layout.addWidget(params_sections, 1)

        def _new_params_page(box: QtWidgets.QGroupBox) -> QtWidgets.QWidget:
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.setSpacing(12)
            page_layout.addWidget(box)
            page_layout.addStretch(1)
            return page

        steps_scroll = QtWidgets.QScrollArea()
        steps_scroll.setWidgetResizable(True)
        steps_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        steps_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        steps_scroll.setWidget(_new_params_page(steps_box))
        self.steps_scroll = steps_scroll
        params_sections.add_page("Pipeline steps", steps_scroll)
        params_sections.add_page("Run metadata", _new_params_page(acquisition_box))
        params_sections.add_page("Sorting and metrics", _new_params_page(metrics_box))
        params_sections.add_page("Sync and CatGT", _new_params_page(sync_box))
        params_sections.add_page("Tool and outputs", _new_params_page(paths_box))
        params_sections.setCurrentIndex(0)
        self.params_sections = params_sections

        settings_actions = QtWidgets.QHBoxLayout()
        self.btn_load_settings_file = QtWidgets.QPushButton("Load Settings File")
        self.btn_save_settings_file = QtWidgets.QPushButton("Save Settings File")
        self.btn_load_settings_file.setProperty("role", "ghost")
        self.btn_save_settings_file.setProperty("role", "ghost")
        settings_actions.addWidget(self.btn_load_settings_file, 0)
        settings_actions.addWidget(self.btn_save_settings_file, 0)
        settings_actions.addStretch(1)
        self.btn_save_params = QtWidgets.QPushButton("Save As Default")
        self.btn_save_params.setProperty("role", "secondary")
        self.btn_save_params.clicked.connect(self.save_settings)
        settings_actions.addWidget(self.btn_save_params, 0)
        settings_page_layout.addLayout(settings_actions)

        work_sections = SideNavStack(vertical_labels=True, compact_rail=True)
        work_sections.add_page("Queue", queue_box)
        self.settings_section_index = work_sections.add_page("Settings", settings_page)
        self.log_section_index = work_sections.add_page("Log", log_box)
        self.completed_section_index = work_sections.add_page("Completed", done_box)
        work_sections.setCurrentIndex(0)
        self.work_sections = work_sections
        main.addWidget(work_sections, 1)
        main.addWidget(self.progress, 0)
        self._refresh_queue_summary()

        self.cb_queue_filter.currentIndexChanged.connect(self._on_queue_filter_changed)
        self.btn_concat.clicked.connect(self._concatenate_selected)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_run.clicked.connect(self._run_queue)
        self.list_jobs.itemSelectionChanged.connect(self._update_concat_button_state)
        self.list_jobs.itemSelectionChanged.connect(self._refresh_catgt_summary)
        self.btn_copy_log.clicked.connect(self._copy_log)
        self.btn_scan_completed_root.clicked.connect(self._scan_completed_root)
        self.list_jobs.filesDropped.connect(self._consume_drop)
        self.list_jobs.customContextMenuRequested.connect(self._open_job_context_menu)
        self.list_completed.itemDoubleClicked.connect(self._open_selected_curation)
        self.list_completed.customContextMenuRequested.connect(self._open_completed_context_menu)
        btn_output.clicked.connect(lambda: self._pick_folder(self.ed_output))
        btn_json.clicked.connect(lambda: self._pick_folder(self.ed_json))
        btn_catgt_path.clicked.connect(lambda: self._pick_folder(self.ed_catgt_path))
        btn_tprime_path.clicked.connect(lambda: self._pick_folder(self.ed_tprime_path))
        btn_cwaves_path.clicked.connect(lambda: self._pick_folder(self.ed_cwaves_path))
        btn_ks4_repo.clicked.connect(lambda: self._pick_folder(self.ed_ks4_repo))
        btn_ks_tmp.clicked.connect(lambda: self._pick_folder(self.ed_ks_tmp))
        self.btn_install_tools.clicked.connect(self._install_missing_tools)
        self.ed_output.editingFinished.connect(self._persist_settings)
        self.ed_output.textChanged.connect(lambda _text: self._refresh_output_preview())
        self.cb_output_layout.currentIndexChanged.connect(self._on_output_layout_changed)
        self.cb_queue_filter.currentIndexChanged.connect(lambda _idx: self._persist_settings())
        self.ed_json.editingFinished.connect(self._persist_settings)
        for checkbox in [
            self.ck_catgt,
            self.ck_catgt_extract_only,
            self.ck_save_catgt_ap_bin,
            self.ck_tprime,
            self.ck_ks,
            self.ck_post,
            self.ck_noise,
            self.ck_wvf,
            self.ck_qm,
            self.ck_pybomb,
            self.ck_slay,
        ]:
            checkbox.toggled.connect(lambda _checked=False: self._persist_settings())
        self.ck_slay.toggled.connect(self._on_slay_toggled)
        self.step_board.orderChanged.connect(self._on_step_order_changed)
        self.step_board.settingsRequested.connect(self._open_step_settings)
        self.ck_catgt_extract_only.toggled.connect(self._on_catgt_output_mode_changed)
        self.cb_ks_ver.currentTextChanged.connect(self._persist_settings)
        self.cb_catgt_output_streams.currentIndexChanged.connect(self._on_catgt_output_mode_changed)
        self.cb_catgt_output_streams.currentIndexChanged.connect(lambda _index: self._persist_settings())
        self.sp_catgt_lf_lowpass.valueChanged.connect(lambda _value: self._persist_settings())
        self.sp_catgt_lf_downsample.currentTextChanged.connect(lambda _value: self._persist_settings())
        self.ed_gate.editingFinished.connect(self._persist_settings)
        self.ed_trigger.editingFinished.connect(self._persist_settings)
        self.ed_probe.editingFinished.connect(self._persist_settings)
        self.ed_region.editingFinished.connect(self._persist_settings)
        self.ed_ks_th.editingFinished.connect(self._persist_settings)
        self.ed_ni_extract.editingFinished.connect(self._persist_settings)
        self.ed_catgt_cmd.editingFinished.connect(self._persist_settings)
        self.ed_tostream.editingFinished.connect(self._persist_settings)
        self.ed_qm_isi.valueChanged.connect(lambda _value: self._persist_settings())
        self.ed_sync_period.valueChanged.connect(lambda _value: self._persist_settings())
        self.cb_catgt_car_mode.currentTextChanged.connect(self._persist_settings)
        self.sp_loccar_min.valueChanged.connect(lambda _value: self._persist_settings())
        self.sp_loccar_max.valueChanged.connect(lambda _value: self._persist_settings())
        self.sp_ks4_dup_ms.valueChanged.connect(lambda _value: self._persist_settings())
        self.sp_ks4_min_template.valueChanged.connect(lambda _value: self._persist_settings())
        self.sp_cwaves_um.valueChanged.connect(lambda _value: self._persist_settings())
        for sorter_widget in [
            self.sp_ks_th_universal,
            self.sp_ks_th_learned,
            self.sp_ks4_batch_size,
            self.sp_ks4_nblocks,
            self.sp_ks4_tmin,
            self.sp_ks4_tmax,
        ]:
            sorter_widget.valueChanged.connect(self._on_visible_sorter_setting_changed)
        self.ed_catgt_cmd.textChanged.connect(lambda _text: self._refresh_catgt_summary())
        self.ed_ni_extract.textChanged.connect(lambda _text: self._refresh_catgt_summary())
        self.ed_tostream.textChanged.connect(lambda _text: self._refresh_catgt_summary())
        self.cb_catgt_output_streams.currentIndexChanged.connect(lambda _index: self._refresh_catgt_summary())
        self.ed_catgt_path.editingFinished.connect(self._persist_settings)
        self.ed_tprime_path.editingFinished.connect(self._persist_settings)
        self.ed_cwaves_path.editingFinished.connect(self._persist_settings)
        self.ed_ks4_repo.editingFinished.connect(self._persist_settings)
        self.ed_catgt_path.editingFinished.connect(self._refresh_tool_status)
        self.ed_tprime_path.editingFinished.connect(self._refresh_tool_status)
        self.ed_cwaves_path.editingFinished.connect(self._refresh_tool_status)
        self.ed_ks4_repo.editingFinished.connect(self._refresh_tool_status)
        self.ed_ks_tmp.editingFinished.connect(self._persist_settings)
        self.btn_configure_catgt.clicked.connect(self._open_catgt_builder)
        self.btn_to_curation.clicked.connect(self._open_selected_curation)
        self.btn_to_histology.clicked.connect(self._open_selected_histology)
        self.btn_adv_ks4.clicked.connect(self._open_ks4_advanced)
        self.btn_save_settings_file.clicked.connect(self.saveSettingsFileRequested.emit)
        self.btn_load_settings_file.clicked.connect(self.loadSettingsFileRequested.emit)
        self._on_catgt_output_mode_changed()

    def output_layout(self) -> str:
        """Return the selected output layout mode (see ``preprocessing.OUTPUT_LAYOUTS``)."""
        value = self.cb_output_layout.currentData()
        return normalize_output_layout(str(value or ""), mirror_raw_hierarchy=True)

    def _sync_visible_ks4_settings(self) -> None:
        """Copy the frequently used KS4 controls into the shared override map."""
        universal = float(self.sp_ks_th_universal.value())
        learned = float(self.sp_ks_th_learned.value())
        self.ed_ks_th.setText(f"[{universal:g},{learned:g}]")
        self._ks4_adv_params.update(
            {
                "Th_universal": universal,
                "Th_learned": learned,
                "batch_size": int(self.sp_ks4_batch_size.value()),
                "nblocks": int(self.sp_ks4_nblocks.value()),
                "tmin": float(self.sp_ks4_tmin.value()),
                "tmax": float(self.sp_ks4_tmax.value()),
            }
        )

    def _apply_ks4_values_to_visible_controls(self) -> None:
        """Reflect restored or advanced-dialog KS4 values in the main form."""
        try:
            threshold_values = [float(value) for value in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", self.ed_ks_th.text())]
        except ValueError:
            threshold_values = []
        defaults = {
            "Th_universal": threshold_values[0] if len(threshold_values) > 0 else 8.0,
            "Th_learned": threshold_values[1] if len(threshold_values) > 1 else 9.0,
            "batch_size": 60000,
            "nblocks": 5,
            "tmin": 0.0,
            "tmax": -1.0,
        }
        for key, default in defaults.items():
            value = self._ks4_adv_params.get(key, default)
            if value is None:
                value = default
            if key == "Th_universal":
                self.sp_ks_th_universal.setValue(float(value))
            elif key == "Th_learned":
                self.sp_ks_th_learned.setValue(float(value))
            elif key == "batch_size":
                self.sp_ks4_batch_size.setValue(int(value))
            elif key == "nblocks":
                self.sp_ks4_nblocks.setValue(int(value))
            elif key == "tmin":
                self.sp_ks4_tmin.setValue(float(value))
            elif key == "tmax":
                self.sp_ks4_tmax.setValue(float(value))
        self._sync_visible_ks4_settings()

    def _on_visible_sorter_setting_changed(self, *_args) -> None:
        self._sync_visible_ks4_settings()
        self._persist_settings()

    def _refresh_catgt_summary(self, *_args) -> None:
        """Update the compact summary and complete command preview on the settings page."""
        if not hasattr(self, "txt_catgt_preview"):
            return
        selected = self._selected_inqueue_jobs()
        job = selected[0] if selected else (self.jobs[0] if self.jobs else {})
        bin_path = Path(str(job.get("bin_file") or "")) if job.get("bin_file") else None
        identity = parse_spikeglx_bin_name(str(bin_path)) if bin_path else {}
        run_name = str(identity.get("run_name") or job.get("name") or "<run name>")
        current_gate = str(identity.get("gate_string") or "0")
        current_trigger = str(identity.get("trigger_string") or "0,0")
        current_probe = str(identity.get("probe_string") or "0")
        gate_mode = self.ed_gate.text().strip().lower()
        trigger_mode = self.ed_trigger.text().strip().lower()
        probe_mode = self.ed_probe.text().strip().lower()
        gate = self._available_gate_range(bin_path, run_name, current_gate) if bin_path and gate_mode == "all" else (
            current_gate if gate_mode == "current" else ("0,0" if gate_mode == "all" else self.ed_gate.text().strip())
        )
        trigger = "start,end" if trigger_mode == "all" else (
            current_trigger if trigger_mode == "current" else self.ed_trigger.text().strip()
        )
        probe = current_probe if probe_mode == "current" else self.ed_probe.text().strip()
        input_directory = "<input folder>"
        if bin_path and len(bin_path.parents) > 1:
            input_directory = str(bin_path.parents[2] if len(bin_path.parents) > 2 and "_imec" in bin_path.parent.name else bin_path.parents[1])
        output_mode = str(self.cb_catgt_output_streams.currentData() or "ap")
        mode_label = {"ap": "AP", "lfp": "LFP", "both": "AP + LFP"}.get(output_mode, "AP")
        gate_label = {"current": f"input gate {current_gate}", "all": f"all gates ({gate})"}.get(gate_mode, f"gates {gate}")
        trigger_label = {"current": f"input trigger {current_trigger}", "all": "all triggers"}.get(trigger_mode, f"triggers {trigger}")
        probe_label = f"input probe {current_probe}" if probe_mode == "current" else f"probe {probe} of {self._catgt_probe_count} recorded"
        self.lbl_catgt_summary.setText(f"{mode_label}. {gate_label}. {trigger_label}. {probe_label}.")
        self.txt_catgt_preview.setPlainText(
            build_catgt_command_preview(
                run_name=run_name,
                input_directory=input_directory,
                output_directory="<configured output folder>",
                gate_string=gate,
                trigger_string=trigger,
                probe_string=probe,
                output_streams=output_mode,
                car_mode=self.cb_catgt_car_mode.currentText(),
                loccar_min_um=float(self.sp_loccar_min.value()),
                loccar_max_um=float(self.sp_loccar_max.value()),
                command_flags=self.ed_catgt_cmd.text().strip(),
                extractor_flags=self.ed_ni_extract.text().strip(),
            )
        )

    def _on_catgt_output_mode_changed(self, *_args) -> None:
        """Enable LFP-specific controls only when CatGT will write LF data."""
        regular_catgt = not self.ck_catgt_extract_only.isChecked()
        self.cb_catgt_output_streams.setEnabled(regular_catgt)
        use_lfp = regular_catgt and self.cb_catgt_output_streams.currentData() in {"lfp", "both"}
        self.sp_catgt_lf_lowpass.setEnabled(use_lfp)
        self.sp_catgt_lf_downsample.setEnabled(use_lfp)

    def _set_output_layout(self, mode: str) -> None:
        index = self.cb_output_layout.findData(normalize_output_layout(mode, mirror_raw_hierarchy=True))
        self.cb_output_layout.setCurrentIndex(index if index >= 0 else 0)

    def _on_output_layout_changed(self, _index: int) -> None:
        self._refresh_output_preview()
        self._persist_settings()

    def _refresh_output_preview(self) -> None:
        """Show the folder the first queued run would actually be written to."""
        if not hasattr(self, "lbl_output_preview"):
            return
        mode = self.output_layout()
        root = self.ed_output.text().strip()
        if not root:
            self.lbl_output_preview.setText("Set an Output root above.")
            return
        job = self.jobs[0] if self.jobs else None
        ks_tag = f"ks{self.cb_ks_ver.currentText().strip() or '4'}".replace(".", "")
        if job is not None:
            extracted_root, ks_folder = default_pipeline_raw_output_layout(
                str(job.get("bin_file", "")),
                root,
                ks_tag,
                str(job.get("probe_string") or "0"),
                run_name=str(job.get("name") or "run"),
                layout=mode,
            )
            text = f"{job.get('name', 'run')} -> {ks_folder}"
        else:
            extracted_root, _ks = default_pipeline_raw_output_layout(
                "", root, ks_tag, "0", run_name="<run name>", layout=mode
            )
            text = f"Example: {extracted_root}"
        if mode == OUTPUT_LAYOUT_EXACT and len(self.jobs) > 1:
            text += f"  -  warning: all {len(self.jobs)} queued runs share this folder."
        self.lbl_output_preview.setText(text)

    def _configured_tool_paths(self) -> Dict[str, str]:
        return {
            "catgt": self.ed_catgt_path.text().strip(),
            "tprime": self.ed_tprime_path.text().strip(),
            "cwaves": self.ed_cwaves_path.text().strip(),
            "kilosort": self.ed_ks4_repo.text().strip(),
        }

    def _refresh_tool_status(self) -> List[str]:
        ks_path = installed_kilosort_path()
        configured_ks = self.ed_ks4_repo.text().strip()
        if ks_path is not None and (not configured_ks or not Path(configured_ks).expanduser().is_dir()):
            self.ed_ks4_repo.setText(str(ks_path))
        missing = missing_tools(self._configured_tool_paths())
        os_label = detected_os().title()
        if self._tool_install_worker is not None:
            # An install is in flight: leave the live label alone and keep the button
            # as the way back to its progress window.
            self.btn_install_tools.setEnabled(True)
            self.btn_install_tools.setText("Show progress")
            return missing
        if missing:
            names = ", ".join(tool_display_name(key) for key in missing)
            self.lbl_tool_status.setText(f"Detected {os_label}. Missing or incompatible: {names}.")
            self.btn_install_tools.setText("Install missing tools")
        else:
            self.lbl_tool_status.setText(f"Detected {os_label}. All preprocessing tools are ready.")
            # Still clickable: the review dialog is how the user re-checks a healthy
            # install, or reinstalls a tool that misbehaves.
            self.btn_install_tools.setText("Check tools...")
        self.btn_install_tools.setEnabled(True)
        return missing

    def _offer_missing_tools(self) -> None:
        app = QtWidgets.QApplication.instance()
        if app is not None and app.platformName().lower() == "offscreen":
            return
        if detected_os() not in {"windows", "linux"}:
            return
        # On the very first launch the diagnostics dialog reports these same tools
        # (plus every Python dependency) and offers to install them, so skip this
        # prompt instead of stacking two dialogs on top of each other.
        if bool(self.settings.value("doctor/first_run_pending", False, type=bool)):
            self._refresh_tool_status()
            return
        missing = self._refresh_tool_status()
        if not missing or self._tool_install_worker is not None:
            return
        self._confirm_and_install_tools(missing)

    def _install_missing_tools(self) -> None:
        # An install already in flight: bring its progress window back instead of
        # starting a second run or claiming everything is ready.
        if self._tool_install_worker is not None:
            self._show_tool_install_dialog()
            return
        self._refresh_tool_status()
        self._open_tool_review()

    def _tool_status_rows(self) -> List[ToolStatus]:
        """Build the current status of every external tool for the review dialog."""
        os_name = detected_os()
        native_supported = os_name in {"windows", "linux"}
        paths = self._configured_tool_paths()
        rows: List[ToolStatus] = []
        for tool in NATIVE_TOOLS:
            configured = paths.get(tool.key, "")
            rows.append(
                ToolStatus(
                    key=tool.key,
                    name=tool.name,
                    ready=bool(configured) and native_tool_is_installed(tool, configured, os_name),
                    location=configured,
                    installable=native_supported,
                    note="" if native_supported else f"no prebuilt package for {os_name}",
                )
            )
        ks_path = installed_kilosort_path()
        version = installed_kilosort_version()
        rows.append(
            ToolStatus(
                key="kilosort",
                name="Kilosort4",
                ready=ks_path is not None,
                location=str(ks_path or ""),
                installable=True,
                note=f"kilosort {version}" if version else "",
            )
        )
        return rows

    def _open_tool_review(self) -> None:
        """Show the tool review dialog: status per tool, re-check, install/reinstall."""
        os_name = detected_os()
        dialog = ToolMaintenanceDialog(
            theme=str(self.settings.value("plot/theme", "Light")),
            platform_label=f"Detected {os_name.title()}. ",
            parent=self,
        )
        dialog.set_rows(self._tool_status_rows())
        dialog.recheckRequested.connect(
            lambda: (self._refresh_tool_status(), dialog.set_rows(self._tool_status_rows()))
        )
        # force=True: a ticked tool that is already present is an explicit refresh.
        # It is a no-op for a tool that is simply absent.
        dialog.installRequested.connect(lambda keys: self._start_tool_install(list(keys), force=True))
        dialog.exec()

    def _show_tool_install_dialog(self) -> None:
        """Show (or re-show) the installer progress window if there is one."""
        dialog = self._tool_install_dialog
        if dialog is None:
            return
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _confirm_and_install_tools(self, missing: List[str]) -> None:
        names = ", ".join(tool_display_name(key) for key in missing)
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setWindowTitle("Install missing preprocessing tools")
        box.setText(f"Install the {detected_os().title()} versions of: {names}?")
        box.setInformativeText(
            "CatGT, TPrime, and C_Waves will be downloaded from the official SpikeGLX site into "
            "this project's tools folder. Kilosort4 will be installed with pip into the Python "
            "environment currently running NeuroPyGuiN. This requires internet access."
        )
        install_button = box.addButton("Install", QtWidgets.QMessageBox.AcceptRole)
        box.addButton("Later", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(install_button)
        box.exec()
        if box.clickedButton() is not install_button:
            return
        self._start_tool_install(missing)

    def _start_tool_install(self, requested: List[str], force: bool = False) -> None:
        if self._tool_install_worker is not None:
            self._show_tool_install_dialog()
            return
        requested = [str(key) for key in requested]
        names = [tool_display_name(key) for key in requested]
        project_root = Path(__file__).resolve().parents[2]
        worker = ToolInstallWorker(project_root, self._configured_tool_paths(), requested, force=force)

        # A live progress window: downloads report bytes, pip runs indeterminate, and
        # every log line is mirrored there as well as into the run log.
        dialog: ToolInstallProgressDialog | None = None
        app = QtWidgets.QApplication.instance()
        if app is None or app.platformName().lower() != "offscreen":
            dialog = ToolInstallProgressDialog(
                names, theme=str(self.settings.value("plot/theme", "Light")), parent=self
            )
            worker.signals.log.connect(dialog.append_log)
            worker.signals.progress.connect(dialog.set_progress)
        self._tool_install_dialog = dialog

        worker.signals.log.connect(lambda message: self._append_log(f"[Tool installer] {message}"))
        worker.signals.progress.connect(self._on_tool_install_progress)
        worker.signals.finished.connect(self._tool_install_finished)
        worker.signals.failed.connect(self._tool_install_failed)
        self._tool_install_worker = worker
        self.btn_install_tools.setEnabled(True)
        self.btn_install_tools.setText("Show progress")
        self.lbl_tool_status.setText(f"Installing {', '.join(names)}...")
        self._append_log(
            f"[Tool installer] Detected {detected_os().title()}; installing: " + ", ".join(names)
        )
        if dialog is not None:
            dialog.show()
        self.pool.start(worker)

    @QtCore.Slot(str, float)
    def _on_tool_install_progress(self, label: str, fraction: float) -> None:
        """Mirror installer progress into the always-visible settings row."""
        if fraction < 0:
            self.lbl_tool_status.setText(str(label))
            return
        self.lbl_tool_status.setText(f"{label}  ({fraction * 100:.0f}%)")

    def _apply_installed_tool_paths(self, installed: Dict[str, str]) -> None:
        fields = {
            "catgt": self.ed_catgt_path,
            "tprime": self.ed_tprime_path,
            "cwaves": self.ed_cwaves_path,
            "kilosort": self.ed_ks4_repo,
        }
        for key, path in installed.items():
            field = fields.get(key)
            if field is not None and path:
                field.setText(str(path))
            elif key == "iblapps" and path:
                self.settings.setValue("histology/iblapps_path", str(path))

    def _end_tool_install(self, ok: bool, message: str) -> None:
        """Close out an install run: settle the progress window and the button.

        The outcome is shown in the progress window when it is still open, and as a
        message box only when the user sent the install to the background.
        """
        dialog = self._tool_install_dialog
        self._tool_install_worker = None
        self.btn_install_tools.setText("Install missing tools")
        # Recompute the row now that the worker is gone, so a retry stays clickable.
        self._refresh_tool_status()
        if dialog is not None:
            dialog.finish(ok, message)
            if dialog.isVisible():
                return
        icon = QtWidgets.QMessageBox.Information if ok else QtWidgets.QMessageBox.Critical
        QtWidgets.QMessageBox(icon, "Preprocessing tools", message, parent=self).exec()

    @QtCore.Slot(object)
    def _tool_install_finished(self, installed: object) -> None:
        requested = list(self._tool_install_worker.requested) if self._tool_install_worker is not None else []
        result = dict(installed) if isinstance(installed, dict) else {}
        self._apply_installed_tool_paths(result)
        self._persist_settings()
        self.settings.sync()
        missing_now = self._refresh_tool_status()
        remaining = [key for key in missing_now if key in requested]
        if remaining:
            names = ", ".join(tool_display_name(key) for key in remaining)
            self._end_tool_install(
                False, f"Installation finished, but these tools still failed verification: {names}"
            )
            return
        self._end_tool_install(
            True, "The selected libraries/tools are installed and available."
        )

    @QtCore.Slot(str)
    def _tool_install_failed(self, message: str) -> None:
        # Adopt any tools that completed before a later download failed.
        defaults = default_tool_paths(Path(__file__).resolve().parents[2])
        ready_defaults = [key for key in defaults if key not in missing_tools(defaults)]
        self._apply_installed_tool_paths({key: defaults[key] for key in ready_defaults})
        self._persist_settings()
        self._refresh_tool_status()
        self._append_log(f"[Tool installer] Failed: {message}")
        self._end_tool_install(
            False, f"The installer stopped safely. Completed tools were kept.\n\n{message}"
        )

    def _open_parameters_window(self) -> None:
        if hasattr(self, "work_sections") and hasattr(self, "settings_section_index"):
            self.work_sections.setCurrentIndex(int(self.settings_section_index))

    def _pick_folder(self, target: QtWidgets.QLineEdit) -> None:
        start = self.settings.value("paths/last_folder", str(Path.cwd()))
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder", start)
        if folder:
            target.setText(folder)
            self._set_last_folder(folder)
            self._add_recent("recent_folders", folder)
            self._persist_settings()

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if event.mimeData().hasUrls():
            dropped = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            self._consume_drop(dropped)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _add_files(self) -> None:
        start = self.settings.value("paths/last_file_dir", self.settings.value("paths/last_folder", str(Path.cwd())))
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select AP .bin files",
            str(start),
            "Recordings (*.ap.bin structure.oebin continuous.dat settings.xml);;"
            "SpikeGLX AP BIN (*.ap.bin);;Open Ephys (structure.oebin continuous.dat settings.xml);;BIN files (*.bin)",
        )
        if files:
            self._set_last_file_dir(files[0])
            self._add_recent("recent_files", files[0])
        self._add_paths(files)

    def _add_folder(self) -> None:
        start = self.settings.value("paths/last_folder", str(Path.cwd()))
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder", start)
        if folder:
            self._set_last_folder(folder)
            self._add_recent("recent_folders", folder)
            self._add_paths([folder])

    def _consume_drop(self, dropped: List[str]) -> None:
        self._add_paths(dropped)

    @staticmethod
    def _normalized_path(path: str) -> str:
        try:
            return str(Path(path).resolve())
        except Exception:
            return str(Path(path))

    def _queue_filter_mode(self) -> str:
        return str(self.cb_queue_filter.currentData() or "non_processed")

    def _completed_entry_for_job(self, job: Dict[str, str]) -> Dict[str, object] | None:
        """Find the completed-history entry matching a queue job, or None.

        Matches first on normalized bin path, then falls back to matching the
        run name plus gate and probe strings so completed runs scanned from a
        different root still pair with their queued counterpart.
        """
        job_bin = self._normalized_path(str(job.get("bin_file") or ""))
        job_run = str(job.get("name") or "")
        job_gate = str(job.get("gate_string") or "")
        job_probe = str(job.get("probe_string") or "")
        for entry in self.completed_runs:
            entry_bin = str(entry.get("bin_file") or "")
            if entry_bin and self._normalized_path(entry_bin) == job_bin:
                return self._normalize_completed_entry(entry)
            if entry_bin:
                parsed = parse_spikeglx_bin_name(entry_bin)
                entry_run = str(parsed.get("run_name") or entry.get("run_name") or "")
                entry_gate = str(parsed.get("gate_string") or "")
                entry_probe = str(parsed.get("probe_string") or "")
            else:
                entry_run = str(entry.get("run_name") or "")
                entry_gate = str((entry.get("job_snapshot") or {}).get("gate_string") or "")
                entry_probe = str((entry.get("job_snapshot") or {}).get("probe_string") or "")
            if entry_run == job_run and entry_gate == job_gate and entry_probe == job_probe:
                return self._normalize_completed_entry(entry)
        return None

    def _queue_item_text(self, job: Dict[str, str], completed_entry: Dict[str, object] | None = None) -> str:
        base = (
            f"{job['name']}  |  g{job['gate_string']} t{job['trigger_string']} p{job['probe_string']}  |  {job['bin_file']}"
        )
        if job.get("source_format") == "openephys":
            base = f"[Open Ephys]  {base}"
        overrides = job.get("cfg_overrides")
        if isinstance(overrides, dict) and overrides.get("run_catgt_extract_only") and not overrides.get("run_kilosort", True):
            base = f"{base}  |  NI events only"
        if completed_entry is not None:
            return f"{base}  |  completed"
        return base

    def _refresh_job_list_view(self) -> None:
        if not hasattr(self, "list_jobs"):
            return
        self.list_jobs.clear()
        if self._queue_filter_mode() == "all":
            jobs_to_show = list(self._raw_run_catalog.values())
        else:
            jobs_to_show = list(self.jobs)
        queue_bin_paths = {self._normalized_path(str(job.get("bin_file") or "")) for job in self.jobs}
        ok_icon = QtGui.QIcon(str(self._OK_ICON)) if self._OK_ICON.exists() else QtGui.QIcon()
        for job in jobs_to_show:
            completed_entry = self._completed_entry_for_job(job)
            item = QtWidgets.QListWidgetItem(self._queue_item_text(job, completed_entry))
            payload = {
                "job": dict(job),
                "bin_file": str(job.get("bin_file") or ""),
                "in_queue": self._normalized_path(str(job.get("bin_file") or "")) in queue_bin_paths,
                "completed_entry": completed_entry,
            }
            item.setData(QtCore.Qt.UserRole, payload)
            if completed_entry is not None and not ok_icon.isNull():
                item.setIcon(ok_icon)
                tooltip = [
                    "Completed run",
                    *self._completed_tooltip_lines(completed_entry),
                ]
                item.setToolTip("\n".join(tooltip))
            else:
                item.setToolTip(str(job.get("bin_file") or ""))
            self.list_jobs.addItem(item)
        self._update_concat_button_state()

    def _ingest_bins(self, bins: List[str], *, queue_completed: bool) -> tuple[int, int, int]:
        """Validate AP bins and register them in the catalog and queue.

        Every valid bin is recorded in the raw-run catalog; it is also appended
        to the queue unless it is already queued, or it is already completed and
        ``queue_completed`` is False. Returns ``(added_to_catalog, queued, completed)``.
        """
        added_catalog = 0
        queued = 0
        completed = 0
        existing_queue = {self._normalized_path(j["bin_file"]) for j in self.jobs}
        for b in bins:
            ok, reason = validate_spikeglx_ap_bin(b)
            if not ok:
                self._append_log(f"Skipping {b}: {reason}")
                continue
            parsed = parse_spikeglx_bin_name(b)
            job = {
                "name": parsed["run_name"],
                "bin_file": b,
                "workdir": str(Path(b).parent),
                "gate_string": parsed["gate_string"],
                "trigger_string": parsed["trigger_string"],
                "probe_string": parsed["probe_string"],
                "source_format": "openephys" if is_openephys_staged_bin(b) else "spikeglx",
            }
            norm_bin = self._normalized_path(b)
            if norm_bin not in self._raw_run_catalog:
                added_catalog += 1
            self._raw_run_catalog[norm_bin] = job
            is_completed = self._completed_entry_for_job(job) is not None
            if is_completed:
                completed += 1
            if is_completed and not queue_completed:
                continue
            if norm_bin in existing_queue:
                continue
            self.jobs.append(job)
            existing_queue.add(norm_bin)
            queued += 1
        return added_catalog, queued, completed

    def _stage_openephys_paths(self, paths: List[str]) -> List[str]:
        """Find Open Ephys Neuropixels streams under ``paths`` and stage them.

        Each AP stream becomes a SpikeGLX-named run under the output root (see
        :mod:`neuropyguin.openephys`), so the rest of the queue treats it like any
        SpikeGLX recording. Returns the staged ``*.ap.bin`` paths.
        """
        if not paths:
            return []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            recordings, skipped = discover_openephys_recordings(paths)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        for where, reason in skipped:
            self._append_log(f"Open Ephys: skipped {where}: {reason}")
        if not recordings:
            return []
        stage_root = self.ed_output.text().strip()
        if not stage_root:
            self._append_log("Open Ephys: set an Output root in Settings first; recordings are staged there.")
            return []

        progress_dialog: QtWidgets.QProgressDialog | None = None

        def on_copy_progress(done: int, total: int) -> None:
            # Only reached when neither a hard link nor a symlink was possible.
            nonlocal progress_dialog
            if progress_dialog is None:
                progress_dialog = QtWidgets.QProgressDialog(
                    "Copying Open Ephys data (linking was not possible)...", "", 0, 1000, self
                )
                progress_dialog.setCancelButton(None)
                progress_dialog.setWindowModality(QtCore.Qt.WindowModal)
                progress_dialog.show()
            progress_dialog.setValue(int(1000 * done / max(total, 1)))
            QtWidgets.QApplication.processEvents()

        staged_bins: List[str] = []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            for rec in recordings:
                try:
                    staged = stage_openephys_recording(rec, stage_root, progress=on_copy_progress)
                except Exception as exc:
                    self._append_log(f"Open Ephys: could not stage {rec.describe()}: {exc}")
                    continue
                staged_bins.append(str(staged.ap_bin))
                self._append_log(
                    f"Open Ephys: staged {rec.ap.label} ({rec.ap.num_channels} ch, {rec.ap.sample_rate:g} Hz) "
                    f"as {staged.ap_bin.name} [{staged.link_mode}]"
                    + (f"; events: {staged.events_csv.name}" if staged.events_csv else "")
                )
                for warning in staged.warnings:
                    self._append_log(f"Open Ephys warning ({rec.run_name}): {warning}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            if progress_dialog is not None:
                progress_dialog.close()
        return staged_bins

    def _add_paths(self, paths: List[str]) -> None:
        bins = discover_bin_files(paths)
        oe_bins = self._stage_openephys_paths(paths)
        bins = bins + [b for b in oe_bins if b not in bins]
        if not bins and paths:
            self._append_log(
                "No recordings found. Expected SpikeGLX *.imec0.ap.bin files or an Open Ephys recording "
                "(folder containing structure.oebin)."
            )
        _added_catalog, queued, completed = self._ingest_bins(bins, queue_completed=True)
        if paths:
            first = paths[0]
            p = Path(first)
            if p.exists():
                if p.is_file():
                    self._set_last_file_dir(str(p.parent))
                    self._add_recent("recent_files", str(p))
                else:
                    self._set_last_folder(str(p))
                    self._add_recent("recent_folders", str(p))
                self._persist_settings()
        if bins:
            self._append_log(
                f"Added {queued} run(s) to queue from selection."
                + (f" {completed} already completed run(s) are still shown with the completed icon in All runs." if completed else "")
            )
        self._refresh_job_list_view()
        self._refresh_queue_summary()

    def _refresh_queue_summary(self) -> None:
        # The output preview names the first queued run, so it follows the queue.
        self._refresh_output_preview()
        self._refresh_catgt_summary()
        self._update_concat_button_state()
        self.act_clear_queue.setEnabled(bool(self.jobs or self._raw_run_catalog) and not (self._running or self._concatenating))
        self.btn_run.setEnabled(bool(self.jobs) and not (self._running or self._concatenating))
        if not hasattr(self, "lbl_queue_summary"):
            return
        n_jobs = len(self.jobs)
        total_known = len(self._raw_run_catalog)
        total_completed = sum(1 for job in self._raw_run_catalog.values() if self._completed_entry_for_job(job) is not None)
        if self._concatenating:
            self.lbl_queue_summary.setText(
                "Concatenating selected recordings into a joint binary. The fused run will be added "
                "to the queue when finished."
            )
            return
        if self._running:
            remaining = len(self._queue)
            msg = f"{n_jobs} recording(s) loaded. Queue running with {remaining} remaining after the active job."
        elif n_jobs == 0:
            msg = "Queue is empty. Use Add recordings or drop SpikeGLX .ap.bin files / Open Ephys folders here to begin."
        elif n_jobs == 1:
            msg = "1 recording queued and ready to run."
        else:
            msg = f"{n_jobs} recordings queued and ready to run."
        if total_known and self._queue_filter_mode() == "all":
            msg += f" Showing {total_known} known raw run(s), {total_completed} completed."
        elif total_known:
            pending_known = max(total_known - total_completed, 0)
            msg += f" {pending_known} known non-processed run(s) in the current raw-run catalog."
        if self.completed_runs:
            msg += f" {len(self.completed_runs)} completed run(s) available in Completed."
        self.lbl_queue_summary.setText(msg)

    def _on_queue_filter_changed(self, _index: int) -> None:
        self._refresh_job_list_view()
        self._refresh_queue_summary()

    def _remove_selected(self) -> None:
        if self._running or self._concatenating:
            self._append_log("Wait for the active task before removing queued recordings.")
            return
        selected_items = list(self.list_jobs.selectedItems())
        if not selected_items:
            return
        remove_bins: List[str] = []
        ignored = 0
        for item in selected_items:
            payload = item.data(QtCore.Qt.UserRole)
            if not isinstance(payload, dict):
                continue
            if bool(payload.get("in_queue")):
                remove_bins.append(self._normalized_path(str(payload.get("bin_file") or "")))
            else:
                ignored += 1
        if remove_bins:
            remove_set = set(remove_bins)
            self.jobs = [job for job in self.jobs if self._normalized_path(job["bin_file"]) not in remove_set]
        if ignored:
            self._append_log("Completed-only runs shown in All runs were not removed from history or catalog.")
        self._refresh_job_list_view()
        self._refresh_queue_summary()

    def _clear(self) -> None:
        if self._running or self._concatenating:
            self._append_log("Wait for the active task before clearing the queue.")
            return
        self.list_jobs.clear()
        self.jobs.clear()
        self._raw_run_catalog.clear()
        self._refresh_queue_summary()

    def _selected_inqueue_jobs(self) -> List[Dict[str, str]]:
        """Return queued job dicts for the current selection, in visual (top-down) order."""
        out: List[Dict[str, str]] = []
        for row in range(self.list_jobs.count()):
            item = self.list_jobs.item(row)
            if item is None or not item.isSelected():
                continue
            payload = item.data(QtCore.Qt.UserRole)
            if not isinstance(payload, dict) or not bool(payload.get("in_queue")):
                continue
            job = payload.get("job")
            if isinstance(job, dict) and job.get("bin_file"):
                out.append(dict(job))
        return out

    def _update_concat_button_state(self) -> None:
        if not hasattr(self, "btn_concat"):
            return
        busy = self._running or self._concatenating
        selected_count = len(self._selected_inqueue_jobs())
        self.btn_concat.setVisible(selected_count >= 2 and not busy)
        self.btn_concat.setEnabled(selected_count >= 2 and not busy)
        self.btn_remove.setVisible(selected_count >= 1 and not busy)
        self.btn_remove.setEnabled(selected_count >= 1 and not busy)

    def _prepare_concat_status_panel(self, run_name: str, n_files: int) -> None:
        self._clear_step_status_panel()
        self.lbl_active_run_name.setText(f"Concatenating {n_files} runs into {run_name}")
        widget = StepStatusItem("Concatenate binaries", self.step_status_host)
        self._step_widgets[ConcatenationWorker.STEP_KEY] = widget
        self.step_status_host_layout.insertWidget(self.step_status_host_layout.count() - 1, widget)

    def _concatenate_selected(self) -> None:
        if self._running or self._concatenating:
            self._append_log("Cannot concatenate while a job is running.")
            return
        jobs = self._selected_inqueue_jobs()
        if len(jobs) < 2:
            self._append_log("Select at least two queued AP recordings to concatenate.")
            return

        bin_files = [str(job["bin_file"]) for job in jobs]
        meta_files = [str(find_meta_for_bin(b)) for b in bin_files]
        missing = [b for b, m in zip(bin_files, meta_files) if not Path(m).exists()]
        if missing:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing meta files",
                "Cannot concatenate; no .meta found next to:\n" + "\n".join(missing),
            )
            return

        ok, reason, _info = validate_concat_inputs(meta_files)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Incompatible recordings", reason)
            return

        run_names = [
            str(job.get("name") or parse_spikeglx_bin_name(b).get("run_name") or Path(b).stem)
            for job, b in zip(jobs, bin_files)
        ]
        combined_default = build_concat_run_name(run_names)
        first = Path(bin_files[0])

        # The fused run lands under the Output root, following the same Output layout
        # choice as every other run: mirrored into a new session folder plus a
        # 'spike_sorting' level, one folder per run, or straight into the Output root.
        # This resolver maps a combined run name to its destination, and the dialog
        # shows it read-only and live as the run name is edited.
        layout_mode = self.output_layout()

        def resolve_dest(run_name: str) -> str:
            name = str(run_name).strip() or combined_default
            base = mirrored_concat_base_dir(
                first,
                self.ed_output.text().strip(),
                name,
                layout=layout_mode,
            )
            # Only the mirrored layout adds the per-session 'spike_sorting' level; the
            # other layouts write where the user asked, with no extra nesting.
            if layout_mode == OUTPUT_LAYOUT_MIRROR:
                return str(base / "spike_sorting")
            return str(base)

        defaults = {
            "svd_clean": self.settings.value("preproc/concat_svd_clean", True, type=bool),
            "n_svd_components": int(self.settings.value("preproc/concat_n_components", 5)),
            "batch_seconds": float(self.settings.value("preproc/concat_batch_seconds", 0.5)),
            "extract_ni": self.settings.value("preproc/concat_extract_ni", True, type=bool),
        }
        dlg = ConcatenateDialog(run_names, combined_default, defaults, resolve_dest, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        vals = dlg.values()
        combined = str(vals.get("run_name") or combined_default).strip() or combined_default
        out_dir = resolve_dest(combined)
        probe = str(jobs[0].get("probe_string") or "0")
        layout = default_concat_run_layout(out_dir, combined, probe)
        target_bin = layout["bin"]

        if target_bin.exists():
            answer = QtWidgets.QMessageBox.question(
                self,
                "Overwrite existing file?",
                f"{target_bin}\nalready exists. Overwrite it?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return

        try:
            layout["probe_folder"].mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot create folder", str(exc))
            return

        self.settings.setValue("preproc/concat_svd_clean", bool(vals["svd_clean"]))
        self.settings.setValue("preproc/concat_n_components", int(vals["n_svd_components"]))
        self.settings.setValue("preproc/concat_batch_seconds", float(vals["batch_seconds"]))
        self.settings.setValue("preproc/concat_extract_ni", bool(vals.get("extract_ni", True)))
        self._settings_sync_timer.start()

        # Remember which source sessions to switch to NI events-only once the
        # fused run has been written (applied in _on_concat_finished).
        self._pending_concat_ni_extract = (
            [self._normalized_path(b) for b in bin_files]
            if bool(vals.get("extract_ni", True))
            else []
        )

        cfg = ConcatenationConfig(
            bin_files=bin_files,
            meta_files=meta_files,
            target_bin=str(target_bin),
            run_name=combined,
            svd_clean=bool(vals["svd_clean"]),
            n_svd_components=int(vals["n_svd_components"]),
            batch_seconds=float(vals["batch_seconds"]),
        )

        self._concatenating = True
        self.btn_concat.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.progress.setValue(0)
        self._prepare_concat_status_panel(combined, len(bin_files))
        if hasattr(self, "work_sections") and hasattr(self, "log_section_index"):
            self.work_sections.setCurrentIndex(int(self.log_section_index))
        self._append_log(
            f"Starting concatenation of {len(bin_files)} recording(s) into {target_bin}"
        )

        worker = ConcatenationWorker(cfg)
        worker.signals.log.connect(self._append_log)
        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.error.connect(self._append_log)
        worker.signals.stepStarted.connect(self._on_worker_step_started)
        worker.signals.stepProgress.connect(self._on_worker_step_progress)
        worker.signals.stepFinished.connect(self._on_worker_step_finished)
        worker.signals.finished.connect(self._on_concat_finished)
        self.pool.start(worker)
        self._refresh_queue_summary()

    def _on_concat_finished(self, result: Dict) -> None:
        self._concatenating = False
        self.btn_run.setEnabled(True)
        ok = bool(result.get("ok"))
        run_name = str(result.get("job") or result.get("run_name") or "concat")
        if ok:
            target_bin = str(result.get("target_bin") or "")
            self.lbl_active_run_name.setText(f"{run_name} (concatenated)")
            self._append_log(f"Concatenation complete: {target_bin}")
            split = str(result.get("splitinfo_path") or "")
            if split:
                self._append_log(
                    f"Per-session split map saved to {split}. "
                    "Use it to separate sorted spikes back into each session."
                )
            if target_bin and Path(target_bin).exists():
                self._add_paths([target_bin])
                self._select_job_in_queue(target_bin)
                if hasattr(self, "work_sections"):
                    self.work_sections.setCurrentIndex(0)
                self._append_log(
                    f"Added concatenated run '{run_name}' to the queue. "
                    "Configure the pipeline steps and Run queue to sort all sessions together."
                )
                if self._pending_concat_ni_extract:
                    self._apply_ni_extract_overrides(self._pending_concat_ni_extract)
        self._pending_concat_ni_extract = []
        if not ok:
            self.lbl_active_run_name.setText(f"{run_name} (concatenation failed)")
            widget = self._step_widgets.get(ConcatenationWorker.STEP_KEY)
            if widget is not None and widget.percent_label.text() != "Failed":
                widget.set_failed()
        if ok:
            self.progress.setValue(100)
        self._update_concat_button_state()
        self._refresh_queue_summary()

    def _apply_ni_extract_overrides(self, source_bins: List[str]) -> None:
        """Switch the source sessions to a CatGT extract-only (NI events) pass.

        They are kept in the queue so a single Run produces both the joint sort
        (fused run) and each session's NI event files, but they are no longer
        sorted individually. TPrime alignment is included only if the user has
        the TPrime step enabled (it needs a per-session sort to resolve).
        """
        overrides = {
            "run_catgt": False,
            "run_catgt_extract_only": True,
            "save_catgt_ap_bin": False,
            "run_tprime": self.ck_tprime.isChecked(),
            "run_kilosort": False,
            "run_kilosort_postproc": False,
            "run_noise_templates": False,
            "run_mean_waveforms": False,
            "run_quality_metrics": False,
            "run_pybombcell": False,
            "run_slay": False,
        }
        targets = {self._normalized_path(b) for b in source_bins}
        matched: set[str] = set()
        for job in self.jobs:
            norm = self._normalized_path(str(job.get("bin_file") or ""))
            if norm in targets:
                job["cfg_overrides"] = dict(overrides)
                matched.add(norm)
        for raw_bin in source_bins:
            norm = self._normalized_path(raw_bin)
            if norm in matched:
                continue
            ok_bin, _reason = validate_spikeglx_ap_bin(raw_bin)
            if not ok_bin:
                continue
            parsed = parse_spikeglx_bin_name(raw_bin)
            job = {
                "name": parsed["run_name"],
                "bin_file": raw_bin,
                "workdir": str(Path(raw_bin).parent),
                "gate_string": parsed["gate_string"],
                "trigger_string": parsed["trigger_string"],
                "probe_string": parsed["probe_string"],
                "cfg_overrides": dict(overrides),
            }
            self.jobs.append(job)
            self._raw_run_catalog[norm] = {k: v for k, v in job.items() if k != "cfg_overrides"}
            matched.add(norm)
        if matched:
            self._append_log(
                f"Switched {len(matched)} source session(s) to CatGT extract-only (NI events)"
                + (" with TPrime alignment" if self.ck_tprime.isChecked() else "")
                + ". They stay in the queue but are not sorted individually."
            )
        self._refresh_job_list_view()
        self._refresh_queue_summary()

    def _collect_cfg(self) -> EcephysPipelineConfig:
        self._sync_visible_ks4_settings()
        return EcephysPipelineConfig(
            output_root=self.ed_output.text().strip(),
            json_root=self.ed_json.text().strip(),
            mirror_raw_hierarchy_output=self.output_layout() == OUTPUT_LAYOUT_MIRROR,
            output_layout=self.output_layout(),
            save_catgt_ap_bin=self.ck_save_catgt_ap_bin.isChecked(),
            run_catgt=self.ck_catgt.isChecked(),
            run_catgt_extract_only=self.ck_catgt_extract_only.isChecked(),
            run_tprime=self.ck_tprime.isChecked(),
            run_kilosort=self.ck_ks.isChecked(),
            run_kilosort_postproc=self.ck_post.isChecked(),
            run_noise_templates=self.ck_noise.isChecked(),
            run_mean_waveforms=self.ck_wvf.isChecked(),
            run_quality_metrics=self.ck_qm.isChecked(),
            run_pybombcell=self.ck_pybomb.isChecked(),
            run_slay=self.ck_slay.isChecked(),
            slay_settings=load_slay_settings(self.settings),
            slay_python=stored_slay_python(self.settings),
            step_order=self.step_board.order(),
            pybombcell_settings=self._stored_pybombcell_settings(),
            ks_ver=self.cb_ks_ver.currentText(),
            gate_string=self.ed_gate.text().strip(),
            trigger_string=self.ed_trigger.text().strip(),
            probe_string=self.ed_probe.text().strip(),
            region_name=self.ed_region.text().strip(),
            ni_extract_string=self.ed_ni_extract.text().strip(),
            catgt_cmd_string=self.ed_catgt_cmd.text().strip(),
            catgt_output_streams=str(self.cb_catgt_output_streams.currentData() or "ap"),
            catgt_lf_lowpass_hz=float(self.sp_catgt_lf_lowpass.value()),
            catgt_lf_downsample=int(self.sp_catgt_lf_downsample.currentText()),
            sync_period=float(self.ed_sync_period.value()),
            tostream_sync_params=self.ed_tostream.text().strip(),
            ks_th=self.ed_ks_th.text().strip(),
            qm_isi_thresh=float(self.ed_qm_isi.value()),
            catgt_car_mode=self.cb_catgt_car_mode.currentText().strip(),
            catgt_loccar_min_um=float(self.sp_loccar_min.value()),
            catgt_loccar_max_um=float(self.sp_loccar_max.value()),
            ks4_duplicate_spike_ms=float(self.sp_ks4_dup_ms.value()),
            ks4_min_template_size_um=float(self.sp_ks4_min_template.value()),
            c_waves_snr_um=float(self.sp_cwaves_um.value()),
            ks4_advanced_params=dict(self._ks4_adv_params),
            catgt_path=self.ed_catgt_path.text().strip(),
            tprime_path=self.ed_tprime_path.text().strip(),
            cwaves_path=self.ed_cwaves_path.text().strip(),
            ks4_repo_path=self.ed_ks4_repo.text().strip(),
            kilosort_output_tmp=self.ed_ks_tmp.text().strip(),
        )

    @staticmethod
    def _serialize_cfg(cfg: EcephysPipelineConfig) -> Dict[str, object]:
        data = asdict(cfg)
        return json.loads(json.dumps(data))

    @staticmethod
    def _normalize_completed_entry(entry: Dict[str, object]) -> Dict[str, object]:
        out = {
            "run_name": str(entry.get("run_name") or ""),
            "ks_folder": str(entry.get("ks_folder") or ""),
            "bin_file": str(entry.get("bin_file") or ""),
            "label": str(entry.get("label") or ""),
            "finished_at": str(entry.get("finished_at") or ""),
            "params_file": str(entry.get("params_file") or ""),
            "source_root": str(entry.get("source_root") or ""),
            "job_snapshot": dict(entry.get("job_snapshot") or {}),
            "cfg_snapshot": dict(entry.get("cfg_snapshot") or {}),
        }
        if not out["label"]:
            out["label"] = f"{out['run_name']} | {out['ks_folder']}"
        return out

    @staticmethod
    def _completed_tooltip_lines(entry: Dict[str, object]) -> List[str]:
        lines = [str(entry["ks_folder"])]
        if entry.get("finished_at"):
            lines.append(f"Completed: {entry['finished_at']}")
        if entry.get("bin_file"):
            lines.append(f"Input: {entry['bin_file']}")
        if entry.get("params_file"):
            lines.append(f"Params: {entry['params_file']}")
        if entry.get("source_root"):
            lines.append(f"Scanned from: {entry['source_root']}")
        return lines

    def _add_completed_item(self, entry: Dict[str, object]) -> None:
        normalized = self._normalize_completed_entry(entry)
        item = QtWidgets.QListWidgetItem(str(normalized["label"]))
        item.setData(QtCore.Qt.UserRole, normalized)
        item.setToolTip("\n".join(self._completed_tooltip_lines(normalized)))
        self.list_completed.addItem(item)

    def _upsert_completed_entry(self, entry: Dict[str, object]) -> int:
        normalized = self._normalize_completed_entry(entry)
        existing_index = next(
            (idx for idx, existing in enumerate(self.completed_runs) if existing.get("ks_folder") == normalized["ks_folder"]),
            None,
        )
        if existing_index is None:
            self.completed_runs.append(normalized)
            self._add_completed_item(normalized)
            return self.list_completed.count() - 1

        self.completed_runs[existing_index] = normalized
        existing_item = self.list_completed.item(existing_index)
        if existing_item is not None:
            existing_item.setText(str(normalized["label"]))
            existing_item.setData(QtCore.Qt.UserRole, normalized)
            existing_item.setToolTip("\n".join(self._completed_tooltip_lines(normalized)))
        return existing_index

    def _persist_completed_history(self) -> None:
        payload = [self._normalize_completed_entry(entry) for entry in self.completed_runs]
        self.settings.setValue("preproc/completed_runs_history_json", json.dumps(payload))
        self._settings_sync_timer.start()

    def _restore_completed_history(self) -> None:
        self.completed_runs.clear()
        self.list_completed.clear()
        raw_history = self.settings.value("preproc/completed_runs_history_json", "[]")
        try:
            payload = json.loads(str(raw_history) or "[]")
        except Exception:
            payload = []
        if not isinstance(payload, list):
            payload = []
        for raw_entry in payload:
            if not isinstance(raw_entry, dict):
                continue
            entry = self._normalize_completed_entry(raw_entry)
            if not entry["run_name"] or not entry["ks_folder"]:
                continue
            self.completed_runs.append(entry)
            self._add_completed_item(entry)
        if self.list_completed.count():
            self.list_completed.setCurrentRow(self.list_completed.count() - 1)
        self._refresh_job_list_view()

    def _completed_entry_from_item(self, item: QtWidgets.QListWidgetItem | None) -> Dict[str, object] | None:
        if item is None:
            return None
        raw_entry = item.data(QtCore.Qt.UserRole)
        if not isinstance(raw_entry, dict):
            return None
        return self._normalize_completed_entry(raw_entry)

    def _selected_completed_entry(self) -> Dict[str, object] | None:
        item = self.list_completed.currentItem()
        if item is None and self.list_completed.count():
            item = self.list_completed.item(self.list_completed.count() - 1)
        return self._completed_entry_from_item(item)

    def _selected_completed_entries(
        self,
        item_override: QtWidgets.QListWidgetItem | None = None,
    ) -> List[Dict[str, object]]:
        items = self.list_completed.selectedItems()
        if not items and item_override is not None:
            items = [item_override]
        if not items:
            current = self.list_completed.currentItem()
            if current is not None:
                items = [current]
        if not items and self.list_completed.count():
            last_item = self.list_completed.item(self.list_completed.count() - 1)
            if last_item is not None:
                items = [last_item]

        out: List[Dict[str, object]] = []
        for item in items:
            entry = self._completed_entry_from_item(item)
            if entry is not None:
                out.append(entry)
        return out

    def _show_completed_run_parameters(self, entry: Dict[str, object]) -> None:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Run Parameters: {entry.get('run_name', '')}")
        dlg.resize(860, 620)
        layout = QtWidgets.QVBoxLayout(dlg)

        summary = QtWidgets.QLabel(
            f"Completed: {entry.get('finished_at') or 'unknown'}\n"
            f"Kilosort folder: {entry.get('ks_folder', '')}\n"
            f"Input bin: {entry.get('bin_file', '') or 'unknown'}\n"
            f"Params file: {entry.get('params_file', '') or 'unknown'}"
        )
        summary.setWordWrap(True)
        summary.setObjectName("SectionHint")
        layout.addWidget(summary)

        viewer = QtWidgets.QPlainTextEdit()
        viewer.setReadOnly(True)
        viewer.setProperty("logView", True)
        viewer.setPlainText(
            json.dumps(
                {
                    "run_name": entry.get("run_name"),
                    "finished_at": entry.get("finished_at"),
                    "ks_folder": entry.get("ks_folder"),
                    "bin_file": entry.get("bin_file"),
                    "params_file": entry.get("params_file"),
                    "source_root": entry.get("source_root"),
                    "job_snapshot": entry.get("job_snapshot", {}),
                    "cfg_snapshot": entry.get("cfg_snapshot", {}),
                },
                indent=2,
                sort_keys=True,
            )
        )
        layout.addWidget(viewer, 1)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        btns.rejected.connect(dlg.reject)
        btns.accepted.connect(dlg.accept)
        btns.button(QtWidgets.QDialogButtonBox.Close).clicked.connect(dlg.accept)
        layout.addWidget(btns)
        dlg.exec()

    def _open_completed_folder(self, entry: Dict[str, object]) -> None:
        folder = Path(str(entry.get("ks_folder") or ""))
        if not folder.exists():
            self._append_log(f"Completed folder not found: {folder}")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def _resolve_completed_entry_bin_file(self, entry: Dict[str, object]) -> str:
        """Locate the source AP bin for a completed run on disk, or "".

        Tries the snapshot and entry bin paths; relative candidates are also
        resolved against the params-file folder and the scanned source root.
        Returns the first existing path as a string, or empty if none resolve.
        """
        params_file_raw = str(entry.get("params_file") or "").strip()
        source_root_raw = str(entry.get("source_root") or "").strip()
        params_file = Path(params_file_raw).expanduser() if params_file_raw else None
        source_root = Path(source_root_raw).expanduser() if source_root_raw else None
        snapshot = entry.get("job_snapshot") or {}
        candidates = [
            str((snapshot.get("bin_file") or "")).strip(),
            str(entry.get("bin_file") or "").strip(),
        ]
        for raw_path in candidates:
            if not raw_path:
                continue
            path = Path(raw_path).expanduser()
            search_paths = [path]
            if not path.is_absolute():
                if params_file:
                    search_paths.append(params_file.parent / path)
                if source_root:
                    search_paths.append(source_root / path)
            for candidate in search_paths:
                try:
                    resolved = candidate.resolve()
                except Exception:
                    resolved = candidate
                if resolved.exists():
                    return str(resolved)
        return ""

    def _job_from_completed_entry(self, entry: Dict[str, object]) -> Dict[str, str] | None:
        bin_file = self._resolve_completed_entry_bin_file(entry)
        if not bin_file:
            return None
        snapshot = entry.get("job_snapshot") or {}
        parsed = parse_spikeglx_bin_name(bin_file)
        return {
            "name": str(snapshot.get("name") or entry.get("run_name") or parsed.get("run_name") or "").strip(),
            "bin_file": bin_file,
            "workdir": str(Path(bin_file).parent),
            "gate_string": str(snapshot.get("gate_string") or parsed.get("gate_string") or "0").strip(),
            "trigger_string": str(snapshot.get("trigger_string") or parsed.get("trigger_string") or "0,0").strip(),
            "probe_string": str(snapshot.get("probe_string") or parsed.get("probe_string") or "0").strip(),
        }

    def _select_job_in_queue(self, bin_file: str) -> None:
        target = self._normalized_path(bin_file)
        for row in range(self.list_jobs.count()):
            item = self.list_jobs.item(row)
            if item is None:
                continue
            payload = item.data(QtCore.Qt.UserRole)
            if not isinstance(payload, dict):
                continue
            item_bin = str(payload.get("bin_file") or "")
            if self._normalized_path(item_bin) != target:
                continue
            self.list_jobs.setCurrentRow(row)
            self.list_jobs.scrollToItem(item, QtWidgets.QAbstractItemView.PositionAtCenter)
            return

    def _requeue_completed_entry(self, entry: Dict[str, object]) -> None:
        job = self._job_from_completed_entry(entry)
        if job is None:
            self._append_log(
                f"Could not locate the original AP bin for completed run {entry.get('run_name', '')}; "
                "re-run requires the source raw input."
            )
            return
        bin_file = str(job.get("bin_file") or "")
        ok, reason = validate_spikeglx_ap_bin(bin_file)
        if not ok:
            self._append_log(f"Cannot re-queue {entry.get('run_name', '')} from {bin_file}: {reason}")
            return
        norm_bin = self._normalized_path(bin_file)
        self._raw_run_catalog[norm_bin] = dict(job)
        already_queued = any(self._normalized_path(str(existing.get("bin_file") or "")) == norm_bin for existing in self.jobs)
        if not already_queued:
            self.jobs.append(job)
        queue_filter_index = self.cb_queue_filter.findData("non_processed")
        if queue_filter_index >= 0:
            self.cb_queue_filter.setCurrentIndex(queue_filter_index)
        self._refresh_job_list_view()
        self._refresh_queue_summary()
        if hasattr(self, "work_sections"):
            self.work_sections.setCurrentIndex(0)
        self._select_job_in_queue(bin_file)
        if already_queued:
            self._append_log(f"{entry.get('run_name', '')} is already in the queue.")
            return
        self._append_log(f"Re-queued {entry.get('run_name', '')} from {bin_file}. Adjust settings if needed, then run queue.")

    def _open_completed_in_postprocessing(self, entry: Dict[str, object]) -> None:
        folder = str(entry.get("ks_folder") or "")
        if folder:
            self.openPostProcessingRequested.emit(folder)

    def _open_completed_in_histology(self, entry: Dict[str, object]) -> None:
        folder = str(entry.get("ks_folder") or "")
        if folder:
            self.openHistologyRequested.emit(folder)

    def _show_completed_entry_menu(self, entry: Dict[str, object], global_pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        act_open_folder = menu.addAction("Open Folder in Explorer")
        act_view_params = menu.addAction("View Run Parameters")
        act_requeue = menu.addAction("Re-run with New Parameters")
        act_post = menu.addAction("Load in Post-Processing")
        act_hist = menu.addAction("Set up Histology")
        action = menu.exec(global_pos)
        if action is act_open_folder:
            self._open_completed_folder(entry)
        elif action is act_view_params:
            self._show_completed_run_parameters(entry)
        elif action is act_requeue:
            self._requeue_completed_entry(entry)
        elif action is act_post:
            self._open_completed_in_postprocessing(entry)
        elif action is act_hist:
            self._open_completed_in_histology(entry)

    def _scan_raw_root(self) -> None:
        start = str(
            self.settings.value(
                "paths/last_raw_root",
                self.settings.value("paths/last_folder", self.ed_output.text().strip() or str(Path.cwd())),
            )
        )
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Scan Raw Root for Runs",
            start,
        )
        if not folder:
            return
        self.settings.setValue("paths/last_raw_root", folder)
        self._set_last_folder(folder)
        self._add_recent("recent_folders", folder)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            bins = discover_bin_files([folder])
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        oe_bins = self._stage_openephys_paths([folder])
        bins = bins + [b for b in oe_bins if b not in bins]
        if not bins:
            self._append_log(f"No raw SpikeGLX AP bins or Open Ephys recordings found under {folder}")
            return
        added_catalog, queued, completed = self._ingest_bins(bins, queue_completed=False)
        self._refresh_job_list_view()
        self._refresh_queue_summary()
        if hasattr(self, "work_sections"):
            self.work_sections.setCurrentIndex(0)
        self._append_log(
            f"Scanned raw root {folder}: found {len(bins)} run(s), added {added_catalog} to catalog, queued {queued} non-processed run(s), skipped {completed} completed run(s)."
        )

    def _open_job_context_menu(self, pos: QtCore.QPoint) -> None:
        item = self.list_jobs.itemAt(pos)
        if item is None:
            return
        self.list_jobs.setCurrentItem(item)
        payload = item.data(QtCore.Qt.UserRole)
        if not isinstance(payload, dict):
            return
        entry = payload.get("completed_entry")
        if isinstance(entry, dict):
            menu = QtWidgets.QMenu(self)
            act_completed = menu.addAction("Completed Run Actions...")
            act_completed.setEnabled(False)
            menu.addSeparator()
            act_open_folder = menu.addAction("Open Folder in Explorer")
            act_view_params = menu.addAction("View Run Parameters")
            act_requeue = menu.addAction("Re-run with New Parameters")
            act_post = menu.addAction("Load in Post-Processing")
            act_remove = None
            if bool(payload.get("in_queue")):
                menu.addSeparator()
                act_remove = menu.addAction("Remove from Queue")
            action = menu.exec(self.list_jobs.viewport().mapToGlobal(pos))
            completed_entry = self._normalize_completed_entry(entry)
            if action is act_open_folder:
                self._open_completed_folder(completed_entry)
            elif action is act_view_params:
                self._show_completed_run_parameters(completed_entry)
            elif action is act_requeue:
                self._requeue_completed_entry(completed_entry)
            elif action is act_post:
                self._open_completed_in_postprocessing(completed_entry)
            elif act_remove is not None and action is act_remove:
                self._remove_selected()
            return

        if bool(payload.get("in_queue")):
            menu = QtWidgets.QMenu(self)
            act_remove = menu.addAction("Remove from Queue")
            action = menu.exec(self.list_jobs.viewport().mapToGlobal(pos))
            if action is act_remove:
                self._remove_selected()

    def _scan_completed_root(self) -> None:
        start = str(
            self.settings.value(
                "paths/last_processed_root",
                self.settings.value("paths/last_folder", self.ed_output.text().strip() or str(Path.cwd())),
            )
        )
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Scan Processed Root for Completed Runs",
            start,
        )
        if not folder:
            return
        self.settings.setValue("paths/last_processed_root", folder)
        self._set_last_folder(folder)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            discovered = discover_completed_runs(folder)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not discovered:
            self._append_log(f"No completed Kilosort runs found under {folder}")
            return

        added = 0
        updated = 0
        last_row = -1
        existing_paths = {str(entry.get("ks_folder") or "") for entry in self.completed_runs}
        for entry in discovered:
            if str(entry.get("ks_folder") or "") in existing_paths:
                updated += 1
            else:
                added += 1
            last_row = self._upsert_completed_entry(entry)
            existing_paths.add(str(entry.get("ks_folder") or ""))

        if last_row >= 0:
            self.list_completed.setCurrentRow(last_row)
        self._persist_completed_history()
        self._refresh_job_list_view()
        self._refresh_queue_summary()
        if hasattr(self, "work_sections"):
            self.work_sections.setCurrentIndex(self.completed_section_index)
        self._append_log(
            f"Scanned {folder}: found {len(discovered)} completed run(s), added {added}, updated {updated}."
        )

    def _open_completed_context_menu(self, pos: QtCore.QPoint) -> None:
        item = self.list_completed.itemAt(pos)
        if item is None:
            return
        self.list_completed.setCurrentItem(item)
        entry = self._completed_entry_from_item(item)
        if entry is None:
            return
        self._show_completed_entry_menu(entry, self.list_completed.viewport().mapToGlobal(pos))

    def _planned_step_definitions(
        self, cfg: EcephysPipelineConfig, *, is_concat_run: bool = False
    ) -> List[tuple[str, str]]:
        """List the (step_key, label) pairs the worker will run for this config.

        Order mirrors the worker's execution order (CatGT first, then the
        user's step order) so the status panel lines up with reported step
        progress. TPrime is omitted for concatenated runs because they have no
        continuous sync stream to align against.
        """
        steps: List[tuple[str, str]] = []
        if cfg.run_catgt:
            if cfg.run_catgt_extract_only:
                label = "CatGT extract-only + AP save" if cfg.save_catgt_ap_bin else "CatGT extract-only"
                steps.append(("catgt_extract_only", label))
            else:
                steps.append(("catgt", "CatGT"))
        elif cfg.run_catgt_extract_only:
            label = "CatGT extract-only + AP save" if cfg.save_catgt_ap_bin else "CatGT extract-only"
            steps.append(("catgt_extract_only", label))
        later = {
            "kilosort": ("Kilosort", cfg.run_kilosort),
            "kilosort_postproc": ("Kilosort Postprocessing", cfg.run_kilosort_postproc),
            "noise_templates": ("Noise Templates", cfg.run_noise_templates),
            "mean_waveforms": ("Mean Waveforms", cfg.run_mean_waveforms),
            "quality_metrics": ("Quality Metrics", cfg.run_quality_metrics),
            # Concatenated runs have no continuous sync / nidq stream to align
            # against, so the worker skips TPrime for them; mirror that here.
            "tprime": ("TPrime", cfg.run_tprime and not is_concat_run),
            "pybombcell": ("py_bombcell", cfg.run_pybombcell),
            "slay": ("SLAy auto-merge", getattr(cfg, "run_slay", False)),
        }
        enabled = {key: bool(flag) for key, (_label, flag) in later.items()}
        for key in runnable_order(getattr(cfg, "step_order", None), enabled):
            steps.append((key, later[key][0]))
        return steps

    def _clear_step_status_panel(self) -> None:
        self._step_widgets.clear()
        while self.step_status_host_layout.count():
            item = self.step_status_host_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.lbl_active_run_name.setText("No active run")
        placeholder = QtWidgets.QLabel("Run a queue item to see live step status here.")
        placeholder.setObjectName("SectionHint")
        placeholder.setWordWrap(True)
        self.step_status_host_layout.addWidget(placeholder, 0)
        self.step_status_host_layout.addStretch(1)

    def _prepare_step_status_panel(
        self, run_name: str, cfg: EcephysPipelineConfig, *, is_concat_run: bool = False
    ) -> None:
        self._clear_step_status_panel()
        self.lbl_active_run_name.setText(run_name)
        for step_key, label in self._planned_step_definitions(cfg, is_concat_run=is_concat_run):
            widget = StepStatusItem(label, self.step_status_host)
            self._step_widgets[step_key] = widget
            self.step_status_host_layout.insertWidget(self.step_status_host_layout.count() - 1, widget)
        if not self._step_widgets:
            placeholder = QtWidgets.QLabel("No enabled preprocessing steps for this run.")
            placeholder.setObjectName("SectionHint")
            placeholder.setWordWrap(True)
            self.step_status_host_layout.insertWidget(self.step_status_host_layout.count() - 1, placeholder)

    def _on_worker_step_started(self, step_key: str, _label: str) -> None:
        widget = self._step_widgets.get(step_key)
        if widget is not None:
            widget.set_running()

    def _on_worker_step_progress(self, step_key: str, percent: int) -> None:
        widget = self._step_widgets.get(step_key)
        if widget is not None:
            widget.set_progress(percent)

    def _on_worker_step_finished(self, step_key: str, ok: bool) -> None:
        widget = self._step_widgets.get(step_key)
        if widget is not None:
            if ok:
                widget.set_finished()
            else:
                widget.set_failed()

    def _run_queue(self) -> None:
        if self._running or self._concatenating:
            return
        if not self.jobs:
            self._append_log("No jobs in queue.")
            return
        if not self._confirm_shared_output_folder():
            return
        # Snapshot the configuration once, so editing settings while a queue is
        # running cannot silently change the methods used on later recordings.
        try:
            cfg = self._collect_cfg()
        except (TypeError, ValueError) as exc:
            self._append_log(f"Invalid pipeline settings: {exc}")
            return
        if not self._planned_step_definitions(cfg):
            self._append_log("Select at least one pipeline step in Settings before running.")
            self.work_sections.setCurrentIndex(self.settings_section_index)
            return
        if not cfg.output_root:
            self._append_log("Choose an output folder in Settings before running.")
            self.work_sections.setCurrentIndex(self.settings_section_index)
            return
        if cfg.run_slay and not describe_slay_environment(cfg.slay_python or None)["found"]:
            # Ask now rather than fail at the very end of a long queue.
            answer = QtWidgets.QMessageBox.question(
                self,
                "SLAy environment not found",
                "The SLAy auto-merge step is enabled, but its Python environment was not found "
                "(set it up in Curation > SLAy merges).\n\nRun the queue without the SLAy step?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return
            cfg.run_slay = False
            self._append_log("SLAy step left out of this queue: environment not found.")
        self._persist_settings()
        self.settings.sync()
        self._queue_cfg = cfg
        self._append_log("Pipeline settings captured for this queue. Later edits apply to the next queue.")

        self._queue = [dict(job) for job in self.jobs]
        self._running = True
        self.btn_run.setEnabled(False)
        self.progress.setValue(0)
        self._update_concat_button_state()
        self._refresh_queue_summary()
        self._run_next()

    def _confirm_shared_output_folder(self) -> bool:
        """Warn before several runs are written into one folder, and overwrite each other.

        Only the "Output root itself" layout can do this: the other layouts give every
        run its own destination. Returns False when the user cancels.
        """
        if self.output_layout() != OUTPUT_LAYOUT_EXACT or len(self.jobs) < 2:
            return True
        answer = QtWidgets.QMessageBox.question(
            self,
            "Runs share one output folder",
            f"The output layout is set to the Output root itself, so all {len(self.jobs)} queued "
            f"runs write into:\n\n{self.ed_output.text().strip()}\n\n"
            "Runs on the same probe will overwrite each other's Kilosort results. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _run_next(self) -> None:
        if not self._queue:
            self._running = False
            self._queue_cfg = None
            self.btn_run.setEnabled(True)
            self.progress.setValue(100)
            self._append_log("All jobs completed.")
            self._update_concat_button_state()
            self._refresh_queue_summary()
            return

        job = self._queue.pop(0)
        self._refresh_queue_summary()
        cfg = replace(self._queue_cfg) if self._queue_cfg is not None else self._collect_cfg()
        overrides = job.get("cfg_overrides")
        if isinstance(overrides, dict) and overrides:
            cfg = replace(cfg, **{k: v for k, v in overrides.items() if hasattr(cfg, k)})
            self._append_log(
                f"[{job.get('name', '')}] Using per-job step overrides: "
                + ", ".join(f"{k}={overrides[k]}" for k in sorted(overrides))
            )
        job_bin = job.get("bin_file")
        job_is_concat = bool(job_bin) and is_concatenated_run_bin(job_bin)
        self._prepare_step_status_panel(
            str(job.get("name") or "Unknown run"), cfg, is_concat_run=job_is_concat
        )
        self._active_run_context = {
            "job_snapshot": dict(job),
            "cfg_snapshot": self._serialize_cfg(cfg),
        }
        worker = EcephysPipelineWorker(job, cfg)
        worker.signals.log.connect(self._append_log)
        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.error.connect(self._append_log)
        worker.signals.stepStarted.connect(self._on_worker_step_started)
        worker.signals.stepProgress.connect(self._on_worker_step_progress)
        worker.signals.stepFinished.connect(self._on_worker_step_finished)
        worker.signals.finished.connect(self._on_job_finished)
        self.pool.start(worker)

    def _on_job_finished(self, result: Dict) -> None:
        warnings = result.get("warnings") or []
        if result.get("ok") and warnings:
            status = "OK WITH WARNINGS"
        else:
            status = "OK" if result.get("ok") else "FAILED"
        self._append_log(f"Job {result.get('job')} finished: {status}")
        run_name = str(result.get("job", ""))
        if not result.get("ok"):
            if self._step_widgets and not any(widget.percent_label.text() == "Failed" for widget in self._step_widgets.values()):
                first_widget = next(iter(self._step_widgets.values()))
                if first_widget.percent_label.text() == "Pending":
                    first_widget.set_failed()
        if result.get("ok") and warnings:
            final_label = "completed with warnings"
        else:
            final_label = "completed" if result.get("ok") else "failed"
        self.lbl_active_run_name.setText(f"{run_name} ({final_label})")
        if result.get("ok"):
            ks_folder = str(result.get("ks_folder") or "")
            if not ks_folder:
                ks_ver = self.cb_ks_ver.currentText()
                ks_tag = {"2.0": "ks2", "2.5": "ks25", "3.0": "ks3", "4": "ks4"}.get(ks_ver, "ks4")
                ks_folder = str(
                    (Path(self.ed_output.text().strip()) / run_name / default_kilosort_output_name(ks_tag, self.ed_probe.text().strip())).resolve()
                )
            active_context = self._active_run_context or {}
            entry = self._normalize_completed_entry(
                {
                    "run_name": run_name,
                    "ks_folder": ks_folder,
                    "label": f"{run_name} | {ks_folder}",
                    "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "bin_file": str((active_context.get("job_snapshot") or {}).get("bin_file") or ""),
                    "job_snapshot": active_context.get("job_snapshot") or {},
                    "cfg_snapshot": active_context.get("cfg_snapshot") or {},
                }
            )
            target_row = self._upsert_completed_entry(entry)
            self.list_completed.setCurrentRow(target_row)
            self._persist_completed_history()
            # A successful recording leaves the pending queue. Failed recordings
            # remain available for correction and retry, without rerunning success.
            completed_bin = self._normalized_path(str((active_context.get("job_snapshot") or {}).get("bin_file") or ""))
            self.jobs = [job for job in self.jobs if self._normalized_path(str(job.get("bin_file") or "")) != completed_bin]
            self._refresh_job_list_view()
        self._active_run_context = None
        self._refresh_queue_summary()
        self._run_next()

    def _append_log(self, line: str) -> None:
        self.log.appendPlainText(line)

    def _copy_log(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.log.toPlainText())
        self._append_log("Log copied to clipboard.")

    def _restore_settings(self) -> None:
        self._restoring_settings = True
        try:
            output_root = self.settings.value("preproc/output_root", "")
            json_root = self.settings.value("preproc/json_root", "")
            if output_root:
                self.ed_output.setText(str(output_root))
            if json_root:
                self.ed_json.setText(str(json_root))
            # Output layout: prefer the explicit setting, and fall back to the older
            # boolean key so an existing install keeps the layout it has been using.
            legacy_mirror = bool(
                self.settings.value("preproc/mirror_raw_hierarchy_output", True, type=bool)
            )
            self._set_output_layout(
                normalize_output_layout(
                    str(self.settings.value("preproc/output_layout", "")),
                    mirror_raw_hierarchy=legacy_mirror,
                )
            )
            queue_filter = str(self.settings.value("preproc/raw_run_filter", "non_processed"))
            queue_filter_index = max(0, self.cb_queue_filter.findData(queue_filter))
            self.cb_queue_filter.setCurrentIndex(queue_filter_index)
            self.ck_save_catgt_ap_bin.setChecked(
                bool(self.settings.value("preproc/save_catgt_ap_bin", False, type=bool))
            )
            self.cb_ks_ver.setCurrentText(str(self.settings.value("preproc/ks_ver", self.cb_ks_ver.currentText())))
            self.ed_gate.setText(str(self.settings.value("preproc/gate_string", self.ed_gate.text())))
            self.ed_trigger.setText(str(self.settings.value("preproc/trigger_string", self.ed_trigger.text())))
            self.ed_probe.setText(str(self.settings.value("preproc/probe_string", self.ed_probe.text())))
            if self.ed_gate.text().strip() == "0":
                self.ed_gate.setText("current")
            if self.ed_trigger.text().strip() == "0,0":
                self.ed_trigger.setText("current")
            if self.ed_probe.text().strip() == "0":
                self.ed_probe.setText("current")
            self._catgt_probe_count = max(
                1, int(self.settings.value("preproc/catgt_probe_count", self._catgt_probe_count))
            )
            self._catgt_probe_ids = str(
                self.settings.value("preproc/catgt_probe_ids", self._catgt_probe_ids)
            )
            self.ed_region.setText(str(self.settings.value("preproc/region_name", self.ed_region.text())))
            self.ed_ks_th.setText(str(self.settings.value("preproc/ks_th", self.ed_ks_th.text())))
            self.ed_ni_extract.setText(str(self.settings.value("preproc/ni_extract_string", self.ed_ni_extract.text())))
            self.ed_catgt_cmd.setText(str(self.settings.value("preproc/catgt_cmd_string", self.ed_catgt_cmd.text())))
            output_streams = str(self.settings.value("preproc/catgt_output_streams", "ap"))
            output_stream_index = self.cb_catgt_output_streams.findData(output_streams)
            self.cb_catgt_output_streams.setCurrentIndex(max(0, output_stream_index))
            self.sp_catgt_lf_lowpass.setValue(float(self.settings.value("preproc/catgt_lf_lowpass_hz", 300.0)))
            self.sp_catgt_lf_downsample.setCurrentText(str(self.settings.value("preproc/catgt_lf_downsample", "12")))
            self.ed_tostream.setText(str(self.settings.value("preproc/tostream_sync_params", self.ed_tostream.text())))
            car_mode = self.settings.value("preproc/catgt_car_mode", "gbldmx")
            idx = self.cb_catgt_car_mode.findText(str(car_mode))
            if idx >= 0:
                self.cb_catgt_car_mode.setCurrentIndex(idx)
            self.ed_qm_isi.setValue(float(self.settings.value("preproc/qm_isi_thresh", float(self.ed_qm_isi.value()))))
            self.ed_sync_period.setValue(float(self.settings.value("preproc/sync_period", float(self.ed_sync_period.value()))))
            self.sp_loccar_min.setValue(float(self.settings.value("preproc/catgt_loccar_min_um", 40.0)))
            self.sp_loccar_max.setValue(float(self.settings.value("preproc/catgt_loccar_max_um", 160.0)))
            self.sp_ks4_dup_ms.setValue(float(self.settings.value("preproc/ks4_duplicate_spike_ms", 0.25)))
            self.sp_ks4_min_template.setValue(float(self.settings.value("preproc/ks4_min_template_size_um", 10.0)))
            self.sp_cwaves_um.setValue(float(self.settings.value("preproc/c_waves_snr_um", 160.0)))
            self.ed_catgt_path.setText(str(self.settings.value("preproc/catgt_path", self.ed_catgt_path.text())))
            self.ed_tprime_path.setText(str(self.settings.value("preproc/tprime_path", self.ed_tprime_path.text())))
            self.ed_cwaves_path.setText(str(self.settings.value("preproc/cwaves_path", self.ed_cwaves_path.text())))
            self.ed_ks4_repo.setText(str(self.settings.value("preproc/ks4_repo_path", self.ed_ks4_repo.text())))
            self.ed_ks_tmp.setText(str(self.settings.value("preproc/kilosort_output_tmp", self.ed_ks_tmp.text())))
            for key, checkbox in [
                ("preproc/run_catgt", self.ck_catgt),
                ("preproc/run_catgt_extract_only", self.ck_catgt_extract_only),
                ("preproc/run_tprime", self.ck_tprime),
                ("preproc/run_kilosort", self.ck_ks),
                ("preproc/run_kilosort_postproc", self.ck_post),
                ("preproc/run_noise_templates", self.ck_noise),
                ("preproc/run_mean_waveforms", self.ck_wvf),
                ("preproc/run_quality_metrics", self.ck_qm),
                ("preproc/run_pybombcell", self.ck_pybomb),
                ("preproc/run_slay", self.ck_slay),
            ]:
                checkbox.setChecked(bool(self.settings.value(key, checkbox.isChecked(), type=bool)))
            # Missing or stale orders are repaired by the board (pipeline_order rules).
            self.step_board.set_order(str(self.settings.value("preproc/step_order", "") or ""))
            raw_adv = str(self.settings.value("preproc/ks4_advanced_params_json", "{}"))
            try:
                self._ks4_adv_params = json.loads(raw_adv) if raw_adv else {}
            except Exception:
                self._ks4_adv_params = {}
            self._apply_ks4_values_to_visible_controls()
            self._restore_completed_history()
        finally:
            self._restoring_settings = False
        self._refresh_output_preview()

    def _persist_settings(self) -> None:
        if self._restoring_settings:
            return
        self.settings.setValue("preproc/output_root", self.ed_output.text().strip())
        self.settings.setValue("preproc/json_root", self.ed_json.text().strip())
        self.settings.setValue("preproc/output_layout", self.output_layout())
        # Kept in sync for anything still reading the older boolean key.
        self.settings.setValue(
            "preproc/mirror_raw_hierarchy_output",
            self.output_layout() == OUTPUT_LAYOUT_MIRROR,
        )
        self.settings.setValue("preproc/raw_run_filter", self._queue_filter_mode())
        self.settings.setValue("preproc/save_catgt_ap_bin", self.ck_save_catgt_ap_bin.isChecked())
        self.settings.setValue("preproc/ks_ver", self.cb_ks_ver.currentText())
        self.settings.setValue("preproc/gate_string", self.ed_gate.text().strip())
        self.settings.setValue("preproc/trigger_string", self.ed_trigger.text().strip())
        self.settings.setValue("preproc/probe_string", self.ed_probe.text().strip())
        self.settings.setValue("preproc/catgt_probe_count", int(self._catgt_probe_count))
        self.settings.setValue("preproc/catgt_probe_ids", self._catgt_probe_ids)
        self.settings.setValue("preproc/region_name", self.ed_region.text().strip())
        self.settings.setValue("preproc/ks_th", self.ed_ks_th.text().strip())
        self.settings.setValue("preproc/qm_isi_thresh", float(self.ed_qm_isi.value()))
        self.settings.setValue("preproc/ni_extract_string", self.ed_ni_extract.text().strip())
        self.settings.setValue("preproc/catgt_cmd_string", self.ed_catgt_cmd.text().strip())
        self.settings.setValue("preproc/catgt_output_streams", str(self.cb_catgt_output_streams.currentData() or "ap"))
        self.settings.setValue("preproc/catgt_lf_lowpass_hz", float(self.sp_catgt_lf_lowpass.value()))
        self.settings.setValue("preproc/catgt_lf_downsample", int(self.sp_catgt_lf_downsample.currentText()))
        self.settings.setValue("preproc/sync_period", float(self.ed_sync_period.value()))
        self.settings.setValue("preproc/tostream_sync_params", self.ed_tostream.text().strip())
        self.settings.setValue("preproc/catgt_car_mode", self.cb_catgt_car_mode.currentText())
        self.settings.setValue("preproc/catgt_loccar_min_um", float(self.sp_loccar_min.value()))
        self.settings.setValue("preproc/catgt_loccar_max_um", float(self.sp_loccar_max.value()))
        self.settings.setValue("preproc/ks4_duplicate_spike_ms", float(self.sp_ks4_dup_ms.value()))
        self.settings.setValue("preproc/ks4_min_template_size_um", float(self.sp_ks4_min_template.value()))
        self.settings.setValue("preproc/c_waves_snr_um", float(self.sp_cwaves_um.value()))
        self.settings.setValue("preproc/catgt_path", self.ed_catgt_path.text().strip())
        self.settings.setValue("preproc/tprime_path", self.ed_tprime_path.text().strip())
        self.settings.setValue("preproc/cwaves_path", self.ed_cwaves_path.text().strip())
        self.settings.setValue("preproc/ks4_repo_path", self.ed_ks4_repo.text().strip())
        self.settings.setValue("preproc/kilosort_output_tmp", self.ed_ks_tmp.text().strip())
        for key, checkbox in [
            ("preproc/run_catgt", self.ck_catgt),
            ("preproc/run_catgt_extract_only", self.ck_catgt_extract_only),
            ("preproc/run_tprime", self.ck_tprime),
            ("preproc/run_kilosort", self.ck_ks),
            ("preproc/run_kilosort_postproc", self.ck_post),
            ("preproc/run_noise_templates", self.ck_noise),
            ("preproc/run_mean_waveforms", self.ck_wvf),
            ("preproc/run_quality_metrics", self.ck_qm),
            ("preproc/run_pybombcell", self.ck_pybomb),
            ("preproc/run_slay", self.ck_slay),
        ]:
            self.settings.setValue(key, checkbox.isChecked())
        self.settings.setValue("preproc/ks4_advanced_params_json", json.dumps(self._ks4_adv_params))
        self.settings.setValue("preproc/step_order", format_step_order(self.step_board.order()))
        self._settings_sync_timer.start()

    def save_settings(self) -> None:
        """Persist the current widget state as the defaults for the next launch."""
        self._persist_settings()
        self.settings.sync()
        self._append_log("Preprocessing settings saved as defaults for the next app launch.")

    def _set_last_folder(self, folder: str) -> None:
        self.settings.setValue("paths/last_folder", folder)

    def _set_last_file_dir(self, file_or_dir: str) -> None:
        p = Path(file_or_dir)
        folder = str(p if p.is_dir() else p.parent)
        self.settings.setValue("paths/last_file_dir", folder)
        self.settings.setValue("paths/last_folder", folder)

    def _get_recent(self, key: str) -> List[str]:
        value = self.settings.value(key, [])
        if isinstance(value, str):
            return [value] if value else []
        if value is None:
            return []
        return [str(v) for v in value]

    def _add_recent(self, key: str, path: str, max_items: int = 12) -> None:
        p = str(Path(path))
        rec = [r for r in self._get_recent(key) if r != p]
        rec.insert(0, p)
        self.settings.setValue(key, rec[:max_items])

    def _activate_preprocessing(self) -> None:
        """Bring this tab forward before a File-menu queue action opens a dialog."""
        tabs = getattr(self.window(), "tabs", None)
        if isinstance(tabs, QtWidgets.QTabWidget):
            tabs.setCurrentWidget(self)

    def _open_add_files(self) -> None:
        self._activate_preprocessing()
        self._add_files()

    def _open_add_folder(self) -> None:
        self._activate_preprocessing()
        self._add_folder()

    def _open_scan_raw_root(self) -> None:
        self._activate_preprocessing()
        self._scan_raw_root()

    def _populate_recent_menu(self, menu: QtWidgets.QMenu, key: str, item_name: str) -> None:
        """Refresh a recent locations submenu immediately before it opens."""
        menu.clear()
        recent_paths = [path for path in self._get_recent(key) if Path(path).exists()]
        if not recent_paths:
            empty = menu.addAction(f"No recent {item_name}s")
            empty.setEnabled(False)
            return
        for path in recent_paths:
            action = menu.addAction(Path(path).name or path)
            action.setToolTip(path)
            action.triggered.connect(
                lambda checked=False, selected=path: self._open_recent_path(selected)
            )

    def _open_recent_path(self, path: str) -> None:
        self._activate_preprocessing()
        self._add_paths([path])

    def _open_selected_curation(self, item: QtWidgets.QListWidgetItem | None = None) -> None:
        entries = self._selected_completed_entries(item)
        folders = completed_run_target_folders(entries)
        if folders:
            self.openCurationRequested.emit(folders)

    def _open_selected_histology(self, item: QtWidgets.QListWidgetItem | None = None) -> None:
        entries = self._selected_completed_entries(item)
        if not entries:
            self._append_log("Select a completed run to set up histology.")
            return
        if len(entries) > 1:
            self._append_log("Histology is per probe; using the first selected run.")
        folder = str(entries[0].get("ks_folder") or "")
        if folder:
            self.openHistologyRequested.emit(folder)

    def clear_completed_history(self) -> None:
        """Drop the completed-runs history from the list, memory, and settings."""
        self.completed_runs.clear()
        self.list_completed.clear()
        self.settings.remove("preproc/completed_runs_history_json")
        self.settings.sync()
        self._refresh_queue_summary()

    def is_busy(self) -> bool:
        """Return True while a queue run or a concatenation is in progress."""
        return bool(self._running or self._concatenating)

    def _on_slay_toggled(self, checked: bool) -> None:
        """Warn at once (not at the end of a long run) when SLAy cannot run."""
        if not checked or self._restoring_settings:
            return
        status = describe_slay_environment(stored_slay_python(self.settings) or None)
        if status["found"]:
            self._append_log(f"SLAy step enabled: {status['message']}.")
        else:
            self._append_log(
                "SLAy step enabled, but the SLAy environment was not found. Set it up in "
                "Curation > SLAy merges > Set up environment; otherwise Run queue will ask before running without it."
            )

    # ------------------------------------------------------------------
    # Pipeline step cards: order and per-step settings
    # ------------------------------------------------------------------

    def _step_card_specs(self) -> List[StepCardSpec]:
        """Describe the card of every pipeline step (checkbox, hint, gear tip)."""
        no_settings = "Runs with the ecephys_spike_sorting defaults; there is nothing to adjust here."
        return [
            StepCardSpec("catgt", self.ck_catgt, "Filter, re-reference and extract sync events",
                         "CatGT setup: gates, probes, filters, reference and event extraction"),
            StepCardSpec("catgt_extract_only", self.ck_catgt_extract_only,
                         "Regenerate event files only, without new AP output",
                         "Extract-only options and the CatGT event setup"),
            StepCardSpec("kilosort", self.ck_ks, "Spike sorting",
                         "Kilosort version, detection thresholds, drift correction and time window"),
            StepCardSpec("kilosort_postproc", self.ck_post, "Remove duplicate spikes", "", no_settings),
            StepCardSpec("noise_templates", self.ck_noise, "Flag noise-like templates", "", no_settings),
            StepCardSpec("mean_waveforms", self.ck_wvf, "Mean waveforms and waveform metrics (C_Waves)",
                         "C_Waves SNR radius"),
            StepCardSpec("quality_metrics", self.ck_qm, "ISI violations, isolation and amplitude metrics",
                         "Refractory (ISI) threshold"),
            StepCardSpec("tprime", self.ck_tprime, "Align event times across streams",
                         "TPrime sync period and reference stream"),
            StepCardSpec("pybombcell", self.ck_pybomb, "Classify units: good, MUA, noise, non-somatic",
                         "py_bombcell thresholds (shared with Curation)"),
            StepCardSpec("slay", self.ck_slay, "Find units split in two and propose merges",
                         "SLAy settings (shared with Curation > SLAy merges)"),
        ]

    def _on_step_order_changed(self, order: List[str]) -> None:
        """Save the new order and say what will run, in which order."""
        self._persist_settings()
        enabled = {
            "kilosort": self.ck_ks.isChecked(),
            "kilosort_postproc": self.ck_post.isChecked(),
            "noise_templates": self.ck_noise.isChecked(),
            "mean_waveforms": self.ck_wvf.isChecked(),
            "quality_metrics": self.ck_qm.isChecked(),
            "tprime": self.ck_tprime.isChecked(),
            "pybombcell": self.ck_pybomb.isChecked(),
            "slay": self.ck_slay.isChecked(),
        }
        labels = {card.key: card.spec.checkbox.text() for card in map(self.step_board.card, order)}
        running = [labels[key] for key in runnable_order(order, enabled)]
        self._append_log("Step order after CatGT: " + (" > ".join(running) if running else "(no steps enabled)"))

    def _open_step_settings(self, step: str) -> None:
        """Open the settings of ``step`` (the gear on its card)."""
        if step == "catgt":
            # The guided CatGT window already holds every CatGT setting.
            self.btn_configure_catgt.click()
            return
        if step == "pybombcell":
            self._open_pybombcell_settings()
            return
        if step == "slay":
            self._open_slay_settings()
            return

        catgt_action = ("Configure CatGT...", self.btn_configure_catgt.click)
        if step == "catgt_extract_only":
            dialog = StepSettingsDialog(
                "CatGT extract-only",
                "Regenerates the event text files (XA/XD/XIA/XID) without repeating filtering. Which "
                "streams and bits are extracted is part of the CatGT setup.",
                [
                    MirroredField(
                        "Keep CatGT AP bin",
                        self.ck_save_catgt_ap_bin,
                        "Keep a *_tcat.imecX.ap.bin on raw input by running the full CatGT AP pass.",
                    )
                ],
                actions=[catgt_action],
                parent=self,
            )
        elif step == "kilosort":
            dialog = StepSettingsDialog(
                "Kilosort",
                "Batch size, drift blocks, time window, duplicate window and template size apply to "
                "Kilosort 4. Every other KS4 value is under Advanced sorting parameters.",
                [
                    MirroredField("Kilosort version", self.cb_ks_ver),
                    MirroredField("Universal threshold", self.sp_ks_th_universal,
                                  "Lower thresholds detect more spikes and may increase false detections."),
                    MirroredField("Learned-template threshold", self.sp_ks_th_learned,
                                  "Detection around learned templates; lower values can recover weaker units."),
                    MirroredField("Batch size (samples)", self.sp_ks4_batch_size,
                                  "Larger batches use more GPU memory."),
                    MirroredField("Drift correction blocks", self.sp_ks4_nblocks,
                                  "0 disables drift correction, 1 is rigid, more allows non-rigid correction."),
                    MirroredField("Sort from", self.sp_ks4_tmin),
                    MirroredField("Sort until", self.sp_ks4_tmax, "-1 means the end of the recording."),
                    MirroredField("Duplicate spike window", self.sp_ks4_dup_ms,
                                  "Same-unit spikes closer than this (ms) are removed as duplicates."),
                    MirroredField("Min template size (um)", self.sp_ks4_min_template,
                                  "Smallest Gaussian spatial envelope width for templates."),
                ],
                actions=[("Advanced sorting parameters...", self.btn_adv_ks4.click)],
                parent=self,
            )
        elif step == "mean_waveforms":
            dialog = StepSettingsDialog(
                "Mean waveforms",
                "C_Waves averages each cluster's spikes from the binary and computes waveform metrics.",
                [MirroredField("SNR radius (um)", self.sp_cwaves_um, "Radius used for the waveform SNR.")],
                parent=self,
            )
        elif step == "quality_metrics":
            dialog = StepSettingsDialog(
                "Quality metrics",
                "Allen/IBL cluster metrics: ISI violations, presence ratio, amplitude cutoff and "
                "PC-based isolation.",
                [MirroredField("ISI threshold (s)", self.ed_qm_isi,
                               "Refractory-violation threshold used for ISI and contamination metrics.")],
                parent=self,
            )
        elif step == "tprime":
            dialog = StepSettingsDialog(
                "TPrime",
                "Maps event times from every stream onto the reference stream's clock. The reference "
                "stream and the event extractors come from the CatGT setup.",
                [
                    MirroredField("Sync period (s)", self.ed_sync_period, "Period of the sync pulses."),
                    MirroredField("Reference stream", self.ed_tostream),
                    MirroredField("Event extractors", self.ed_ni_extract),
                ],
                actions=[catgt_action],
                parent=self,
            )
        else:
            return
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        if step == "kilosort":
            # The visible KS4 controls feed the advanced-parameter dict.
            self._sync_visible_ks4_settings()
        self._persist_settings()
        self._append_log(f"{dialog.windowTitle()} settings updated.")

    def _stored_pybombcell_settings(self) -> Dict[str, object]:
        """py_bombcell parameters saved by Curation (or the card's gear)."""
        from ..pybombcell_integration import decode_pybombcell_settings_payload

        raw = str(self.settings.value("curation/pybombcell_settings_json", "") or "")
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return decode_pybombcell_settings_payload(parsed) if isinstance(parsed, dict) else {}

    def _open_pybombcell_settings(self) -> None:
        """Edit the py_bombcell parameters shared with the Curation tab."""
        from ..pybombcell_integration import normalize_pybombcell_settings
        from .curation_tab import PyBombcellSettingsDialog

        dialog = PyBombcellSettingsDialog(normalize_pybombcell_settings(self._stored_pybombcell_settings()), self)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        self.settings.setValue("curation/pybombcell_settings_json", json.dumps(dialog.values()))
        self.settings.sync()
        self._append_log("py_bombcell settings saved (shared with Curation; used by the pipeline step).")

    def _open_slay_settings(self) -> None:
        """Edit the SLAy settings shared with Curation > SLAy merges."""
        dlg = SlaySettingsDialog(load_slay_settings(self.settings), self, python_override=stored_slay_python(self.settings))
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        save_slay_settings(self.settings, dlg.values())
        self.settings.sync()
        self._append_log("SLAy settings saved (shared with Curation > SLAy merges).")

    def _open_ks4_advanced(self) -> None:
        self._sync_visible_ks4_settings()
        dlg = Ks4AdvancedDialog(self._ks4_adv_params, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self._ks4_adv_params = dlg.values()
        self._apply_ks4_values_to_visible_controls()
        self._persist_settings()
        n = len(self._ks4_adv_params)
        self._append_log(f"KS4 advanced parameters updated ({n} values).")

    def _open_catgt_builder(self) -> None:
        selected = self._selected_inqueue_jobs()
        job = selected[0] if selected else (self.jobs[0] if self.jobs else {})
        bin_path = Path(str(job.get("bin_file") or "")) if job.get("bin_file") else None
        identity = parse_spikeglx_bin_name(str(bin_path)) if bin_path else {}
        run_name = str(identity.get("run_name") or job.get("name") or "")
        if bin_path and len(bin_path.parents) > 1:
            input_directory = str(bin_path.parents[2] if len(bin_path.parents) > 2 and "_imec" in bin_path.parent.name else bin_path.parents[1])
        else:
            input_directory = ""
        current_gate = str(identity.get("gate_string") or "0")
        current_trigger = str(identity.get("trigger_string") or "0,0")
        current_probe = str(identity.get("probe_string") or "0")
        all_gate_range = self._available_gate_range(bin_path, run_name, current_gate) if bin_path else f"{current_gate},{current_gate}"
        dlg = CatGTSetupDialog(
            initial_command=self.ed_catgt_cmd.text().strip(),
            initial_to_stream=self.ed_tostream.text().strip(),
            initial_extractors=self.ed_ni_extract.text().strip(),
            initial_output_streams=str(self.cb_catgt_output_streams.currentData() or "ap"),
            initial_gate=self.ed_gate.text().strip() or "current",
            initial_trigger=self.ed_trigger.text().strip() or "current",
            initial_probe=self.ed_probe.text().strip() or "current",
            initial_probe_count=self._catgt_probe_count,
            initial_probe_ids=self._catgt_probe_ids,
            initial_lf_lowpass_hz=float(self.sp_catgt_lf_lowpass.value()),
            initial_lf_downsample=int(self.sp_catgt_lf_downsample.currentText()),
            initial_car_mode=self.cb_catgt_car_mode.currentText(),
            initial_loccar_min_um=float(self.sp_loccar_min.value()),
            initial_loccar_max_um=float(self.sp_loccar_max.value()),
            run_name=run_name,
            input_directory=input_directory,
            output_directory="<configured output folder>",
            current_gate=current_gate,
            current_trigger=current_trigger,
            current_probe=current_probe,
            all_gate_range=all_gate_range,
            parent=self,
        )
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        values = dlg.values()
        self.ed_catgt_cmd.setText(str(values["catgt_cmd_string"]))
        self.ed_ni_extract.setText(str(values["ni_extract_string"]))
        self.ed_tostream.setText(str(values["tostream_sync_params"]))
        self.ed_gate.setText(str(values["gate_string"]))
        self.ed_trigger.setText(str(values["trigger_string"]))
        self.ed_probe.setText(str(values["probe_string"]))
        self._catgt_probe_count = int(values["probe_count"])
        self._catgt_probe_ids = str(values["probe_ids"])
        self.cb_catgt_output_streams.setCurrentIndex(
            max(0, self.cb_catgt_output_streams.findData(values["catgt_output_streams"]))
        )
        self.sp_catgt_lf_lowpass.setValue(float(values["catgt_lf_lowpass_hz"]))
        self.sp_catgt_lf_downsample.setCurrentText(str(values["catgt_lf_downsample"]))
        self.cb_catgt_car_mode.setCurrentText(str(values["catgt_car_mode"]))
        self.sp_loccar_min.setValue(float(values["catgt_loccar_min_um"]))
        self.sp_loccar_max.setValue(float(values["catgt_loccar_max_um"]))
        self._persist_settings()
        self._refresh_catgt_summary()
        self._append_log("CatGT run selection, filters, events, and sync settings updated.")

    @staticmethod
    def _available_gate_range(bin_path: Path, run_name: str, fallback_gate: str) -> str:
        """Find the first and last gate folders for the selected run."""
        gates: List[int] = []
        target = str(run_name).replace(" ", "_").lower()
        for parent in list(bin_path.parents)[1:5]:
            try:
                children = list(parent.iterdir())
            except OSError:
                continue
            for child in children:
                if not child.is_dir():
                    continue
                match = re.fullmatch(r"(.+)_g(\d+)", child.name, re.IGNORECASE)
                if match and match.group(1).replace(" ", "_").lower() == target:
                    gates.append(int(match.group(2)))
        if gates:
            return f"{min(gates)},{max(gates)}"
        return f"{fallback_gate},{fallback_gate}"

    def _open_tprime_builder(self) -> None:
        """Keep old internal call sites routed through the combined CatGT setup window."""
        self._open_catgt_builder()
