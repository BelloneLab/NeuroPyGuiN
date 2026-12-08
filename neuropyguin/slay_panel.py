"""SLAy page of the Curation tab: environment, settings, runs and merge review.

SLAy (Koukuntla et al., 2025) finds units that the spike sorter split in two
and proposes merges. This widget is the interactive front end around
:mod:`neuropyguin.slay_runner`:

* **Run**: create or verify the separate SLAy Python environment, then run
  SLAy on the folders selected in the Curation folder list.
* **Settings**: the shared SLAy settings form (the Preprocessing pipeline step
  reads the same QSettings key, so both entry points always agree).
* **Results**: the proposed merge groups of the current folder with their
  scores, the merge-card figure of the selected group, and Apply / Undo.

Heavy work (SLAy itself, environment setup, applying merges) runs in
``FunctionWorker`` threads. Worker threads never touch widgets: they emit
through :class:`_Relay`, whose signals Qt queues onto the GUI thread.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd
from PySide6 import QtCore, QtGui, QtWidgets

from .slay_env import TORCH_VARIANT_LABELS, describe_slay_environment, find_slay_python, probe_slay_python, run_slay_env_setup
from .slay_figures import merge_card_pages, merge_card_png
from .slay_runner import (
    apply_slay_merges,
    describe_slay_settings,
    refresh_bombcell_after_relabel,
    run_slay_on_folder,
    slay_default_settings,
    slay_output_dir,
    slay_progress_from_line,
    summarize_slay_results,
    undo_slay_merges,
)
from .slay_settings_dialog import (
    SLAY_PYTHON_KEY,
    SlaySettingsForm,
    load_slay_settings,
    save_slay_settings,
    stored_slay_python,
)
from .workers import FunctionWorker

#: Columns of the merge-group table: (header, column in slay_merge_groups.csv, format).
_GROUP_COLUMNS = (
    ("Group", "group_id", "G{:d}"),
    ("Units", "unit_ids", "{}"),
    ("Spikes", "n_spikes", "{:,d}"),
    ("Score (min)", "min_final_metric", "{:.2f}"),
    ("Similarity", "mean_similarity", "{:.2f}"),
    ("CCG", "mean_ccg_metric", "{:.2f}"),
    ("Refractory (max)", "max_refractory_penalty", "{:.2f}"),
    ("Distance (um)", "max_peak_distance_um", "{:.0f}"),
)

#: Tooltips explaining each score column in plain words.
_COLUMN_HELP = {
    "Score (min)": "SLAy final score of the weakest pair in the group (merged when above the threshold).",
    "Similarity": "Mean waveform similarity of the pairs in the group (1 = identical shape).",
    "CCG": "Mean cross-correlogram structure metric: high when the two units fire like one neuron.",
    "Refractory (max)": "Worst refractory-period penalty in the group (0 = no violations of the joint train).",
    "Distance (um)": "Largest distance between the units' peak channels.",
}


class _Relay(QtCore.QObject):
    """Carries log lines, progress and status from worker threads to the GUI.

    The object lives in the GUI thread, so a signal emitted from a worker is
    delivered through a queued connection and the slots run on the GUI thread.
    """

    line = QtCore.Signal(str)
    percent = QtCore.Signal(int)
    status = QtCore.Signal(str)


class _CardPreview(QtWidgets.QLabel):
    """Image label that keeps the merge-card page scaled to its own size."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QtGui.QPixmap] = None
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumHeight(220)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setObjectName("SectionHint")
        self.setWordWrap(True)

    def show_image(self, path: Optional[Path], placeholder: str) -> None:
        """Display ``path`` (scaled), or the placeholder text when it is missing."""
        if path is not None and path.is_file():
            self._pixmap = QtGui.QPixmap(str(path))
            self.setText("")
            self._rescale()
        else:
            self._pixmap = None
            self.setPixmap(QtGui.QPixmap())
            self.setText(placeholder)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        self.setPixmap(
            self._pixmap.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        )


class SlayPanel(QtWidgets.QWidget):
    """Interactive SLAy page embedded in the Curation tab.

    Parameters
    ----------
    thread_pool:
        Pool the background workers run on (the app's shared pool).
    settings:
        The app's ``QSettings``; SLAy settings and the chosen interpreter live here.
    folders_provider:
        Returns the Kilosort folders currently selected in the Curation list.
    log_cb:
        Optional sink for log lines (the Curation log page).
    open_in_phy:
        Optional callback that opens a folder in Phy.
    phy_running:
        Optional callback telling whether Phy is open (Apply/Undo refuse then,
        because a later Phy save would overwrite the relabelled files).
    on_relabel:
        Optional callback run (GUI thread) after merges were applied or undone
        in a folder, so views holding the old cluster ids can be cleared.
    """

    def __init__(
        self,
        thread_pool: QtCore.QThreadPool,
        settings: QtCore.QSettings,
        *,
        folders_provider: Callable[[], List[str]],
        log_cb: Callable[[str], None] | None = None,
        open_in_phy: Callable[[str], None] | None = None,
        phy_running: Callable[[], bool] | None = None,
        on_relabel: Callable[[str], None] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.pool = thread_pool
        self.settings = settings
        self._folders_provider = folders_provider
        self._external_log = log_cb
        self._open_in_phy = open_in_phy
        self._phy_running = phy_running or (lambda: False)
        self._on_relabel = on_relabel
        self._task = ""  # name of the running background task ("" = idle)
        self._on_done: Optional[Callable[[Dict], None]] = None  # callback of the running task
        self._cancel = threading.Event()
        self._current_folder = ""
        self._groups = pd.DataFrame()
        self._card_pages: Dict[int, int] = {}
        self._summary: Dict[str, object] = {}  # summarize_slay_results() of the current folder
        self._env_found = False
        self._relay = _Relay(self)
        self._relay.line.connect(self._append_log)
        self._relay.percent.connect(self._on_percent)
        self._relay.status.connect(lambda text: self.lbl_status.setText(text))
        self._build_ui()
        self.refresh_environment()
        self._refresh_settings_summary()
        self._sync_buttons()

    # ------------------------------------------------------------------ UI --

    @staticmethod
    def _hint(text: str) -> QtWidgets.QLabel:
        """Small grey explanatory paragraph (styled by the app's QSS)."""
        label = QtWidgets.QLabel(text)
        label.setObjectName("SectionHint")
        label.setWordWrap(True)
        return label

    @staticmethod
    def _button(text: str, role: str, tooltip: str = "") -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.setProperty("role", role)
        if tooltip:
            button.setToolTip(tooltip)
        return button

    @staticmethod
    def _section(title: str) -> tuple[QtWidgets.QGroupBox, QtWidgets.QVBoxLayout]:
        box = QtWidgets.QGroupBox(title)
        box.setProperty("settingsSection", True)
        layout = QtWidgets.QVBoxLayout(box)
        layout.setSpacing(10)
        return box, layout

    def _build_ui(self) -> None:
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        # Same document-mode sub-tabs as the Quality review section.
        self.pages = QtWidgets.QTabWidget()
        self.pages.setDocumentMode(True)
        self.pages.setUsesScrollButtons(True)
        self.pages.setStyleSheet("QTabBar::tab { min-width: 0px; padding: 8px 10px; }")
        self.pages.addTab(self._build_run_page(), "Run")
        self.pages.addTab(self._build_settings_page(), "Settings")
        self.pages.addTab(self._build_results_page(), "Results")
        self.pages.setCurrentIndex(0)
        outer.addWidget(self.pages, 1)

    def _build_run_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # -- Environment -----------------------------------------------------
        env_box, env_l = self._section("SLAy environment")
        env_l.addWidget(
            self._hint(
                "SLAy runs in its own Python 3.11 environment (PyTorch and SpikeInterface 0.106), "
                "so it never changes this app's packages. Setup downloads about 3 GB once."
            )
        )
        self.lbl_env = QtWidgets.QLabel()
        self.lbl_env.setWordWrap(True)
        self.lbl_env.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        env_l.addWidget(self.lbl_env)

        setup_row = QtWidgets.QHBoxLayout()
        self.combo_torch = QtWidgets.QComboBox()
        self.combo_torch.addItem("Automatic (CUDA 12.8 if an NVIDIA GPU answers, else CPU)", "auto")
        for key, label in TORCH_VARIANT_LABELS.items():
            self.combo_torch.addItem(label, key)
        self.combo_torch.setToolTip(
            "PyTorch build for the autoencoder. RTX 50xx (Blackwell) cards need CUDA 12.8 or newer; "
            "GTX 10xx (Pascal) cards need CUDA 12.6."
        )
        self.btn_setup = self._button("Set up environment", "primary")
        setup_row.addWidget(QtWidgets.QLabel("PyTorch build"), 0)
        setup_row.addWidget(self.combo_torch, 1)
        setup_row.addWidget(self.btn_setup, 0)
        env_l.addLayout(setup_row)

        env_actions = QtWidgets.QHBoxLayout()
        self.btn_verify = self._button(
            "Verify", "secondary", "Import SLAy inside its environment and report versions and GPU."
        )
        self.btn_choose_python = self._button(
            "Choose Python...", "ghost", "Use an existing environment that already has SLAy installed."
        )
        self.btn_auto_python = self._button(
            "Automatic discovery", "ghost", "Forget the chosen interpreter and search the usual conda locations."
        )
        env_actions.addWidget(self.btn_verify)
        env_actions.addWidget(self.btn_choose_python)
        env_actions.addWidget(self.btn_auto_python)
        env_actions.addStretch(1)
        env_l.addLayout(env_actions)
        layout.addWidget(env_box, 0)

        # -- Run ---------------------------------------------------------------
        run_box, run_l = self._section("Run SLAy")
        run_l.addWidget(
            self._hint(
                "Runs on the folders selected in the Recordings + Phy list. Suggest mode only writes proposals "
                "(CSV tables, figures and a slay_group column for Phy). Apply mode also relabels "
                "spike_clusters.npy like a Phy merge, after a backup, and can be undone."
            )
        )
        self.lbl_settings_summary = self._hint("")
        run_l.addWidget(self.lbl_settings_summary)
        run_row = QtWidgets.QHBoxLayout()
        self.btn_run = self._button("Run SLAy on selected folders", "primary")
        self.btn_stop = self._button("Stop", "ghost", "Cancel the running SLAy job or environment setup.")
        run_row.addWidget(self.btn_run)
        run_row.addWidget(self.btn_stop)
        run_row.addStretch(1)
        run_l.addLayout(run_row)
        self.lbl_status = QtWidgets.QLabel("Idle.")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        run_l.addWidget(self.lbl_status)
        run_l.addWidget(self.progress)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setProperty("logView", True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setPlaceholderText("SLAy output appears here (also copied to Curation > Activity).")
        self.log_view.setMinimumHeight(200)
        run_l.addWidget(self.log_view, 1)
        layout.addWidget(run_box, 1)

        self.btn_setup.clicked.connect(self._setup_environment)
        self.btn_verify.clicked.connect(self._verify_environment)
        self.btn_choose_python.clicked.connect(self._choose_python)
        self.btn_auto_python.clicked.connect(self._use_automatic_python)
        self.btn_run.clicked.connect(self._run_selected)
        self.btn_stop.clicked.connect(self.cancel)
        return page

    def _build_settings_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        box, box_l = self._section("SLAy settings")
        box_l.addWidget(
            self._hint(
                "Shared with the SLAy step of the Preprocessing pipeline. Changes are saved immediately. "
                "Hover a field for an explanation."
            )
        )
        self.form = SlaySettingsForm(load_slay_settings(self.settings))
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self.form)
        box_l.addWidget(scroll, 1)
        row = QtWidgets.QHBoxLayout()
        self.btn_reset_settings = self._button("Reset to SLAy defaults", "ghost")
        row.addStretch(1)
        row.addWidget(self.btn_reset_settings)
        box_l.addLayout(row)
        layout.addWidget(box, 1)

        self.form.changed.connect(self._on_settings_changed)
        self.btn_reset_settings.clicked.connect(lambda: self.form.set_values(slay_default_settings()))
        return page

    def _build_results_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        box, box_l = self._section("Proposed merges")

        head = QtWidgets.QHBoxLayout()
        self.lbl_folder = QtWidgets.QLabel("No folder selected.")
        self.lbl_folder.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.btn_reload = self._button("Reload", "ghost", "Re-read the SLAy outputs of the selected folder.")
        head.addWidget(self.lbl_folder, 1)
        head.addWidget(self.btn_reload, 0)
        box_l.addLayout(head)
        self.lbl_summary = self._hint("")
        box_l.addWidget(self.lbl_summary)

        self.table = QtWidgets.QTableWidget(0, len(_GROUP_COLUMNS) + 1)
        headers = ["Merge"] + [name for name, _, _ in _GROUP_COLUMNS]
        self.table.setHorizontalHeaderLabels(headers)
        for col, name in enumerate(headers):
            if name in _COLUMN_HELP:
                self.table.horizontalHeaderItem(col).setToolTip(_COLUMN_HELP[name])
        self.table.horizontalHeaderItem(0).setToolTip("Untick a group to leave it out of Apply.")
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)

        self.card = _CardPreview()
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(self.table)
        split.addWidget(self.card)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([190, 560])
        box_l.addWidget(split, 1)

        apply_row = QtWidgets.QHBoxLayout()
        self.btn_apply = self._button(
            "Apply checked merges", "primary",
            "Relabel spike_clusters.npy like a Phy merge (files are backed up first).",
        )
        self.btn_undo = self._button("Undo apply", "secondary", "Restore the files saved before Apply.")
        self.btn_phy = self._button(
            "Open in Phy", "secondary",
            "Review in Phy: sort the cluster view by the slay_group column to see each proposal.",
        )
        apply_row.addWidget(self.btn_apply)
        apply_row.addWidget(self.btn_undo)
        apply_row.addWidget(self.btn_phy)
        apply_row.addStretch(1)
        box_l.addLayout(apply_row)

        open_row = QtWidgets.QHBoxLayout()
        self.btn_open_summary = self._button("Summary figure", "ghost")
        self.btn_open_cards = self._button("Merge cards (PDF)", "ghost")
        self.btn_open_dir = self._button("Output folder", "ghost")
        open_row.addWidget(self.btn_open_summary)
        open_row.addWidget(self.btn_open_cards)
        open_row.addWidget(self.btn_open_dir)
        open_row.addStretch(1)
        box_l.addLayout(open_row)
        layout.addWidget(box, 1)

        self.btn_reload.clicked.connect(self.load_results)
        self.table.itemSelectionChanged.connect(self._on_group_selected)
        self.btn_apply.clicked.connect(self._apply_checked)
        self.btn_undo.clicked.connect(lambda: self._undo())
        self.btn_phy.clicked.connect(self._open_phy)
        self.btn_open_summary.clicked.connect(lambda: self._open_output("figures/slay_summary.png"))
        self.btn_open_cards.clicked.connect(lambda: self._open_output("figures/slay_merge_cards.pdf"))
        self.btn_open_dir.clicked.connect(lambda: self._open_output(""))
        return page

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802 (Qt override)
        """Re-sync with QSettings: the Preprocessing dialog may have changed them."""
        super().showEvent(event)
        if not self._task:
            self.reload_settings()
            self.refresh_environment()

    # ------------------------------------------------------------ helpers --

    def _append_log(self, line: str) -> None:
        """Append a line to the page log and forward it to the Curation log."""
        self.log_view.appendPlainText(line)
        if self._external_log is not None:
            self._external_log(line)

    def _on_percent(self, value: int) -> None:
        self.progress.setValue(max(0, min(100, int(value))))

    def _python_override(self) -> str:
        return stored_slay_python(self.settings)

    def is_busy(self) -> bool:
        """True while a SLAy job, setup or apply/undo is running."""
        return bool(self._task)

    def cancel(self) -> None:
        """Ask the running job to stop (the SLAy subprocess is terminated)."""
        if not self._task:
            return
        self._cancel.set()
        self.lbl_status.setText(f"Stopping {self._task}...")

    def _sync_buttons(self) -> None:
        """Enable only the actions that make sense right now."""
        busy = bool(self._task)
        found = bool(self._env_found)
        has_results = not self._groups.empty
        applied = bool(self._summary.get("applied")) if self._summary else False
        self.btn_setup.setEnabled(not busy)
        self.btn_verify.setEnabled(not busy and found)
        self.btn_choose_python.setEnabled(not busy)
        self.btn_auto_python.setEnabled(not busy and bool(self._python_override()))
        self.btn_run.setEnabled(not busy and found)
        self.btn_stop.setEnabled(busy)
        self.btn_apply.setEnabled(not busy and has_results and not applied)
        self.btn_undo.setEnabled(not busy and applied)
        self.btn_phy.setEnabled(bool(self._current_folder) and self._open_in_phy is not None)
        has_out = bool(self._current_folder) and slay_output_dir(self._current_folder).is_dir()
        for button in (self.btn_open_summary, self.btn_open_cards, self.btn_open_dir, self.btn_reload):
            button.setEnabled(has_out)

    def _start(self, task: str, fn: Callable, *args, on_done: Callable[[Dict], None], **kwargs) -> None:
        """Run ``fn`` on the pool; ``on_done`` receives ``{"ok", "result"}``."""
        self._task = task
        self._cancel.clear()
        self.progress.setValue(0)
        self.lbl_status.setText(f"{task[:1].upper()}{task[1:]}...")
        self._sync_buttons()
        self._on_done = on_done
        worker = FunctionWorker(fn, *args, **kwargs)
        # Bound methods of this widget: Qt queues them onto the GUI thread.
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.finished.connect(self._on_worker_finished)
        self.pool.start(worker)

    @QtCore.Slot(str)
    def _on_worker_error(self, message: str) -> None:
        self._append_log(f"[slay] {self._task or 'task'} failed: {message}")

    @QtCore.Slot(dict)
    def _on_worker_finished(self, payload: Dict) -> None:
        callback, self._on_done = self._on_done, None
        self._task = ""
        try:
            if callback is not None:
                callback(payload)
        finally:
            self._sync_buttons()

    # -------------------------------------------------------- environment --

    def refresh_environment(self) -> None:
        """Re-discover the SLAy interpreter and update the status line."""
        status = describe_slay_environment(self._python_override() or None)
        self._env_found = bool(status["found"])
        if status["found"]:
            source = "chosen interpreter" if self._python_override() else "found automatically"
            self.lbl_env.setText(f"Ready: {status['message']} ({source}).")
            self.btn_setup.setText("Repair / update")
            self.btn_setup.setProperty("role", "secondary")
        else:
            self.lbl_env.setText(
                "Not installed. Click Set up environment (needs conda or the one-click installer's micromamba), "
                "or choose the python.exe of an environment that already has SLAy."
            )
            self.btn_setup.setText("Set up environment")
            self.btn_setup.setProperty("role", "primary")
        # Re-polish so the QSS picks up the changed role property.
        self.btn_setup.style().unpolish(self.btn_setup)
        self.btn_setup.style().polish(self.btn_setup)
        self._sync_buttons()

    def _setup_environment(self) -> None:
        variant = str(self.combo_torch.currentData() or "auto")
        self._append_log(f"[slay] Setting up the SLAy environment (torch: {variant})...")
        relay, cancel = self._relay, self._cancel

        def job() -> Dict[str, object]:
            # Runs on a worker thread: only the relay talks to the GUI.
            return run_slay_env_setup(
                None if variant == "auto" else variant,
                log_cb=relay.line.emit,
                progress_cb=relay.percent.emit,
                cancel_event=cancel,
            )

        self._start("environment setup", job, on_done=self._on_setup_done)

    def _on_setup_done(self, payload: Dict) -> None:
        result = payload.get("result") or {}
        if payload.get("ok") and result.get("ok"):
            python = str(result.get("python") or "")
            # Keep the interpreter explicit only when discovery would miss it.
            if python and (find_slay_python(None) or "").lower() != python.lower():
                self.settings.setValue(SLAY_PYTHON_KEY, python)
            probe = result.get("probe") or {}
            self._append_log(
                f"[slay] Environment ready: SLAy {probe.get('slay', '?')}, torch {probe.get('torch', '?')}, "
                f"device {probe.get('device', '?')}."
            )
            self.lbl_status.setText("Environment ready.")
        else:
            error = str(result.get("error") or "setup did not finish")
            self._append_log(f"[slay] Environment setup failed: {error}")
            self.lbl_status.setText("Environment setup failed (see log).")
        self.refresh_environment()

    def _verify_environment(self) -> None:
        python = find_slay_python(self._python_override() or None)
        if not python:
            self.refresh_environment()
            return
        self._append_log(f"[slay] Verifying {python} (imports torch, takes a few seconds)...")
        self._start("verification", probe_slay_python, python, on_done=self._on_verify_done)

    def _on_verify_done(self, payload: Dict) -> None:
        probe = payload.get("result") or {}
        if probe.get("ok"):
            gpu = probe.get("device") if probe.get("cuda_available") else "CPU only (no CUDA device visible)"
            self._append_log(
                f"[slay] OK: Python {probe.get('python')}, SLAy {probe.get('slay')}, "
                f"SpikeInterface {probe.get('spikeinterface')}, torch {probe.get('torch')}, {gpu}."
            )
            self.lbl_status.setText(f"Verified: {gpu}.")
        else:
            self._append_log(f"[slay] Verification failed: {probe.get('error', 'unknown error')}")
            self.lbl_status.setText("Verification failed (see log).")

    def _choose_python(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Python of an environment with SLAy installed", "", "Python (python.exe python python3)"
        )
        if not path:
            return
        status = describe_slay_environment(path)
        if not status["found"]:
            QtWidgets.QMessageBox.warning(
                self, "SLAy not found",
                f"{path} does not look like a Python environment with SLAy installed.",
            )
            return
        self.settings.setValue(SLAY_PYTHON_KEY, path)
        self.refresh_environment()

    def _use_automatic_python(self) -> None:
        self.settings.remove(SLAY_PYTHON_KEY)
        self.refresh_environment()

    # ----------------------------------------------------------- settings --

    def _on_settings_changed(self) -> None:
        save_slay_settings(self.settings, self.form.values())
        self._refresh_settings_summary()

    def _refresh_settings_summary(self) -> None:
        values = load_slay_settings(self.settings)
        self.lbl_settings_summary.setText(f"Current settings: {describe_slay_settings(values)}.")

    def reload_settings(self) -> None:
        """Pull the stored settings into the form (after the pipeline dialog saved them)."""
        self.form.blockSignals(True)
        self.form.set_values(load_slay_settings(self.settings))
        self.form.blockSignals(False)
        self._refresh_settings_summary()

    # --------------------------------------------------------------- runs --

    def _run_selected(self) -> None:
        folders = list(self._folders_provider() or [])
        if not folders:
            QtWidgets.QMessageBox.information(
                self, "No folder selected", "Select one or more Kilosort folders in the Recordings + Phy list first."
            )
            return
        values = load_slay_settings(self.settings)
        if values["action"] == "apply":
            if self._phy_running():
                QtWidgets.QMessageBox.warning(
                    self, "Close Phy first",
                    "Apply mode rewrites spike_clusters.npy. Close Phy first, otherwise its next save "
                    "would overwrite the merges.",
                )
                return
            answer = QtWidgets.QMessageBox.question(
                self, "Apply merges automatically?",
                f"Apply mode will relabel spike_clusters.npy in {len(folders)} folder(s) without review "
                "(each folder is backed up first and Undo is available).\n\nContinue?",
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return
        python = self._python_override()
        relay, cancel = self._relay, self._cancel
        self._append_log(f"[slay] Running SLAy on {len(folders)} folder(s)...")

        def job() -> Dict[str, object]:
            # Runs on a worker thread; failures are recorded per folder.
            results: List[Dict[str, object]] = []

            def log(line: str) -> None:
                relay.line.emit(line)
                percent = slay_progress_from_line(line)
                if percent is not None:
                    relay.percent.emit(percent)

            for index, folder in enumerate(folders, start=1):
                if cancel.is_set():
                    break
                relay.status.emit(f"Folder {index}/{len(folders)}: {Path(folder).name}")
                relay.percent.emit(0)
                try:
                    payload = run_slay_on_folder(
                        folder, values, log_cb=log, python=python or None, cancel_cb=cancel.is_set
                    )
                except Exception as exc:  # noqa: BLE001 (one bad folder must not stop the batch)
                    log(f"[slay] Failed on {folder}: {exc}")
                    results.append({"ok": False, "ks_folder": folder, "error": str(exc)})
                    continue
                applied = payload.get("applied") or {}
                if applied.get("n_groups"):
                    try:
                        refresh_bombcell_after_relabel(folder, log_cb=log)
                    except Exception as exc:  # noqa: BLE001
                        log(f"[slay] py_bombcell refresh failed (labels may describe old ids): {exc}")
                results.append(
                    {
                        "ok": True,
                        "ks_folder": folder,
                        "n_merge_groups": payload.get("n_merge_groups", 0),
                        "applied": bool(applied),
                    }
                )
            relay.percent.emit(100)
            return {"results": results, "cancelled": cancel.is_set()}

        self._start("SLAy run", job, on_done=self._on_run_done)

    def _on_run_done(self, payload: Dict) -> None:
        outcome = payload.get("result") or {}
        results = list(outcome.get("results") or [])
        ok = [r for r in results if r.get("ok")]
        failed = [r for r in results if not r.get("ok")]
        note = " (stopped)" if outcome.get("cancelled") else ""
        self.lbl_status.setText(f"Done{note}: {len(ok)} folder(s) ok, {len(failed)} failed.")
        for r in ok:
            verb = "applied" if r.get("applied") else "proposed"
            self._append_log(f"[slay] {Path(str(r['ks_folder'])).name}: {r.get('n_merge_groups', 0)} merge group(s) {verb}.")
            if r.get("applied") and self._on_relabel is not None:
                self._on_relabel(str(r["ks_folder"]))
        if ok:
            self.set_current_folder(str(ok[0]["ks_folder"]), force=True)
            self.pages.setCurrentIndex(2)

    # ------------------------------------------------------------ results --

    def set_current_folder(self, folder: Optional[str], *, force: bool = False) -> None:
        """Show the SLAy results of ``folder`` (the Curation list selection)."""
        folder = str(folder or "")
        if folder == self._current_folder and not force:
            return
        self._current_folder = folder
        self.load_results()

    def load_results(self) -> None:
        """Read the saved SLAy outputs of the current folder into the table."""
        self.table.setRowCount(0)
        self._groups = pd.DataFrame()
        self._card_pages = {}
        self._summary = {}
        folder = self._current_folder
        if not folder:
            self.lbl_folder.setText("No folder selected.")
            self.lbl_summary.setText("Select a Kilosort folder in the Recordings + Phy list.")
            self.card.show_image(None, "")
            self._sync_buttons()
            return
        self.lbl_folder.setText(folder)
        summary = summarize_slay_results(folder)
        self._summary = summary
        if not summary["has_results"]:
            self.lbl_summary.setText("No SLAy results in this folder yet. Run SLAy from the Run page.")
            self.card.show_image(None, "")
            self._sync_buttons()
            return

        out_dir = Path(str(summary["out_dir"]))
        try:
            self._groups = pd.read_csv(out_dir / "slay_merge_groups.csv")
        except Exception as exc:  # noqa: BLE001
            self.lbl_summary.setText(f"Could not read slay_merge_groups.csv: {exc}")
            self._sync_buttons()
            return
        self._card_pages = self._read_card_pages(out_dir)
        self.lbl_summary.setText(self._summary_text(summary))
        self._fill_table(applied=bool(summary["applied"]))
        if self.table.rowCount():
            self.table.selectRow(0)
        else:
            self.card.show_image(None, "SLAy found no oversplit units in this folder.")
        self._sync_buttons()

    def _read_card_pages(self, out_dir: Path) -> Dict[int, int]:
        """Map group ids to merge-card pages using the run's cards file."""
        try:
            request = json.loads((out_dir / "slay_request.json").read_text(encoding="utf-8"))
            return merge_card_pages(Path(str(request.get("cards_npz", ""))), self._groups)
        except Exception:  # noqa: BLE001 (figures are optional)
            return {}

    @staticmethod
    def _summary_text(summary: Dict[str, object]) -> str:
        params = summary.get("merge_parameters") or {}
        manifest = summary.get("manifest") or {}
        bits = [
            f"{summary['n_merge_groups']} merge group(s) covering {summary['n_units_in_groups']} of "
            f"{summary['n_units_analyzed']} analysed units",
            f"similarity {summary.get('similarity_type') or '?'}",
        ]
        if params:
            bits.append(
                "k1 {k1}, k2 {k2}, threshold {t}".format(
                    k1=params.get("k1", "?"), k2=params.get("k2", "?"), t=params.get("merge_threshold", "?")
                )
                + f" ({manifest.get('parameters_source', '?')})"
            )
        text = "; ".join(bits) + f". Run {summary.get('finished_at', '')}."
        if summary.get("applied"):
            text += (
                f" Applied {summary.get('applied_at', '')}: cluster ids in this folder now include the merged ids. "
                "Undo restores the backup."
            )
        return text

    def _fill_table(self, *, applied: bool) -> None:
        frame = self._groups
        self.table.setRowCount(len(frame))
        for row, record in enumerate(frame.itertuples(index=False)):
            check = QtWidgets.QTableWidgetItem()
            flags = QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable
            if not applied:
                flags |= QtCore.Qt.ItemIsUserCheckable
            check.setFlags(flags)
            check.setCheckState(QtCore.Qt.Checked)
            check.setData(QtCore.Qt.UserRole, int(record.group_id))
            self.table.setItem(row, 0, check)
            for col, (_, field, fmt) in enumerate(_GROUP_COLUMNS, start=1):
                value = getattr(record, field)
                try:
                    if isinstance(value, float) and pd.isna(value):
                        text = "NA"
                    elif "d}" in fmt:
                        text = fmt.format(int(value))
                    else:
                        text = fmt.format(value)
                except (TypeError, ValueError):
                    text = str(value)
                if field == "unit_ids":
                    text = " + ".join(str(value).split(";"))
                item = QtWidgets.QTableWidgetItem(text)
                if field != "unit_ids":
                    item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.table.setItem(row, col, item)

    def _selected_group_id(self) -> Optional[int]:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return int(item.data(QtCore.Qt.UserRole)) if item is not None else None

    def _on_group_selected(self) -> None:
        gid = self._selected_group_id()
        if gid is None or not self._current_folder:
            return
        figures = slay_output_dir(self._current_folder) / "figures"
        single = merge_card_png(figures, gid)
        if single.is_file():
            self.card.show_image(single, "")
            self.card.setToolTip(f"Merge card of G{gid}: waveforms on the probe (left) and cross-correlograms (right).")
            return
        # Results written before single-group cards existed: show the page instead.
        page = self._card_pages.get(gid)
        if page is None:
            self.card.show_image(None, f"No merge card was drawn for G{gid}.")
            return
        path = figures / f"slay_merge_cards_p{page:02d}.png"
        self.card.show_image(path, f"Merge card page {page} is missing; redraw the figures by re-running SLAy.")
        self.card.setToolTip(f"G{gid} is on merge-card page {page} (three groups per page).")

    def _checked_groups(self) -> List[List[int]]:
        groups: List[List[int]] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is None or item.checkState() != QtCore.Qt.Checked:
                continue
            raw = str(self._groups.iloc[row]["unit_ids"])
            members = [int(u) for u in raw.split(";") if u.strip()]
            if len(members) >= 2:
                groups.append(members)
        return groups

    def _apply_checked(self) -> None:
        folder = self._current_folder
        groups = self._checked_groups()
        if not folder or not groups:
            QtWidgets.QMessageBox.information(self, "Nothing to apply", "Tick at least one merge group.")
            return
        if self._phy_running():
            QtWidgets.QMessageBox.warning(
                self, "Close Phy first",
                "Phy is open. Close it before applying, otherwise its next save would overwrite the merges.",
            )
            return
        censor_ms = float(load_slay_settings(self.settings)["censor_ms"])
        n_units = sum(len(g) for g in groups)
        answer = QtWidgets.QMessageBox.question(
            self, "Apply SLAy merges?",
            f"Merge {len(groups)} group(s) ({n_units} units) in\n{folder}\n\n"
            "spike_clusters.npy, cluster_group.tsv and cluster_slay_group.tsv are backed up to "
            "slay/backup_before_apply first, and Undo restores them. Each group gets a new cluster id, "
            f"as in a Phy merge. Spikes closer than {censor_ms:.3f} ms inside a merged unit (double "
            "detections) move to a separate noise cluster; nothing is deleted.\n\nContinue?",
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        relay = self._relay

        def job() -> Dict[str, object]:
            applied = apply_slay_merges(folder, groups, censor_ms=censor_ms, log_cb=relay.line.emit)
            try:
                refresh_bombcell_after_relabel(folder, log_cb=relay.line.emit)
            except Exception as exc:  # noqa: BLE001
                relay.line.emit(f"[slay] py_bombcell refresh failed (labels may describe old ids): {exc}")
            return applied

        self._start("applying merges", job, on_done=self._on_apply_done)

    def _on_apply_done(self, payload: Dict) -> None:
        result = payload.get("result") or {}
        if payload.get("ok"):
            self._append_log(
                f"[slay] Applied {result.get('n_groups', 0)} group(s), {result.get('n_units_merged', 0)} units; "
                f"{result.get('n_duplicates', 0)} double-detected spikes moved to noise clusters."
            )
            stale = result.get("stale_files") or []
            if stale:
                self._append_log(
                    "[slay] These files still describe the old cluster ids: " + ", ".join(map(str, stale))
                )
            self.lbl_status.setText("Merges applied.")
            self._notify_relabel()
        else:
            self.lbl_status.setText("Apply failed (see log).")
        self.load_results()

    def _notify_relabel(self) -> None:
        """Tell the host tab that cluster ids changed in the current folder."""
        if self._on_relabel is not None and self._current_folder:
            self._on_relabel(self._current_folder)

    def _undo(self, *, force: bool = False) -> None:
        folder = self._current_folder
        if not folder:
            return
        if self._phy_running():
            QtWidgets.QMessageBox.warning(self, "Close Phy first", "Close Phy before undoing the merges.")
            return
        relay = self._relay

        def job() -> Dict[str, object]:
            try:
                result = undo_slay_merges(folder, force=force, log_cb=relay.line.emit)
            except RuntimeError as exc:
                # A changed spike_clusters.npy means Phy saved edits after Apply.
                return {"ok": False, "error": str(exc), "needs_force": "changed after" in str(exc)}
            try:
                refresh_bombcell_after_relabel(folder, log_cb=relay.line.emit)
            except Exception as exc:  # noqa: BLE001
                relay.line.emit(f"[slay] py_bombcell refresh failed: {exc}")
            return result

        self._start("undo", job, on_done=self._on_undo_done)

    def _on_undo_done(self, payload: Dict) -> None:
        result = payload.get("result") or {}
        if result.get("ok"):
            self.lbl_status.setText("Merges undone.")
            self._notify_relabel()
        elif result.get("needs_force"):
            answer = QtWidgets.QMessageBox.question(
                self, "Discard later edits?",
                f"{result.get('error')}\n\nUndo anyway and lose the edits saved after Apply?",
            )
            if answer == QtWidgets.QMessageBox.Yes:
                QtCore.QTimer.singleShot(0, lambda: self._undo(force=True))
                return
        else:
            self._append_log(f"[slay] Undo failed: {result.get('error', 'see log')}")
            self.lbl_status.setText("Undo failed (see log).")
        self.load_results()

    # ------------------------------------------------------------- opening --

    def _open_phy(self) -> None:
        if self._current_folder and self._open_in_phy is not None:
            self._open_in_phy(self._current_folder)

    def _open_output(self, relative: str) -> None:
        if not self._current_folder:
            return
        target = slay_output_dir(self._current_folder) / relative if relative else slay_output_dir(self._current_folder)
        if not target.exists():
            self._append_log(f"[slay] Not found: {target}")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target)))
