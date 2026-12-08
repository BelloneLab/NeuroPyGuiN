"""SLAy settings form, shared by the Curation tab and the Preprocessing pipeline.

One widget (:class:`SlaySettingsForm`) edits every SLAy knob; the Curation tab
embeds it, the Preprocessing tab opens it in :class:`SlaySettingsDialog`. Both
read and write the same QSettings key (:data:`SLAY_SETTINGS_KEY`), so the
pipeline step and the manual run always agree.
"""

from __future__ import annotations

from typing import Dict, Mapping

from PySide6 import QtCore, QtWidgets

from .slay_env import describe_slay_environment
from .slay_runner import (
    SLAY_CHOICE_LABELS,
    SLAY_CHOICES,
    normalize_slay_settings,
    slay_default_settings,
    slay_settings_from_json,
)

#: QSettings keys shared by every SLAy entry point.
SLAY_SETTINGS_KEY = "slay/settings_json"
SLAY_PYTHON_KEY = "slay/python"


def load_slay_settings(settings: QtCore.QSettings) -> Dict[str, object]:
    """Read the persisted SLAy settings (defaults when absent or corrupt)."""
    return slay_settings_from_json(str(settings.value(SLAY_SETTINGS_KEY, "") or ""))


def save_slay_settings(settings: QtCore.QSettings, values: Mapping[str, object]) -> None:
    """Persist normalised SLAy settings."""
    import json

    settings.setValue(SLAY_SETTINGS_KEY, json.dumps(normalize_slay_settings(values)))


def stored_slay_python(settings: QtCore.QSettings) -> str:
    """User-chosen SLAy interpreter ("" = automatic discovery)."""
    return str(settings.value(SLAY_PYTHON_KEY, "") or "")


# Help text shown as tooltips; written for users, not for SLAy developers.
_HELP: Dict[str, str] = {
    "similarity_type": (
        "How waveform similarity is measured. Autoencoder (SLAy's default) learns waveform shape "
        "features on this recording; it trains in a few minutes on a GPU. Template L2 is fast but "
        "produced more false merges and misses on some recordings in the SLAy paper."
    ),
    "parameter_mode": (
        "Automatic: SLAy splits some of your own units artificially and picks k1, k2 and the threshold "
        "that recover those splits best. Needs at least 4 units with 1000+ spikes; otherwise the manual "
        "values are used and the log says so."
    ),
    "k1": "Weight of the cross-correlogram structure metric in the final score.",
    "k2": "Weight of the refractory-period penalty in the final score.",
    "merge_threshold": "Pairs whose final score exceeds this value are merged (manual mode).",
    "max_distance_um": "Never merge units whose peak channels are farther apart than this (um).",
    "similarity_threshold": "Only pairs at least this similar are scored at all.",
    "maximum_contamination": "Refractory contamination tolerated before the penalty applies.",
    "ccg_window_ms": "Cross-correlogram window (total width, ms).",
    "ccg_bin_ms": "Cross-correlogram bin width; SLAy recommends 0.5 to 2 ms.",
    "unit_filter": (
        "Which units SLAy considers. The SLAy authors advise removing noise and multi-units first. "
        "Unlabelled and non-somatic units stay in."
    ),
    "label_source": (
        "Where unit labels come from. Automatic uses the newer of py_bombcell and phy "
        "cluster_group.tsv, then Kilosort's KSLabel."
    ),
    "min_spikes": "Units with fewer spikes are left out (the autoencoder cannot learn from them).",
    "preprocess": (
        "Filtering applied to SLAy's in-memory copy of the recording (the binary is never changed). "
        "Automatic skips it when CatGT already high-passed the data."
    ),
    "bandpass_min_hz": "Low cut-off of the analysis-copy bandpass.",
    "bandpass_max_hz": "High cut-off of the analysis-copy bandpass.",
    "num_channels": "Channels per unit used for waveforms (SLAy needs at least 8).",
    "max_spikes_per_unit": "Random spikes per unit used for waveforms and the autoencoder.",
    "action": (
        "Suggest: write proposals (CSV, figures, a 'slay_group' column in phy) and change nothing. "
        "Apply: merge them phy-style (new ids in spike_clusters.npy) with a backup and Undo."
    ),
    "censor_ms": "When applying, spikes closer than this to the previous spike of the merged unit are "
    "duplicates; they move to a small noise cluster.",
    "device": "Where the autoencoder trains. Automatic uses the GPU when PyTorch sees one.",
    "n_jobs": "Parallel workers for waveform extraction (0 = automatic).",
    "seed": "Random seed, for reproducible runs.",
    "retrain_autoencoder": "Train a new autoencoder even if a saved model exists.",
    "model_path": (
        "Optional shared autoencoder file. Leave empty to keep one model per sort. Reusing a model "
        "saves time across recordings with the same probe and animal."
    ),
    "keep_analyzer": "Keep SpikeInterface's SortingAnalyzer on disk (for spikeinterface-gui). Uses disk space.",
    "timeout_min": "Stop SLAy if it runs longer than this.",
}


class SlaySettingsForm(QtWidgets.QWidget):
    """Edit every SLAy setting; emits :attr:`changed` on any edit."""

    changed = QtCore.Signal()

    def __init__(self, values: Mapping[str, object] | None = None, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._widgets: Dict[str, QtWidgets.QWidget] = {}
        self._loading = False
        self._build()
        self.set_values(values or slay_default_settings())

    # -- construction -------------------------------------------------------

    def _combo(self, key: str) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        for choice in SLAY_CHOICES[key]:
            combo.addItem(SLAY_CHOICE_LABELS.get(choice, choice), choice)
        combo.currentIndexChanged.connect(self._emit_changed)
        return combo

    def _double(self, lo: float, hi: float, step: float, decimals: int, suffix: str = "") -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        if suffix:
            spin.setSuffix(suffix)
        spin.valueChanged.connect(self._emit_changed)
        return spin

    def _int(self, lo: int, hi: int, step: int = 1, suffix: str = "", special: str = "") -> QtWidgets.QSpinBox:
        spin = QtWidgets.QSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        if suffix:
            spin.setSuffix(suffix)
        if special:
            spin.setSpecialValueText(special)
        spin.valueChanged.connect(self._emit_changed)
        return spin

    def _check(self, text: str) -> QtWidgets.QCheckBox:
        box = QtWidgets.QCheckBox(text)
        box.toggled.connect(self._emit_changed)
        return box

    def _section(self, title: str, hint: str) -> tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
        box = QtWidgets.QGroupBox(title)
        box.setProperty("settingsSection", True)
        outer = QtWidgets.QVBoxLayout(box)
        outer.setSpacing(8)
        label = QtWidgets.QLabel(hint)
        label.setObjectName("SectionHint")
        label.setWordWrap(True)
        outer.addWidget(label)
        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        outer.addLayout(form)
        return box, form

    def _add(self, form: QtWidgets.QFormLayout, key: str, label: str, widget: QtWidgets.QWidget) -> None:
        self._widgets[key] = widget
        widget.setToolTip(_HELP.get(key, ""))
        title = QtWidgets.QLabel(label)
        title.setToolTip(_HELP.get(key, ""))
        form.addRow(title, widget)

    def _build(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        method, form = self._section(
            "Method",
            "How SLAy scores each pair of units. The defaults follow the SLAy paper.",
        )
        self._add(form, "similarity_type", "Waveform similarity", self._combo("similarity_type"))
        self._add(form, "parameter_mode", "Merge parameters", self._combo("parameter_mode"))
        self._add(form, "k1", "k1 (CCG weight)", self._double(0.0, 10.0, 0.05, 3))
        self._add(form, "k2", "k2 (refractory weight)", self._double(0.0, 10.0, 0.1, 3))
        self._add(form, "merge_threshold", "Merge threshold", self._double(0.0, 1.0, 0.05, 3))
        self._add(form, "max_distance_um", "Max peak distance", self._double(1.0, 5000.0, 10.0, 1, " um"))
        self._add(form, "similarity_threshold", "Similarity gate", self._double(0.0, 1.0, 0.05, 3))
        self._add(form, "maximum_contamination", "Max contamination", self._double(0.0, 1.0, 0.01, 3))
        self._add(form, "ccg_window_ms", "CCG window", self._double(10.0, 1000.0, 10.0, 1, " ms"))
        self._add(form, "ccg_bin_ms", "CCG bin", self._double(0.1, 10.0, 0.1, 2, " ms"))
        layout.addWidget(method)

        data, form = self._section(
            "Units and data",
            "Which units SLAy sees and how its analysis copy of the recording is prepared.",
        )
        self._add(form, "unit_filter", "Units considered", self._combo("unit_filter"))
        self._add(form, "label_source", "Unit labels from", self._combo("label_source"))
        self._add(form, "min_spikes", "Minimum spikes", self._int(2, 100000, 10))
        self._add(form, "preprocess", "Filtering", self._combo("preprocess"))
        self._add(form, "bandpass_min_hz", "Bandpass low", self._double(1.0, 5000.0, 50.0, 0, " Hz"))
        self._add(form, "bandpass_max_hz", "Bandpass high", self._double(100.0, 15000.0, 500.0, 0, " Hz"))
        self._add(form, "num_channels", "Channels per unit", self._int(2, 64))
        self._add(form, "max_spikes_per_unit", "Spikes per unit", self._int(50, 20000, 50))
        layout.addWidget(data)

        run, form = self._section(
            "Result and execution",
            "Suggest-only never modifies the sort. Apply is reversible with Undo.",
        )
        self._add(form, "action", "Result", self._combo("action"))
        self._add(form, "censor_ms", "Duplicate window", self._double(0.0, 2.0, 0.01, 3, " ms"))
        self._add(form, "device", "Device", self._combo("device"))
        self._add(form, "n_jobs", "Workers", self._int(0, 256, 1, special="automatic"))
        self._add(form, "seed", "Random seed", self._int(0, 2**31 - 1))
        self._add(form, "timeout_min", "Timeout", self._double(1.0, 10080.0, 30.0, 0, " min"))
        model_row = QtWidgets.QWidget()
        model_layout = QtWidgets.QHBoxLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        self.ed_model_path = QtWidgets.QLineEdit()
        self.ed_model_path.setPlaceholderText("one model per sort (default)")
        self.ed_model_path.textChanged.connect(self._emit_changed)
        btn_browse = QtWidgets.QPushButton("Browse")
        btn_browse.setProperty("role", "ghost")
        btn_browse.clicked.connect(self._browse_model)
        model_layout.addWidget(self.ed_model_path, 1)
        model_layout.addWidget(btn_browse, 0)
        self._add(form, "model_path", "Autoencoder file", model_row)
        self._add(form, "retrain_autoencoder", "", self._check("Retrain the autoencoder"))
        self._add(form, "keep_analyzer", "", self._check("Keep the SortingAnalyzer on disk"))
        layout.addWidget(run)
        layout.addStretch(1)

        self._widgets["parameter_mode"].currentIndexChanged.connect(self._sync_enabled)  # type: ignore[attr-defined]
        self._widgets["similarity_type"].currentIndexChanged.connect(self._sync_enabled)  # type: ignore[attr-defined]
        self._widgets["preprocess"].currentIndexChanged.connect(self._sync_enabled)  # type: ignore[attr-defined]
        self._widgets["action"].currentIndexChanged.connect(self._sync_enabled)  # type: ignore[attr-defined]

    # -- behaviour ----------------------------------------------------------

    def _browse_model(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Shared SLAy autoencoder", self.ed_model_path.text(), "PyTorch model (*.pt)",
            options=QtWidgets.QFileDialog.DontConfirmOverwrite,
        )
        if path:
            self.ed_model_path.setText(path)

    def _emit_changed(self, *_args) -> None:
        if not self._loading:
            self.changed.emit()

    def _sync_enabled(self, *_args) -> None:
        values = self.values()
        manual = values["parameter_mode"] == "manual"
        for key in ("k1", "k2", "merge_threshold"):
            self._widgets[key].setEnabled(manual)
        autoencoder = values["similarity_type"] == "autoencoder"
        for key in ("model_path", "retrain_autoencoder"):
            self._widgets[key].setEnabled(autoencoder)
        filtered = values["preprocess"] in {"auto", "bandpass", "bandpass_cmr"}
        for key in ("bandpass_min_hz", "bandpass_max_hz"):
            self._widgets[key].setEnabled(filtered)
        self._widgets["censor_ms"].setEnabled(values["action"] == "apply")

    def set_values(self, values: Mapping[str, object]) -> None:
        """Load ``values`` (normalised first) into the widgets."""
        normalized = normalize_slay_settings(values)
        self._loading = True
        try:
            for key, widget in self._widgets.items():
                value = normalized[key]
                if isinstance(widget, QtWidgets.QComboBox):
                    index = widget.findData(value)
                    widget.setCurrentIndex(max(index, 0))
                elif isinstance(widget, QtWidgets.QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                    widget.setValue(value)  # type: ignore[arg-type]
                elif key == "model_path":
                    self.ed_model_path.setText(str(value))
        finally:
            self._loading = False
        self._sync_enabled()

    def values(self) -> Dict[str, object]:
        """Return the normalised settings currently shown."""
        out: Dict[str, object] = {}
        for key, widget in self._widgets.items():
            if isinstance(widget, QtWidgets.QComboBox):
                out[key] = widget.currentData()
            elif isinstance(widget, QtWidgets.QCheckBox):
                out[key] = widget.isChecked()
            elif isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                out[key] = widget.value()
            elif key == "model_path":
                out[key] = self.ed_model_path.text().strip()
        return normalize_slay_settings(out)


class SlaySettingsDialog(QtWidgets.QDialog):
    """Modal SLAy settings editor used by the Preprocessing pipeline."""

    def __init__(
        self,
        values: Mapping[str, object],
        parent: QtWidgets.QWidget | None = None,
        *,
        python_override: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("SLAy auto-merge settings")
        self.resize(560, 760)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        status = describe_slay_environment(python_override or None)
        env_label = QtWidgets.QLabel(
            status["message"]
            if status["found"]
            else "SLAy environment not found. Set it up from Curation > SLAy merges before running the pipeline step."
        )
        env_label.setObjectName("SectionHint")
        env_label.setWordWrap(True)
        layout.addWidget(env_label)

        self.form = SlaySettingsForm(values)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self.form)
        layout.addWidget(scroll, 1)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, parent=self)
        reset = buttons.addButton("Reset to SLAy defaults", QtWidgets.QDialogButtonBox.ResetRole)
        reset.clicked.connect(lambda: self.form.set_values(slay_default_settings()))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> Dict[str, object]:
        return self.form.values()
