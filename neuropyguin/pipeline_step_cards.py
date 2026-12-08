"""Reorderable pipeline step cards and a small per-step settings dialog.

The Preprocessing tab shows one card per pipeline step:

    [ 3 ]  [x] Noise Templates                         [^] [v] [gear]
           Flag noise-like templates

* The number is the step's place in the run order.
* The checkbox is the tab's existing ``ck_*`` checkbox, re-hosted inside the
  card, so saving, restoring and building the run config keep working
  unchanged.
* The arrows move the step up or down. Steps whose place is fixed show a lock
  instead (the reason is in its tooltip); moves that would break an ordering
  rule are disabled with the reason as tooltip. All rules live in
  :mod:`neuropyguin.pipeline_order`, shared with the CLI and the worker.
* The gear asks the tab to open that step's settings.

:class:`StepSettingsDialog` edits a few existing widgets through mirrored
editors: it copies each source widget's value and range into a fresh editor,
and only writes back on OK. The source widgets stay the single place where the
value lives, so the Settings pages, persistence and the run config never see a
second copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

from .pipeline_order import (
    LOCK_REASONS,
    LOCKED_STEPS,
    can_move_step,
    move_step,
    normalize_step_order,
)


# ---------------------------------------------------------------------------
# Data describing one card
# ---------------------------------------------------------------------------


@dataclass
class StepCardSpec:
    """Everything a card needs to know about its step.

    ``settings_tip`` doubles as the switch for the gear: an empty string means
    the step has no adjustable settings, so the gear is shown disabled with
    ``no_settings_tip`` as explanation.
    """

    key: str
    checkbox: QtWidgets.QCheckBox
    description: str
    settings_tip: str = ""
    no_settings_tip: str = "This step has no adjustable settings."


#: Theme-tinted SVG icons shipped with the app (``<name>-light/dark.svg``).
_ASSET_DIR = Path(__file__).resolve().parent / "assets"

#: Icon file stem for each tool-button role.
_ICON_FOR_ROLE = {
    "stepGear": "gear",
    "stepLock": "lock",
    "stepMoveUp": "chevron-up",
    "stepMoveDown": "chevron-down",
}


_ICON_CACHE: Dict[str, QtGui.QIcon] = {}


def _svg_icon(path: Path, size: int = 16) -> QtGui.QIcon:
    """Rasterize an SVG into a crisp multi-resolution icon.

    Rendered with QtSvg directly because some Qt builds ship without the SVG
    image-format plugin, in which case ``QIcon("file.svg")`` is silently empty.
    """
    key = str(path)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    icon = QtGui.QIcon()
    renderer = QtSvg.QSvgRenderer(key)
    if renderer.isValid():
        for scale in (1, 2, 3):
            pixmap = QtGui.QPixmap(size * scale, size * scale)
            pixmap.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(pixmap)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            renderer.render(painter)
            painter.end()
            pixmap.setDevicePixelRatio(scale)
            icon.addPixmap(pixmap, QtGui.QIcon.Normal)
            # Qt's generated "disabled" look greys the icon, which is invisible
            # for light icons on the dark theme; fade it instead (any theme).
            # Both pixmaps share the device pixel ratio, so drawing one into
            # the other covers it exactly (logical size on logical size).
            faded = QtGui.QPixmap(pixmap.size())
            faded.setDevicePixelRatio(scale)
            faded.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(faded)
            painter.setOpacity(0.32)
            painter.drawPixmap(0, 0, pixmap)
            painter.end()
            icon.addPixmap(faded, QtGui.QIcon.Disabled)
    _ICON_CACHE[key] = icon
    return icon


def _theme_icon(widget: QtWidgets.QWidget, stem: str) -> QtGui.QIcon:
    """The ``stem`` icon tinted for the widget's current theme.

    The theme is read from the application palette (dark window = dark
    theme), so the icon follows a live theme switch without knowing how it
    was made. The widget's own palette is not used: style sheets with a
    transparent background make its Window color transparent black.
    """
    app = QtWidgets.QApplication.instance()
    palette = app.palette() if app is not None else widget.palette()
    dark = palette.color(QtGui.QPalette.Window).lightness() < 128
    path = _ASSET_DIR / f"{stem}-{'dark' if dark else 'light'}.svg"
    return _svg_icon(path) if path.is_file() else QtGui.QIcon()


def _repolish(widget: QtWidgets.QWidget) -> None:
    """Re-apply the style sheet after a dynamic property changed."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _tool_button(prop: str, tooltip: str, parent: QtWidgets.QWidget) -> QtWidgets.QToolButton:
    """A small flat icon button; its icon comes from the theme QSS (``prop``)."""
    button = QtWidgets.QToolButton(parent)
    button.setProperty("stepTool", True)
    button.setProperty(prop, True)
    button.setProperty("iconStem", _ICON_FOR_ROLE[prop])
    button.setIcon(_theme_icon(button, _ICON_FOR_ROLE[prop]))
    button.setAutoRaise(True)
    button.setIconSize(QtCore.QSize(14, 14))
    button.setFixedSize(28, 28)
    button.setCursor(QtCore.Qt.PointingHandCursor)
    button.setToolTip(tooltip)
    return button


# ---------------------------------------------------------------------------
# One card
# ---------------------------------------------------------------------------


class PipelineStepCard(QtWidgets.QFrame):
    """A single step: order badge, enable checkbox, hint, move arrows, gear."""

    moveRequested = QtCore.Signal(str, int)
    settingsRequested = QtCore.Signal(str)

    def __init__(self, spec: StepCardSpec, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.key = spec.key
        self.locked = spec.key in LOCKED_STEPS
        self.setProperty("stepCard", True)
        self.setProperty("stepOn", True)
        self.setObjectName(f"stepCard_{spec.key}")
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(10, 6, 6, 6)
        row.setSpacing(10)

        # Run-order badge (1, 2, 3...).
        self.badge = QtWidgets.QLabel("", self)
        self.badge.setProperty("stepBadge", True)
        self.badge.setFixedSize(24, 24)
        self.badge.setAlignment(QtCore.Qt.AlignCenter)
        row.addWidget(self.badge, 0, QtCore.Qt.AlignVCenter)

        # Title (the tab's own checkbox) over a one-line description.
        text = QtWidgets.QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(0)
        spec.checkbox.setParent(self)
        text.addWidget(spec.checkbox)
        self.hint = QtWidgets.QLabel(spec.description, self)
        self.hint.setProperty("stepHint", True)
        # Indent the hint under the checkbox text, not under its indicator.
        indicator = spec.checkbox.style().pixelMetric(QtWidgets.QStyle.PM_IndicatorWidth, None, spec.checkbox)
        spacing = spec.checkbox.style().pixelMetric(QtWidgets.QStyle.PM_CheckBoxLabelSpacing, None, spec.checkbox)
        self.hint.setContentsMargins(max(indicator + spacing, 0), 0, 0, 0)
        text.addWidget(self.hint)
        row.addLayout(text, 1)

        # Move controls, or a lock for steps with a fixed place.
        self.btn_up: Optional[QtWidgets.QToolButton] = None
        self.btn_down: Optional[QtWidgets.QToolButton] = None
        self.lock: Optional[QtWidgets.QToolButton] = None
        if self.locked:
            self.lock = _tool_button("stepLock", "Fixed place: " + LOCK_REASONS.get(spec.key, ""), self)
            self.lock.setCursor(QtCore.Qt.ArrowCursor)
            self.lock.setFocusPolicy(QtCore.Qt.NoFocus)
            row.addWidget(self.lock, 0, QtCore.Qt.AlignVCenter)
            # Keep the gear aligned with the cards that have two arrows.
            row.addSpacing(28 + row.spacing())
        else:
            self.btn_up = _tool_button("stepMoveUp", "Run earlier", self)
            self.btn_down = _tool_button("stepMoveDown", "Run later", self)
            self.btn_up.setAccessibleName(f"Move {spec.checkbox.text()} up")
            self.btn_down.setAccessibleName(f"Move {spec.checkbox.text()} down")
            self.btn_up.clicked.connect(lambda: self.moveRequested.emit(self.key, -1))
            self.btn_down.clicked.connect(lambda: self.moveRequested.emit(self.key, +1))
            row.addWidget(self.btn_up, 0, QtCore.Qt.AlignVCenter)
            row.addWidget(self.btn_down, 0, QtCore.Qt.AlignVCenter)
            # Keyboard: Alt+Up / Alt+Down while anything in the card has focus.
            for keys, delta in (("Alt+Up", -1), ("Alt+Down", +1)):
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), self)
                shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
                shortcut.activated.connect(lambda d=delta: self.moveRequested.emit(self.key, d))

        has_settings = bool(spec.settings_tip)
        self.btn_gear = _tool_button("stepGear", spec.settings_tip or spec.no_settings_tip, self)
        self.btn_gear.setAccessibleName(f"{spec.checkbox.text()} settings")
        self.btn_gear.setEnabled(has_settings)
        self.btn_gear.clicked.connect(lambda: self.settingsRequested.emit(self.key))
        row.addWidget(self.btn_gear, 0, QtCore.Qt.AlignVCenter)
        if not has_settings:
            # Disabled buttons may not show tooltips on every platform, so the
            # card explains it too.
            self.setToolTip(spec.no_settings_tip)

        spec.checkbox.toggled.connect(self._sync_enabled_look)
        self._flash_timer = QtCore.QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.setInterval(650)
        self._flash_timer.timeout.connect(lambda: self._set_flash(False))
        self._sync_enabled_look(spec.checkbox.isChecked())

    # -- appearance ---------------------------------------------------------

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802 - Qt override
        """Re-tint the icons when the theme (palette) changes."""
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.ApplicationPaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self.refresh_icons()

    def refresh_icons(self) -> None:
        """Load every tool-button icon for the current theme."""
        for button in self.findChildren(QtWidgets.QToolButton):
            stem = button.property("iconStem")
            if stem:
                button.setIcon(_theme_icon(button, str(stem)))

    def set_position(self, number: int) -> None:
        """Show the card's place in the run order."""
        self.badge.setText(str(number))

    def set_move_state(self, up: Tuple[bool, str], down: Tuple[bool, str]) -> None:
        """Enable or disable the arrows, with the reason as tooltip."""
        for button, (allowed, reason), default in (
            (self.btn_up, up, "Run earlier (Alt+Up)"),
            (self.btn_down, down, "Run later (Alt+Down)"),
        ):
            if button is None:
                continue
            button.setEnabled(bool(allowed))
            button.setToolTip(default if allowed else reason)

    def flash(self) -> None:
        """Briefly outline the card so the eye follows a move."""
        self._set_flash(True)
        self._flash_timer.start()

    def _set_flash(self, on: bool) -> None:
        self.setProperty("stepFlash", bool(on))
        _repolish(self)

    def _sync_enabled_look(self, checked: bool) -> None:
        """Dim the card (and badge) of a step that will not run."""
        on = bool(checked)
        for widget in (self, self.badge):
            widget.setProperty("stepOn", on)
            _repolish(widget)


# ---------------------------------------------------------------------------
# The whole list
# ---------------------------------------------------------------------------


class PipelineStepBoard(QtWidgets.QWidget):
    """Vertical list of :class:`PipelineStepCard` kept in a valid run order."""

    orderChanged = QtCore.Signal(list)
    settingsRequested = QtCore.Signal(str)

    def __init__(
        self,
        specs: Sequence[StepCardSpec],
        order: Optional[Sequence[str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._cards: Dict[str, PipelineStepCard] = {}
        for spec in specs:
            card = PipelineStepCard(spec, self)
            card.moveRequested.connect(self.move)
            card.settingsRequested.connect(self.settingsRequested)
            self._cards[spec.key] = card
        self._order: List[str] = []
        self.set_order(order)

    # -- queries ------------------------------------------------------------

    def order(self) -> List[str]:
        """The current run order (all steps, enabled or not)."""
        return list(self._order)

    def card(self, key: str) -> PipelineStepCard:
        """The card of step ``key`` (KeyError when unknown)."""
        return self._cards[key]

    # -- changes ------------------------------------------------------------

    def set_order(self, order, *, emit: bool = False) -> None:
        """Show ``order`` (normalized, so any stored value is safe to pass)."""
        self._order = [key for key in normalize_step_order(order) if key in self._cards]
        self._relayout()
        if emit:
            self.orderChanged.emit(self.order())

    def move(self, key: str, delta: int) -> bool:
        """Move ``key`` by ``delta`` places if the rules allow it."""
        allowed, _reason = can_move_step(self._order, key, delta)
        if not allowed:
            return False
        self._order = [k for k in move_step(self._order, key, delta) if k in self._cards]
        self._relayout()
        self._cards[key].flash()
        self.orderChanged.emit(self.order())
        return True

    def _relayout(self) -> None:
        """Re-stack the cards in order and refresh badges and arrows."""
        while self._layout.count():
            self._layout.takeAt(0)
        for position, key in enumerate(self._order, start=1):
            card = self._cards[key]
            self._layout.addWidget(card)
            card.set_position(position)
            card.set_move_state(can_move_step(self._order, key, -1), can_move_step(self._order, key, +1))


# ---------------------------------------------------------------------------
# Per-step settings dialog with mirrored editors
# ---------------------------------------------------------------------------


@dataclass
class MirroredField:
    """One row of :class:`StepSettingsDialog`: a label, a source widget, help."""

    label: str
    source: QtWidgets.QWidget
    help: str = ""


@dataclass
class _Mirror:
    """A mirrored editor plus how to copy values between it and its source."""

    editor: QtWidgets.QWidget
    load: Callable[[], None]
    store: Callable[[], None]
    read_only: bool = False


def _mirror(source: QtWidgets.QWidget, parent: QtWidgets.QWidget) -> _Mirror:
    """Build an editor of the same kind as ``source`` with the same limits."""
    if isinstance(source, QtWidgets.QDoubleSpinBox):
        editor = QtWidgets.QDoubleSpinBox(parent)
        editor.setDecimals(source.decimals())
        editor.setRange(source.minimum(), source.maximum())
        editor.setSingleStep(source.singleStep())
        editor.setPrefix(source.prefix())
        editor.setSuffix(source.suffix())
        editor.setSpecialValueText(source.specialValueText())
        return _Mirror(editor, lambda: editor.setValue(source.value()), lambda: source.setValue(editor.value()))
    if isinstance(source, QtWidgets.QSpinBox):
        editor = QtWidgets.QSpinBox(parent)
        editor.setRange(source.minimum(), source.maximum())
        editor.setSingleStep(source.singleStep())
        editor.setPrefix(source.prefix())
        editor.setSuffix(source.suffix())
        editor.setSpecialValueText(source.specialValueText())
        return _Mirror(editor, lambda: editor.setValue(source.value()), lambda: source.setValue(editor.value()))
    if isinstance(source, QtWidgets.QComboBox):
        editor = QtWidgets.QComboBox(parent)
        for index in range(source.count()):
            editor.addItem(source.itemText(index), source.itemData(index))
        return _Mirror(
            editor,
            lambda: editor.setCurrentIndex(source.currentIndex()),
            lambda: source.setCurrentIndex(editor.currentIndex()),
        )
    if isinstance(source, QtWidgets.QCheckBox):
        editor = QtWidgets.QCheckBox(source.text(), parent)
        return _Mirror(editor, lambda: editor.setChecked(source.isChecked()), lambda: source.setChecked(editor.isChecked()))
    if isinstance(source, QtWidgets.QLineEdit):
        editor = QtWidgets.QLineEdit(parent)
        read_only = source.isReadOnly()
        editor.setReadOnly(read_only)
        editor.setPlaceholderText(source.placeholderText())

        def store() -> None:
            if not read_only:
                source.setText(editor.text())

        return _Mirror(editor, lambda: editor.setText(source.text()), store, read_only=read_only)
    raise TypeError(f"Cannot mirror a {type(source).__name__}")


class StepSettingsDialog(QtWidgets.QDialog):
    """Edit one step's settings without duplicating where they are stored.

    ``actions`` are extra buttons (label, callback) for settings that live in
    their own dialog (for example the guided CatGT setup). Pressing one first
    writes the current edits back, runs the callback, then reloads every field,
    so the two dialogs never disagree.
    """

    def __init__(
        self,
        title: str,
        intro: str,
        fields: Sequence[MirroredField],
        *,
        actions: Sequence[Tuple[str, Callable[[], None]]] = (),
        note: str = "",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(460)
        self._mirrors: List[_Mirror] = []

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)

        heading = QtWidgets.QLabel(title, self)
        heading.setObjectName("StepStatusTitle")
        layout.addWidget(heading)
        if intro:
            intro_label = QtWidgets.QLabel(intro, self)
            intro_label.setObjectName("SectionHint")
            intro_label.setWordWrap(True)
            layout.addWidget(intro_label)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        row = 0
        for spec in fields:
            mirror = _mirror(spec.source, self)
            mirror.load()
            mirror.editor.setToolTip(spec.help or spec.source.toolTip())
            self._mirrors.append(mirror)
            if isinstance(mirror.editor, QtWidgets.QCheckBox):
                grid.addWidget(mirror.editor, row, 0, 1, 2)
            else:
                label = QtWidgets.QLabel(spec.label, self)
                label.setBuddy(mirror.editor)
                grid.addWidget(label, row, 0)
                grid.addWidget(mirror.editor, row, 1)
            row += 1
            if spec.help:
                help_label = QtWidgets.QLabel(spec.help, self)
                help_label.setProperty("stepHint", True)
                help_label.setWordWrap(True)
                grid.addWidget(help_label, row, 1)
                row += 1
            grid.setRowMinimumHeight(row, 6)
            row += 1
        layout.addLayout(grid)

        if actions:
            action_row = QtWidgets.QHBoxLayout()
            action_row.setSpacing(8)
            for text, callback in actions:
                button = QtWidgets.QPushButton(text, self)
                button.setProperty("role", "secondary")
                button.clicked.connect(lambda _checked=False, cb=callback: self._run_action(cb))
                action_row.addWidget(button)
            action_row.addStretch(1)
            layout.addLayout(action_row)

        if note:
            note_label = QtWidgets.QLabel(note, self)
            note_label.setProperty("stepHint", True)
            note_label.setWordWrap(True)
            layout.addWidget(note_label)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, self)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setProperty("role", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def editors(self) -> List[QtWidgets.QWidget]:
        """The mirrored editors, in field order (used by tests)."""
        return [mirror.editor for mirror in self._mirrors]

    def _store_all(self) -> None:
        for mirror in self._mirrors:
            mirror.store()

    def _load_all(self) -> None:
        for mirror in self._mirrors:
            mirror.load()

    def _run_action(self, callback: Callable[[], None]) -> None:
        """Write edits back, open the other dialog, then reload every field."""
        self._store_all()
        callback()
        self._load_all()

    def accept(self) -> None:  # noqa: D401 - Qt override
        """Write every mirrored value back to its source widget."""
        self._store_all()
        super().accept()
