"""Pipeline step order: rules, repair, the CLI flag and the Preprocessing cards."""
from pathlib import Path
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets

from neuropyguin import pipeline_step_cards as cards
from neuropyguin.pipeline_order import (
    DEFAULT_STEP_ORDER,
    LOCKED_STEPS,
    MOVABLE_STEPS,
    can_move_step,
    can_place_step,
    format_step_order,
    move_step,
    normalize_step_order,
    place_step,
    runnable_order,
    step_order_problems,
    step_runs_before,
)


# ---------------------------------------------------------------------------
# Pure order logic
# ---------------------------------------------------------------------------


def test_default_order_is_the_historical_run_order() -> None:
    """Without a saved order a run must be step for step what it always was."""
    legacy = [
        "kilosort", "kilosort_postproc", "noise_templates", "mean_waveforms",
        "quality_metrics", "tprime", "pybombcell", "slay",
    ]
    assert list(DEFAULT_STEP_ORDER[2:]) == legacy
    assert normalize_step_order(None) == list(DEFAULT_STEP_ORDER)
    assert normalize_step_order("") == list(DEFAULT_STEP_ORDER)
    assert LOCKED_STEPS == ("catgt", "catgt_extract_only", "kilosort", "kilosort_postproc")


def test_normalize_repairs_stale_or_hand_edited_orders() -> None:
    # Unknown names and duplicates go; locked steps return to the top.
    order = normalize_step_order("slay, bogus, kilosort, slay, pybombcell")
    assert order[:4] == list(LOCKED_STEPS)
    assert sorted(order) == sorted(DEFAULT_STEP_ORDER)
    # Missing steps keep their default neighbourhood.
    assert order.index("slay") < order.index("pybombcell")
    # Broken rule (noise after SLAy) is repaired by moving noise up.
    repaired = normalize_step_order(["slay", "noise_templates"])
    assert repaired.index("noise_templates") < repaired.index("slay")
    # Separators: commas, spaces and ">" all work.
    assert normalize_step_order("tprime > slay pybombcell") == normalize_step_order(["tprime", "slay", "pybombcell"])


def test_strict_problems_for_the_command_line() -> None:
    assert step_order_problems("slay,pybombcell") == []
    assert step_order_problems(list(DEFAULT_STEP_ORDER)) == []
    assert any("Unknown" in p for p in step_order_problems("slay,typo"))
    assert any("more than once" in p for p in step_order_problems("slay,slay"))
    assert any("always run first" in p for p in step_order_problems("slay,kilosort"))
    assert any("always run first" in p for p in step_order_problems("kilosort_postproc,kilosort"))
    assert any("noise_templates must run before slay" in p for p in step_order_problems("slay,noise_templates"))


def test_moves_respect_locks_bounds_and_rules() -> None:
    order = list(DEFAULT_STEP_ORDER)
    assert can_move_step(order, "kilosort", +1)[0] is False
    assert can_move_step(order, "noise_templates", -1)[0] is False  # would enter the locked head
    assert can_move_step(order, "slay", +1)[0] is False  # already last
    # SLAy directly below Noise Templates: moving it up would break the rule.
    allowed, reason = can_move_step("noise_templates,slay,mean_waveforms", "slay", -1)
    assert allowed is False and "Noise Templates" in reason
    moved = move_step(order, "slay", -1)
    assert moved.index("slay") < moved.index("pybombcell")
    assert move_step(order, "kilosort", +1) == order  # illegal moves change nothing
    assert step_runs_before(moved, "slay", "pybombcell") is True


def test_drop_placement_respects_locks_and_rules() -> None:
    order = list(DEFAULT_STEP_ORDER)
    # Drop SLAy right after Noise Templates (index 5 in the full order).
    dropped = place_step(order, "slay", 5)
    assert dropped == list(LOCKED_STEPS) + [
        "noise_templates", "slay", "mean_waveforms", "quality_metrics", "tprime", "pybombcell"
    ]
    # Past the end means "last"; locked steps and the locked head refuse.
    assert place_step(order, "tprime", 99)[-1] == "tprime"
    assert can_place_step(order, "kilosort", 6)[0] is False
    allowed, reason = can_place_step(order, "pybombcell", 2)
    assert allowed is False and "fixed" in reason
    # Above Noise Templates would break the rule: refused with the reason.
    allowed, reason = can_place_step(order, "slay", 4)
    assert allowed is False and "Noise Templates" in reason
    assert place_step(order, "slay", 4) == order
    # Noise Templates may not sink below SLAy either.
    assert can_place_step(order, "noise_templates", 9)[0] is False
    assert can_place_step(order, "noise_templates", 8)[0] is True


def test_runnable_order_keeps_only_enabled_steps() -> None:
    order = move_step(DEFAULT_STEP_ORDER, "slay", -1)
    enabled = {"kilosort": True, "pybombcell": True, "slay": True, "tprime": False}
    assert runnable_order(order, enabled) == ["kilosort", "slay", "pybombcell"]
    assert format_step_order(order).split(",") == order


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _build(argv):
    """Parse ``preprocess run`` arguments into a config, ignoring saved GUI state."""
    from neuropyguin.cli.parser import build_parser
    from neuropyguin.cli.pipeline_config import build_pipeline_config

    parser = build_parser()
    args = parser.parse_args(["preprocess", "plan", "x.bin", "--no-saved-settings", *argv])
    return build_pipeline_config(args)


def test_cli_step_order_flag_sets_and_validates_the_order() -> None:
    from neuropyguin.cli._common import CommandError
    from neuropyguin.cli.pipeline_config import enabled_steps

    cfg = _build(["--steps", "kilosort,pybombcell,slay", "--step-order", "slay,pybombcell"])
    assert enabled_steps(cfg) == ["kilosort", "slay", "pybombcell"]
    assert _build([]).step_order == list(DEFAULT_STEP_ORDER)
    with pytest.raises(CommandError, match="noise_templates must run before slay"):
        _build(["--step-order", "slay,noise_templates"])
    with pytest.raises(CommandError, match="Unknown"):
        _build(["--step-order", "slay,bombcel"])


def test_saved_gui_order_and_bombcell_settings_reach_the_cli(tmp_path: Path) -> None:
    from neuropyguin.cli.pipeline_config import settings_pipeline_overrides

    store = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat)
    store.setValue("preproc/step_order", "kilosort,slay,pybombcell")
    store.setValue("curation/pybombcell_settings_json", json.dumps({"minAmplitude": 33}))
    out = settings_pipeline_overrides(store)
    assert out["step_order"].index("slay") < out["step_order"].index("pybombcell")
    assert out["pybombcell_settings"] == {"minAmplitude": 33}


# ---------------------------------------------------------------------------
# Preprocessing tab cards
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def make_tab(application, tmp_path, monkeypatch):
    """Build Preprocessing tabs that share one temporary settings file."""
    from neuropyguin.tabs import preprocessing_tab as preprocessing

    original_settings = QtCore.QSettings
    monkeypatch.setattr(
        QtCore, "QSettings", lambda *args: original_settings(str(tmp_path / "prefs.ini"), original_settings.IniFormat)
    )
    monkeypatch.setattr(preprocessing.PreprocessingTab, "_offer_missing_tools", lambda self: None)
    monkeypatch.setattr(preprocessing.PreprocessingTab, "_refresh_tool_status", lambda self: [])
    made = []

    def factory():
        tab = preprocessing.PreprocessingTab(QtCore.QThreadPool())
        made.append(tab)
        return tab

    yield factory
    for tab in made:
        tab.close()
        tab.deleteLater()
    application.processEvents()


def test_cards_host_the_step_checkboxes_and_replace_the_slay_button(make_tab) -> None:
    tab = make_tab()
    assert not hasattr(tab, "btn_slay_settings")
    assert tab.step_board.order() == list(DEFAULT_STEP_ORDER)
    assert tab.step_board.card("slay").spec.checkbox is tab.ck_slay
    assert tab.ck_slay.parent() is tab.step_board.card("slay")
    for key in LOCKED_STEPS:
        card = tab.step_board.card(key)
        assert card.lock is not None and card.btn_up is None
    for key in MOVABLE_STEPS:
        assert tab.step_board.card(key).btn_up is not None
    # Steps without exposed settings get a disabled gear, never an invented dialog.
    assert not tab.step_board.card("noise_templates").btn_gear.isEnabled()
    assert tab.step_board.card("slay").btn_gear.isEnabled()
    assert not tab.step_board.card("slay").btn_gear.icon().isNull()


def test_reordering_persists_and_drives_the_run_config(make_tab) -> None:
    tab = make_tab()
    tab.ck_slay.setChecked(True)
    for _ in range(12):  # as high as the rules allow
        tab.step_board.card("slay").btn_up.click()
    order = tab.step_board.order()
    assert order.index("slay") == order.index("noise_templates") + 1
    assert not tab.step_board.card("slay").btn_up.isEnabled()
    assert "Noise Templates" in tab.step_board.card("slay").btn_up.toolTip()

    cfg = tab._collect_cfg()
    assert cfg.step_order == order
    planned = [key for key, _label in tab._planned_step_definitions(cfg)]
    assert planned.index("slay") < planned.index("mean_waveforms") < planned.index("pybombcell")

    restored = make_tab()  # a fresh tab reads the saved order back
    assert restored.step_board.order() == order


def test_gear_dialog_writes_back_only_on_ok(make_tab, monkeypatch) -> None:
    tab = make_tab()
    tab.sp_cwaves_um.setValue(160.0)

    def accept_with(value):
        def fake_exec(dialog):
            dialog.editors()[0].setValue(value)
            dialog.accept()
            return QtWidgets.QDialog.Accepted
        return fake_exec

    def cancel_with(value):
        def fake_exec(dialog):
            dialog.editors()[0].setValue(value)
            dialog.reject()
            return QtWidgets.QDialog.Rejected
        return fake_exec

    monkeypatch.setattr(cards.StepSettingsDialog, "exec", cancel_with(222.0))
    tab.step_board.card("mean_waveforms").btn_gear.click()
    assert tab.sp_cwaves_um.value() == 160.0
    monkeypatch.setattr(cards.StepSettingsDialog, "exec", accept_with(222.0))
    tab.step_board.card("mean_waveforms").btn_gear.click()
    assert tab.sp_cwaves_um.value() == 222.0
    assert float(tab.settings.value("preproc/c_waves_snr_um")) == 222.0


def test_bombcell_gear_saves_the_settings_the_pipeline_uses(make_tab, monkeypatch) -> None:
    from neuropyguin.tabs import curation_tab

    tab = make_tab()

    def fake_exec(dialog):
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(curation_tab.PyBombcellSettingsDialog, "exec", fake_exec)
    monkeypatch.setattr(
        curation_tab.PyBombcellSettingsDialog,
        "values",
        lambda dialog: {**dialog._values, "minAmplitude": 33.0},
    )
    tab.step_board.card("pybombcell").btn_gear.click()
    assert tab._collect_cfg().pybombcell_settings["minAmplitude"] == 33.0


def test_curation_keeps_folder_thresholds_but_adopts_card_edits(application, tmp_path, monkeypatch) -> None:
    """Showing Curation must not replace a folder's thresholds with stored ones,
    yet must pick up an edit made from the Preprocessing py_bombcell gear."""
    from neuropyguin.tabs import curation_tab as curation

    original_settings = QtCore.QSettings
    monkeypatch.setattr(
        QtCore, "QSettings", lambda *args: original_settings(str(tmp_path / "c.ini"), original_settings.IniFormat)
    )
    monkeypatch.setattr(curation, "summarize_saved_pybombcell_results", lambda *args, **kwargs: {})
    tab = curation.CurationTab(QtCore.QThreadPool())
    try:
        # A folder's manifest thresholds, loaded in memory only (never stored).
        tab._pybombcell_settings = {**tab._pybombcell_settings, "minAmplitude": 99}
        tab.show(); application.processEvents(); tab.hide(); tab.show(); application.processEvents()
        assert tab._pybombcell_settings["minAmplitude"] == 99

        # The Preprocessing gear writes the shared key: Curation adopts it on show.
        tab.hide()
        tab.settings.setValue("curation/pybombcell_settings_json", json.dumps({"minAmplitude": 12}))
        tab.show(); application.processEvents()
        assert tab._pybombcell_settings["minAmplitude"] == 12
    finally:
        tab.close()
        tab.deleteLater()
        application.processEvents()


def test_config_json_is_strict_and_round_trips_nan_thresholds(tmp_path: Path) -> None:
    """py_bombcell's NaN thresholds must not leak bare NaN into --json output."""
    import argparse
    import math

    from neuropyguin.cli.pipeline_config import build_pipeline_config, config_as_dict
    from neuropyguin.pybombcell_integration import pybombcell_default_settings

    settings = pybombcell_default_settings()
    assert math.isnan(settings["ss_min"])  # the case that matters
    snapshot = tmp_path / "cfg.json"
    snapshot.write_text(json.dumps({"pybombcell_settings": {"ss_min": "__NaN__", "minAmplitude": 33}}))
    args = argparse.Namespace(no_saved_settings=True, config=str(snapshot), steps=None, with_steps=None,
                              without_steps=None, save_catgt_ap_bin=None, ks4_param=None)
    cfg = build_pipeline_config(args)
    assert math.isnan(cfg.pybombcell_settings["ss_min"]) and cfg.pybombcell_settings["minAmplitude"] == 33
    text = json.dumps(config_as_dict(cfg), allow_nan=False)  # strict JSON: would raise on NaN
    assert json.loads(text)["pybombcell_settings"]["ss_min"] == "__NaN__"


# ---------------------------------------------------------------------------
# Drag and drop on the board (real mouse events)
# ---------------------------------------------------------------------------


def _mouse(widget, kind, local, buttons):
    """Send a mouse event with an explicit button state (QTest.mouseMove does not)."""
    from PySide6 import QtGui

    local = QtCore.QPointF(local)
    global_pos = QtCore.QPointF(widget.mapToGlobal(local.toPoint()))
    button = QtCore.Qt.LeftButton if kind != QtCore.QEvent.MouseMove else QtCore.Qt.NoButton
    event = QtGui.QMouseEvent(kind, local, global_pos, button, buttons, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(widget, event)


def _board(application):
    """A shown board with one card per step (plain checkboxes)."""
    specs = [
        cards.StepCardSpec(key, QtWidgets.QCheckBox(key), f"{key} step", settings_tip="")
        for key in DEFAULT_STEP_ORDER
    ]
    board = cards.PipelineStepBoard(specs)
    board.resize(520, 700)
    board.show()
    board._layout.activate()
    application.processEvents()
    return board


def _drag_card(board, key, to_key, *, release=True, below=False):
    """Press on ``key``'s grip, drag over ``to_key``'s card, optionally release."""
    card = board.card(key)
    grip = card.grip.geometry().center()
    _mouse(card, QtCore.QEvent.MouseButtonPress, grip, QtCore.Qt.LeftButton)
    target = board.card(to_key).geometry()
    y = target.bottom() - 2 if below else target.top() + 2
    for step in range(1, 9):  # several moves, like a real hand
        start = card.mapTo(board, grip)
        point = QtCore.QPoint(start.x(), start.y() + (y - start.y()) * step // 8)
        _mouse(card, QtCore.QEvent.MouseMove, card.mapFrom(board, point), QtCore.Qt.LeftButton)
    if release:
        _mouse(card, QtCore.QEvent.MouseButtonRelease, card.mapFrom(board, QtCore.QPoint(grip.x(), y)), QtCore.Qt.NoButton)


def test_dragging_a_card_reorders_and_reports_once(application) -> None:
    board = _board(application)
    seen = []
    board.orderChanged.connect(seen.append)
    assert board.card("slay").grip is not None and board.card("kilosort").grip is None

    _drag_card(board, "slay", "mean_waveforms")
    order = board.order()
    assert order.index("noise_templates") < order.index("slay") < order.index("mean_waveforms")
    assert not board.is_dragging()
    assert seen == [order]  # one signal per drop, not one per preview step
    assert board.card("slay").graphicsEffect() is None
    board.close()


def test_blocked_drop_explains_and_esc_cancels(application) -> None:
    board = _board(application)
    seen = []
    board.orderChanged.connect(seen.append)

    # Dragging SLAy onto the locked head: the slot stops under Noise Templates.
    _drag_card(board, "slay", "kilosort", release=False)
    assert board.is_dragging()
    assert board._drag.blocked and board._drag.reason
    preview = board.order()
    assert preview.index("slay") == preview.index("noise_templates") + 1

    # Esc puts everything back and emits nothing.
    from PySide6.QtTest import QTest

    QTest.keyClick(board, QtCore.Qt.Key_Escape)
    assert not board.is_dragging()
    assert board.order() == list(DEFAULT_STEP_ORDER)
    assert seen == []
    # The release that follows the cancelled drag is harmless.
    _mouse(board.card("slay"), QtCore.QEvent.MouseButtonRelease, QtCore.QPoint(5, 5), QtCore.Qt.NoButton)
    assert board.order() == list(DEFAULT_STEP_ORDER) and seen == []
    board.close()


def test_locked_cards_do_not_drag(application) -> None:
    board = _board(application)
    _drag_card(board, "slay", "slay")  # no-op drag: order unchanged
    card = board.card("kilosort")
    _mouse(card, QtCore.QEvent.MouseButtonPress, QtCore.QPoint(20, 10), QtCore.Qt.LeftButton)
    _mouse(card, QtCore.QEvent.MouseMove, QtCore.QPoint(20, 200), QtCore.Qt.LeftButton)
    assert not board.is_dragging()
    _mouse(card, QtCore.QEvent.MouseButtonRelease, QtCore.QPoint(20, 200), QtCore.Qt.NoButton)
    assert board.order() == list(DEFAULT_STEP_ORDER)
    board.close()
