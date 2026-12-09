"""The animated logo (signal model and widget) and the shaded theme."""
from pathlib import Path
import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

from neuropyguin import animated_logo as logo
from neuropyguin.styles import build_app_qss

ICON = Path(__file__).resolve().parents[1] / "neuropyguin" / "assets" / "neuropyguin-icon.svg"


# ---------------------------------------------------------------------------
# Signal model (no Qt needed)
# ---------------------------------------------------------------------------


def test_geometry_constants_match_the_svg_master() -> None:
    text = ICON.read_text(encoding="utf-8")
    # The halo and the coloured line share the same path data.
    assert text.count(f'd="{logo.STATIC_TRACE_PATH}"') == 2
    numbers = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", logo.STATIC_TRACE_PATH)]
    # M28 316 H165 L199 259 L247 389 L287 281 L319 339 L343 316 H484
    assert (numbers[0], numbers[1], numbers[2], numbers[-1]) == (
        logo.X_START, logo.BASELINE_Y, logo.LOGO_SPIKE_START, logo.X_END,
    )
    corners = list(zip(numbers[3:-1:2], numbers[4:-1:2]))
    expected = [(logo.LOGO_SPIKE_START + dx, logo.BASELINE_Y + dy) for dx, dy in logo.SPIKE_KNOTS[1:]]
    assert corners == expected


def test_frame_zero_is_the_static_logo() -> None:
    points = logo.SpikeTrace().polyline(0.0)
    assert points[0] == (logo.X_START, logo.BASELINE_Y)
    assert points[-1] == (logo.X_END, logo.BASELINE_Y)
    by_x = dict(points)
    for dx, dy in logo.SPIKE_KNOTS:
        assert by_x[logo.LOGO_SPIKE_START + dx] == pytest.approx(logo.BASELINE_Y + dy)
    # Everything outside the logo's spike is flat: no noise, no second spike.
    spike_end = logo.LOGO_SPIKE_START + logo.SPIKE_KNOTS[-1][0]
    outside = [y for x, y in points if x < logo.LOGO_SPIKE_START or x > spike_end]
    assert outside and all(y == pytest.approx(logo.BASELINE_Y) for y in outside)


def test_trace_is_repeatable_moves_and_stays_inside_the_logo() -> None:
    trace = logo.SpikeTrace()
    first = trace.polyline(0.0)
    later = trace.polyline(7.5)
    assert later != first
    assert trace.polyline(7.5) == later                      # same time, same picture
    assert logo.SpikeTrace().polyline(7.5) == later          # also from a fresh tape
    tallest = max(abs(dy) for _dx, dy in logo.SPIKE_KNOTS) + logo.NOISE_AMPLITUDE
    for t in (0.3, 2.0, 7.5, 31.0, 123.4):
        points = trace.polyline(t)
        xs = [x for x, _y in points]
        assert xs == sorted(xs) and xs[0] == logo.X_START and xs[-1] == logo.X_END
        # The line ends always sit on the baseline (spikes shrink near the ends).
        assert points[0][1] == pytest.approx(logo.BASELINE_Y)
        assert points[-1][1] == pytest.approx(logo.BASELINE_Y)
        assert all(abs(y - logo.BASELINE_Y) <= tallest + 1e-6 for _x, y in points)


def test_long_runs_stay_small_and_rewind_cleanly() -> None:
    trace = logo.SpikeTrace()
    start = trace.polyline(0.0)
    for minute in range(1, 61):                              # an hour of recording
        trace.polyline(minute * 60.0)
    assert len(trace._events) < 12                           # old spikes are forgotten
    # Spikes never overlap: each starts after the previous one ended plus the gap.
    events = trace._events
    for (start_a, _size, width_a), (start_b, _s, _w) in zip(events, events[1:]):
        assert start_b >= start_a + trace._width(width_a) + logo.MIN_GAP - 1e-9
    assert trace.polyline(0.0) == start                      # switching off shows the logo again
    period = 2.0 * (logo.X_END - logo.X_START)
    assert 0.0 <= trace.gradient_shift(1234.5) < period
    assert trace.gradient_shift(0.0) == 0.0


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _frame(widget: QtWidgets.QWidget) -> QtGui.QImage:
    """Render the widget on a transparent image."""
    image = QtGui.QImage(widget.size(), QtGui.QImage.Format_ARGB32)
    image.fill(QtCore.Qt.transparent)
    widget.render(image, QtCore.QPoint(), QtGui.QRegion(), QtWidgets.QWidget.DrawChildren)
    return image


def _different_pixels(a: QtGui.QImage, b: QtGui.QImage, tolerance: int = 48) -> float:
    """Share of pixels whose colour differs clearly between two images."""
    assert a.size() == b.size()
    count = 0
    for y in range(a.height()):
        for x in range(a.width()):
            pa, pb = a.pixelColor(x, y), b.pixelColor(x, y)
            if (
                abs(pa.red() - pb.red()) + abs(pa.green() - pb.green())
                + abs(pa.blue() - pb.blue()) + abs(pa.alpha() - pb.alpha())
            ) > tolerance:
                count += 1
    return count / float(a.width() * a.height())


def test_still_frame_matches_the_static_icon_and_later_frames_differ(application) -> None:
    widget = logo.AnimatedLogo(128, animated=False)
    still = _frame(widget)

    master = QtGui.QImage(128, 128, QtGui.QImage.Format_ARGB32)
    master.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(master)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    QtSvg.QSvgRenderer(str(ICON)).render(painter)
    painter.end()
    assert _different_pixels(still, master) < 0.01           # the familiar mark

    widget.set_phase(7.5)
    moved = _frame(widget)
    assert _different_pixels(still, moved) > 0.02            # the trace has scrolled
    widget.set_phase(0.0)
    assert _different_pixels(still, _frame(widget)) == 0.0
    widget.deleteLater()


def test_timer_runs_only_while_shown_and_animated(application) -> None:
    widget = logo.AnimatedLogo(40)
    assert not widget.is_running()                           # not on screen yet
    widget.show()
    application.processEvents()
    assert widget.is_running()
    widget._tick()
    assert widget.phase() >= 0.0

    widget.set_animated(False)                               # View > Animate logo off
    assert not widget.is_running() and widget.phase() == 0.0
    widget.set_animated(True)
    assert widget.is_running()

    widget.hide()
    application.processEvents()
    assert not widget.is_running()                           # no work while hidden
    widget.deleteLater()


def test_header_shows_the_mark_and_the_view_toggle_is_remembered(application, tmp_path) -> None:
    from neuropyguin import app as npg

    class Shell(QtWidgets.QMainWindow):
        """Just enough of the main window to build its header."""

        _logo_animation_enabled = npg.NeuroPyGuiNMainWindow._logo_animation_enabled
        _set_logo_animation = npg.NeuroPyGuiNMainWindow._set_logo_animation
        _build_workspace_toolbar = npg.NeuroPyGuiNMainWindow._build_workspace_toolbar

        def _open_command_palette(self) -> None:
            pass

    shell = Shell()
    shell.settings = QtCore.QSettings(str(tmp_path / "prefs.ini"), QtCore.QSettings.IniFormat)
    shell._build_workspace_toolbar()
    assert isinstance(shell.brand_logo, logo.AnimatedLogo)
    assert shell.brand_logo.is_animated()                    # on by default

    shell._set_logo_animation(False)
    assert not shell.brand_logo.is_animated()
    assert shell._logo_animation_enabled() is False          # saved for the next launch
    shell.close()
    shell.deleteLater()


# ---------------------------------------------------------------------------
# Shaded theme
# ---------------------------------------------------------------------------


def _rule(qss: str, selector: str) -> str:
    """The body of the first rule whose selector is exactly ``selector``."""
    match = re.search(r"(?m)^" + re.escape(selector) + r" \{\n(.*?)\n\}", qss, re.S)
    assert match, selector
    return match.group(1)


@pytest.mark.parametrize("theme", ["Light", "Dark"])
def test_buttons_and_cards_are_shaded_in_every_state(application, theme) -> None:
    qss = build_app_qss(theme)
    assert "%(" not in qss                                   # every token was filled in
    shaded = [
        "QPushButton", "QPushButton:hover", "QPushButton:pressed", "QPushButton:checked",
        'QPushButton[role="primary"]', 'QPushButton[role="primary"]:hover',
        'QPushButton[role="primary"]:pressed', 'QPushButton[role="secondary"]',
        'QFrame[stepCard="true"]', 'QFrame[stepCard="true"][stepOn="false"]',
        'QWidget[stepStatusItem="true"]', "QGroupBox", "QTabBar::tab",
    ]
    for selector in shaded:
        assert "qlineargradient" in _rule(qss, selector), selector
    # Raised things carry a light top edge and a shaded bottom edge.
    for selector in ("QPushButton", 'QPushButton[role="primary"]', 'QFrame[stepCard="true"]'):
        body = _rule(qss, selector)
        assert "border-top-color" in body and "border-bottom-color" in body
    # Disabled and ghost buttons stay flat on purpose.
    assert "qlineargradient" not in _rule(qss, "QPushButton:disabled")
    assert "qlineargradient" not in _rule(qss, 'QPushButton[role="ghost"]')

    # The sheet must also be accepted by Qt (a parse error logs a warning and
    # leaves widgets unstyled): a styled button reports the sheet's padding.
    button = QtWidgets.QPushButton("Run")
    button.setStyleSheet(qss)
    button.ensurePolished()
    assert button.sizeHint().height() >= 38
    button.deleteLater()


# ---------------------------------------------------------------------------
# Animated README logo (generated file)
# ---------------------------------------------------------------------------


def test_animated_readme_logo_is_current_and_self_contained() -> None:
    import importlib.util
    import xml.etree.ElementTree as ET

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_animated_logo_svg", root / "tools" / "make_animated_logo_svg.py")
    maker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maker)

    # The committed file is what the generator produces from today's master.
    assert maker.TARGET.read_text(encoding="utf-8") == maker.build()

    tree = ET.parse(maker.TARGET).getroot()
    tags = {node.tag.rsplit("}", 1)[-1] for node in tree.iter()}
    assert not tags & {"image", "text", "script"}            # vector only, nothing external
    text = maker.TARGET.read_text(encoding="utf-8")
    assert logo.STATIC_TRACE_PATH not in text                # the still trace is gone
    assert "prefers-reduced-motion" in text                  # stands still on request
    # One loop slides the tape by exactly the colour pattern's period.
    assert maker.LOOP_LENGTH == 2.0 * (logo.X_END - logo.X_START)
    assert f"translateX(-{maker.LOOP_LENGTH:g}px)" in text
    # The README shows the animated file; the app keeps the static masters.
    assert "neuropyguin-logo-animated.svg" in (root / "README.md").read_text(encoding="utf-8")
