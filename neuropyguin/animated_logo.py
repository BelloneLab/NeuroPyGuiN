"""The NeuroPyGuiN mark with a live spike trace.

The static logo shows a penguin crossed by one action potential. This module
draws the same picture, but the trace behaves like a strip-chart recording:
the signal scrolls from right to left, new spikes of different sizes arrive at
irregular times, a little baseline noise rides on the line, and the purple to
teal colour gradient travels with the signal.

Two parts, kept separate on purpose:

* :class:`SpikeTrace` is plain Python (no Qt). It answers one question: at
  time ``t``, which points does the trace go through? It is deterministic, so
  the same ``t`` always gives the same picture and tests can check frames.
* :class:`AnimatedLogo` is the widget. It paints the penguin (rendered once
  from the SVG master, without its static trace) and strokes the live trace on
  top. A timer only advances the time; everything else follows from it.

At time zero the picture is exactly the static logo, so switching the
animation off (View > Animate logo) shows the familiar mark.

All numbers that shape the animation are in the "Parameters" block below.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Parameters (edit here)
# ---------------------------------------------------------------------------

#: Milliseconds between frames (40 ms is 25 frames per second). One frame of
#: the header logo costs about one millisecond, so this keeps the animation
#: near two percent of one processor core.
FRAME_INTERVAL_MS = 40

#: How fast the trace scrolls, in logo units per second. The logo is 512 units
#: wide and the trace is 456 units long, so 115 means a spike needs about four
#: seconds to cross the penguin.
SCROLL_SPEED = 115.0

#: Colour travel relative to the trace: 1.0 moves the gradient with the signal
#: (like coloured tape), 0.0 keeps the logo's fixed colours, 2.0 is twice as fast.
GRADIENT_SPEED = 1.0

#: The "units" being recorded: (spike size relative to the logo's spike,
#: how often that unit fires relative to the others). A near, a middle and a
#: far neuron give big, medium and small spikes.
SPIKE_UNITS: Tuple[Tuple[float, float], ...] = ((1.0, 0.40), (0.66, 0.35), (0.42, 0.25))

#: Flat baseline always left between two spikes (logo units): the refractory gap.
MIN_GAP = 44.0

#: Mean of the extra, random part of the gap (exponential, like a Poisson train).
MEAN_GAP = 105.0

#: Peak size of the baseline noise in logo units (0 disables it). The logo's
#: spike is 130 units tall, so 3.0 is a quiet recording.
NOISE_AMPLITUDE = 3.0

#: Seed of the spike train. Any integer gives another, equally valid recording.
SEED = 11

# ---------------------------------------------------------------------------
# Geometry of the SVG master (do not edit: a test checks it against the file)
# ---------------------------------------------------------------------------

#: Side of the icon's square view box.
VIEW_BOX = 512.0

#: The trace runs along this height, from X_START to X_END.
BASELINE_Y = 316.0
X_START = 28.0
X_END = 484.0

#: The logo's spike as (distance from its start, height) pairs. Negative is up.
#: From the path "M28 316 H165 L199 259 L247 389 L287 281 L319 339 L343 316 H484".
SPIKE_KNOTS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (34.0, -57.0),
    (82.0, 73.0),
    (122.0, -35.0),
    (154.0, 23.0),
    (178.0, 0.0),
)

#: Where the logo's own spike starts. It is the first spike on the tape.
LOGO_SPIKE_START = 165.0

#: The path data of the static trace, used to find and remove it in the SVG.
STATIC_TRACE_PATH = "M28 316 H165 L199 259 L247 389 L287 281 L319 339 L343 316 H484"

#: Stroke widths and colours of the trace (white halo under a gradient line).
HALO_WIDTH = 30.0
LINE_WIDTH = 17.0
HALO_COLOR = "#f7fcff"
GRADIENT_STOPS: Tuple[Tuple[float, str], ...] = ((0.0, "#6556a6"), (0.55, "#527da9"), (1.0, "#39b4c5"))

#: Spikes shrink to nothing near both ends of the trace so the round line ends
#: always sit on the baseline, as in the logo. Flat margin, then a smooth ramp.
_END_MARGIN = 10.0
_END_RAMP = 70.0

#: Distance between ordinary sample points of the drawn line (logo units).
_SAMPLE_STEP = 4.0

_ICON_PATH = Path(__file__).resolve().parent / "assets" / "neuropyguin-icon.svg"


# ---------------------------------------------------------------------------
# The signal (plain Python)
# ---------------------------------------------------------------------------


def _smoothstep(value: float) -> float:
    """0 below 0, 1 above 1, and a smooth S-curve in between."""
    value = 0.0 if value < 0.0 else 1.0 if value > 1.0 else value
    return value * value * (3.0 - 2.0 * value)


def _end_taper(x: float) -> float:
    """How much of a spike's height is shown at screen position ``x`` (0..1)."""
    rise = _smoothstep((x - X_START - _END_MARGIN) / _END_RAMP)
    fall = _smoothstep((X_END - _END_MARGIN - x) / _END_RAMP)
    return rise * fall


class SpikeTrace:
    """An endless, repeatable recording on a tape that scrolls past the logo.

    Think of a paper tape moving left under a window. ``u`` is a position on
    the tape; at time ``t`` the window shows tape positions ``x + speed * t``
    for screen positions ``x`` between ``X_START`` and ``X_END``.

    The tape starts with the logo's own spike in the logo's own place, so the
    frame at ``t = 0`` is the static logo. After it, spikes follow one another
    with a fixed refractory gap plus a random (exponential) wait, each drawn
    from one of the :data:`SPIKE_UNITS`.
    """

    def __init__(self, seed: int = SEED, speed: float = SCROLL_SPEED) -> None:
        self.seed = int(seed)
        self.speed = float(speed)
        # Three slow sine waves with fixed random phases make smooth,
        # repeatable baseline noise. Their wavelengths are several line
        # widths long, so the thick line wanders gently instead of looking
        # frayed.
        phase_rng = random.Random(self.seed * 7919 + 1)
        self._noise_waves = [
            (wavelength, phase_rng.uniform(0.0, 2.0 * math.pi), weight)
            for wavelength, weight in ((53.0, 0.45), (89.0, 0.33), (149.0, 0.22))
        ]
        self._reset()

    # -- the spike train ----------------------------------------------------

    def _reset(self) -> None:
        """Start the tape again: only the logo's spike, generator rewound."""
        self._rng = random.Random(self.seed)
        # Each event: (tape position of its start, height scale, width scale).
        self._events: List[Tuple[float, float, float]] = [(LOGO_SPIKE_START, 1.0, 1.0)]
        # Tape positions left of this have been forgotten (see _forget).
        self._forgotten_until = 0.0
        # The second spike starts off screen, so frame zero shows one spike.
        self._next_free = X_END + MIN_GAP

    @staticmethod
    def _width(scale: float) -> float:
        """Tape length of a spike with width scale ``scale``."""
        return SPIKE_KNOTS[-1][0] * scale

    def _extend(self, u_max: float) -> None:
        """Generate spikes until the tape is filled up to ``u_max``."""
        sizes = [size for size, _weight in SPIKE_UNITS]
        weights = [weight for _size, weight in SPIKE_UNITS]
        while self._next_free <= u_max:
            start = self._next_free + self._rng.expovariate(1.0 / MEAN_GAP)
            size = self._rng.choices(sizes, weights=weights, k=1)[0]
            # Small spikes are also a little narrower, so they stay spike-like.
            width_scale = 0.6 + 0.4 * size
            self._events.append((start, size, width_scale))
            self._next_free = start + self._width(width_scale) + MIN_GAP

    def _forget(self, u_min: float) -> None:
        """Drop spikes that scrolled out, so memory stays flat over long runs."""
        keep_from = 0
        for index, (start, _size, width_scale) in enumerate(self._events):
            if start + self._width(width_scale) >= u_min:
                break
            keep_from = index + 1
        if keep_from:
            del self._events[:keep_from]
            self._forgotten_until = max(self._forgotten_until, u_min)

    def _visible_events(self, u_min: float, u_max: float) -> List[Tuple[float, float, float]]:
        """Spikes that touch the tape span ``u_min..u_max``."""
        if u_min < self._forgotten_until:
            # Time went backwards past what was forgotten: replay from the start.
            self._reset()
        self._extend(u_max)
        self._forget(u_min - 1.0)
        return [
            event for event in self._events
            if event[0] <= u_max and event[0] + self._width(event[2]) >= u_min
        ]

    # -- the trace ----------------------------------------------------------

    @staticmethod
    def _spike_height(offset: float, size: float, width_scale: float) -> float:
        """Height of one spike ``offset`` tape units after its start."""
        for (x0, y0), (x1, y1) in zip(SPIKE_KNOTS, SPIKE_KNOTS[1:]):
            left, right = x0 * width_scale, x1 * width_scale
            if left <= offset <= right:
                share = (offset - left) / (right - left)
                return size * (y0 + (y1 - y0) * share)
        return 0.0

    def _noise(self, u: float) -> float:
        """Baseline noise at tape position ``u`` (zero on the logo's own stretch)."""
        if NOISE_AMPLITUDE <= 0.0:
            return 0.0
        # No noise on the first screenful, so frame zero is the clean logo;
        # it fades in over the next 160 units of tape.
        gain = _smoothstep((u - X_END) / 160.0)
        if gain <= 0.0:
            return 0.0
        total = sum(
            weight * math.sin(2.0 * math.pi * u / wavelength + phase)
            for wavelength, phase, weight in self._noise_waves
        )
        return NOISE_AMPLITUDE * gain * total

    def polyline(self, t: float) -> List[Tuple[float, float]]:
        """The points of the trace at time ``t`` seconds, left to right.

        Coordinates are in the logo's 512-unit space. The first and last point
        are always the logo's line ends on the baseline.
        """
        shift = self.speed * max(0.0, float(t))
        u_min, u_max = X_START + shift, X_END + shift
        events = self._visible_events(u_min, u_max)

        # Sample positions: an even grid, plus every spike corner so peaks
        # stay as sharp as in the logo.
        steps = int(round((X_END - X_START) / _SAMPLE_STEP))
        xs = {X_START + (X_END - X_START) * index / steps for index in range(steps + 1)}
        for start, _size, width_scale in events:
            for knot_x, _knot_y in SPIKE_KNOTS:
                x = start + knot_x * width_scale - shift
                if X_START < x < X_END:
                    xs.add(x)

        points: List[Tuple[float, float]] = []
        for x in sorted(xs):
            u = x + shift
            height = self._noise(u)
            for start, size, width_scale in events:
                if start <= u <= start + self._width(width_scale):
                    height += self._spike_height(u - start, size, width_scale)
                    break  # spikes never overlap
            points.append((x, BASELINE_Y + _end_taper(x) * height))
        return points

    def gradient_shift(self, t: float) -> float:
        """How far the colour gradient has travelled at time ``t`` (logo units).

        The gradient is mirrored end to end, so it repeats every two trace
        lengths; the shift is wrapped to that period.
        """
        period = 2.0 * (X_END - X_START)
        return (GRADIENT_SPEED * self.speed * max(0.0, float(t))) % period


# ---------------------------------------------------------------------------
# The widget (Qt)
# ---------------------------------------------------------------------------

from PySide6 import QtCore, QtGui, QtSvg, QtWidgets  # noqa: E402 - the signal above is Qt-free


def _penguin_svg() -> Tuple[bytes, bool]:
    """The icon SVG without its static trace, and whether the trace was found.

    When the master is ever redrawn and the trace cannot be found, the whole
    icon is returned and the widget shows it as a still picture.
    """
    try:
        text = _ICON_PATH.read_text(encoding="utf-8")
    except OSError:
        return b"", False
    pattern = re.compile(r"<path\s+d=\"" + re.escape(STATIC_TRACE_PATH) + r"\"[^>]*/>")
    stripped, count = pattern.subn("", text)
    if count != 2:  # the halo and the coloured line
        return text.encode("utf-8"), False
    return stripped.encode("utf-8"), True


_PENGUIN_CACHE: Dict[int, QtGui.QPixmap] = {}
_PENGUIN_SVG: Optional[Tuple[bytes, bool]] = None


def _penguin_pixmap(pixels: int) -> Tuple[QtGui.QPixmap, bool]:
    """The penguin rendered ``pixels`` wide (physical pixels), cached."""
    global _PENGUIN_SVG
    if _PENGUIN_SVG is None:
        _PENGUIN_SVG = _penguin_svg()
    data, live = _PENGUIN_SVG
    if pixels not in _PENGUIN_CACHE:
        pixmap = QtGui.QPixmap(pixels, pixels)
        pixmap.fill(QtCore.Qt.transparent)
        renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(data))
        if renderer.isValid():
            painter = QtGui.QPainter(pixmap)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            renderer.render(painter)
            painter.end()
        _PENGUIN_CACHE[pixels] = pixmap
    return _PENGUIN_CACHE[pixels], live


class AnimatedLogo(QtWidgets.QWidget):
    """The penguin mark with a scrolling spike trace.

    ``size`` is the side of the square widget in logical pixels. The timer
    runs only while the widget is shown and animation is switched on; with it
    off the widget shows the static logo.
    """

    def __init__(self, size: int = 40, parent: Optional[QtWidgets.QWidget] = None, animated: bool = True) -> None:
        super().__init__(parent)
        self.setFixedSize(int(size), int(size))
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAccessibleName("NeuroPyGuiN logo")
        self._trace = SpikeTrace()
        self._phase = 0.0          # seconds of recording shown so far
        self._animated = bool(animated)
        self._clock = QtCore.QElapsedTimer()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(FRAME_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)

    # -- control ------------------------------------------------------------

    def phase(self) -> float:
        """Seconds of recording that have scrolled past."""
        return self._phase

    def set_phase(self, seconds: float) -> None:
        """Jump to a point in the recording (0 is the static logo)."""
        self._phase = max(0.0, float(seconds))
        self.update()

    def is_animated(self) -> bool:
        """Whether the trace is allowed to move."""
        return self._animated

    def set_animated(self, on: bool) -> None:
        """Switch the motion on or off. Off shows the static logo."""
        self._animated = bool(on)
        if not self._animated:
            self.set_phase(0.0)
        self._sync_timer()

    def is_running(self) -> bool:
        """Whether frames are being produced right now."""
        return self._timer.isActive()

    def _sync_timer(self) -> None:
        """Run the timer exactly when the widget is on screen and animated."""
        should_run = self._animated and self.isVisible()
        if should_run and not self._timer.isActive():
            self._clock.start()
            self._timer.start()
        elif not should_run and self._timer.isActive():
            self._timer.stop()

    def _tick(self) -> None:
        """Advance the recording by the real time since the last frame."""
        elapsed = self._clock.restart() / 1000.0
        window = self.window()
        if window is not None and window.isMinimized():
            return  # nothing to see: hold the picture, do no work
        # After a stall (a busy moment in the app) carry on smoothly instead
        # of jumping ahead.
        self._phase += min(elapsed, 0.1)
        self.update()

    # -- Qt events ----------------------------------------------------------

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:  # noqa: N802 - Qt override
        super().hideEvent(event)
        self._sync_timer()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt override
        side = min(self.width(), self.height())
        ratio = self.devicePixelRatioF()
        pixmap, live = _penguin_pixmap(max(1, int(round(side * ratio))))

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.drawPixmap(QtCore.QRectF(0, 0, side, side), pixmap, QtCore.QRectF(pixmap.rect()))
        if not live:
            painter.end()
            return  # the pixmap already holds the whole static icon

        # Draw the trace in the logo's own 512-unit coordinates.
        painter.scale(side / VIEW_BOX, side / VIEW_BOX)
        points = self._trace.polyline(self._phase)
        path = QtGui.QPainterPath(QtCore.QPointF(*points[0]))
        for x, y in points[1:]:
            path.lineTo(x, y)

        # White halo first, so the line reads on light and dark backgrounds.
        halo = QtGui.QPen(QtGui.QColor(HALO_COLOR), HALO_WIDTH)
        halo.setCapStyle(QtCore.Qt.RoundCap)
        halo.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.strokePath(path, halo)

        # The logo's gradient, mirrored so it repeats without a seam, and
        # slid left by how far the colours have travelled.
        shift = self._trace.gradient_shift(self._phase)
        gradient = QtGui.QLinearGradient(X_START - shift, 0.0, X_END - shift, 0.0)
        gradient.setSpread(QtGui.QGradient.ReflectSpread)
        for position, color in GRADIENT_STOPS:
            gradient.setColorAt(position, QtGui.QColor(color))
        line = QtGui.QPen(QtGui.QBrush(gradient), LINE_WIDTH)
        line.setCapStyle(QtCore.Qt.RoundCap)
        line.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.strokePath(path, line)
        painter.end()
