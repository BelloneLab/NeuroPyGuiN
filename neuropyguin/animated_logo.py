"""The NeuroPyGuiN mark with a live spike trace.

The static logo shows a penguin crossed by one action potential. This module
draws the same picture, but the trace behaves like a strip-chart recording:
the signal scrolls from right to left, new spikes of different sizes arrive at
irregular times on a flat baseline, and the purple to teal colour gradient
travels with the signal. The new spikes have the shape of a recorded
(extracellular) action potential: a fast deep trough, then a smaller, slower
rebound.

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

#: True: the penguin wears a headset and the spikes travel outwards from its
#: two ear cups. False: the original look, one trace across the belly.
HEADSET = True

#: Headset traces: how fast spikes travel outwards (logo units per second),
#: how far the traces reach from the ear cups inside the square mark, and how
#: large the spikes are drawn relative to SPIKE_WAVEFORM.
OUTWARD_SPEED = 85.0
HEADSET_REACH = 92.0
HEADSET_SPIKE_SCALE = 0.55
HEADSET_LINE_WIDTH = 11.0
HEADSET_HALO_WIDTH = 20.0

#: Small marks (the 40 pixel one in the header) get bolder traces and bigger
#: spikes, or the signal would be thinner than a pixel. "Small" is a widget
#: side below SMALL_MARK_BELOW pixels.
SMALL_MARK_BELOW = 96
SMALL_MARK_SPIKE_SCALE = 0.80
SMALL_MARK_LINE_WIDTH = 17.0
SMALL_MARK_HALO_WIDTH = 28.0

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

#: Shape of every spike after the logo's own one, as (distance from the start,
#: height) pairs in logo units for a size 1.0 spike. Negative is up. It follows
#: an extracellular action potential: a small bump up, a fast deep trough, a
#: rebound about a third as tall, and a slower return to the baseline.
SPIKE_WAVEFORM: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (7.0, -8.0),      # small bump before the spike
    (20.0, 78.0),     # the trough: fast and deep
    (34.0, -27.0),    # rebound
    (46.0, -19.0),
    (60.0, -10.0),
    (76.0, -4.0),
    (92.0, 0.0),      # back on the baseline
)

#: Smaller spikes are a little shorter in time as well: a size ``s`` spike is
#: ``WIDTH_BASE + WIDTH_PER_SIZE * s`` times as long as the shape above.
WIDTH_BASE = 0.75
WIDTH_PER_SIZE = 0.25

#: Flat baseline always left between two spikes (logo units): the refractory gap.
MIN_GAP = 44.0

#: Mean of the extra, random part of the gap (exponential, like a Poisson train).
MEAN_GAP = 105.0

#: Peak size of a slow baseline wander in logo units (0 = flat baseline).
#: Real noise is much finer than the logo's thick line can show, and a slow
#: wander makes the line look wavy, so the default is a flat baseline.
NOISE_AMPLITUDE = 0.0

#: Seed of the spike train. Any integer gives another, equally valid recording.
SEED = 11

#: The penguin blinks at these moments (seconds) of a cycle BLINK_PERIOD long.
#: Two close times make a double blink. One blink lasts BLINK_SECONDS.
BLINK_TIMES: Tuple[float, ...] = (2.6, 6.1, 6.45, 10.2)
BLINK_PERIOD = 11.7
BLINK_SECONDS = 0.20

#: Breathing: the penguin grows this share taller and back (feet stay put),
#: once every BREATH_SECONDS. 0 switches it off.
BREATH_AMOUNT = 0.018
BREATH_SECONDS = 3.2

#: Extra charm on top of the master drawing: a second, smaller sparkle in each
#: eye and rosier cheeks (opacity added to the drawing's own blush, 0..1).
EYE_SPARKLE = True
EXTRA_BLUSH = 0.30

#: A yawn lasts this long: the beak opens, stays open, closes (shares of it).
YAWN_SECONDS = 2.8
YAWN_OPENING = 0.28
YAWN_CLOSING = 0.34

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

#: The face, from the SVG master: eye centres and radii, and the beak.
EYE_CENTRES: Tuple[Tuple[float, float], ...] = ((199.0, 177.0), (313.0, 177.0))
EYE_RADII = (15.0, 19.0)
EYE_COLOR = "#193f54"
GLINT_OFFSET = (-5.0, -7.0)     # the white highlight, relative to the eye centre
GLINT_RADIUS = 5.5
SPARKLE_OFFSET = (5.5, 8.0)     # the second, smaller highlight
SPARKLE_RADIUS = 2.6
CHEEK_CENTRES: Tuple[Tuple[float, float], ...] = ((175.0, 209.0), (337.0, 209.0))
CHEEK_RADII = (19.0, 10.0)
CHEEK_COLOR = "#f4a3ac"
FEET_Y = 455.0                  # the penguin breathes upwards from here
FACE_COLOR = "#ffffff"          # the belly's colour around the eyes and beak
BEAK_CENTRE = (256.0, 205.0)
BEAK_FILL = ("#ffd077", "#e5a04b")
BEAK_EDGE = "#b57940"
MOUTH_COLOR = "#7c3a34"
TONGUE_COLOR = "#e88f8c"

#: The headset, drawn over the penguin (512-unit coordinates). The ear cups
#: sit on the sides of the head at eye height; the band goes over the head.
EAR_Y = 172.0                      # height of the ear cups and of both traces
EAR_CUP_SIZE = (38.0, 70.0)        # width, height of one ear cup
EAR_CUP_CENTRES_X = (118.0, 394.0) # left and right cup
HEADBAND_TOP_Y = 20.0              # control height of the band's curve (lower = higher arc)
HEADSET_DARK = "#173e54"
HEADSET_MID = "#235a70"
HEADSET_LIGHT = "#46b7ca"

#: Stroke widths and colours of the trace (white halo under a gradient line).
HALO_WIDTH = 30.0
LINE_WIDTH = 17.0
HALO_COLOR = "#f7fcff"
GRADIENT_STOPS: Tuple[Tuple[float, str], ...] = ((0.0, "#6556a6"), (0.55, "#527da9"), (1.0, "#39b4c5"))

#: Spikes shrink to nothing near both ends of the trace so the round line ends
#: always sit on the baseline, as in the logo. Flat margin, then a smooth ramp.
_END_MARGIN = 8.0
_END_RAMP = 36.0

#: Headset traces: where the first spike sits on the tape, which tape position
#: is at the ear cup in the still picture (the first spike is then just out),
#: and the lengths over which spikes grow at the cup and shrink at the far end.
_OUTWARD_FIRST_SPIKE = 10.0
_OUTWARD_STILL_HEAD = 132.0
_OUTWARD_RISE = 12.0
_OUTWARD_FALL = 26.0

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


def width_scale(size: float) -> float:
    """How much longer or shorter than the drawn shape a spike of this size is."""
    return WIDTH_BASE + WIDTH_PER_SIZE * size


def spike_knots(start: float) -> Tuple[Tuple[float, float], ...]:
    """The shape of the spike that starts at tape position ``start``.

    The very first spike is the logo's own zigzag, so the still picture is the
    logo; every later one is the recorded-spike shape.
    """
    return SPIKE_KNOTS if start == LOGO_SPIKE_START else SPIKE_WAVEFORM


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

    def __init__(self, seed: int = SEED, speed: float = SCROLL_SPEED, logo_spike: bool = True) -> None:
        self.seed = int(seed)
        self.speed = float(speed)
        # False: the tape holds recorded-shape spikes only (headset traces).
        self.logo_spike = bool(logo_spike)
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
        if not self.logo_spike:
            # One full-size spike at a fixed place, so the still picture shows it.
            first = (_OUTWARD_FIRST_SPIKE, 1.0, width_scale(1.0))
            self._events = [first]
            self._next_free = first[0] + self._width(first) + MIN_GAP

    @staticmethod
    def _width(event: Tuple[float, float, float]) -> float:
        """Tape length of one spike."""
        return spike_knots(event[0])[-1][0] * event[2]

    def _extend(self, u_max: float) -> None:
        """Generate spikes until the tape is filled up to ``u_max``."""
        sizes = [size for size, _weight in SPIKE_UNITS]
        weights = [weight for _size, weight in SPIKE_UNITS]
        while self._next_free <= u_max:
            start = self._next_free + self._rng.expovariate(1.0 / MEAN_GAP)
            size = self._rng.choices(sizes, weights=weights, k=1)[0]
            event = (start, size, width_scale(size))
            self._events.append(event)
            self._next_free = start + self._width(event) + MIN_GAP

    def _forget(self, u_min: float) -> None:
        """Drop spikes that scrolled out, so memory stays flat over long runs."""
        keep_from = 0
        for index, event in enumerate(self._events):
            if event[0] + self._width(event) >= u_min:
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
            if event[0] <= u_max and event[0] + self._width(event) >= u_min
        ]

    # -- the trace ----------------------------------------------------------

    @staticmethod
    def _spike_height(offset: float, event: Tuple[float, float, float]) -> float:
        """Height of one spike ``offset`` tape units after its start."""
        start, size, stretch = event
        knots = spike_knots(start)
        for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
            left, right = x0 * stretch, x1 * stretch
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
        for start, _size, stretch in events:
            for knot_x, _knot_y in spike_knots(start):
                x = start + knot_x * stretch - shift
                if X_START < x < X_END:
                    xs.add(x)

        points: List[Tuple[float, float]] = []
        for x in sorted(xs):
            u = x + shift
            height = self._noise(u)
            for event in events:
                if event[0] <= u <= event[0] + self._width(event):
                    height += self._spike_height(u - event[0], event)
                    break  # spikes never overlap
            points.append((x, BASELINE_Y + _end_taper(x) * height))
        return points

    def outward(self, t: float, reach: float, scale: float = 1.0) -> List[Tuple[float, float]]:
        """A trace that leaves a source and travels away from it.

        Returns (distance from the source, height) pairs from 0 to ``reach``
        at time ``t``. New signal appears at the source and moves outwards;
        spikes are drawn ``scale`` times the size of :data:`SPIKE_WAVEFORM`.
        Both ends sit on the baseline: spikes grow out of the source and
        shrink away at the far end. Use a tape made with ``logo_spike=False``.
        """
        scale = max(scale, 1e-6)
        span = reach / scale                                 # tape length on show
        head = _OUTWARD_STILL_HEAD + self.speed * max(0.0, float(t))   # tape position at the source
        u_min, u_max = max(0.0, head - span), head
        events = self._visible_events(u_min, u_max)

        steps = max(2, int(round(reach / _SAMPLE_STEP)))
        distances = {reach * index / steps for index in range(steps + 1)}
        for event in events:
            for knot_x, _knot_y in spike_knots(event[0]):
                distance = (head - (event[0] + knot_x * event[2])) * scale
                if 0.0 < distance < reach:
                    distances.add(distance)

        points: List[Tuple[float, float]] = []
        for distance in sorted(distances):
            u = head - distance / scale
            height = 0.0
            for event in events:
                if event[0] <= u <= event[0] + self._width(event):
                    height = self._spike_height(u - event[0], event)
                    break
            taper = _smoothstep(distance / _OUTWARD_RISE) * _smoothstep((reach - distance) / _OUTWARD_FALL)
            points.append((distance, taper * scale * height))
        return points

    def gradient_shift(self, t: float) -> float:
        """How far the colour gradient has travelled at time ``t`` (logo units).

        The gradient is mirrored end to end, so it repeats every two trace
        lengths; the shift is wrapped to that period.
        """
        period = 2.0 * (X_END - X_START)
        return (GRADIENT_SPEED * self.speed * max(0.0, float(t))) % period


# ---------------------------------------------------------------------------
# The face (plain Python): when to blink, when to yawn
# ---------------------------------------------------------------------------


def eye_openness(t: float) -> float:
    """How open the eyes are at time ``t``: 1 is open, 0 is shut.

    A blink shuts the eyes quickly and opens them a little more slowly.
    """
    if t <= 0.0 or BLINK_SECONDS <= 0.0 or BLINK_PERIOD <= 0.0:
        return 1.0
    moment = t % BLINK_PERIOD
    for blink in BLINK_TIMES:
        share = (moment - blink) / BLINK_SECONDS
        if 0.0 <= share <= 1.0:
            # Shut over the first 40 percent, open again over the rest.
            return 1.0 - _smoothstep(share / 0.4) if share < 0.4 else _smoothstep((share - 0.4) / 0.6)
    return 1.0


def breath_scale(t: float) -> float:
    """How tall the penguin is at time ``t`` relative to the drawing (1 at rest)."""
    if t <= 0.0 or BREATH_AMOUNT <= 0.0 or BREATH_SECONDS <= 0.0:
        return 1.0
    return 1.0 + BREATH_AMOUNT * 0.5 * (1.0 - math.cos(2.0 * math.pi * t / BREATH_SECONDS))


def yawn_amount(t: float, first: Optional[float], every: float = 0.0) -> float:
    """How wide the beak is open at time ``t``: 0 is shut, 1 is a full yawn.

    The first yawn starts ``first`` seconds in (``None`` means never) and, when
    ``every`` is positive, another one starts that many seconds after each.
    """
    if first is None or t < first:
        return 0.0
    since = t - first
    if every > 0.0:
        since %= max(every, YAWN_SECONDS)
    share = since / YAWN_SECONDS
    if share >= 1.0:
        return 0.0
    if share < YAWN_OPENING:
        return _smoothstep(share / YAWN_OPENING)
    if share > 1.0 - YAWN_CLOSING:
        return _smoothstep((1.0 - share) / YAWN_CLOSING)
    return 1.0


# ---------------------------------------------------------------------------
# The widget (Qt)
# ---------------------------------------------------------------------------

from PySide6 import QtCore, QtGui, QtSvg, QtWidgets  # noqa: E402 - the signal above is Qt-free


def strip_static_trace(svg_text: str) -> Tuple[str, bool]:
    """Remove the static trace from one of the logo SVGs.

    Returns the SVG text and whether the trace was found. When the master is
    ever redrawn and the trace cannot be found, the text comes back untouched
    and the caller shows it as a still picture.
    """
    pattern = re.compile(r"<path\s+d=\"" + re.escape(STATIC_TRACE_PATH) + r"\"[^>]*/>")
    stripped, count = pattern.subn("", svg_text)
    if count != 2:  # the halo and the coloured line
        return svg_text, False
    return stripped, True


def _penguin_svg() -> Tuple[bytes, bool]:
    """The icon SVG without its static trace, and whether the trace was found."""
    try:
        text = _ICON_PATH.read_text(encoding="utf-8")
    except OSError:
        return b"", False
    stripped, live = strip_static_trace(text)
    return stripped.encode("utf-8"), live


def paint_face(painter: QtGui.QPainter, openness: float, yawn: float) -> None:
    """Draw the lively parts of the face over the still penguin.

    ``openness`` is 1 for open eyes and 0 for shut ones, ``yawn`` is 0 for a
    shut beak and 1 for a full yawn. With open eyes and a shut beak only the
    charm is added (eye sparkle, rosier cheeks); otherwise the eyes and the
    beak are painted over and drawn again. The painter must be in the icon's
    512-unit coordinates.
    """
    # A yawning penguin squeezes its eyes shut.
    openness = min(openness, 1.0 - _smoothstep(yawn / 0.35))

    # Rosier cheeks, and rosier still while yawning.
    blush = min(1.0, EXTRA_BLUSH + 0.25 * yawn)
    if blush > 0.0:
        cheek = QtGui.QColor(CHEEK_COLOR)
        cheek.setAlphaF(blush)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(cheek)
        for centre_x, centre_y in CHEEK_CENTRES:
            painter.drawEllipse(QtCore.QPointF(centre_x, centre_y), *CHEEK_RADII)

    if openness >= 0.999 and yawn <= 0.001:
        if EYE_SPARKLE:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(255, 255, 255, 235))
            for centre_x, centre_y in EYE_CENTRES:
                painter.drawEllipse(
                    QtCore.QPointF(centre_x + SPARKLE_OFFSET[0], centre_y + SPARKLE_OFFSET[1]),
                    SPARKLE_RADIUS, SPARKLE_RADIUS,
                )
        return
    face = QtGui.QColor(FACE_COLOR)
    dark = QtGui.QColor(EYE_COLOR)
    radius_x, radius_y = EYE_RADII

    if openness < 0.999:
        for centre_x, centre_y in EYE_CENTRES:
            # Paint the eye over, then draw it again as tall as it is open.
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(face)
            painter.drawEllipse(QtCore.QPointF(centre_x, centre_y), radius_x + 2.5, radius_y + 2.5)
            height = radius_y * openness
            if height > 3.5:
                painter.setBrush(dark)
                painter.drawEllipse(QtCore.QPointF(centre_x, centre_y), radius_x, height)
                if openness > 0.6:
                    painter.setBrush(QtGui.QColor("#ffffff"))
                    painter.drawEllipse(
                        QtCore.QPointF(centre_x + GLINT_OFFSET[0], centre_y + GLINT_OFFSET[1] * openness),
                        GLINT_RADIUS, GLINT_RADIUS * openness,
                    )
            else:
                # Shut: one soft, downward curve (a sleepy eyelid).
                lid = QtGui.QPen(dark, 5.0)
                lid.setCapStyle(QtCore.Qt.RoundCap)
                painter.setPen(lid)
                painter.setBrush(QtCore.Qt.NoBrush)
                curve = QtGui.QPainterPath(QtCore.QPointF(centre_x - radius_x, centre_y - 1.0))
                curve.quadTo(centre_x, centre_y + 9.0, centre_x + radius_x, centre_y - 1.0)
                painter.drawPath(curve)

    if yawn > 0.001:
        centre_x, centre_y = BEAK_CENTRE
        # Paint the shut beak over.
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(face)
        painter.drawEllipse(QtCore.QPointF(centre_x, centre_y + 2.0), 27.0, 25.0)

        gold = QtGui.QLinearGradient(0.0, centre_y - 20.0, 0.0, centre_y + 40.0)
        gold.setColorAt(0.0, QtGui.QColor(BEAK_FILL[0]))
        gold.setColorAt(1.0, QtGui.QColor(BEAK_FILL[1]))
        edge = QtGui.QPen(QtGui.QColor(BEAK_EDGE), 4.0)
        edge.setJoinStyle(QtCore.Qt.RoundJoin)

        # The open mouth: a dark oval that grows downwards, with a tongue.
        mouth_half_width = 13.0 + 5.0 * yawn
        mouth_half_height = 3.0 + 19.0 * yawn
        mouth_centre = QtCore.QPointF(centre_x, centre_y - 2.0 + mouth_half_height)
        painter.setPen(edge)
        painter.setBrush(QtGui.QColor(MOUTH_COLOR))
        painter.drawEllipse(mouth_centre, mouth_half_width, mouth_half_height)
        if yawn > 0.3:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(TONGUE_COLOR))
            painter.save()
            clip = QtGui.QPainterPath()
            clip.addEllipse(mouth_centre, mouth_half_width - 2.5, mouth_half_height - 2.5)
            painter.setClipPath(clip, QtCore.Qt.IntersectClip)
            painter.drawEllipse(
                QtCore.QPointF(centre_x, mouth_centre.y() + mouth_half_height * 0.75),
                mouth_half_width * 0.8, mouth_half_height * 0.55,
            )
            painter.restore()

        # The upper beak, lifted a little, on top of the mouth.
        lift = 5.0 * yawn
        upper = QtGui.QPainterPath(QtCore.QPointF(centre_x - 20.0, centre_y - 6.0 - lift))
        upper.quadTo(centre_x, centre_y - 17.0 - lift, centre_x + 20.0, centre_y - 6.0 - lift)
        upper.quadTo(centre_x + 11.0, centre_y + 4.0 - lift, centre_x, centre_y + 5.0 - lift)
        upper.quadTo(centre_x - 11.0, centre_y + 4.0 - lift, centre_x - 20.0, centre_y - 6.0 - lift)
        upper.closeSubpath()
        painter.setPen(edge)
        painter.setBrush(QtGui.QBrush(gold))
        painter.drawPath(upper)


def apply_breath(painter: QtGui.QPainter, phase: float, pixels_per_unit: float) -> None:
    """Stretch everything painted next as the breathing penguin, feet fixed.

    Call it before drawing the penguin; ``pixels_per_unit`` is the size of one
    logo unit in the painter's current coordinates.
    """
    scale = breath_scale(phase)
    if scale != 1.0:
        feet = FEET_Y * pixels_per_unit
        painter.translate(0.0, feet)
        painter.scale(1.0, scale)
        painter.translate(0.0, -feet)


def penguin_pixmap(pixels: int) -> Tuple[QtGui.QPixmap, bool]:
    """The penguin without its belly trace, ``pixels`` wide, and whether that worked."""
    return _penguin_pixmap(pixels)


def _round_pen(brush, width: float) -> QtGui.QPen:
    """A pen with round ends and corners, as the logo's lines have."""
    pen = QtGui.QPen(brush, width)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    return pen


def paint_headset(
    painter: QtGui.QPainter,
    left: SpikeTrace,
    right: SpikeTrace,
    phase: float,
    reach: float = HEADSET_REACH,
    scale: float = HEADSET_SPIKE_SCALE,
    line_width: float = HEADSET_LINE_WIDTH,
    halo_width: float = HEADSET_HALO_WIDTH,
) -> None:
    """Draw the headset and the two traces leaving its ear cups.

    ``left`` and ``right`` are tapes made with ``logo_spike=False``; ``reach``
    is how far each trace runs from its ear cup. The painter must be in the
    icon's 512-unit coordinates. Order: traces first, then the headset, so
    the signal visibly comes out of the cups.
    """
    cup_width, cup_height = EAR_CUP_SIZE
    left_x, right_x = EAR_CUP_CENTRES_X
    period = 2.0 * reach
    shift = (GRADIENT_SPEED * left.speed * max(0.0, phase)) % period

    # (tape, x of the cup's outer edge, direction: -1 goes left, +1 goes right)
    sides = ((left, left_x - cup_width / 2.0 + 4.0, -1.0), (right, right_x + cup_width / 2.0 - 4.0, 1.0))
    for tape, source_x, direction in sides:
        points = tape.outward(phase, reach, scale)
        path = QtGui.QPainterPath(QtCore.QPointF(source_x, EAR_Y + points[0][1]))
        for distance, height in points[1:]:
            path.lineTo(source_x + direction * distance, EAR_Y + height)
        painter.strokePath(path, _round_pen(QtGui.QColor(HALO_COLOR), halo_width))
        # The logo's colours, teal at the cup, travelling outwards with the signal.
        start = source_x + direction * shift
        gradient = QtGui.QLinearGradient(start, 0.0, start + direction * reach, 0.0)
        gradient.setSpread(QtGui.QGradient.ReflectSpread)
        for position, color in GRADIENT_STOPS:
            gradient.setColorAt(1.0 - position, QtGui.QColor(color))
        painter.strokePath(path, _round_pen(QtGui.QBrush(gradient), line_width))

    # The band over the head: a dark arc with a light stripe.
    band = QtGui.QPainterPath(QtCore.QPointF(left_x, EAR_Y - cup_height / 2.0 + 6.0))
    band.cubicTo(left_x, HEADBAND_TOP_Y, right_x, HEADBAND_TOP_Y, right_x, EAR_Y - cup_height / 2.0 + 6.0)
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.strokePath(band, _round_pen(QtGui.QColor(HEADSET_DARK), 15.0))
    painter.strokePath(band, _round_pen(QtGui.QColor(HEADSET_LIGHT), 4.5))

    # The ear cups: a dark shell, a cushion, and a small ring in the logo's colours.
    for centre_x in (left_x, right_x):
        shell = QtCore.QRectF(centre_x - cup_width / 2.0, EAR_Y - cup_height / 2.0, cup_width, cup_height)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(HEADSET_DARK))
        painter.drawRoundedRect(shell, 15.0, 15.0)
        painter.setBrush(QtGui.QColor(HEADSET_MID))
        painter.drawRoundedRect(shell.adjusted(6.0, 7.0, -6.0, -7.0), 10.0, 10.0)
        ring = QtGui.QLinearGradient(0.0, EAR_Y - 12.0, 0.0, EAR_Y + 12.0)
        ring.setColorAt(0.0, QtGui.QColor(GRADIENT_STOPS[-1][1]))
        ring.setColorAt(1.0, QtGui.QColor(GRADIENT_STOPS[0][1]))
        painter.setBrush(QtGui.QBrush(ring))
        painter.drawEllipse(QtCore.QPointF(centre_x, EAR_Y), 7.0, 7.0)


def make_headset_tapes() -> Tuple[SpikeTrace, SpikeTrace]:
    """The two recordings (left and right ear cup) of the headset look."""
    return (
        SpikeTrace(SEED, OUTWARD_SPEED, logo_spike=False),
        SpikeTrace(SEED + 1, OUTWARD_SPEED, logo_spike=False),
    )


def paint_trace(painter: QtGui.QPainter, trace: SpikeTrace, phase: float) -> None:
    """Stroke the live trace at time ``phase`` (seconds).

    The painter must already be in the icon's 512-unit coordinates: scale it,
    and translate it when the penguin sits inside a larger picture.
    """
    points = trace.polyline(phase)
    path = QtGui.QPainterPath(QtCore.QPointF(*points[0]))
    for x, y in points[1:]:
        path.lineTo(x, y)

    # White halo first, so the line reads on light and dark backgrounds.
    halo = QtGui.QPen(QtGui.QColor(HALO_COLOR), HALO_WIDTH)
    halo.setCapStyle(QtCore.Qt.RoundCap)
    halo.setJoinStyle(QtCore.Qt.RoundJoin)
    painter.strokePath(path, halo)

    # The logo's gradient, mirrored so it repeats without a seam, and slid
    # left by how far the colours have travelled.
    shift = trace.gradient_shift(phase)
    gradient = QtGui.QLinearGradient(X_START - shift, 0.0, X_END - shift, 0.0)
    gradient.setSpread(QtGui.QGradient.ReflectSpread)
    for position, color in GRADIENT_STOPS:
        gradient.setColorAt(position, QtGui.QColor(color))
    line = QtGui.QPen(QtGui.QBrush(gradient), LINE_WIDTH)
    line.setCapStyle(QtCore.Qt.RoundCap)
    line.setJoinStyle(QtCore.Qt.RoundJoin)
    painter.strokePath(path, line)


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
    off the widget shows the static logo. The penguin also blinks. Set
    ``yawn_after`` (seconds) to make it yawn once that much time has passed,
    and ``yawn_every`` to repeat the yawn.
    """

    def __init__(self, size: int = 40, parent: Optional[QtWidgets.QWidget] = None, animated: bool = True) -> None:
        super().__init__(parent)
        self.setFixedSize(int(size), int(size))
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setAccessibleName("NeuroPyGuiN logo")
        self._trace = SpikeTrace()                  # the belly trace (HEADSET = False)
        self._tapes = make_headset_tapes()          # the two ear cup traces (HEADSET = True)
        self._phase = 0.0          # seconds of recording shown so far
        self._animated = bool(animated)
        self.yawn_after: Optional[float] = None   # seconds until the first yawn, None = never
        self.yawn_every = 0.0                     # seconds between yawns, 0 = only one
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
        if live:
            apply_breath(painter, self._phase, side / VIEW_BOX)
        painter.drawPixmap(QtCore.QRectF(0, 0, side, side), pixmap, QtCore.QRectF(pixmap.rect()))
        if not live:
            painter.end()
            return  # the pixmap already holds the whole static icon

        # Draw the trace in the logo's own 512-unit coordinates.
        painter.scale(side / VIEW_BOX, side / VIEW_BOX)
        paint_face(painter, eye_openness(self._phase), yawn_amount(self._phase, self.yawn_after, self.yawn_every))
        if HEADSET and side < SMALL_MARK_BELOW:
            paint_headset(
                painter, self._tapes[0], self._tapes[1], self._phase,
                scale=SMALL_MARK_SPIKE_SCALE, line_width=SMALL_MARK_LINE_WIDTH, halo_width=SMALL_MARK_HALO_WIDTH,
            )
        elif HEADSET:
            paint_headset(painter, self._tapes[0], self._tapes[1], self._phase)
        else:
            paint_trace(painter, self._trace, self._phase)
        painter.end()
