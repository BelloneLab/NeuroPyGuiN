"""Build the animated README logo from the static SVG master.

Run from the repository root (or press Run in an IDE):

    python tools/make_animated_logo_svg.py

It reads ``neuropyguin/assets/neuropyguin-logo.svg`` (never changed) and writes
``neuropyguin/assets/neuropyguin-logo-animated.svg``: the same logo, but the
spike trace scrolls like a strip-chart recording and its colour gradient
travels with it. The animation is plain CSS inside the SVG, so it plays
wherever the file is shown as an image (for example in the README on GitHub)
and stands still for people who asked their system for reduced motion.

How the loop works
------------------
* A long "tape" with three spikes (big, medium, small) is drawn once and slid
  left by exactly one loop length, forever. The tape repeats with that
  length, so the jump back to the start cannot be seen.
* The colour gradient is mirrored end to end. Its pattern repeats every two
  trace lengths, which is the loop length, so the colours loop seamlessly too.
* The first spike sits where the static logo has its spike: the first frame
  (and the reduced-motion picture) is the familiar logo.
* Near both ends the moving spikes fade out over a still baseline, so the
  rounded line ends never move. That baseline is only drawn near the ends:
  in the middle the tape itself is the line, so nothing crosses a spike.

The in-app logo (``neuropyguin/animated_logo.py``) draws an endless, random
spike train instead; this file needs a loop, so its spikes are listed below.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuropyguin.animated_logo import (  # noqa: E402 - needs ROOT on the path
    BASELINE_Y,
    GRADIENT_STOPS,
    HALO_COLOR,
    HALO_WIDTH,
    LINE_WIDTH,
    MIN_GAP,
    SCROLL_SPEED,
    SPIKE_KNOTS,
    STATIC_TRACE_PATH,
    X_END,
    X_START,
)

# ---------------------------------------------------------------------------
# Parameters (edit here)
# ---------------------------------------------------------------------------

SOURCE = ROOT / "neuropyguin" / "assets" / "neuropyguin-logo.svg"
TARGET = ROOT / "neuropyguin" / "assets" / "neuropyguin-logo-animated.svg"

#: One loop of tape, in logo units. Two trace lengths, so the mirrored colour
#: gradient (which repeats every two trace lengths) loops with it.
LOOP_LENGTH = 2.0 * (X_END - X_START)

#: The spikes of one loop: (tape position of the start, size). The first is
#: the logo's own spike; sizes match the in-app "units" (1.0, 0.66, 0.42).
LOOP_SPIKES: Tuple[Tuple[float, float], ...] = ((165.0, 1.0), (540.0, 0.66), (744.0, 0.42))

#: Seconds for one loop. The default gives the in-app scroll speed.
LOOP_SECONDS = LOOP_LENGTH / SCROLL_SPEED

#: Spikes are fully visible between these screen positions and fade to
#: nothing towards the line ends (same ramp as the in-app taper).
FADE_OUTER = 10.0   # fully hidden this close to an end
FADE_RAMP = 70.0    # fade length
BASELINE_OVERLAP = 12.0   # the still baseline ends this far inside the fully visible zone


def _width_scale(size: float) -> float:
    """Small spikes are a little narrower (same rule as the in-app trace)."""
    return 0.6 + 0.4 * size


def _check_loop() -> None:
    """Refuse spike lists that overlap or would show a seam at the loop point."""
    previous_end = None
    for start, size in LOOP_SPIKES:
        end = start + SPIKE_KNOTS[-1][0] * _width_scale(size)
        if previous_end is not None and start < previous_end + MIN_GAP:
            raise SystemExit(f"Spike at {start} starts too close to the previous one.")
        previous_end = end
    first_start = LOOP_SPIKES[0][0]
    if previous_end + MIN_GAP > first_start + LOOP_LENGTH:
        raise SystemExit("The last spike runs into the next loop's first spike.")
    # Frame zero must show only the logo's spike.
    for start, _size in LOOP_SPIKES[1:]:
        if start < X_END + MIN_GAP:
            raise SystemExit(f"Spike at {start} would be visible in the first frame.")


def _tape_path() -> str:
    """Path data of two screens of tape: flat line with every spike on it."""
    tape_end = X_END + LOOP_LENGTH
    parts: List[str] = [f"M{X_START:g} {BASELINE_Y:g}"]
    for loop in (0, 1):
        for start, size in LOOP_SPIKES:
            origin = start + loop * LOOP_LENGTH
            scale = _width_scale(size)
            if origin + SPIKE_KNOTS[-1][0] * scale > tape_end:
                continue
            parts.append(f"H{origin:g}")
            for dx, dy in SPIKE_KNOTS[1:]:
                parts.append(f"L{origin + dx * scale:.2f} {BASELINE_Y + dy * size:.2f}")
    parts.append(f"H{tape_end:g}")
    return " ".join(parts)


def build() -> str:
    """Return the animated SVG text."""
    _check_loop()
    text = SOURCE.read_text(encoding="utf-8")

    # 1. Take the static trace out (white halo + coloured line).
    trace = re.compile(r"[ \t]*<path\s+d=\"" + re.escape(STATIC_TRACE_PATH) + r"\"[^>]*/>\n?")
    text, removed = trace.subn("", text)
    if removed != 2:
        raise SystemExit("Could not find the static trace in the logo master (expected 2 paths).")

    # 2. Mirror the colour gradient so it repeats without a seam.
    gradient_open = '<linearGradient id="signal" '
    if text.count(gradient_open) != 1:
        raise SystemExit("Could not find the trace gradient in the logo master.")
    text = text.replace(gradient_open, gradient_open + 'spreadMethod="reflect" ')

    # 3. Masks and the animation rule.
    fade_in_0 = X_START + FADE_OUTER
    fade_in_1 = fade_in_0 + FADE_RAMP
    fade_out_1 = X_END - FADE_OUTER
    fade_out_0 = fade_out_1 - FADE_RAMP
    span = X_END - X_START
    stops = [
        (0.0, 0.0),
        ((fade_in_0 - X_START) / span, 0.0),
        ((fade_in_1 - X_START) / span, 1.0),
        ((fade_out_0 - X_START) / span, 1.0),
        ((fade_out_1 - X_START) / span, 0.0),
        (1.0, 0.0),
    ]
    fade_stops = "".join(
        f'<stop offset="{offset:.4f}" stop-color="#fff" stop-opacity="{opacity:g}"/>' for offset, opacity in stops
    )
    # The still baseline is the opposite: solid wherever spikes are fading,
    # gone (after a short overlap) where they are fully visible.
    end_stops = "".join(
        f'<stop offset="{offset:.4f}" stop-color="#fff" stop-opacity="{opacity:g}"/>'
        for offset, opacity in (
            (0.0, 1.0),
            ((fade_in_1 - X_START) / span, 1.0),
            ((fade_in_1 + BASELINE_OVERLAP - X_START) / span, 0.0),
            ((fade_out_0 - BASELINE_OVERLAP - X_START) / span, 0.0),
            ((fade_out_0 - X_START) / span, 1.0),
            (1.0, 1.0),
        )
    )
    defs = f"""
    <!-- Animated trace: masks keep the line ends still while the tape slides. -->
    <linearGradient id="spikeFade" x1="{X_START:g}" y1="0" x2="{X_END:g}" y2="0" gradientUnits="userSpaceOnUse">{fade_stops}</linearGradient>
    <mask id="spikeWindow" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">
      <rect x="0" y="0" width="512" height="512" fill="url(#spikeFade)"/>
    </mask>
    <linearGradient id="endsFade" x1="{X_START:g}" y1="0" x2="{X_END:g}" y2="0" gradientUnits="userSpaceOnUse">{end_stops}</linearGradient>
    <mask id="lineEnds" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">
      <rect x="0" y="0" width="512" height="512" fill="url(#endsFade)"/>
    </mask>
    <mask id="lineShape" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">
      <path d="M{X_START:g} {BASELINE_Y:g} H{X_END:g}" fill="none" stroke="#fff" stroke-width="{LINE_WIDTH:g}" stroke-linecap="round"/>
    </mask>
    <style>
      .tape {{ animation: tape-scroll {LOOP_SECONDS:.2f}s linear infinite; }}
      @keyframes tape-scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-{LOOP_LENGTH:g}px); }} }}
      @media (prefers-reduced-motion: reduce) {{ .tape {{ animation: none; }} }}
    </style>
  </defs>"""
    if text.count("\n  </defs>") != 1:
        raise SystemExit("Unexpected <defs> layout in the logo master.")
    text = text.replace("\n  </defs>", defs)

    # 4. The live trace, where the static one was (last thing in the penguin).
    tape = _tape_path()
    tape_end = X_END + LOOP_LENGTH
    stroke = 'fill="none" stroke-linecap="round" stroke-linejoin="round"'
    live = f"""    <!-- Still baseline near both ends: white halo, then the travelling colours inside the line's own shape. -->
    <g mask="url(#lineEnds)">
      <path d="M{X_START:g} {BASELINE_Y:g} H{X_END:g}" fill="none" stroke="{HALO_COLOR}" stroke-width="{HALO_WIDTH:g}" stroke-linecap="round"/>
      <g mask="url(#lineShape)"><g class="tape">
        <path d="M0 {BASELINE_Y:g} H{tape_end + 30:g}" fill="none" stroke="url(#signal)" stroke-width="{LINE_WIDTH + 2:g}"/>
      </g></g>
    </g>
    <!-- Scrolling spikes, fading out towards both line ends. -->
    <g mask="url(#spikeWindow)"><g class="tape">
      <path d="{tape}" {stroke} stroke="{HALO_COLOR}" stroke-width="{HALO_WIDTH:g}"/>
      <path d="{tape}" {stroke} stroke="url(#signal)" stroke-width="{LINE_WIDTH:g}"/>
    </g></g>
"""
    anchor = "  </g></g>\n"
    if text.count(anchor) != 1:
        raise SystemExit("Could not find the end of the penguin group in the logo master.")
    text = text.replace(anchor, live + anchor)

    text = text.replace(
        "The NeuroPyGuiN penguin and neural waveform above the outlined NeuroPyGuiN wordmark.",
        "The NeuroPyGuiN penguin crossed by a scrolling neural recording, above the outlined NeuroPyGuiN wordmark.",
    )
    # Keep the colour list in one place: fail if the master's stops drifted.
    for _offset, color in GRADIENT_STOPS:
        if color not in text:
            raise SystemExit(f"Gradient colour {color} is missing from the logo master.")
    return text


def main() -> None:
    svg = build()
    TARGET.write_text(svg, encoding="utf-8", newline="\n")
    print(f"Wrote {TARGET.relative_to(ROOT)} ({len(svg)} bytes, loop {LOOP_SECONDS:.2f} s)")


if __name__ == "__main__":
    main()
