"""Build the animated README logo from the static SVG master.

Run from the repository root (or press Run in an IDE):

    python tools/make_animated_logo_svg.py

It reads ``neuropyguin/assets/neuropyguin-logo.svg`` (never changed) and writes
``neuropyguin/assets/neuropyguin-logo-animated.svg``: the penguin of the app's
loading screen. It wears a headset, spikes travel outwards from both ear cups,
it breathes, blinks, and yawns once per cycle. The animation is plain CSS
inside the SVG, so it plays wherever the file is shown as an image (for
example in the README on GitHub) and stands still for people who asked their
system for reduced motion.

How the loop works
------------------
* For each ear cup a long "tape" (a flat line with a few spikes) is drawn once
  and slid outwards by exactly one loop length, forever. The tape repeats
  with that length, so the jump back to the start cannot be seen.
* The colour gradient is mirrored end to end and painted on the tape, so the
  colours travel with the signal. Its pattern repeats every two trace
  lengths, which is the loop length.
* A mask shows the tape only between the ear cup and the trace's far end and
  fades it out there. The right-hand trace is the left one mirrored and
  started half a loop later, so the two sides do not move in step.
* Eyes, beak and breathing run on their own, slower cycle (FACE_SECONDS).

The in-app logo (``neuropyguin/animated_logo.py``) draws endless, random spike
trains instead; this file needs a loop, so its spikes are listed below. Shapes,
colours and sizes are imported from the app so the two cannot drift apart.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuropyguin.animated_logo import (  # noqa: E402 - needs ROOT on the path
    BEAK_CENTRE,
    BEAK_EDGE,
    BEAK_FILL,
    BREATH_AMOUNT,
    BREATH_SECONDS,
    CHEEK_CENTRES,
    CHEEK_COLOR,
    CHEEK_RADII,
    EAR_CUP_CENTRES_X,
    EAR_CUP_SIZE,
    EAR_Y,
    EXTRA_BLUSH,
    EYE_CENTRES,
    FACE_COLOR,
    FEET_Y,
    GRADIENT_STOPS,
    HALO_COLOR,
    HEADBAND_TOP_Y,
    HEADSET_DARK,
    HEADSET_HALO_WIDTH,
    HEADSET_LIGHT,
    HEADSET_LINE_WIDTH,
    HEADSET_MID,
    MIN_GAP,
    MOUTH_COLOR,
    OUTWARD_SPEED,
    SPARKLE_OFFSET,
    SPARKLE_RADIUS,
    SPIKE_WAVEFORM,
    STATIC_TRACE_PATH,
    TONGUE_COLOR,
    width_scale,
)
from neuropyguin.splash import HEADSET_REACH, HEADSET_SPIKE_SCALE  # noqa: E402

# ---------------------------------------------------------------------------
# Parameters (edit here)
# ---------------------------------------------------------------------------

SOURCE = ROOT / "neuropyguin" / "assets" / "neuropyguin-logo.svg"
TARGET = ROOT / "neuropyguin" / "assets" / "neuropyguin-logo-animated.svg"

#: One loop of tape, in logo units. Two trace lengths, so the mirrored colour
#: gradient (which repeats every two trace lengths) loops with it.
LOOP_LENGTH = 2.0 * HEADSET_REACH

#: The spikes of one loop: (distance of the spike's leading end from the loop
#: start, size). Sizes match the in-app "units" (1.0, 0.66, 0.42).
LOOP_SPIKES: Tuple[Tuple[float, float], ...] = ((40.0, 1.0), (215.0, 0.42), (395.0, 0.66), (590.0, 1.0))

#: Seconds for one loop of tape. The default gives the in-app outward speed.
LOOP_SECONDS = LOOP_LENGTH / (OUTWARD_SPEED * HEADSET_SPIKE_SCALE)

#: The traces fade out over this length at their far end (logo units).
FADE_LENGTH = 60.0

#: The face: one cycle of blinks and a yawn, in seconds, and where in the
#: cycle (percent) the blinks fall and the yawn starts and ends.
FACE_SECONDS = 16.0
BLINK_AT_PERCENT: Tuple[float, ...] = (14.0, 36.0, 39.0, 58.0)
BLINK_PERCENT = 1.3          # how long one blink lasts
YAWN_FROM_PERCENT = 72.0
YAWN_TO_PERCENT = 90.0


def _spike_length(size: float) -> float:
    """Drawn length of one spike on the tape."""
    return SPIKE_WAVEFORM[-1][0] * width_scale(size) * HEADSET_SPIKE_SCALE


def _check_loop() -> None:
    """Refuse spike lists that overlap or would show a seam at the loop point."""
    gap = MIN_GAP * HEADSET_SPIKE_SCALE
    previous_end = None
    for start, size in LOOP_SPIKES:
        if previous_end is not None and start < previous_end + gap:
            raise SystemExit(f"Spike at {start} starts too close to the previous one.")
        previous_end = start + _spike_length(size)
    if previous_end + gap > LOOP_SPIKES[0][0] + LOOP_LENGTH:
        raise SystemExit("The last spike runs into the next loop's first spike.")


def _tape_path(source_x: float) -> str:
    """Path data of the left-hand tape: three loops of flat line with spikes.

    The trace is visible from ``source_x - HEADSET_REACH`` to ``source_x``
    and slides left by one loop, so the path spans that window plus a loop.
    A spike's leading end (the start of the waveform) points outwards, left.
    """
    left_end = source_x - HEADSET_REACH - 20.0
    right_end = source_x + LOOP_LENGTH + 20.0
    parts: List[str] = [f"M{left_end:g} {EAR_Y:g}"]
    for loop in (-1, 0, 1):
        for start, size in LOOP_SPIKES:
            origin = source_x - HEADSET_REACH + loop * LOOP_LENGTH + start
            stretch = width_scale(size) * HEADSET_SPIKE_SCALE
            if origin < left_end or origin + _spike_length(size) > right_end:
                continue
            parts.append(f"H{origin:.2f}")
            for dx, dy in SPIKE_WAVEFORM[1:]:
                parts.append(f"L{origin + dx * stretch:.2f} {EAR_Y + dy * size * HEADSET_SPIKE_SCALE:.2f}")
    parts.append(f"H{right_end:g}")
    return " ".join(parts)


def _percent(value: float) -> str:
    """A keyframe position."""
    return f"{value:.2f}%"


def _face_keyframes() -> str:
    """CSS keyframes for the eyes (blinks, shut while yawning) and the yawn."""
    eye: List[str] = ["0% { transform: scaleY(1); }"]
    for at in BLINK_AT_PERCENT:
        eye.append(f"{_percent(at)} {{ transform: scaleY(1); }}")
        eye.append(f"{_percent(at + BLINK_PERCENT * 0.4)} {{ transform: scaleY(0.1); }}")
        eye.append(f"{_percent(at + BLINK_PERCENT)} {{ transform: scaleY(1); }}")
    opening = YAWN_FROM_PERCENT + 4.0
    closing = YAWN_TO_PERCENT - 5.0
    eye.append(f"{_percent(YAWN_FROM_PERCENT)} {{ transform: scaleY(1); }}")
    eye.append(f"{_percent(YAWN_FROM_PERCENT + 1.6)} {{ transform: scaleY(0.1); }}")
    eye.append(f"{_percent(YAWN_TO_PERCENT - 1.6)} {{ transform: scaleY(0.1); }}")
    eye.append(f"{_percent(YAWN_TO_PERCENT)} {{ transform: scaleY(1); }}")
    eye.append("100% { transform: scaleY(1); }")
    yawn = [
        "0% { transform: scale(0.6, 0); opacity: 0; }",
        f"{_percent(YAWN_FROM_PERCENT)} {{ transform: scale(0.6, 0); opacity: 0; }}",
        f"{_percent(YAWN_FROM_PERCENT + 0.5)} {{ transform: scale(0.7, 0.12); opacity: 1; }}",
        f"{_percent(opening)} {{ transform: scale(1, 1); opacity: 1; }}",
        f"{_percent(closing)} {{ transform: scale(1, 1); opacity: 1; }}",
        f"{_percent(YAWN_TO_PERCENT - 0.5)} {{ transform: scale(0.7, 0.12); opacity: 1; }}",
        f"{_percent(YAWN_TO_PERCENT)} {{ transform: scale(0.6, 0); opacity: 0; }}",
        "100% { transform: scale(0.6, 0); opacity: 0; }",
    ]
    return (
        "      @keyframes eye-blink { " + " ".join(eye) + " }\n"
        "      @keyframes beak-yawn { " + " ".join(yawn) + " }"
    )


def build() -> str:
    """Return the animated SVG text."""
    _check_loop()
    text = SOURCE.read_text(encoding="utf-8")

    # 1. Take the static belly trace out (white halo + coloured line).
    trace = re.compile(r"[ \t]*<path\s+d=\"" + re.escape(STATIC_TRACE_PATH) + r"\"[^>]*/>\n?")
    text, removed = trace.subn("", text)
    if removed != 2:
        raise SystemExit("Could not find the static trace in the logo master (expected 2 paths).")

    # 2. Make the eyes and their highlights animatable.
    for centre_x, centre_y in EYE_CENTRES:
        eye = f'<ellipse cx="{centre_x:g}" cy="{centre_y:g}" rx="15" ry="19" fill="#193f54"/>'
        if text.count(eye) != 1:
            raise SystemExit("Could not find an eye in the logo master.")
        text = text.replace(eye, eye.replace("<ellipse ", '<ellipse class="eye" '))
        glint = f'<circle cx="{centre_x - 5:g}" cy="{centre_y - 7:g}" r="5.5" fill="#fff"/>'
        if text.count(glint) != 1:
            raise SystemExit("Could not find an eye highlight in the logo master.")
        sparkle = (
            f'<circle class="eye" cx="{centre_x + SPARKLE_OFFSET[0]:g}" cy="{centre_y + SPARKLE_OFFSET[1]:g}" '
            f'r="{SPARKLE_RADIUS:g}" fill="#fff" opacity=".92"/>'
        )
        text = text.replace(glint, glint.replace("<circle ", '<circle class="eye" ') + "\n    " + sparkle)

    # 3. Geometry shared by both sides. Everything is drawn for the left ear
    #    cup; the right-hand trace is the same picture mirrored.
    cup_width, cup_height = EAR_CUP_SIZE
    left_x, right_x = EAR_CUP_CENTRES_X
    source_x = left_x - cup_width / 2.0 + 4.0
    far_x = source_x - HEADSET_REACH
    mirror = f"translate({left_x + right_x:g} 0) scale(-1 1)"
    fade_share = FADE_LENGTH / HEADSET_REACH
    colour_stops = "".join(
        f'<stop offset="{position:g}" stop-color="{color}"/>' for position, color in GRADIENT_STOPS
    )

    defs = f"""
    <!-- Headset traces: the colours ride on the sliding tape; the mask shows it from the ear cup outwards and fades its far end. -->
    <linearGradient id="tapeColours" x1="{far_x:g}" y1="0" x2="{source_x:g}" y2="0" gradientUnits="userSpaceOnUse" spreadMethod="reflect">{colour_stops}</linearGradient>
    <linearGradient id="traceFade" x1="{far_x:g}" y1="0" x2="{source_x:g}" y2="0" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="{fade_share:.4f}" stop-color="#fff" stop-opacity="1"/><stop offset="1" stop-color="#fff" stop-opacity="1"/>
    </linearGradient>
    <mask id="traceWindow" maskUnits="userSpaceOnUse" x="{far_x:g}" y="0" width="{HEADSET_REACH:g}" height="512">
      <rect x="{far_x:g}" y="0" width="{HEADSET_REACH:g}" height="512" fill="url(#traceFade)"/>
    </mask>
    <linearGradient id="cupRing" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="{GRADIENT_STOPS[-1][1]}"/><stop offset="1" stop-color="{GRADIENT_STOPS[0][1]}"/>
    </linearGradient>
    <style>
      .tape {{ animation: tape-out {LOOP_SECONDS:.2f}s linear infinite; }}
      .tape.late {{ animation-delay: -{LOOP_SECONDS * 0.47:.2f}s; }}
      .eye {{ transform-box: fill-box; transform-origin: center; animation: eye-blink {FACE_SECONDS:g}s linear infinite; }}
      .yawn {{ transform-box: fill-box; transform-origin: 50% 0%; animation: beak-yawn {FACE_SECONDS:g}s ease-in-out infinite; }}
      .breath {{ transform-origin: 256px {FEET_Y:g}px; animation: breathe {BREATH_SECONDS / 2.0:g}s ease-in-out infinite alternate; }}
      @keyframes tape-out {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-{LOOP_LENGTH:g}px); }} }}
      @keyframes breathe {{ from {{ transform: scaleY(1); }} to {{ transform: scaleY({1.0 + BREATH_AMOUNT:g}); }} }}
{_face_keyframes()}
      @media (prefers-reduced-motion: reduce) {{ .tape, .eye, .breath {{ animation: none; }} .yawn {{ animation: none; opacity: 0; }} }}
    </style>
  </defs>"""
    if text.count("\n  </defs>") != 1:
        raise SystemExit("Unexpected <defs> layout in the logo master.")
    text = text.replace("\n  </defs>", defs)

    # 4. The penguin breathes.
    penguin_open = '<g id="penguin">'
    if text.count(penguin_open) != 1:
        raise SystemExit("Could not find the penguin group in the logo master.")
    text = text.replace(penguin_open, '<g id="penguin" class="breath">')

    # 5. Cheeks, yawn, traces and headset: the last things in the penguin group.
    tape = _tape_path(source_x)
    stroke = 'fill="none" stroke-linecap="round" stroke-linejoin="round"'
    beak_x, beak_y = BEAK_CENTRE
    mouth_ry = 22.0
    cheeks = "".join(
        f'\n    <ellipse cx="{x:g}" cy="{y:g}" rx="{CHEEK_RADII[0]:g}" ry="{CHEEK_RADII[1]:g}" fill="{CHEEK_COLOR}" opacity="{EXTRA_BLUSH:g}"/>'
        for x, y in CHEEK_CENTRES
    )

    def trace_group(extra_class: str, transform: str) -> str:
        attribute = f' transform="{transform}"' if transform else ""
        return f"""    <g{attribute} mask="url(#traceWindow)"><g class="tape{extra_class}">
      <path d="{tape}" {stroke} stroke="{HALO_COLOR}" stroke-width="{HEADSET_HALO_WIDTH:g}"/>
      <path d="{tape}" {stroke} stroke="url(#tapeColours)" stroke-width="{HEADSET_LINE_WIDTH:g}"/>
    </g></g>
"""

    def ear_cup(centre_x: float) -> str:
        x, y = centre_x - cup_width / 2.0, EAR_Y - cup_height / 2.0
        return (
            f'    <rect x="{x:g}" y="{y:g}" width="{cup_width:g}" height="{cup_height:g}" rx="15" fill="{HEADSET_DARK}"/>\n'
            f'    <rect x="{x + 6:g}" y="{y + 7:g}" width="{cup_width - 12:g}" height="{cup_height - 14:g}" rx="10" fill="{HEADSET_MID}"/>\n'
            f'    <circle cx="{centre_x:g}" cy="{EAR_Y:g}" r="7" fill="url(#cupRing)"/>\n'
        )

    band_y = EAR_Y - cup_height / 2.0 + 6.0
    band = f"M{left_x:g} {band_y:g} C{left_x:g} {HEADBAND_TOP_Y:g} {right_x:g} {HEADBAND_TOP_Y:g} {right_x:g} {band_y:g}"
    live = f"""    <!-- Rosier cheeks. -->{cheeks}
    <!-- The yawn: a cover over the shut beak, the open mouth with a tongue, and the lifted upper beak. -->
    <g class="yawn">
      <ellipse cx="{beak_x:g}" cy="{beak_y + 2:g}" rx="27" ry="25" fill="{FACE_COLOR}"/>
      <ellipse cx="{beak_x:g}" cy="{beak_y - 2 + mouth_ry:g}" rx="18" ry="{mouth_ry:g}" fill="{MOUTH_COLOR}" stroke="{BEAK_EDGE}" stroke-width="4"/>
      <ellipse cx="{beak_x:g}" cy="{beak_y + 2 * mouth_ry - 9:g}" rx="11" ry="7" fill="{TONGUE_COLOR}"/>
      <path d="M{beak_x - 20:g} {beak_y - 11:g} Q{beak_x:g} {beak_y - 22:g} {beak_x + 20:g} {beak_y - 11:g} Q{beak_x + 11:g} {beak_y - 1:g} {beak_x:g} {beak_y:g} Q{beak_x - 11:g} {beak_y - 1:g} {beak_x - 20:g} {beak_y - 11:g} Z" fill="{BEAK_FILL[0]}" stroke="{BEAK_EDGE}" stroke-width="4" stroke-linejoin="round"/>
    </g>
    <!-- Spikes travelling outwards from both ear cups (the right side is the left one mirrored, half a loop later). -->
{trace_group("", "")}{trace_group(" late", mirror)}    <!-- The headset: band over the head, then the ear cups on top of the traces. -->
    <path d="{band}" fill="none" stroke="{HEADSET_DARK}" stroke-width="15" stroke-linecap="round"/>
    <path d="{band}" fill="none" stroke="{HEADSET_LIGHT}" stroke-width="4.5" stroke-linecap="round"/>
{ear_cup(left_x)}{ear_cup(right_x)}"""
    anchor = "  </g></g>\n"
    if text.count(anchor) != 1:
        raise SystemExit("Could not find the end of the penguin group in the logo master.")
    text = text.replace(anchor, live + anchor)

    text = text.replace(
        "The NeuroPyGuiN penguin and neural waveform above the outlined NeuroPyGuiN wordmark.",
        "The NeuroPyGuiN penguin wearing a headset, with neural spikes travelling out of both ear cups, above the outlined NeuroPyGuiN wordmark.",
    )
    return text


def main() -> None:
    svg = build()
    TARGET.write_text(svg, encoding="utf-8", newline="\n")
    print(f"Wrote {TARGET.relative_to(ROOT)} ({len(svg)} bytes, tape loop {LOOP_SECONDS:.2f} s, face cycle {FACE_SECONDS:g} s)")


if __name__ == "__main__":
    main()
