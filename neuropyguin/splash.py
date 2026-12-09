"""The loading screen: the logo with its spike trace running while the app starts.

Why a second process
--------------------
Starting NeuroPyGuiN keeps the main program busy for a while: first the
scientific libraries are imported, then the window with its four tabs is
built. A program that is busy cannot repaint, so a loading picture drawn by
the main program can only stand still.

The loading screen therefore runs in a small helper process of its own. It
only needs Qt, so it is on screen in about a second, long before the main
program has finished importing, and it animates smoothly whatever the main
program is doing.

How the two talk
----------------
* The main program calls :func:`start` as its very first step (see
  ``main.py``) and :func:`close` once its window is on screen.
* The helper holds one end of a pipe. When the main program closes its end
  (or ends for any reason, even a crash) the helper fades out and exits.
* Two backstops make sure a loading screen can never be left behind: the
  helper also watches whether the main program is still alive, and it gives
  up on its own after :data:`MAX_LIFETIME_S`.

If the helper cannot be started, :func:`start` returns False and the caller
shows the old, still splash picture instead. Clicking the loading screen
dismisses it (useful when a start-up message appears underneath).

Run ``python -m neuropyguin.splash`` to look at it on its own (click to close).
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Parameters (edit here)
# ---------------------------------------------------------------------------

#: Largest width of the loading screen in logical pixels, and the largest
#: share of the screen it may take (width and height).
MAX_LOGICAL_WIDTH = 960
SCREEN_SHARE = 0.8

#: Small text under the wordmark, and its colour.
CAPTION = "Loading NeuroPyGuiN..."
CAPTION_COLOR = "#6b7c93"
CAPTION_POINT_SIZE = 10

#: The penguin yawns when loading takes long: first after this many seconds,
#: then again every YAWN_EVERY_S seconds (None for YAWN_AFTER_S = never).
YAWN_AFTER_S: Optional[float] = 10.0
YAWN_EVERY_S = 14.0

#: With the headset look the two traces have room to run far out to the
#: sides here: how far from each ear cup (logo units), and the spike size.
HEADSET_REACH = 370.0
HEADSET_SPIKE_SCALE = 0.85

#: Fade-out time once the main window is up (milliseconds, 0 for none).
FADE_OUT_MS = 220

#: The helper closes itself after this many seconds whatever happens.
MAX_LIFETIME_S = 300.0

#: After asking the helper to close, wait this long before ending it by force.
FORCE_CLOSE_AFTER_S = 2.0

#: Set this environment variable to 1 to start without a loading screen.
DISABLE_ENV = "NEUROPYGUIN_NO_SPLASH"

# ---------------------------------------------------------------------------
# Geometry of the logo SVG (do not edit: a test checks it against the file)
# ---------------------------------------------------------------------------

#: View box of ``neuropyguin-logo.svg``.
LOGO_WIDTH = 1200.0
LOGO_HEIGHT = 720.0

#: Where the 512-unit penguin sits inside that view box.
PENGUIN_OFFSET = (344.0, 26.0)

#: Vertical centre of the caption in logo units (under the wordmark).
CAPTION_Y = 697.0

#: How the penguin is wrapped in the logo SVG (start and end of its group).
_PENGUIN_GROUP_OPEN = '<g transform="translate(344 26)"><g id="penguin">'
_PENGUIN_GROUP_CLOSE = "</g></g>"

_PACKAGE_DIR = Path(__file__).resolve().parent
_LOGO_PATH = _PACKAGE_DIR / "assets" / "neuropyguin-logo.svg"


# ---------------------------------------------------------------------------
# Main program side (no Qt here, so importing this module costs nothing)
# ---------------------------------------------------------------------------

#: The running helper, if any, and whether a start was ever tried.
_PROCESS: Optional[subprocess.Popen] = None
_TRIED = False


def _disabled() -> bool:
    """True when no loading screen should be shown at all."""
    if os.environ.get(DISABLE_ENV) == "1":
        return True
    # Tests and headless runs draw into memory: there is no screen to show it on.
    return os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] in {"offscreen", "minimal"}


def is_running() -> bool:
    """Whether a loading screen started by this program is still up."""
    return _PROCESS is not None and _PROCESS.poll() is None


def start() -> bool:
    """Show the loading screen. Returns True when it is (already) running.

    Only one start is ever attempted per program: if the helper could not be
    started, or ended early, this keeps returning False so the caller falls
    back to the still picture instead of trying again.
    """
    global _PROCESS, _TRIED
    if is_running():
        return True
    if _TRIED or _disabled():
        return False
    _TRIED = True

    root = str(_PACKAGE_DIR.parent)
    env = os.environ.copy()
    # Make "neuropyguin" importable in the helper wherever it is started from.
    env["PYTHONPATH"] = root + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else root
    try:
        _PROCESS = subprocess.Popen(
            [sys.executable, "-m", "neuropyguin.splash", "--parent", str(os.getpid())],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # Never flash a console window for the helper on Windows.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        _PROCESS = None
        return False
    atexit.register(close)
    return True


def _force_close(process: subprocess.Popen) -> None:
    """End a helper that did not leave on its own."""
    try:
        if process.poll() is None:
            process.terminate()
    except Exception:
        pass


def close() -> None:
    """Let the loading screen fade out. Safe to call at any time, any number of times."""
    global _PROCESS
    process, _PROCESS = _PROCESS, None
    if process is None:
        return
    try:
        # Closing our end of the pipe is the signal: the helper fades and exits.
        process.stdin.close()
    except Exception:
        pass
    if process.poll() is None:
        # Backstop for a helper that never saw the signal.
        timer = threading.Timer(FORCE_CLOSE_AFTER_S, _force_close, args=(process,))
        timer.daemon = True
        timer.start()


# ---------------------------------------------------------------------------
# Helper side (everything below runs only in the helper process)
# ---------------------------------------------------------------------------


def _parent_watcher(parent_pid: int):
    """Return a function that says whether the main program is still alive."""
    if parent_pid <= 0:
        return lambda: True
    if sys.platform.startswith("win"):
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        handle = kernel32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
        if not handle:
            return lambda: False  # already gone
        # A process handle becomes "signalled" (wait returns 0) when it ends.
        return lambda: kernel32.WaitForSingleObject(handle, 0) != 0
    # Elsewhere an orphaned process is handed to another parent.
    return lambda: os.getppid() == parent_pid


def _hand_over_focus(parent_pid: int) -> None:
    """Bring the main program's window to the front as the loading screen leaves.

    Windows only lets the program the user is working in move another window
    to the front. While the app loads, that program is this helper (the
    loading screen was the app's only window), so the helper passes the focus
    on. If the user has meanwhile switched to something else, nothing is done:
    the app then opens quietly behind, without interrupting them.
    """
    if parent_pid <= 0 or not sys.platform.startswith("win"):
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32

        def owner_pid(hwnd) -> int:
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            return pid.value

        if owner_pid(user32.GetForegroundWindow()) != os.getpid():
            return  # the user is working elsewhere

        # The main window is the largest visible window of the main program.
        best = {"hwnd": None, "area": 0}

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _lparam):
            if owner_pid(hwnd) == parent_pid and user32.IsWindowVisible(hwnd):
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                area = max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)
                if area > best["area"]:
                    best["hwnd"], best["area"] = hwnd, area
            return True

        user32.EnumWindows(visit, 0)
        if best["hwnd"]:
            user32.SetForegroundWindow(best["hwnd"])
    except Exception:
        pass  # focus is a courtesy, never a reason to fail


def _wait_for_pipe_end(closed: threading.Event) -> None:
    """Block until the main program closes its end of the pipe, then flag it."""
    stream = sys.stdin
    if stream is None:
        return  # no pipe (started by hand): the other backstops apply
    try:
        reader = getattr(stream, "buffer", stream)
        while reader.read(1024):
            pass
    except Exception:
        return
    closed.set()


def _helper_main(argv: Optional[list] = None) -> int:
    """Show the animated loading screen until told to go."""
    import argparse

    parser = argparse.ArgumentParser(description="NeuroPyGuiN loading screen")
    parser.add_argument("--parent", type=int, default=0, help="process id of the main program")
    args = parser.parse_args(argv)

    from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

    from neuropyguin.animated_logo import (
        FRAME_INTERVAL_MS,
        HEADSET,
        VIEW_BOX,
        SpikeTrace,
        make_headset_tapes,
        paint_headset,
        eye_openness,
        paint_face,
        paint_trace,
        apply_breath,
        penguin_pixmap,
        strip_static_trace,
        yawn_amount,
    )

    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("NeuroPyGuiN")
    app.setFont(QtGui.QFont("Segoe UI", 10))

    # The same switch as View > Animate logo in the app (read only).
    settings = QtCore.QSettings("NeuroPyGuiN", "NeuroPyGuiN")
    animated = bool(settings.value("ui/animate_logo", True, type=bool))

    try:
        svg_text, live = strip_static_trace(_LOGO_PATH.read_text(encoding="utf-8"))
    except OSError:
        return 1
    # Take the penguin out of the background picture, so it can be drawn on
    # its own and breathe while the wordmark stays still. If the master's
    # layout ever changes, the penguin simply stays in the background.
    separate_penguin = False
    group_start = svg_text.find(_PENGUIN_GROUP_OPEN)
    group_end = svg_text.find(_PENGUIN_GROUP_CLOSE, group_start)
    if live and group_start >= 0 and group_end >= 0:
        svg_text = svg_text[:group_start] + svg_text[group_end + len(_PENGUIN_GROUP_CLOSE):]
        separate_penguin = True
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg_text.encode("utf-8")))
    if not renderer.isValid():
        return 1

    parent_alive = _parent_watcher(args.parent)
    pipe_closed = threading.Event()
    threading.Thread(target=_wait_for_pipe_end, args=(pipe_closed,), daemon=True).start()

    class LoadingScreen(QtWidgets.QWidget):
        """A frameless card: the logo, drawn once, with the live trace on top."""

        def __init__(self) -> None:
            super().__init__(
                None,
                QtCore.Qt.SplashScreen                 # no taskbar button
                | QtCore.Qt.FramelessWindowHint,
                # Deliberately not "always on top": click any other window and
                # the loading screen goes behind it, so it never blocks work.
            )
            self.setWindowTitle("NeuroPyGuiN")
            self.setAttribute(QtCore.Qt.WA_TranslucentBackground)   # rounded corners
            self.setCursor(QtCore.Qt.PointingHandCursor)

            # Size: as large as the old splash, within the screen.
            screen = QtGui.QGuiApplication.primaryScreen()
            available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1200, 800)
            size = QtCore.QSizeF(LOGO_WIDTH, LOGO_HEIGHT).scaled(
                min(MAX_LOGICAL_WIDTH, available.width() * SCREEN_SHARE),
                available.height() * SCREEN_SHARE,
                QtCore.Qt.KeepAspectRatio,
            ).toSize()
            self.setFixedSize(size)
            self.move(available.center() - QtCore.QPoint(size.width() // 2, size.height() // 2))

            # The logo without its trace, rendered once at the screen's pixel density.
            ratio = self.devicePixelRatioF()
            self._logo = QtGui.QPixmap(round(size.width() * ratio), round(size.height() * ratio))
            self._logo.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(self._logo)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            renderer.render(painter)
            painter.end()

            self._trace = SpikeTrace()
            self._tapes = make_headset_tapes()
            self._phase = 0.0                 # seconds of recording shown
            self._age = 0.0                   # seconds since the screen appeared
            self._fading_for = -1.0           # milliseconds into the fade, -1 = not fading
            self._ticks = 0
            self._clock = QtCore.QElapsedTimer()
            self._clock.start()
            self._timer = QtCore.QTimer(self)
            self._timer.setInterval(FRAME_INTERVAL_MS)
            self._timer.timeout.connect(self._tick)
            self._timer.start()

        def _tick(self) -> None:
            """Advance the recording and check whether it is time to go."""
            elapsed_ms = self._clock.restart()
            self._age += elapsed_ms / 1000.0
            self._ticks += 1

            # Reasons to leave: the signal, a vanished main program, old age.
            if self._fading_for < 0.0:
                if pipe_closed.is_set():
                    self._fading_for = 0.0
                    _hand_over_focus(args.parent)
                elif self._age > MAX_LIFETIME_S or (self._ticks % 12 == 0 and not parent_alive()):
                    app.quit()
                    return
            else:
                self._fading_for += elapsed_ms
                if FADE_OUT_MS <= 0 or self._fading_for >= FADE_OUT_MS:
                    app.quit()
                    return
                self.setWindowOpacity(1.0 - self._fading_for / FADE_OUT_MS)

            if animated and live:
                # After a hiccup carry on smoothly instead of jumping ahead.
                self._phase += min(elapsed_ms / 1000.0, 0.1)
                self.update()

        def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt override
            app.quit()

        def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt override
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            painter.drawPixmap(QtCore.QRectF(self.rect()), self._logo, QtCore.QRectF(self._logo.rect()))

            scale = self.width() / LOGO_WIDTH

            # The caption, in ordinary text size whatever the scale.
            font = QtGui.QFont(self.font())
            font.setPointSize(CAPTION_POINT_SIZE)
            painter.setFont(font)
            painter.setPen(QtGui.QColor(CAPTION_COLOR))
            band = QtCore.QRectF(0.0, CAPTION_Y * scale - 14.0, self.width(), 28.0)
            painter.drawText(band, QtCore.Qt.AlignCenter, CAPTION)

            if live:
                # Into the penguin's own 512-unit coordinates.
                painter.scale(scale, scale)
                painter.translate(*PENGUIN_OFFSET)
                if separate_penguin:
                    apply_breath(painter, self._phase, 1.0)
                    penguin, _ok = penguin_pixmap(max(1, round(VIEW_BOX * scale * self.devicePixelRatioF())))
                    painter.drawPixmap(
                        QtCore.QRectF(0.0, 0.0, VIEW_BOX, VIEW_BOX), penguin, QtCore.QRectF(penguin.rect())
                    )
                paint_face(
                    painter,
                    eye_openness(self._phase),
                    yawn_amount(self._phase, YAWN_AFTER_S, YAWN_EVERY_S),
                )
                if HEADSET:
                    paint_headset(
                        painter, self._tapes[0], self._tapes[1], self._phase,
                        reach=HEADSET_REACH, scale=HEADSET_SPIKE_SCALE,
                    )
                else:
                    painter.setClipRect(QtCore.QRectF(0.0, 0.0, VIEW_BOX, VIEW_BOX))
                    paint_trace(painter, self._trace, self._phase)
            painter.end()

    screen_widget = LoadingScreen()
    screen_widget.show()
    if args.parent > 0 and sys.platform.startswith("win"):
        try:
            # Let the main program bring its own window forward when it is ready.
            import ctypes

            ctypes.windll.user32.AllowSetForegroundWindow(args.parent)
        except Exception:
            pass
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(_helper_main())
