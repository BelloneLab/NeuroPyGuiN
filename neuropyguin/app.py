"""Application entry point for NeuroPyGuiN.

Wires together the four workflow tabs (Preprocessing, Curation, Post
Processing, Histology) inside a single PySide6 main window, installs a few
process-wide safety nets (a Qt message filter and a global excepthook), and
drives a clean shutdown that terminates child processes and thread pools.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets


_KNOWN_QT_WARNING_SNIPPETS = (
    "unique connections require a pointer to member function of a QObject subclass",
)
_PREVIOUS_QT_MESSAGE_HANDLER = None
_QT_MODE_LABELS = {
    QtCore.QtMsgType.QtDebugMsg: "qt.debug",
    QtCore.QtMsgType.QtInfoMsg: "qt.info",
    QtCore.QtMsgType.QtWarningMsg: "qt.warning",
    QtCore.QtMsgType.QtCriticalMsg: "qt.critical",
    QtCore.QtMsgType.QtFatalMsg: "qt.fatal",
}


def _qt_message_filter(mode, context, message) -> None:
    """Drop a known-harmless Qt warning, otherwise pass the message through.

    Suppresses the noisy "unique connections require a pointer to member
    function" warning and forwards everything else to the previous handler (if
    any) or to stdout/stderr with a severity label.
    """
    text = str(message)
    if any(snippet in text for snippet in _KNOWN_QT_WARNING_SNIPPETS):
        return
    if _PREVIOUS_QT_MESSAGE_HANDLER is not None:
        _PREVIOUS_QT_MESSAGE_HANDLER(mode, context, message)
        return
    label = _QT_MODE_LABELS.get(mode, "qt")
    stream = sys.stderr if mode != QtCore.QtMsgType.QtDebugMsg else sys.stdout
    print(f"{label}: {text}", file=stream)


def _install_qt_message_filter() -> None:
    """Install the Qt message filter once, remembering the prior handler."""
    global _PREVIOUS_QT_MESSAGE_HANDLER
    if _PREVIOUS_QT_MESSAGE_HANDLER is None:
        _PREVIOUS_QT_MESSAGE_HANDLER = QtCore.qInstallMessageHandler(_qt_message_filter)


_EXCEPTHOOK_BUSY = False


def _install_global_excepthook() -> None:
    """Keep the GUI alive when an exception escapes a Qt slot.

    PySide6 turns an unhandled Python exception raised inside a slot (a button
    handler, a queued ``finished`` signal, a paint event) into a fatal
    ``qFatal()`` abort: the whole window vanishes with no dialog. Routing those
    exceptions through a custom ``sys.excepthook`` logs the traceback and shows a
    non-fatal dialog instead, so a single bad action (e.g. histology auto-align on
    a degenerate slice) no longer kills the running session.
    """
    import traceback

    previous_hook = sys.excepthook

    def _show_error_dialog(title: str, detail: str) -> None:
        global _EXCEPTHOOK_BUSY
        app = QtWidgets.QApplication.instance()
        if app is None or _EXCEPTHOOK_BUSY:
            return
        _EXCEPTHOOK_BUSY = True
        try:
            box = QtWidgets.QMessageBox(
                QtWidgets.QMessageBox.Icon.Critical, "Unexpected error", title,
            )
            box.setInformativeText(
                "The action could not be completed, but the application is still running."
            )
            box.setDetailedText(detail)
            box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Ok)
            box.exec()
        except Exception:
            pass
        finally:
            _EXCEPTHOOK_BUSY = False

    def _hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            previous_hook(exc_type, exc_value, exc_tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(text, file=sys.stderr)
        # Defer the dialog to the next event-loop tick. Showing a modal dialog
        # synchronously here would run a nested event loop inside the failing
        # call stack (e.g. a paint event), which can re-enter and crash. A
        # single-shot timer lets the current stack unwind first.
        try:
            QtCore.QTimer.singleShot(
                0, lambda: _show_error_dialog(f"{exc_type.__name__}: {exc_value}", text)
            )
        except Exception:
            pass

    sys.excepthook = _hook


_install_qt_message_filter()
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
import pyqtgraph as pg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from neuropyguin.side_nav import SideNavStack
    from neuropyguin.tabs.curation_tab import CurationTab
    from neuropyguin.tabs.postprocessing_tab import PostProcessingTab
    from neuropyguin.tabs.preprocessing_tab import PreprocessingTab
    from neuropyguin.tabs.histology_tab import HistologyTab
    from neuropyguin.processes import terminate_child_processes
    from neuropyguin.styles import build_app_palette, build_app_qss
else:
    from .side_nav import SideNavStack
    from .tabs.curation_tab import CurationTab
    from .tabs.postprocessing_tab import PostProcessingTab
    from .tabs.preprocessing_tab import PreprocessingTab
    from .tabs.histology_tab import HistologyTab
    from .processes import terminate_child_processes
    from .styles import build_app_palette, build_app_qss


def _import_diagnostics():
    """Import the doctor modules, working both as a package and as a script.

    Kept lazy so the (slow) dependency probing is only pulled in when the
    diagnostics are actually requested.
    """
    if __package__ in (None, ""):
        from neuropyguin import doctor as doctor_module
        from neuropyguin.doctor_dialog import DiagnosticsWorker, DoctorDialog
    else:
        from . import doctor as doctor_module
        from .doctor_dialog import DiagnosticsWorker, DoctorDialog
    return doctor_module, DoctorDialog, DiagnosticsWorker


TAB_TITLES = ["Preprocessing", "Curation", "Post Processing", "Histology"]
STARTUP_TAB_OPTIONS = ["Last Used", *TAB_TITLES]
PLOT_THEME_OPTIONS = ["Light", "Dark"]
ASSET_DIR = Path(__file__).resolve().parent / "assets"
SMALL_APP_ICON_PATH = ASSET_DIR / "neuropyguin-icon.svg"
# The same icon as a multi-size Windows .ico (made by install/prepare_icon.py).
WINDOWS_APP_ICON_PATH = ASSET_DIR / "neuropyguin.ico"
BIG_SPLASH_IMAGE_PATH = ASSET_DIR / "neuropyguin-logo.svg"
WINDOWS_APP_ID = "BelloneLab.NeuroPyGuiN"

# Header row (logo and name left of the tabs, action search right of them).
HEADER_LOGO_SIZE = 40                    # side of the animated mark, pixels
HEADER_BRAND_MARGINS = (14, 6, 22, 4)    # left, top, right, bottom around logo + name
HEADER_SEARCH_MARGINS = (12, 6, 14, 4)   # same, around the "Find an action" button


def _load_app_icon() -> QtGui.QIcon:
    """The window and taskbar icon.

    On Windows the multi-size .ico is used: the Windows 11 taskbar showed its
    generic program icon for windows whose icon came from the SVG, and the
    penguin with the .ico. Elsewhere the SVG stays, sharp at every size.
    """
    if sys.platform.startswith("win") and WINDOWS_APP_ICON_PATH.is_file():
        icon = QtGui.QIcon(str(WINDOWS_APP_ICON_PATH))
        if not icon.isNull():
            return icon
    if not SMALL_APP_ICON_PATH.is_file():
        return QtGui.QIcon()
    return QtGui.QIcon(str(SMALL_APP_ICON_PATH))


def _load_splash_pixmap() -> QtGui.QPixmap:
    """Render the vector logo directly at the display's physical pixel density."""
    from PySide6 import QtSvg

    renderer = QtSvg.QSvgRenderer(str(BIG_SPLASH_IMAGE_PATH))
    if not renderer.isValid():
        return QtGui.QPixmap()
    screen = QtGui.QGuiApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen else 1.0
    available = screen.availableGeometry().size() if screen else QtCore.QSize(1200, 800)
    logical_size = renderer.defaultSize().scaled(
        min(960, int(available.width() * 0.8)),
        int(available.height() * 0.8),
        QtCore.Qt.KeepAspectRatio,
    )
    pixmap = QtGui.QPixmap(round(logical_size.width() * ratio), round(logical_size.height() * ratio))
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


#: When to hand Windows the window icon again after the window appears (ms).
TASKBAR_ICON_REFRESH_MS = (0, 1500, 6000)


def _keep_taskbar_icon(window: QtWidgets.QWidget) -> None:
    """Give Windows the window icon again once the app has settled.

    On Windows 11 the taskbar button of this app showed the generic program
    icon although the window carried the right one. Setting the icon again
    after the window is up makes Windows refresh the button (measured:
    generic icon without this, the penguin with it). Why the first icon is
    ignored is not established; a late answer from the busy app is one guess.
    """
    if not sys.platform.startswith("win"):
        return

    def refresh() -> None:
        icon = _load_app_icon()
        if not icon.isNull():
            window.setWindowIcon(icon)

    for delay in TASKBAR_ICON_REFRESH_MS:
        QtCore.QTimer.singleShot(delay, window, refresh)


def _set_windows_taskbar_app_id() -> None:
    """Group the app under its own Windows taskbar identity (no-op elsewhere)."""
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
    except Exception:
        pass


class PreferencesDialog(QtWidgets.QDialog):
    """Modal Settings dialog for theme, plot grid, startup tab, and geometry.

    Holds no persistence logic of its own: it presents the current values and
    exposes the edited ones through ``values()`` for the caller to store.
    """

    def __init__(
        self,
        theme: str,
        show_grid: bool,
        startup_tab: str,
        remember_geometry: bool,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("compactDialog", True)
        self.setWindowTitle("Settings")
        self.resize(720, 420)

        main = QtWidgets.QVBoxLayout(self)
        self.cb_theme = QtWidgets.QComboBox()
        self.cb_theme.addItems(["Light", "Dark"])
        idx = self.cb_theme.findText(str(theme))
        self.cb_theme.setCurrentIndex(idx if idx >= 0 else 0)
        self.cb_theme.setMaximumWidth(140)

        self.ck_grid = QtWidgets.QCheckBox("Show plot grid by default")
        self.ck_grid.setChecked(bool(show_grid))

        self.cb_startup_tab = QtWidgets.QComboBox()
        self.cb_startup_tab.addItems(STARTUP_TAB_OPTIONS)
        startup_value = str(startup_tab) if str(startup_tab) in STARTUP_TAB_OPTIONS else STARTUP_TAB_OPTIONS[0]
        self.cb_startup_tab.setCurrentText(startup_value)
        self.cb_startup_tab.setMaximumWidth(180)

        self.ck_remember_geometry = QtWidgets.QCheckBox("Remember window size and position")
        self.ck_remember_geometry.setChecked(bool(remember_geometry))

        note = QtWidgets.QLabel(
            "These settings apply globally. Folder history and recents can be cleared from File."
        )
        note.setObjectName("SectionHint")
        note.setWordWrap(True)
        main.addWidget(note)

        sections = SideNavStack(
            "Settings",
            "Switch sections from the left instead of scrolling through one long page.",
        )
        main.addWidget(sections, 1)

        def _new_page() -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(12)
            return page, layout

        appearance_page, appearance_layout = _new_page()
        appearance_box = QtWidgets.QGroupBox("Appearance")
        appearance_box.setProperty("settingsSection", True)
        appearance_form = QtWidgets.QFormLayout(appearance_box)
        appearance_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldsStayAtSizeHint)
        appearance_form.setFormAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        appearance_form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        appearance_form.setHorizontalSpacing(14)
        appearance_form.setVerticalSpacing(10)
        appearance_form.addRow("Theme", self.cb_theme)
        appearance_form.addRow("Plot grid", self.ck_grid)
        appearance_layout.addWidget(appearance_box)
        appearance_layout.addStretch(1)
        sections.add_page("Appearance", appearance_page)

        startup_page, startup_layout = _new_page()
        startup_box = QtWidgets.QGroupBox("Startup and layout")
        startup_box.setProperty("settingsSection", True)
        startup_form = QtWidgets.QFormLayout(startup_box)
        startup_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldsStayAtSizeHint)
        startup_form.setFormAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        startup_form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        startup_form.setHorizontalSpacing(14)
        startup_form.setVerticalSpacing(10)
        startup_form.addRow("Startup page", self.cb_startup_tab)
        startup_form.addRow("Window layout", self.ck_remember_geometry)
        startup_layout.addWidget(startup_box)
        startup_layout.addStretch(1)
        sections.add_page("Startup", startup_page)

        sections.setCurrentIndex(0)
        self.sections = sections

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        footer = QtWidgets.QHBoxLayout()
        btn_defaults = QtWidgets.QPushButton("Restore Defaults")
        btn_defaults.clicked.connect(self._restore_defaults)
        footer.addWidget(btn_defaults)
        footer.addStretch(1)
        footer.addWidget(btns)
        main.addLayout(footer)

    def _restore_defaults(self) -> None:
        self.cb_theme.setCurrentText("Light")
        self.ck_grid.setChecked(True)
        self.cb_startup_tab.setCurrentText("Last Used")
        self.ck_remember_geometry.setChecked(True)

    def values(self) -> dict[str, object]:
        """Return the currently selected settings as a plain dict."""
        return {
            "theme": self.cb_theme.currentText(),
            "show_grid": bool(self.ck_grid.isChecked()),
            "startup_tab": self.cb_startup_tab.currentText(),
            "remember_geometry": bool(self.ck_remember_geometry.isChecked()),
        }


class NeuroPyGuiNMainWindow(QtWidgets.QMainWindow):
    """Top-level window hosting the four workflow tabs and the menu bar.

    Owns the QSettings store, the plot theme/grid preferences, the bottom
    busy-indicator timer, and the shutdown sequence that stops background work
    on close.
    """

    def __init__(self) -> None:
        super().__init__()
        self._shutdown_started = False
        self.setWindowTitle("NeuroPyGuiN")
        app_icon = _load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.setMinimumSize(1000, 640)
        self._set_startup_geometry()

        thread_pool = QtCore.QThreadPool.globalInstance()
        self.settings = QtCore.QSettings("NeuroPyGuiN", "NeuroPyGuiN")
        self._plot_theme = "Light"
        self._plot_grid = True
        self._apply_application_theme(str(self.settings.value("plot/theme", "Light")))

        # First-launch dependency self-check. The "pending" flag is written before
        # the tabs exist so the Preprocessing tab can skip its own missing-tool
        # prompt and let the diagnostics dialog, which covers the same tools plus
        # everything else, speak first instead of stacking two dialogs.
        self._doctor_first_run = not bool(
            self.settings.value("doctor/first_run_done", False, type=bool)
        )
        if self._doctor_first_run:
            self.settings.setValue("doctor/first_run_pending", True)
            self.settings.sync()

        tabs = QtWidgets.QTabWidget()
        # Not document mode: that mode rules a line across the whole header row.
        tabs.setDocumentMode(False)
        tabs.tabBar().setDrawBase(False)
        self.pre_tab = PreprocessingTab(thread_pool)
        self.cur_tab = CurationTab(thread_pool)
        self.post_tab = PostProcessingTab(thread_pool)
        self.hist_tab = HistologyTab(thread_pool)
        for t in [self.pre_tab, self.cur_tab, self.post_tab, self.hist_tab]:
            t.setMinimumSize(0, 0)
            t.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        tabs.setMinimumSize(0, 0)
        tabs.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        for title, widget in zip(TAB_TITLES, [self.pre_tab, self.cur_tab, self.post_tab, self.hist_tab]):
            tabs.addTab(widget, title)
        self.tabs = tabs

        self._build_actions()
        self._build_menu_bar()
        self._build_workspace_header()

        self.pre_tab.openCurationRequested.connect(self._open_curation)
        self.pre_tab.openPostProcessingRequested.connect(self._open_postprocessing)
        self.pre_tab.openHistologyRequested.connect(self._open_histology)
        self.pre_tab.saveSettingsFileRequested.connect(self._export_settings_file)
        self.pre_tab.loadSettingsFileRequested.connect(self._load_settings_file)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self.setCentralWidget(tabs)
        status = self.statusBar()
        status.setSizeGripEnabled(False)
        self.bottom_busy = QtWidgets.QProgressBar()
        self.bottom_busy.setTextVisible(False)
        self.bottom_busy.setFixedHeight(5)
        self.bottom_busy.setMaximumWidth(100000)
        self.bottom_busy.setRange(0, 100)
        self.bottom_busy.setValue(0)
        self.bottom_busy.hide()
        status.addPermanentWidget(self.bottom_busy, 1)
        self.busy_timer = QtCore.QTimer(self)
        self.busy_timer.setInterval(120)
        self.busy_timer.timeout.connect(self._refresh_bottom_busy)
        self.busy_timer.start()

        self._restore_plot_preferences()
        self._restore_initial_tab()
        self._restore_window_state()
        self._apply_plot_preferences()
        self._update_action_states()
        # Let the window paint before the (import-heavy) dependency probing starts.
        QtCore.QTimer.singleShot(400, self._maybe_run_startup_doctor)

    def _build_actions(self) -> None:
        self.act_add_ap_files = self.pre_tab.act_add_files
        self.act_add_ap_files.setText("Add AP files...")
        self.act_add_ap_files.setShortcut(QtGui.QKeySequence.Open)

        self.act_add_folder = self.pre_tab.act_add_folder
        self.act_add_folder.setText("Add folder...")
        self.act_add_folder.setShortcut("Ctrl+Shift+O")

        self.act_scan_raw_root = self.pre_tab.act_scan_raw_root
        self.act_scan_raw_root.setText("Scan raw data folder...")
        self.act_clear_queue = self.pre_tab.act_clear_queue

        self.act_set_curation_folder = QtGui.QAction("Set Curation Folder...", self)
        self.act_set_curation_folder.setShortcut("Ctrl+Shift+C")
        self.act_set_curation_folder.triggered.connect(self._pick_curation_folder)

        self.act_open_post_folder = QtGui.QAction("Open Post Processing Folder...", self)
        self.act_open_post_folder.setShortcut("Ctrl+Shift+P")
        self.act_open_post_folder.triggered.connect(self._pick_postprocessing_folder)

        self.act_export_current = QtGui.QAction("Export Current Plot Data...", self)
        self.act_export_current.setShortcut("Ctrl+E")
        self.act_export_current.triggered.connect(self._export_current_plotted_data)

        self.act_save_bombcell = QtGui.QAction("Save Bombcell Labels...", self)
        self.act_save_bombcell.triggered.connect(self._save_bombcell_labels)

        self.act_export_units = QtGui.QAction("Export Units to H5...", self)
        self.act_export_units.triggered.connect(self._export_units_h5)

        self.act_save_settings = QtGui.QAction("Save as Default Settings", self)
        self.act_save_settings.setShortcut(QtGui.QKeySequence.Save)
        self.act_save_settings.triggered.connect(self._save_settings)

        self.act_export_settings_file = QtGui.QAction("Export Settings Preset...", self)
        self.act_export_settings_file.triggered.connect(self._export_settings_file)

        self.act_load_settings_file = QtGui.QAction("Import Settings Preset...", self)
        self.act_load_settings_file.triggered.connect(self._load_settings_file)

        self.act_settings = QtGui.QAction("Application Settings...", self)
        self.act_settings.setShortcut("Ctrl+,")
        self.act_settings.triggered.connect(self._open_settings_dialog)

        self.act_clear_history = QtGui.QAction("Clear Recent Locations and Completed History...", self)
        self.act_clear_history.triggered.connect(self._clear_folder_history)

        self.act_exit = QtGui.QAction("Exit", self)
        self.act_exit.setShortcut(QtGui.QKeySequence.Quit)
        self.act_exit.triggered.connect(self.close)

        self.act_tab_pre = QtGui.QAction("Preprocessing", self)
        self.act_tab_pre.setShortcut("Ctrl+1")
        self.act_tab_pre.triggered.connect(lambda: self.tabs.setCurrentWidget(self.pre_tab))

        self.act_tab_cur = QtGui.QAction("Curation", self)
        self.act_tab_cur.setShortcut("Ctrl+2")
        self.act_tab_cur.triggered.connect(lambda: self.tabs.setCurrentWidget(self.cur_tab))

        self.act_tab_post = QtGui.QAction("Post Processing", self)
        self.act_tab_post.setShortcut("Ctrl+3")
        self.act_tab_post.triggered.connect(lambda: self.tabs.setCurrentWidget(self.post_tab))

        self.act_tab_hist = QtGui.QAction("Histology", self)
        self.act_tab_hist.setShortcut("Ctrl+4")
        self.act_tab_hist.triggered.connect(lambda: self.tabs.setCurrentWidget(self.hist_tab))

        self.theme_group = QtGui.QActionGroup(self)
        self.theme_group.setExclusive(True)

        self.act_theme_light = QtGui.QAction("Light", self)
        self.act_theme_light.setCheckable(True)
        self.act_theme_light.triggered.connect(lambda checked=False: self._set_plot_preferences(theme="Light"))
        self.theme_group.addAction(self.act_theme_light)

        self.act_theme_dark = QtGui.QAction("Dark", self)
        self.act_theme_dark.setCheckable(True)
        self.act_theme_dark.triggered.connect(lambda checked=False: self._set_plot_preferences(theme="Dark"))
        self.theme_group.addAction(self.act_theme_dark)

        self.act_show_grid = QtGui.QAction("Show Grid", self)
        self.act_show_grid.setCheckable(True)
        self.act_show_grid.triggered.connect(self._set_plot_preferences)

        self.act_doctor = QtGui.QAction("Run Diagnostics...", self)
        self.act_doctor.setShortcut("Ctrl+Shift+D")
        self.act_doctor.setStatusTip(
            "Check every Python package, bundled toolbox, GPU runtime, and external tool the app needs."
        )
        self.act_doctor.triggered.connect(lambda checked=False: self._open_doctor())

        self.act_help_settings = QtGui.QAction("Settings Help", self)
        self.act_help_settings.setShortcut(QtGui.QKeySequence.HelpContents)
        self.act_help_settings.triggered.connect(self._show_settings_help)

        self.act_about = QtGui.QAction("About NeuroPyGuiN", self)
        self.act_about.triggered.connect(self._show_about)

    def _build_workspace_header(self) -> None:
        """Put the brand and the action search on the same row as the tabs.

        The logo and name sit in the tab row's left corner and the search
        button in its right corner, so the header costs no row of its own.
        """
        # The mark with a live spike trace (View > Animate logo switches the
        # motion off; it then shows the static logo).
        from neuropyguin.animated_logo import AnimatedLogo

        brand_box = QtWidgets.QWidget(self.tabs)
        brand_box.setObjectName("WorkspaceBrandBox")
        brand_row = QtWidgets.QHBoxLayout(brand_box)
        brand_row.setContentsMargins(*HEADER_BRAND_MARGINS)
        brand_row.setSpacing(10)
        self.brand_logo = AnimatedLogo(HEADER_LOGO_SIZE, brand_box, animated=self._logo_animation_enabled())
        brand_row.addWidget(self.brand_logo)
        brand = QtWidgets.QLabel("NeuroPyGuiN")
        brand.setObjectName("WorkspaceBrand")
        brand_row.addWidget(brand)
        self.tabs.setCornerWidget(brand_box, QtCore.Qt.TopLeftCorner)

        search_box = QtWidgets.QWidget(self.tabs)
        search_box.setObjectName("WorkspaceSearchBox")
        search_row = QtWidgets.QHBoxLayout(search_box)
        search_row.setContentsMargins(*HEADER_SEARCH_MARGINS)
        search = QtWidgets.QPushButton("Find an action   Ctrl+K")
        search.setProperty("role", "secondary")
        search.clicked.connect(self._open_command_palette)
        search_row.addWidget(search)
        self.tabs.setCornerWidget(search_box, QtCore.Qt.TopRightCorner)

        self.act_find_action = QtGui.QAction("Find an action...", self)
        self.act_find_action.setShortcut("Ctrl+K")
        self.act_find_action.triggered.connect(self._open_command_palette)
        self.addAction(self.act_find_action)

    def _open_command_palette(self) -> None:
        """Build fresh entries so unavailable actions never appear actionable."""
        from neuropyguin.command_palette import CommandPalette
        entries = []
        seen = set()
        for action in self.findChildren(QtGui.QAction):
            label = action.text().replace("&", "").strip()
            if not label or label in seen or action.isSeparator() or action.menu() is not None:
                continue
            if action is self.act_find_action or not action.isEnabled() or not action.isVisible():
                continue
            seen.add(label)
            entries.append((label, action.shortcut().toString() or "Command", action.trigger))
        pages = self.post_tab.analysis_tabs
        if isinstance(pages, QtWidgets.QTabWidget):
            for index in range(pages.count()):
                def open_page(i=index):
                    self.tabs.setCurrentWidget(self.post_tab)
                    pages.setCurrentIndex(i)
                entries.append((pages.tabToolTip(index) or pages.tabText(index), "Postprocessing analysis", open_page))
        CommandPalette(self, entries).exec()

    def _build_menu_bar(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        queue_menu = file_menu.addMenu("&Queue")
        queue_menu.addAction(self.act_add_ap_files)
        queue_menu.addAction(self.act_add_folder)
        queue_menu.addAction(self.act_scan_raw_root)
        file_menu.addSeparator()
        recent_files = queue_menu.addMenu("Recent AP files")
        recent_files.aboutToShow.connect(
            lambda: self.pre_tab._populate_recent_menu(recent_files, "recent_files", "AP file")
        )
        recent_folders = queue_menu.addMenu("Recent folders")
        recent_folders.aboutToShow.connect(
            lambda: self.pre_tab._populate_recent_menu(recent_folders, "recent_folders", "folder")
        )
        queue_menu.addSeparator()
        queue_menu.addAction(self.act_clear_queue)

        paths_menu = file_menu.addMenu("Open workspace folder")
        paths_menu.addAction(self.act_set_curation_folder)
        paths_menu.addAction(self.act_open_post_folder)
        file_menu.addSeparator()
        export_menu = file_menu.addMenu("&Export")
        export_menu.addAction(self.act_export_current)
        export_menu.addAction(self.act_save_bombcell)
        export_menu.addAction(self.act_export_units)
        settings_menu = file_menu.addMenu("Settings and &presets")
        settings_menu.addAction(self.act_save_settings)
        settings_menu.addAction(self.act_export_settings_file)
        settings_menu.addAction(self.act_load_settings_file)
        file_menu.addSeparator()
        file_menu.addAction(self.act_settings)
        file_menu.addAction(self.act_clear_history)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.act_tab_pre)
        view_menu.addAction(self.act_tab_cur)
        view_menu.addAction(self.act_tab_post)
        view_menu.addAction(self.act_tab_hist)
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("Theme")
        theme_menu.addAction(self.act_theme_light)
        theme_menu.addAction(self.act_theme_dark)
        view_menu.addAction(self.act_show_grid)
        self.act_animate_logo = QtGui.QAction("Animate logo", self)
        self.act_animate_logo.setCheckable(True)
        self.act_animate_logo.setChecked(self._logo_animation_enabled())
        self.act_animate_logo.setStatusTip("Let the spike trace in the header logo scroll like a live recording.")
        self.act_animate_logo.toggled.connect(self._set_logo_animation)
        view_menu.addAction(self.act_animate_logo)

        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(self.act_doctor)
        help_menu.addSeparator()
        help_menu.addAction(self.act_help_settings)
        help_menu.addAction(self.act_about)

    def _set_startup_geometry(self) -> None:
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is None:
            self.resize(1680, 1020)
            return
        avail = screen.availableGeometry()
        w = min(avail.width(), max(1000, int(avail.width() * 0.96)))
        h = min(avail.height(), max(640, int(avail.height() * 0.94)))
        self.resize(w, h)

    def _restore_initial_tab(self) -> None:
        pref = str(self.settings.value("ui/startup_tab", "Last Used"))
        if pref == "Last Used":
            idx = int(self.settings.value("ui/last_tab_index", 0))
        else:
            idx = TAB_TITLES.index(pref) if pref in TAB_TITLES else 0
        idx = max(0, min(len(TAB_TITLES) - 1, idx))
        self.tabs.setCurrentIndex(idx)

    def _restore_window_state(self) -> None:
        remember = bool(self.settings.value("ui/remember_geometry", True, type=bool))
        if not remember:
            return
        geom = self.settings.value("ui/geometry")
        if isinstance(geom, QtCore.QByteArray) and not geom.isEmpty():
            self.restoreGeometry(geom)
        state = self.settings.value("ui/window_state")
        if isinstance(state, QtCore.QByteArray) and not state.isEmpty():
            self.restoreState(state)

    def _persist_window_state(self) -> None:
        remember = bool(self.settings.value("ui/remember_geometry", True, type=bool))
        if remember:
            self.settings.setValue("ui/geometry", self.saveGeometry())
            self.settings.setValue("ui/window_state", self.saveState())
        else:
            self.settings.remove("ui/geometry")
            self.settings.remove("ui/window_state")

    def _open_curation(self, folders) -> None:
        if isinstance(folders, str):
            targets = [folders]
        else:
            targets = [str(folder).strip() for folder in list(folders or []) if str(folder).strip()]
        if not targets:
            return
        if len(targets) == 1:
            self.cur_tab.open_ks_folder(targets[0])
        else:
            self.cur_tab.set_ks_folders(targets)
            if hasattr(self.cur_tab, "show_phy_page"):
                self.cur_tab.show_phy_page()
        self.tabs.setCurrentWidget(self.cur_tab)

    def _open_postprocessing(self, folder: str) -> None:
        self.post_tab.open_ks_folder(folder)
        self.tabs.setCurrentWidget(self.post_tab)

    def _open_histology(self, ks_folder: str) -> None:
        self.tabs.setCurrentWidget(self.hist_tab)
        self.hist_tab.setup_from_ks_folder(ks_folder)

    def _restore_plot_preferences(self) -> None:
        theme = str(self.settings.value("plot/theme", "Light"))
        grid = bool(self.settings.value("plot/grid", True, type=bool))
        self._set_plot_preferences(theme=theme, grid=grid, apply=False)

    def _apply_application_theme(self, theme: str) -> None:
        app = QtWidgets.QApplication.instance()
        if app is None:
            return
        app.setPalette(build_app_palette(theme))
        app.setStyleSheet(build_app_qss(theme))

    def _set_plot_preferences(
        self,
        checked: bool | None = None,
        *,
        theme: str | None = None,
        grid: bool | None = None,
        apply: bool = True,
    ) -> None:
        if theme is not None:
            theme_value = str(theme)
            self._plot_theme = theme_value if theme_value in PLOT_THEME_OPTIONS else PLOT_THEME_OPTIONS[0]
        if grid is not None:
            self._plot_grid = bool(grid)
        elif checked is not None:
            self._plot_grid = bool(checked)
        if apply:
            self._apply_plot_preferences()
        else:
            self._sync_menu_controls()

    def _sync_menu_controls(self) -> None:
        theme = self._plot_theme
        for action, checked in [
            (self.act_theme_light, theme == "Light"),
            (self.act_theme_dark, theme == "Dark"),
            (self.act_show_grid, self._plot_grid),
        ]:
            action.blockSignals(True)
            action.setChecked(checked)
            action.blockSignals(False)

    def _apply_plot_preferences(self) -> None:
        theme = self._plot_theme
        grid = self._plot_grid
        self.settings.setValue("plot/theme", theme)
        self.settings.setValue("plot/grid", grid)
        self._apply_application_theme(theme)
        dark = theme.lower().startswith("dark")
        pg.setConfigOption("background", "#0b0f14" if dark else "w")
        pg.setConfigOption("foreground", "#e8eef7" if dark else "k")
        for tab in [self.cur_tab, self.post_tab, self.hist_tab]:
            if hasattr(tab, "set_plot_preferences"):
                tab.set_plot_preferences(theme, grid)
        self._sync_menu_controls()

    def _choose_folder(self, title: str) -> str:
        start = str(self.settings.value("paths/last_folder", str(Path.cwd())))
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, title, start)
        if folder:
            self.settings.setValue("paths/last_folder", folder)
        return folder

    def _pick_curation_folder(self) -> None:
        folder = self._choose_folder("Select curated Kilosort folder")
        if not folder:
            return
        self.settings.setValue("curation/phy_folder", folder)
        self.settings.setValue("curation/bomb_folder", folder)
        self.cur_tab.set_ks_folders([folder])
        self.tabs.setCurrentWidget(self.cur_tab)

    def _pick_postprocessing_folder(self) -> None:
        folder = self._choose_folder("Select Kilosort folder for post processing")
        if not folder:
            return
        self.post_tab.open_ks_folder(folder)
        self.tabs.setCurrentWidget(self.post_tab)

    def _export_current_plotted_data(self) -> None:
        current = self.tabs.currentWidget()
        exporter = getattr(current, "_export_plotted_data", None)
        if callable(exporter):
            exporter()

    def _save_bombcell_labels(self) -> None:
        self.tabs.setCurrentWidget(self.cur_tab)
        self.cur_tab._save_labels()

    def _export_units_h5(self) -> None:
        self.tabs.setCurrentWidget(self.post_tab)
        self.post_tab._export_units_file()

    def _open_settings_dialog(self) -> None:
        dlg = PreferencesDialog(
            theme=self._plot_theme,
            show_grid=self._plot_grid,
            startup_tab=str(self.settings.value("ui/startup_tab", "Last Used")),
            remember_geometry=bool(self.settings.value("ui/remember_geometry", True, type=bool)),
            parent=self,
        )
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        values = dlg.values()
        self.settings.setValue("ui/startup_tab", str(values["startup_tab"]))
        self.settings.setValue("ui/remember_geometry", bool(values["remember_geometry"]))
        self._set_plot_preferences(theme=str(values["theme"]), grid=bool(values["show_grid"]))
        self._persist_window_state()

    def _save_settings(self) -> None:
        self._persist_all_settings()
        self.statusBar().showMessage("Settings saved.", 3000)

    def _persist_all_settings(self) -> None:
        persist_preproc = getattr(self.pre_tab, "_persist_settings", None)
        if callable(persist_preproc):
            persist_preproc()

        if hasattr(self.cur_tab, "ed_phy_folder"):
            self.settings.setValue("curation/phy_folder", self.cur_tab.ed_phy_folder.text().strip())
        if hasattr(self.cur_tab, "ed_bomb_folder"):
            self.settings.setValue("curation/bomb_folder", self.cur_tab.ed_bomb_folder.text().strip())
        persist_cur = getattr(self.cur_tab, "_persist_splitter_sizes", None)
        if callable(persist_cur):
            persist_cur()

        if hasattr(self.post_tab, "ed_folder"):
            self.settings.setValue("post/last_folder", self.post_tab.ed_folder.text().strip())

        self.settings.setValue("plot/theme", self._plot_theme)
        self.settings.setValue("plot/grid", self._plot_grid)
        self._persist_window_state()
        self.settings.sync()

    @staticmethod
    def _copy_qsettings(src: QtCore.QSettings, dst: QtCore.QSettings) -> None:
        dst.clear()
        for key in src.allKeys():
            dst.setValue(key, src.value(key))
        dst.sync()

    def _reload_settings_from_store(self) -> None:
        restore_preproc = getattr(self.pre_tab, "_restore_settings", None)
        if callable(restore_preproc):
            restore_preproc()
        restore_cur = getattr(self.cur_tab, "_restore_settings", None)
        if callable(restore_cur):
            restore_cur()
        restore_post = getattr(self.post_tab, "_restore_settings", None)
        if callable(restore_post):
            restore_post()
        self._restore_plot_preferences()
        self._apply_plot_preferences()
        self._restore_window_state()
        self._update_action_states()

    def _export_settings_file(self) -> None:
        self._persist_all_settings()
        start = str(self.settings.value("paths/last_folder", str(Path.cwd())))
        fp, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Settings to File",
            str(Path(start) / "NeuroPyGuiN_settings.ini"),
            "INI files (*.ini)",
        )
        if not fp:
            return
        out_path = Path(fp)
        if out_path.suffix.lower() != ".ini":
            out_path = out_path.with_suffix(".ini")
        file_settings = QtCore.QSettings(str(out_path), QtCore.QSettings.IniFormat)
        self._copy_qsettings(self.settings, file_settings)
        self.settings.setValue("paths/last_folder", str(out_path.parent))
        self.settings.sync()
        self.pre_tab._append_log(f"Settings file saved: {out_path}")
        self.statusBar().showMessage(f"Settings exported to {out_path}", 4000)

    def _load_settings_file(self) -> None:
        start = str(self.settings.value("paths/last_folder", str(Path.cwd())))
        fp, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Settings from File",
            start,
            "INI files (*.ini)",
        )
        if not fp:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Load Settings from File",
            "Replace current app settings with the selected settings file?",
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        in_path = Path(fp)
        file_settings = QtCore.QSettings(str(in_path), QtCore.QSettings.IniFormat)
        self._copy_qsettings(file_settings, self.settings)
        self.settings.setValue("paths/last_folder", str(in_path.parent))
        self.settings.sync()
        self._reload_settings_from_store()
        self.pre_tab._append_log(f"Settings file loaded: {in_path}")
        self.statusBar().showMessage(f"Settings loaded from {in_path}", 4000)

    def _clear_folder_history(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            self,
            "Clear Folder History",
            "Remove saved folder history, recent-file lists, and completed-run history for this app?",
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        for key in [
            "paths/last_folder",
            "paths/last_file_dir",
            "recent_files",
            "recent_folders",
            "preproc/completed_runs_history_json",
            "curation/phy_folder",
            "curation/bomb_folder",
            "quality/last_folder",
            "post/last_folder",
        ]:
            self.settings.remove(key)
        clear_completed_history = getattr(self.pre_tab, "clear_completed_history", None)
        if callable(clear_completed_history):
            clear_completed_history()
        self.cur_tab.ed_phy_folder.clear()
        self.cur_tab.ed_bomb_folder.clear()
        self.post_tab.ed_folder.clear()
        QtWidgets.QMessageBox.information(
            self,
            "History Cleared",
            "Saved folders, recents, and completed-run history were cleared.",
        )

    def _on_tab_changed(self, index: int) -> None:
        self.settings.setValue("ui/last_tab_index", int(index))
        self._update_action_states()

    def _update_action_states(self) -> None:
        current = self.tabs.currentWidget()
        self.act_export_current.setEnabled(callable(getattr(current, "_export_plotted_data", None)))
        self.act_save_bombcell.setEnabled(current is self.cur_tab)
        self.act_export_units.setEnabled(current is self.post_tab)

    def _refresh_bottom_busy(self) -> None:
        tabs = [self.pre_tab, self.cur_tab, self.post_tab, self.hist_tab]
        busy = any(bool(getattr(t, "is_busy", lambda: False)()) for t in tabs)
        if busy:
            if self.bottom_busy.maximum() != 0:
                self.bottom_busy.setRange(0, 0)
            self.bottom_busy.show()
        else:
            if self.bottom_busy.maximum() == 0:
                self.bottom_busy.setRange(0, 100)
            self.bottom_busy.setValue(0)
            self.bottom_busy.hide()

    # --- dependency self-check ("doctor") --------------------------------- #

    def _clear_doctor_pending(self) -> None:
        self.settings.remove("doctor/first_run_pending")
        self.settings.sync()

    def _maybe_run_startup_doctor(self) -> None:
        """Open the diagnostics on the first launch, re-check quietly afterwards."""
        app = QtWidgets.QApplication.instance()
        if app is not None and app.platformName().lower() == "offscreen":
            self._clear_doctor_pending()
            return
        if self._doctor_first_run:
            self._open_doctor(first_run=True)
            return
        if bool(self.settings.value("doctor/check_on_startup", False, type=bool)):
            self._start_silent_doctor()

    def _open_doctor(self, first_run: bool = False) -> None:
        """Show the diagnostics dialog and run the checks in the background."""
        try:
            _doctor, DoctorDialog, _worker = _import_diagnostics()
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(
                self, "Diagnostics", f"The self-check could not be loaded: {exc}"
            )
            return
        dlg = DoctorDialog(
            settings=self.settings,
            pool=QtCore.QThreadPool.globalInstance(),
            theme=self._plot_theme,
            first_run=bool(first_run),
            parent=self,
        )
        dlg.installToolsRequested.connect(self._install_missing_tools_from_doctor)
        dlg.start()
        dlg.exec()
        self._doctor_first_run = False
        self.settings.setValue("doctor/first_run_done", True)
        self._clear_doctor_pending()

    def _start_silent_doctor(self) -> None:
        """Re-check in the background; only surface the dialog on a hard failure."""
        try:
            doctor_module, _dialog, DiagnosticsWorker = _import_diagnostics()
        except Exception:
            return
        worker = DiagnosticsWorker(lambda key, default: self.settings.value(key, default))
        worker.signals.finished.connect(
            lambda results: self._on_silent_doctor_finished(doctor_module, results)
        )
        QtCore.QThreadPool.globalInstance().start(worker)

    def _on_silent_doctor_finished(self, doctor_module, results: object) -> None:
        rows = list(results) if isinstance(results, (list, tuple)) else []
        if not rows:
            return
        if doctor_module.has_blocking_failures(rows):
            self.statusBar().showMessage(doctor_module.headline(rows), 8000)
            self._open_doctor()
            return
        self.statusBar().showMessage(doctor_module.headline(rows), 5000)

    def _install_missing_tools_from_doctor(self, requested: object = None) -> None:
        """Hand off diagnostics-selected install targets to the shared installer."""
        self.tabs.setCurrentWidget(self.pre_tab)
        keys = [str(key) for key in requested] if isinstance(requested, (list, tuple)) else []
        if keys:
            starter = getattr(self.pre_tab, "_start_tool_install", None)
            if callable(starter):
                starter(keys)
                return
        installer = getattr(self.pre_tab, "_install_missing_tools", None)
        if callable(installer):
            installer()
            return
        QtWidgets.QMessageBox.information(
            self,
            "Install missing libraries/tools",
            "Open Preprocessing > Settings > Tool and outputs and use "
            "\"Install missing tools\".",
        )

    def _show_settings_help(self) -> None:
        txt = (
            "When to adjust default settings\n\n"
            "n_chan_bin: total channels in the binary file (including non-ephys channels).\n"
            "batch_size: samples per batch; increase on low-channel probes for better drift estimation.\n"
            "nblocks: drift correction blocks (0=off, 1=rigid, >1=non-rigid).\n"
            "Th_universal / Th_learned: spike detection thresholds.\n"
            "tmin / tmax: sorting start/end times in seconds.\n"
            "nt: waveform length / filter padding in samples.\n"
            "dmin / dminx: vertical/lateral template spacing.\n"
            "min_template_size: minimum spatial template size.\n"
            "nearest_chans / nearest_templates: neighborhood size for template assignment.\n"
            "x_centers: number of x-position template groups.\n"
            "duplicate_spike_ms: same-unit refractory artifact removal window.\n\n"
            "Use ? buttons next to fields for contextual per-setting help."
        )
        QtWidgets.QMessageBox.information(self, "NeuroPyGuiN Settings Help", txt)

    def _logo_animation_enabled(self) -> bool:
        """The saved "Animate logo" choice (on by default)."""
        return bool(self.settings.value("ui/animate_logo", True, type=bool))

    def _set_logo_animation(self, on: bool) -> None:
        """Remember the choice and apply it to the header logo."""
        self.settings.setValue("ui/animate_logo", bool(on))
        logo = getattr(self, "brand_logo", None)
        if logo is not None:
            logo.set_animated(bool(on))

    def _show_about(self) -> None:
        """About box with a large copy of the (animated) mark."""
        from neuropyguin.animated_logo import AnimatedLogo

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("About NeuroPyGuiN")
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(10)
        logo = AnimatedLogo(200, dialog, animated=self._logo_animation_enabled())
        layout.addWidget(logo, 0, QtCore.Qt.AlignHCenter)
        title = QtWidgets.QLabel("NeuroPyGuiN", dialog)
        title.setObjectName("WorkspaceTitle")
        title.setAlignment(QtCore.Qt.AlignHCenter)
        layout.addWidget(title)
        body = QtWidgets.QLabel(
            "Integrated preprocessing, curation, quality-metrics, and post-processing GUI "
            "for Neuropixels workflows.",
            dialog,
        )
        body.setWordWrap(True)
        body.setAlignment(QtCore.Qt.AlignHCenter)
        body.setMinimumWidth(360)
        layout.addWidget(body)
        versions = QtWidgets.QLabel(f"Python {sys.version.split()[0]}  |  Qt {QtCore.qVersion()}", dialog)
        versions.setObjectName("SectionHint")
        versions.setAlignment(QtCore.Qt.AlignHCenter)
        layout.addWidget(versions)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok, dialog)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons, 0, QtCore.Qt.AlignHCenter)
        dialog.exec()
        # Free the box (and stop its logo timer) instead of keeping one more
        # hidden child of the main window per opening.
        dialog.deleteLater()

    @staticmethod
    def _terminate_qprocess(process: QtCore.QProcess | None, timeout_ms: int = 1000) -> None:
        if process is None:
            return
        try:
            if process.state() == QtCore.QProcess.NotRunning:
                return
            process.terminate()
            if not process.waitForFinished(timeout_ms):
                process.kill()
                process.waitForFinished(500)
        except Exception:
            pass

    @staticmethod
    def _clear_thread_pool(pool: QtCore.QThreadPool | None, timeout_ms: int = 750) -> None:
        if pool is None:
            return
        try:
            pool.clear()
        except Exception:
            pass
        try:
            pool.waitForDone(timeout_ms)
        except Exception:
            pass

    def _shutdown_for_exit(self) -> None:
        if self._shutdown_started:
            return
        self._shutdown_started = True
        try:
            self._persist_all_settings()
        except Exception:
            pass
        try:
            self.settings.sync()
        except Exception:
            pass
        try:
            self.busy_timer.stop()
        except Exception:
            pass
        population = getattr(self.post_tab, "population_widget", None)
        if population is not None:
            population.shutdown()
        self._terminate_qprocess(getattr(self.cur_tab, "phy_process", None))
        for pool in (
            QtCore.QThreadPool.globalInstance(),
            getattr(self.hist_tab, "pool", None),
        ):
            try:
                if pool is not None:
                    pool.clear()
            except Exception:
                pass
        try:
            terminate_child_processes(timeout=1.5, kill_timeout=0.75)
        except Exception:
            pass
        for pool in (
            QtCore.QThreadPool.globalInstance(),
            getattr(self.hist_tab, "pool", None),
        ):
            self._clear_thread_pool(pool)
        try:
            self.settings.sync()
        except Exception:
            pass

    @staticmethod
    def _hard_exit(exit_code: int) -> None:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(int(exit_code))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Run the shutdown sequence and force the process to exit.

        A hard exit is used because lingering worker threads or child processes
        can otherwise keep the interpreter alive after the window closes.
        """
        event.accept()
        self._shutdown_for_exit()
        try:
            super().closeEvent(event)
        except Exception:
            pass
        self._hard_exit(0)


def _final_process_exit(win: NeuroPyGuiNMainWindow, exit_code: int) -> None:
    try:
        win._shutdown_for_exit()
    except Exception:
        try:
            terminate_child_processes(timeout=1.0, kill_timeout=0.5)
        except Exception:
            pass
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(int(exit_code))


def main() -> int:
    """Build the QApplication, show the main window, and run the event loop."""
    try:
        from neuropyguin._diagnostics import install_crash_logging
        install_crash_logging()
    except Exception:
        pass
    _set_windows_taskbar_app_id()
    app = QtWidgets.QApplication(sys.argv)
    _install_global_excepthook()
    app.setApplicationName("NeuroPyGuiN")
    app.setApplicationDisplayName("NeuroPyGuiN")
    # Match the installer desktop entry for application-menu and Wayland grouping.
    app.setDesktopFileName("neuropyguin")
    app_icon = _load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)
    fusion = QtWidgets.QStyleFactory.create("Fusion")
    if fusion is not None:
        app.setStyle(fusion)
    app.setFont(QtGui.QFont("Segoe UI", 10))
    # The animated loading screen lives in a helper process (neuropyguin/splash.py)
    # and is normally already up, started by main.py before the slow imports.
    # start() covers other entry points; when no helper can run, fall back to
    # the still picture, which cannot move because building the window below
    # keeps this program busy.
    from neuropyguin import splash as loading_screen

    splash = None
    if not loading_screen.start():
        splash_pixmap = _load_splash_pixmap()
        if not splash_pixmap.isNull():
            # Not kept on top: clicking another window sends it behind.
            splash = QtWidgets.QSplashScreen(splash_pixmap, QtCore.Qt.FramelessWindowHint)
            splash.show()
            splash.showMessage(
                "Loading NeuroPyGuiN...",
                QtCore.Qt.AlignBottom | QtCore.Qt.AlignHCenter,
                QtGui.QColor(loading_screen.CAPTION_COLOR),
            )
            app.processEvents()
    try:
        win = NeuroPyGuiNMainWindow()
        win.showMaximized()
        win.raise_()
        win.activateWindow()
        # Let the window paint once, so the loading screen fades onto the app
        # and not onto an empty frame.
        app.processEvents()
    finally:
        loading_screen.close()
    if splash is not None:
        splash.finish(win)
    _keep_taskbar_icon(win)
    exit_code = int(app.exec())
    _final_process_exit(win, exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
