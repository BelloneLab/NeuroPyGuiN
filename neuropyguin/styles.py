"""Light/dark theme tokens and Qt style-sheet/palette builders for the app.

Each theme is a flat mapping of token name to color string. The QSS template
references those tokens by name via printf-style substitution, so the same
template renders both themes. Callers use ``build_app_qss`` and
``build_app_palette`` to apply a theme to the running QApplication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from PySide6 import QtGui


_LIGHT_THEME = {
    "window_bg": "#f4f7fb",
    "window_elevated": "#ffffff",
    "window_alt": "#e9eff8",
    "surface": "#ffffff",
    "surface_alt": "#f1f5fb",
    "surface_muted": "#f7f9fd",
    "surface_raised": "#fbfdff",
    "border": "#d4dfec",
    "border_soft": "#e3ebf4",
    "border_focus": "#5b8ef2",
    "text": "#1a2433",
    "text_muted": "#6a778d",
    "text_soft": "#41506a",
    "text_heading": "#0f2747",
    "text_invert": "#ffffff",
    "primary": "#215fcf",
    "primary_hover": "#3471de",
    "primary_pressed": "#174fac",
    "primary_disabled": "#9cb8e8",
    "primary_tint": "#eaf1ff",
    "primary_soft": "#bfd3fb",
    "selection_bg": "#2b6ee8",
    "selection_text": "#ffffff",
    "scroll_bg": "#ebf1f8",
    "scroll_handle": "#c4d3e9",
    "progress_bg": "#e7eef7",
    "progress_chunk": "#2f73e6",
    "splitter": "#dde7f3",
    "help_bg": "#f8fbff",
    "help_hover_bg": "#ecf3ff",
    "help_border": "#c7d7ef",
    "help_hover_border": "#8cb0ec",
    "dropzone_bg": "#f8fbff",
    "dropzone_border": "#c7d9f5",
    "menu_hover": "#ebf2fc",
    "danger": "#c2413b",
    # "Light from above" shading. Raised things (buttons, cards, tabs) are
    # lighter at the top and darker at the bottom, with a shaded bottom edge.
    "btn_top": "#ffffff",
    "btn_mid": "#f5f8fc",
    "btn_bottom": "#e3eaf4",
    "btn_hover_top": "#ffffff",
    "btn_hover_bottom": "#d8e4f6",
    "btn_pressed_top": "#d9e2ee",
    "btn_pressed_bottom": "#edf2f9",
    "edge_light": "#d4dfec",
    "edge_shade": "#b3c3d8",
    "btn_border": "#d4dfec",
    "tint_border": "#bfd3fb",
    "tint_edge_light": "#bfd3fb",
    "primary_top": "#3472dd",
    "primary_bottom": "#1a50b8",
    "primary_edge_light": "#7aa6f2",
    "primary_edge_shade": "#143f93",
    "primary_hover_top": "#4380e8",
    "primary_hover_bottom": "#245ecd",
    "primary_pressed_top": "#164aa3",
    "primary_pressed_bottom": "#2a63d0",
    "tint_top": "#f4f8ff",
    "tint_bottom": "#dde8fc",
    "card_top": "#ffffff",
    "card_bottom": "#f1f5fb",
    "card_off_top": "#f8fafd",
    "card_off_bottom": "#eef2f8",
    "card_edge_light": "#e3ebf4",
    "card_edge_shade": "#c3d0e2",
    "panel_bottom": "#f8fafd",
    "tab_top": "#f2f6fb",
    "tab_bottom": "#e2e9f4",
    "chunk_top": "#6aa0f2",
}

_DARK_THEME = {
    "window_bg": "#0f1520",
    "window_elevated": "#151d29",
    "window_alt": "#1a2331",
    "surface": "#18212d",
    "surface_alt": "#1f2a38",
    "surface_muted": "#131b26",
    "surface_raised": "#1c2634",
    "border": "#2a3748",
    "border_soft": "#36465a",
    "border_focus": "#6aa2ff",
    "text": "#e6edf6",
    "text_muted": "#97a9bf",
    "text_soft": "#c2cfdf",
    "text_heading": "#f3f7ff",
    "text_invert": "#f8fbff",
    "primary": "#3c86ff",
    "primary_hover": "#5e9cff",
    "primary_pressed": "#2b70df",
    "primary_disabled": "#4b5f7c",
    "primary_tint": "#182846",
    "primary_soft": "#355786",
    "selection_bg": "#2f71e8",
    "selection_text": "#ffffff",
    "scroll_bg": "#141d29",
    "scroll_handle": "#42566f",
    "progress_bg": "#16202d",
    "progress_chunk": "#4b96ff",
    "splitter": "#243244",
    "help_bg": "#1a2532",
    "help_hover_bg": "#223244",
    "help_border": "#3a4b61",
    "help_hover_border": "#6c89af",
    "dropzone_bg": "#141d28",
    "dropzone_border": "#345277",
    "menu_hover": "#223042",
    "danger": "#f07a72",
    # Same shading for the dark theme. Here the top edge is a thin bright
    # line (the reflection) and the bottom edge falls into shadow.
    "btn_top": "#3e4f69",
    "btn_mid": "#2b3a4f",
    "btn_bottom": "#1f2a3a",
    "btn_hover_top": "#4d6181",
    "btn_hover_bottom": "#2a394e",
    "btn_pressed_top": "#151d29",
    "btn_pressed_bottom": "#283649",
    "edge_light": "#7189ab",
    "edge_shade": "#0b1017",
    "btn_border": "#44566f",
    "tint_border": "#4b7acb",
    "tint_edge_light": "#8ab1f6",
    "primary_top": "#4f93ff",
    "primary_bottom": "#1f5cd3",
    "primary_edge_light": "#b3d1ff",
    "primary_edge_shade": "#123982",
    "primary_hover_top": "#78b0ff",
    "primary_hover_bottom": "#2f70ea",
    "primary_pressed_top": "#1a4fb6",
    "primary_pressed_bottom": "#3579ee",
    "tint_top": "#2c5192",
    "tint_bottom": "#19335c",
    "card_top": "#1f2a39",
    "card_bottom": "#161f2b",
    "card_off_top": "#161e2a",
    "card_off_bottom": "#111823",
    "card_edge_light": "#3f5169",
    "card_edge_shade": "#0a0f16",
    "panel_bottom": "#151d28",
    "tab_top": "#202b3b",
    "tab_bottom": "#161f2c",
    "chunk_top": "#7db3ff",
}


_APP_QSS_TEMPLATE = """
QWidget {
    color: %(text)s;
    font-family: "Inter", "Segoe UI", "DejaVu Sans";
    font-size: 14px;
}
QLabel#WorkspaceBrand { font-size: 20px; font-weight: 800; color: %(text_heading)s; }
QLabel#WorkspaceTitle { font-size: 23px; font-weight: 700; color: %(text_heading)s; }
QLabel#WorkspaceEyebrow { font-size: 11px; font-weight: 600; color: %(text_muted)s; }
QPushButton:focus { border: 2px solid %(border_focus)s; }
QMainWindow, QDialog {
    background: %(window_bg)s;
}
QMenuBar {
    background: transparent;
    border: none;
    spacing: 6px;
    padding: 8px 14px 2px 14px;
}
QMenuBar::item {
    padding: 8px 12px;
    border-radius: 10px;
    background: transparent;
    color: %(text_soft)s;
    font-weight: 600;
}
QMenuBar::item:selected {
    background: %(menu_hover)s;
    color: %(text_heading)s;
}
QMenuBar::item:pressed {
    background: %(surface_alt)s;
}
QStatusBar {
    background: transparent;
    color: %(text_muted)s;
    border-top: 1px solid %(border_soft)s;
    padding: 4px 10px 6px 10px;
}
QToolBar {
    background: transparent;
    border: none;
    border-bottom: 1px solid %(border_soft)s;
    spacing: 10px;
    padding: 8px 16px 12px 16px;
}
QToolBar QLabel {
    color: %(text_heading)s;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid %(border)s;
    border-radius: 8px;
    background: %(window_elevated)s;
    top: -2px;
}
QTabBar::tab {
    padding: 11px 18px;
    margin-right: 8px;
    margin-top: 10px;
    border: 1px solid %(border)s;
    border-bottom: none;
    border-top-left-radius: 14px;
    border-top-right-radius: 14px;
    border-top-color: %(edge_light)s;
    background: %(tab_bg)s;
    color: %(text_soft)s;
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background: %(surface_alt)s;
    color: %(text_heading)s;
}
QTabBar::tab:selected {
    background: %(window_elevated)s;
    color: %(text_heading)s;
}
QGroupBox {
    border: 1px solid %(border)s;
    border-radius: 8px;
    margin-top: 16px;
    padding: 18px 18px 16px 18px;
    background: %(panel_bg)s;
    color: %(text_heading)s;
    font-size: 15px;
    font-weight: 700;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 4px 11px;
    background: %(btn_bg)s;
    color: %(text_heading)s;
    border: 1px solid %(border)s;
    border-top-color: %(edge_light)s;
    border-bottom-color: %(edge_shade)s;
    border-radius: 11px;
}
QGroupBox[settingsSection="true"] {
    background: %(surface_muted)s;
    border-color: %(border_soft)s;
}
QGroupBox[heroCard="true"] {
    background: %(window_elevated)s;
    border-color: %(primary_soft)s;
}
QGroupBox[heroCard="true"]::title {
    background: %(tint_bg)s;
    border-color: %(primary_soft)s;
}
QPushButton {
    background: %(btn_bg)s;
    color: %(text_heading)s;
    border: 1px solid %(btn_border)s;
    border-top-color: %(edge_light)s;
    border-bottom-color: %(edge_shade)s;
    border-radius: 8px;
    padding: 9px 15px;
    font-weight: 600;
    min-height: 20px;
}
QPushButton:hover {
    background: %(btn_hover_bg)s;
    border-color: %(border_focus)s;
}
QPushButton:pressed {
    background: %(btn_pressed_bg)s;
    border-color: %(btn_border)s;
    border-top-color: %(edge_shade)s;
}
QPushButton:checked {
    background: %(tint_bg)s;
    border-color: %(tint_border)s;
    border-top-color: %(tint_edge_light)s;
    border-bottom-color: %(edge_shade)s;
    color: %(text_heading)s;
}
QPushButton:disabled {
    background: %(surface_muted)s;
    border-color: %(border_soft)s;
    color: %(text_muted)s;
}
QPushButton[role="primary"] {
    background: %(primary_bg)s;
    color: %(text_invert)s;
    border: 1px solid %(primary)s;
    border-top-color: %(primary_edge_light)s;
    border-bottom-color: %(primary_edge_shade)s;
}
QPushButton[role="primary"]:hover {
    background: %(primary_hover_bg)s;
    border-color: %(primary_hover)s;
    border-top-color: %(primary_edge_light)s;
    border-bottom-color: %(primary_edge_shade)s;
}
QPushButton[role="primary"]:pressed {
    background: %(primary_pressed_bg)s;
    border-color: %(primary_pressed)s;
    border-top-color: %(primary_edge_shade)s;
}
QPushButton[role="primary"]:disabled {
    background: %(primary_disabled)s;
    border-color: %(primary_disabled)s;
    color: %(text_invert)s;
}
QPushButton[role="secondary"] {
    background: %(tint_bg)s;
    border-color: %(tint_border)s;
    border-top-color: %(tint_edge_light)s;
    border-bottom-color: %(edge_shade)s;
    color: %(text_heading)s;
}
QPushButton[role="secondary"]:hover {
    background: %(btn_hover_bg)s;
    border-color: %(border_focus)s;
}
QPushButton[role="secondary"]:pressed {
    background: %(btn_pressed_bg)s;
}
QPushButton[role="secondary"]:disabled {
    background: %(surface_muted)s;
    border-color: %(border_soft)s;
    color: %(text_muted)s;
}
QPushButton[role="ghost"] {
    background: transparent;
    color: %(text_soft)s;
    border-color: transparent;
}
QPushButton[role="ghost"]:hover {
    background: %(surface_alt)s;
    border-color: %(border_soft)s;
}
QFrame[navRail="true"] {
    background: %(panel_bg)s;
    border: 1px solid %(border_soft)s;
    border-top-color: %(card_edge_light)s;
    border-bottom-color: %(card_edge_shade)s;
    border-radius: 8px;
}
QFrame[navRail="true"][compactRail="true"] {
    border-radius: 16px;
}
QPushButton[navButton="true"] {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    color: %(text_soft)s;
    font-weight: 600;
    min-height: 34px;
    padding: 8px 12px;
    text-align: left;
}
QPushButton[navButton="true"][verticalLabel="true"] {
    min-width: 40px;
    max-width: 40px;
    min-height: 88px;
    padding: 10px 4px;
}
QPushButton[navButton="true"]:hover {
    background: %(surface_alt)s;
    border-color: %(border_soft)s;
}
QPushButton[navButton="true"]:pressed {
    background: %(btn_pressed_bg)s;
}
QPushButton[navButton="true"]:checked {
    background: %(tint_bg)s;
    border-color: %(primary_soft)s;
    color: %(text_heading)s;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QListWidget, QTableWidget {
    border: 1px solid %(border_soft)s;
    border-radius: 8px;
    background: %(surface_raised)s;
    color: %(text)s;
    selection-background-color: %(selection_bg)s;
    selection-color: %(selection_text)s;
    padding: 5px 9px;
    min-height: 26px;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QPlainTextEdit:hover, QListWidget:hover, QTableWidget:hover {
    border-color: %(border)s;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus, QListWidget:focus, QTableWidget:focus {
    border: 1px solid %(border_focus)s;
}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QPlainTextEdit:disabled, QListWidget:disabled, QTableWidget:disabled {
    background: %(surface_muted)s;
    color: %(text_muted)s;
}
QComboBox {
    padding-right: 28px;
}
QSpinBox, QDoubleSpinBox { padding-right: 26px; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right;
    width: 22px; border: none; background: transparent;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 22px; border: none; background: transparent;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url(%(spin_up_arrow)s); width: 10px; height: 10px;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url(%(combo_arrow)s); width: 10px; height: 10px;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 24px;
    border: none;
    background: transparent;
}
QComboBox::down-arrow {
    image: url(%(combo_arrow)s);
    width: 12px;
    height: 12px;
}
QComboBox QAbstractItemView, QListView {
    background: %(window_elevated)s;
    color: %(text)s;
    selection-background-color: %(selection_bg)s;
    selection-color: %(selection_text)s;
    border: 1px solid %(border)s;
    padding: 4px;
}
QAbstractItemView {
    outline: none;
}
QCheckBox {
    color: %(text)s;
    font-size: 14px;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border: 1px solid %(border)s;
    border-radius: 6px;
    background: %(surface_raised)s;
}
QCheckBox::indicator:checked {
    background: %(primary_bg)s;
    border-color: %(primary)s;
}
QCheckBox::indicator:hover {
    border-color: %(border_focus)s;
}
QPlainTextEdit, QListWidget, QTableWidget {
    min-height: 90px;
}
QListWidget::item {
    padding: 8px 10px;
    border-radius: 10px;
    margin: 2px 4px;
}
QListWidget::item:selected {
    background: %(selection_bg)s;
    color: %(selection_text)s;
}
QListWidget::item:hover:!selected {
    background: %(surface_alt)s;
}
QListWidget[dropZone="true"] {
    background: %(dropzone_bg)s;
    border: 2px dashed %(dropzone_border)s;
    padding: 10px;
}
QTableWidget {
    gridline-color: %(border_soft)s;
}
QHeaderView::section {
    background: %(surface_alt)s;
    color: %(text_heading)s;
    border: none;
    border-right: 1px solid %(border_soft)s;
    border-bottom: 1px solid %(border_soft)s;
    padding: 8px 10px;
    font-weight: 700;
}
QLabel {
    color: %(text)s;
}
QLabel#FieldTitle {
    color: %(text_heading)s;
    font-weight: 700;
    font-size: 14px;
}
QLabel#SectionHint {
    color: %(text_muted)s;
    font-size: 13px;
    padding-bottom: 4px;
}
QWidget[compactDialog="true"] {
    font-size: 13px;
}
QWidget[compactDialog="true"] QGroupBox {
    border-radius: 16px;
    margin-top: 14px;
    padding: 14px 14px 12px 14px;
    font-size: 14px;
}
QWidget[compactDialog="true"] QGroupBox::title {
    border-radius: 10px;
    left: 12px;
    padding: 3px 9px;
}
QWidget[compactDialog="true"] QPushButton {
    border-radius: 10px;
    min-height: 18px;
    padding: 7px 12px;
}
QWidget[compactDialog="true"] QPushButton[navButton="true"] {
    min-height: 32px;
    padding: 8px 10px;
}
QWidget[compactDialog="true"] QPushButton[navButton="true"][verticalLabel="true"] {
    min-width: 36px;
    max-width: 36px;
    min-height: 80px;
    padding: 8px 2px;
}
QWidget[compactDialog="true"] QLineEdit,
QWidget[compactDialog="true"] QComboBox,
QWidget[compactDialog="true"] QSpinBox,
QWidget[compactDialog="true"] QDoubleSpinBox,
QWidget[compactDialog="true"] QPlainTextEdit,
QWidget[compactDialog="true"] QListWidget,
QWidget[compactDialog="true"] QTableWidget {
    border-radius: 10px;
    min-height: 28px;
    padding: 5px 8px;
}
QWidget[compactDialog="true"] QCheckBox {
    font-size: 13px;
    spacing: 6px;
}
QWidget[compactDialog="true"] QCheckBox::indicator {
    width: 16px;
    height: 16px;
}
QWidget[compactDialog="true"] QHeaderView::section {
    padding: 6px 8px;
}
QWidget[compactDialog="true"] QLabel#FieldTitle {
    font-size: 13px;
}
QWidget[compactDialog="true"] QLabel#SectionHint {
    font-size: 12px;
}
/* These cards have explicit layout margins; avoid adding a second layer of padding. */
QDialog#CatGTSetupDialog QGroupBox {
    padding: 0px;
    margin-top: 12px;
    border-radius: 8px;
}
QDialog#CatGTSetupDialog QSpinBox,
QDialog#CatGTSetupDialog QDoubleSpinBox {
    padding-right: 28px;
}
QDialog#CatGTSetupDialog QSpinBox::up-button,
QDialog#CatGTSetupDialog QDoubleSpinBox::up-button {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border: none;
    background: transparent;
}
QDialog#CatGTSetupDialog QSpinBox::down-button,
QDialog#CatGTSetupDialog QDoubleSpinBox::down-button {
    subcontrol-origin: padding;
    subcontrol-position: bottom right;
    width: 24px;
    border: none;
    background: transparent;
}
QDialog#CatGTSetupDialog QSpinBox::up-arrow,
QDialog#CatGTSetupDialog QDoubleSpinBox::up-arrow {
    image: url(%(spin_up_arrow)s);
    width: 10px;
    height: 10px;
}
QDialog#CatGTSetupDialog QSpinBox::down-arrow,
QDialog#CatGTSetupDialog QDoubleSpinBox::down-arrow {
    image: url(%(combo_arrow)s);
    width: 10px;
    height: 10px;
}
QLabel#QueueSummary {
    color: %(text_soft)s;
    font-size: 13px;
    font-weight: 600;
    padding-top: 2px;
}
QLabel#HeroTitle {
    color: %(text_heading)s;
    font-size: 21px;
    font-weight: 700;
}
QLabel#HeroSubtitle {
    color: %(text_muted)s;
    font-size: 13px;
}
QToolButton {
    border: 1px solid transparent;
    border-radius: 10px;
    background: transparent;
    color: %(text_soft)s;
    padding: 4px 8px;
}
QToolButton:hover {
    background: %(surface_alt)s;
    border-color: %(border_soft)s;
}
QToolButton[helpButton="true"] {
    min-width: 22px;
    max-width: 22px;
    min-height: 22px;
    max-height: 22px;
    border: 1px solid %(help_border)s;
    border-radius: 11px;
    background: %(btn_bg)s;
    color: %(text_soft)s;
    font-weight: 700;
    font-size: 12px;
    padding: 0;
}
QToolButton[helpButton="true"]:hover {
    background: %(help_hover_bg)s;
    border-color: %(help_hover_border)s;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: %(scroll_bg)s;
    width: 12px;
    border-radius: 6px;
    margin: 2px;
}
QScrollBar:horizontal {
    background: %(scroll_bg)s;
    height: 12px;
    border-radius: 6px;
    margin: 2px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: %(scroll_handle)s;
    min-height: 32px;
    min-width: 32px;
    border-radius: 6px;
}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {
    background: %(border_focus)s;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
    height: 0px;
}
QSplitter::handle {
    background: %(splitter)s;
    border-radius: 3px;
}
QSplitter::handle:horizontal {
    width: 6px;
}
QSplitter::handle:vertical {
    height: 6px;
}
QProgressBar {
    border: 1px solid %(border_soft)s;
    border-radius: 10px;
    text-align: center;
    background: %(progress_bg)s;
    color: %(text_soft)s;
    min-height: 18px;
    font-weight: 600;
}
QProgressBar::chunk {
    border-radius: 9px;
    background: %(chunk_bg)s;
}
QProgressBar[footerProgress="true"] {
    border: none;
    border-radius: 3px;
    background: %(progress_bg)s;
    min-height: 6px;
    max-height: 6px;
    padding: 0;
}
QProgressBar[footerProgress="true"]::chunk {
    border-radius: 3px;
}
QProgressBar[stepProgress="true"] {
    min-height: 10px;
    max-height: 10px;
    border-radius: 6px;
    border: 1px solid %(border_soft)s;
    background: %(surface_alt)s;
    padding: 0;
}
QProgressBar[stepProgress="true"]::chunk {
    border-radius: 5px;
    background: %(chunk_bg)s;
}
QMenu {
    background: %(window_elevated)s;
    color: %(text)s;
    border: 1px solid %(border)s;
    border-radius: 8px;
    padding: 6px;
}
QMenu::item {
    padding: 8px 12px;
    border-radius: 8px;
}
QMenu::item:selected {
    background: %(selection_bg)s;
    color: %(selection_text)s;
}
QToolTip {
    background: %(surface_alt)s;
    color: %(text)s;
    border: 1px solid %(border)s;
    padding: 6px 8px;
}
QPlainTextEdit[logView="true"] {
    background: %(surface_muted)s;
    border: 1px solid %(border)s;
    font-family: "Cascadia Mono";
    font-size: 13px;
}
QFrame[stepCard="true"] {
    background: %(card_bg)s;
    border: 1px solid %(border_soft)s;
    border-top-color: %(card_edge_light)s;
    border-bottom-color: %(card_edge_shade)s;
    border-radius: 10px;
}
QFrame[stepCard="true"]:hover {
    border-color: %(primary_soft)s;
}
QFrame[stepCard="true"][stepOn="false"] {
    background: %(card_off_bg)s;
}
QFrame[stepCard="true"][stepFlash="true"] {
    border: 1px solid %(border_focus)s;
    background: %(tint_bg)s;
}
QFrame[stepCard="true"][stepDragging="true"] {
    background: %(primary_tint)s;
    border: 1px dashed %(border_focus)s;
}
QLabel[stepGhost="true"] {
    background: transparent;
    border: 2px solid %(border_focus)s;
    border-radius: 11px;
}
QLabel[stepGhost="true"][stepBlocked="true"] {
    border-color: %(danger)s;
}
QLabel[stepGrip="true"] {
    background: transparent;
}
QFrame[stepCard="true"] QCheckBox {
    font-weight: 600;
    color: %(text_heading)s;
    background: transparent;
}
QFrame[stepCard="true"][stepOn="false"] QCheckBox {
    color: %(text_soft)s;
}
QLabel[stepBadge="true"] {
    background: %(tint_bg)s;
    color: %(primary)s;
    border: 1px solid %(primary_soft)s;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 700;
}
QLabel[stepBadge="true"][stepOn="false"] {
    background: %(surface_alt)s;
    color: %(text_muted)s;
    border-color: %(border_soft)s;
}
QLabel[stepHint="true"] {
    color: %(text_muted)s;
    font-size: 12px;
    background: transparent;
}
QToolButton[stepTool="true"] {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 0px;
    margin: 0px;
}
QToolButton[stepTool="true"]:hover {
    background: %(surface_alt)s;
    border-color: %(border_soft)s;
}
QToolButton[stepTool="true"]:pressed {
    background: %(primary_tint)s;
    border-color: %(primary_soft)s;
}
QToolButton[stepLock="true"]:hover {
    background: transparent;
    border-color: transparent;
}
QWidget[stepStatusCard="true"] {
    background: %(surface_muted)s;
    border: 1px solid %(border)s;
    border-radius: 8px;
}
QWidget[stepStatusItem="true"] {
    background: %(card_bg)s;
    border: 1px solid %(border_soft)s;
    border-top-color: %(card_edge_light)s;
    border-bottom-color: %(card_edge_shade)s;
    border-radius: 14px;
}
QLabel#StepStatusRunName {
    font-size: 16px;
    font-weight: 700;
    color: %(text_heading)s;
}
QLabel#StepStatusTitle {
    font-size: 13px;
    font-weight: 700;
    color: %(text_heading)s;
}
QLabel#StepStatusPercent {
    font-size: 12px;
    font-weight: 700;
    color: %(text_soft)s;
}
"""


def _theme_tokens(theme: str) -> Dict[str, str]:
    """Return a fresh copy of the token map for ``theme``.

    Any theme name starting with "dark" (case-insensitive) selects the dark
    palette; anything else falls back to the light palette. A copy is returned
    so callers cannot mutate the module-level dictionaries.
    """
    if str(theme).lower().startswith("dark"):
        return dict(_DARK_THEME)
    return dict(_LIGHT_THEME)


_ASSET_DIR = Path(__file__).resolve().parent / "assets"


def _vertical_gradient(*colors: str) -> str:
    """A top-to-bottom QSS gradient through ``colors`` (evenly spaced)."""
    last = max(len(colors) - 1, 1)
    stops = ", ".join(f"stop:{index / last:g} {color}" for index, color in enumerate(colors))
    return f"qlineargradient(x1:0, y1:0, x2:0, y2:1, {stops})"


#: Background gradients built from the shading tokens: name -> token names,
#: listed top to bottom. The template uses them as ``btn_bg``, ``card_bg`` and so on.
_GRADIENTS = {
    "btn_bg": ("btn_top", "btn_mid", "btn_bottom"),
    "btn_hover_bg": ("btn_hover_top", "btn_hover_bottom"),
    "btn_pressed_bg": ("btn_pressed_top", "btn_pressed_bottom"),
    "primary_bg": ("primary_top", "primary_bottom"),
    "primary_hover_bg": ("primary_hover_top", "primary_hover_bottom"),
    "primary_pressed_bg": ("primary_pressed_top", "primary_pressed_bottom"),
    "tint_bg": ("tint_top", "tint_bottom"),
    "card_bg": ("card_top", "card_bottom"),
    "card_off_bg": ("card_off_top", "card_off_bottom"),
    "panel_bg": ("surface", "panel_bottom"),
    "tab_bg": ("tab_top", "tab_bottom"),
    "chunk_bg": ("chunk_top", "progress_chunk"),
}


def build_app_qss(theme: str) -> str:
    """Render the application style sheet for ``theme`` as a QSS string."""
    tokens = _theme_tokens(theme)
    for name, parts in _GRADIENTS.items():
        tokens[name] = _vertical_gradient(*(tokens[part] for part in parts))
    # Combo-box chevron: a small SVG tinted to match the theme's soft text color.
    variant = "dark" if str(theme).lower().startswith("dark") else "light"
    tokens["combo_arrow"] = (_ASSET_DIR / f"chevron-down-{variant}.svg").as_posix()
    tokens["spin_up_arrow"] = (_ASSET_DIR / f"chevron-up-{variant}.svg").as_posix()
    return _APP_QSS_TEMPLATE % tokens


def build_app_palette(theme: str) -> QtGui.QPalette:
    """Build a QPalette matching ``theme`` (complements the QSS style sheet)."""
    tokens = _theme_tokens(theme)
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(tokens["window_bg"]))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(tokens["text"]))
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(tokens["surface_raised"]))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(tokens["surface_alt"]))
    palette.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(tokens["surface_alt"]))
    palette.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(tokens["text"]))
    palette.setColor(QtGui.QPalette.Text, QtGui.QColor(tokens["text"]))
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(tokens["surface_alt"]))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(tokens["text_heading"]))
    palette.setColor(QtGui.QPalette.BrightText, QtGui.QColor(tokens["selection_text"]))
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(tokens["selection_bg"]))
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor(tokens["selection_text"]))
    palette.setColor(QtGui.QPalette.Link, QtGui.QColor(tokens["primary"]))
    palette.setColor(QtGui.QPalette.LinkVisited, QtGui.QColor(tokens["primary_hover"]))
    palette.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor(tokens["text_muted"]))

    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(tokens["text_muted"]))
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(tokens["text_muted"]))
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(tokens["text_muted"]))
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Highlight, QtGui.QColor(tokens["border"]))
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.HighlightedText, QtGui.QColor(tokens["text_muted"]))
    return palette


APP_QSS = build_app_qss("Light")
