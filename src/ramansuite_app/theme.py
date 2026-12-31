"""The look of the window, in one place (Theme.m): palette, font, style sheet.

Light, sepia, dark, or the system's choice. One flat plane: the cards are
the workspace's own colour, set apart by a thin border only.
"""

from __future__ import annotations

import sys

from . import prefs

MODES = ("light", "sepia", "dark", "system")

_PALETTES = {
    "light": dict(
        Navy=(0.106, 0.157, 0.259), NavyHi=(0.165, 0.231, 0.357), NavyText=(0.780, 0.820, 0.890),
        Accent=(0.149, 0.420, 0.800), AccentDark=(0.110, 0.330, 0.650),
        Workspace=(1, 1, 1), Card=(1, 1, 1), Border=(0.835, 0.851, 0.882),
        Text=(0.133, 0.153, 0.200), Muted=(0.455, 0.486, 0.549), Button=(1, 1, 1),
        Grid=(0.880, 0.890, 0.910), StatusBar=(1, 1, 1), StatusText=(0.110, 0.110, 0.130),
        StatusRule=(0.780, 0.780, 0.800), Tint=(0.906, 0.937, 0.988),
        Hover=(0.953, 0.965, 0.984), Sub=(0.961, 0.969, 0.980), Line=(0.839, 0.871, 0.910),
        Soft=(0.890, 0.910, 0.937), Input=(1, 1, 1)),
    "sepia": dict(
        Navy=(0.243, 0.188, 0.141), NavyHi=(0.330, 0.262, 0.200), NavyText=(0.905, 0.855, 0.780),
        Accent=(0.612, 0.380, 0.200), AccentDark=(0.490, 0.290, 0.140),
        Workspace=(0.973, 0.949, 0.906), Card=(0.973, 0.949, 0.906), Border=(0.871, 0.816, 0.729),
        Text=(0.231, 0.184, 0.141), Muted=(0.541, 0.478, 0.400), Button=(0.988, 0.973, 0.945),
        Grid=(0.902, 0.863, 0.796), StatusBar=(0.973, 0.949, 0.906),
        StatusText=(0.290, 0.231, 0.180), StatusRule=(0.871, 0.816, 0.729),
        Tint=(0.933, 0.878, 0.796), Hover=(0.953, 0.918, 0.859), Sub=(0.949, 0.914, 0.851),
        Line=(0.843, 0.780, 0.690), Soft=(0.890, 0.843, 0.765), Input=(0.992, 0.980, 0.957)),
    "dark": dict(
        Navy=(0.071, 0.094, 0.149), NavyHi=(0.130, 0.170, 0.250), NavyText=(0.780, 0.820, 0.890),
        Accent=(0.290, 0.530, 0.910), AccentDark=(0.380, 0.610, 0.960),
        Workspace=(0.137, 0.157, 0.200), Card=(0.137, 0.157, 0.200), Border=(0.240, 0.270, 0.330),
        Text=(0.900, 0.920, 0.950), Muted=(0.600, 0.640, 0.710), Button=(0.170, 0.190, 0.240),
        Grid=(0.250, 0.280, 0.340), StatusBar=(0.137, 0.157, 0.200),
        StatusText=(0.820, 0.850, 0.900), StatusRule=(0.250, 0.280, 0.340),
        Tint=(0.170, 0.240, 0.380), Hover=(0.170, 0.200, 0.260), Sub=(0.160, 0.180, 0.230),
        Line=(0.300, 0.330, 0.400), Soft=(0.240, 0.270, 0.330), Input=(0.115, 0.130, 0.170)),
}

_current: str | None = None


def mode() -> str:
    global _current
    if _current is None:
        m = str(prefs.get("Theme", "light"))
        _current = m if m in MODES else "light"
    return _current


def set_mode(m: str) -> None:
    global _current
    if m not in MODES:
        raise ValueError(f"Theme must be one of {', '.join(MODES)}.")
    prefs.set("Theme", m)
    _current = m


def resolved() -> str:
    m = mode()
    return _system() if m == "system" else m


def resolved_system() -> str:
    """What "system" means right now: light or dark."""
    return _system()


def _system() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                               r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
            if winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0:
                return "dark"
        except OSError:
            pass
    return "light"


def colors() -> dict:
    return _PALETTES[resolved()]


def is_dark() -> bool:
    return resolved() == "dark"


def hex(rgb) -> str:  # noqa: A001
    return "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in rgb[:3])


def font() -> str:
    if sys.platform == "win32":
        return "Segoe UI"
    if sys.platform == "darwin":
        return "Helvetica Neue"
    return "Helvetica"


def plural(n, one, many) -> str:
    return one if n == 1 else many


# =============================================================================
#  Icons (Theme.icon, Theme.buttonIcons)
# =============================================================================
ICONS = __import__("pathlib").Path(__file__).parent / "resources" / "icons"


class IconFile(str):
    """An icon's file, which remembers what was asked for (REQ: name and
    variant), so a change of theme can look the icon up again."""
    req: tuple = ()


def icon(name: str, variant: str = "ink") -> str:
    """The file of one of the interface's line icons, or "".
    VARIANT: "" (rail text colour), "on" (white, for the selected stage and
    accent buttons), "ink" (the text colour), "tool" / "toolon" (card tools)."""
    asked = variant
    if is_dark():
        variant = {"ink": "on", "tool": "toolon"}.get(variant, variant)
    f = ICONS / (name + (f"_{variant}" if variant else "") + ".svg")
    out = IconFile(f.as_posix() if f.is_file() else "")
    out.req = (name, asked)
    return out


# Which icon goes beside which button, by its text: one table for the whole
# application. An icon is shared only by buttons that do the same thing.
BUTTON_ICONS = {
    "Fit spectrum   F5": "run", "Fit spectrum": "run", "Apply step": "run", "Draw": "run",
    "Fit all": "batch", "Apply all ticked": "batch",
    "Save progress": "save", "Save a snapshot now": "save", "Save step": "save", "Save all": "save",
    "Save offset": "save", "Save normalised": "save", "Save all variants": "save",
    "Save figure": "save", "Save current": "save",
    "Final save...": "check", "Final save": "check",
    "Reset to start": "reset", "Reset to raw": "reset",
    "Reload input": "import", "Reload final fits": "import",
    "Folder...": "project", "Browse": "project",
    "Export CSV...": "export", "Export...": "export",
    "Copy": "copy", "Copy the plot's data": "copy",
    "Results...": "table", "Details...": "info", "Snapshots...": "history",
    "Add peak": "add-peak", "Add background": "plus", "Auto-model": "search",
    "Seed from data": "seed", "Background tool...": "baseline", "Background...": "baseline",
    "Remove term": "delete", "Fit this peak": "zoom", "Pick": "range", "Pop out": "link",
    "Fit Si...": "calibrate", "Scan folder": "scan", "Metadata rules...": "settings",
}


def button_icon(text: str, primary: bool = False) -> str:
    name = BUTTON_ICONS.get(str(text).strip())
    return icon(name, "on" if primary else "ink") if name else ""


# =============================================================================
#  The style sheet (Theme.stylesheet, Theme.styleOne)
# =============================================================================
def _mix(a, b, t):
    return tuple((1 - t) * x + t * y for x, y in zip(a, b))


def stylesheet() -> str:
    """Every window's look, as MATLAB's uifigures are drawn: rounded 7 px
    controls with a soft border, cards with 9 px corners, a bold button as
    the accent action, tables without grid lines, thin pill scroll bars."""
    C = colors()
    c = {k: hex(v) for k, v in C.items()}
    hair = hex(_mix(C["Card"], C["Soft"], 0.45))
    thumb = hex(_mix(C["Card"], C["Muted"], 0.35))
    over = hex(_mix(C["Card"], C["Muted"], 0.65))
    f = font()
    # the project tree: a light panel with dark text (dark theme: the dark field)
    tree_bg, tree_fg = ("#F0F5FC", "#1F2942") if resolved() == "light" else (c["Input"], c["Text"])
    chk = _icon("check_on.svg")
    tick = _icon("check_ink.svg") if not is_dark() else chk
    # a heading written in dark blue by hand: the accent's dark in sepia and dark (Theme.darken)
    heading = "#33476B" if resolved() == "light" else c["AccentDark"]
    # the tiles' tints (InfoPanel, retinted as Theme.retint does)
    light = resolved() == "light"
    tile_bg = "#FAFBFD" if light else c["Sub"]
    tile_line = "#E3E8EF" if light else c["Soft"]
    acc_bg = "#F2F6FD" if light else c["Sub"]
    acc_line = "#D4E2F7" if light else c["Line"]
    if is_dark():
        good_bg, good_line, good_v = "#1C2C24", "#2A5A40", "#7FD1A2"
        warn_bg, warn_line, warn_v = "#2E2717", "#6A5220", "#F0C46A"
        bad_bg, bad_line, bad_v = "#2E1A1F", "#6A2A36", "#F08A9C"
    else:
        good_bg, good_line, good_v = "#F2FAF5", "#CDE7D7", "#1E6A44"
        warn_bg, warn_line, warn_v = "#FFF8EA", "#F4DDB0", "#8A5300"
        bad_bg, bad_line, bad_v = "#FDF2F4", "#F2CCD4", "#A3263B"
    arrow = "on" if is_dark() else "ink"          # light on a dark field
    down = _icon(f"chevron-down_{arrow}.svg")
    up = _icon(f"chevron-up_{arrow}.svg")
    return f"""
* {{ font-family: "{f}"; font-size: 12px; color: {c['Text']}; }}
QMainWindow, QDialog, QStackedWidget, QWidget#workspace {{ background: {c['Workspace']}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QToolTip {{ background: {c['Card']}; color: {c['Text']}; border: 1px solid {c['Line']}; padding: 4px; }}
QLabel {{ background: transparent; }}

/* ---- cards ---- */
QFrame#card {{ background: {c['Card']}; border: 1px solid {c['Soft']}; border-radius: 9px; }}
QFrame#cardHead {{ background: transparent; border: none; }}
QFrame#cardRule {{ background: {c['Border']}; border: none; max-height: 1px; min-height: 1px; }}
QWidget#cardBody {{ background: {c['Card']}; border: none; border-bottom-left-radius: 9px;
    border-bottom-right-radius: 9px; }}
QLabel#cardTitle {{ font-weight: bold; font-size: 12px; }}
QLabel#cardNote {{ color: {c['Muted']}; font-size: 11px; }}
QLabel#stageTitle {{ font-size: 18px; font-weight: bold; }}
QLabel[muted="true"] {{ color: {c['Muted']}; }}
QLabel[section="true"] {{ color: {c['Muted']}; font-weight: bold; font-size: 11px; }}

/* ---- the rail (RamanApp.buildRail, HtmlList "rail", ProjectTree) ---- */
QFrame#rail {{ background: {c['Navy']}; }}
QFrame#rail QWidget {{ background: transparent; }}
QLabel#railName {{ color: #ffffff; font-size: 17px; font-weight: bold; }}
QLabel#railVersion {{ color: {c['NavyText']}; font-size: 10px; }}
QLabel#railHead {{ color: #808FAD; font-size: 10px; font-weight: bold; }}
QLabel#railLast {{ color: #9ECCFF; font-size: 10.5px; }}
QPushButton#railStage {{ background: transparent; border: none; border-radius: 7px; color: {c['NavyText']};
    text-align: left; padding: 0 12px; font-size: 13px; min-height: 0; }}
QPushButton#railStage:hover {{ background: rgba(255,255,255,0.07); }}
QPushButton#railStage:checked {{ background: {c['Accent']}; color: #ffffff; font-weight: 600; }}
QPushButton#railStage[folded="true"] {{ text-align: center; padding: 0; }}
QPushButton#railToggle {{ background: transparent; border: none; border-radius: 6px; color: {c['NavyText']};
    font-size: 16px; padding: 0; min-height: 0; }}
QPushButton#railToggle:hover {{ background: rgba(255,255,255,0.10); }}
QFrame#rail QTreeWidget#projectTree {{ background: {tree_bg}; border: none; border-radius: 0;
    color: {tree_fg}; font-size: 11.5px; padding: 2px; }}
QTreeWidget#projectTree::item {{ padding: 1px 0; }}
QTreeWidget#projectTree::item:hover {{ background: {c['Hover']}; }}
QTreeWidget#projectTree::item:selected {{ background: {c['Tint']}; color: #141F40; }}
QPushButton#railLink {{ background: transparent; border: none; color: {c['NavyText']}; padding: 0 6px;
    font-size: 12px; min-height: 0; }}
QPushButton#railLink:hover {{ text-decoration: underline; }}
QLabel#railSep {{ color: #7F8DA6; font-size: 12px; padding: 0 2px; }}

/* ---- the stage's title and the status bar ---- */
QFrame#stageHead {{ background: {c['Card']}; }}
QFrame#statusBar {{ background: {c['StatusBar']}; }}
QLabel#statusPane {{ color: {c['StatusText']}; font-size: 11px; }}
QLabel#statusPane[bold="true"] {{ font-weight: bold; }}
QLabel#statusPane[muted="true"] {{ color: {c['Muted']}; }}
QFrame#statusRule {{ background: {c['StatusRule']}; border: none; }}
QPushButton#statusLink {{ background: transparent; border: none; color: {c['StatusText']};
    padding: 0; font-size: 11px; text-decoration: underline; min-height: 0; text-align: left; }}
QPushButton#statusLink[bold="true"] {{ font-weight: bold; }}

/* ---- a flat list of rows (HtmlList "light"): the correction sequence ---- */
QFrame#seqRow {{ background: transparent; border-radius: 7px; }}
QFrame#seqRow:hover {{ background: {c['Hover']}; }}
QFrame#seqRow[sel="true"] {{ background: {c['Tint']}; border-left: 3px solid {c['Accent']};
    border-top-left-radius: 3px; border-bottom-left-radius: 3px; }}
QLabel#seqLabel {{ font-size: 13px; }}
QLabel#seqLabel[muted="true"] {{ color: {c['Muted']}; }}
QLabel#seqLabel[sel="true"] {{ color: {c['AccentDark']}; font-weight: 600; }}
QLabel#seqNote {{ color: #2E7D4F; font-weight: bold; font-size: 12px; }}

/* ---- information as tiles (InfoPanel) ---- */
QLabel#infoTitle {{ font-size: 10.5px; font-weight: bold; color: {c['Muted']}; letter-spacing: 1px; }}
QPushButton#infoLink {{ background: transparent; border: none; color: {c['Accent']}; font-size: 11.5px;
    padding: 0; min-height: 0; }}
QPushButton#infoLink:hover {{ text-decoration: underline; }}
QFrame#infoTile {{ border: 1px solid {tile_line}; border-radius: 7px; background: {tile_bg}; }}
QFrame#infoTile[kind="good"] {{ border-color: {good_line}; background: {good_bg}; }}
QFrame#infoTile[kind="warn"] {{ border-color: {warn_line}; background: {warn_bg}; }}
QFrame#infoTile[kind="bad"] {{ border-color: {bad_line}; background: {bad_bg}; }}
QFrame#infoTile[kind="accent"] {{ border-color: {acc_line}; background: {acc_bg}; }}
QLabel#infoKey {{ font-size: 10.5px; color: {c['Muted']}; }}
QLabel#infoValue {{ font-size: 12.5px; font-weight: 600; }}
QLabel#infoValue[kind="good"] {{ color: {good_v}; }}
QLabel#infoValue[kind="warn"] {{ color: {warn_v}; }}
QLabel#infoValue[kind="bad"] {{ color: {bad_v}; }}
QLabel#infoValue[kind="muted"] {{ color: {c['Muted']}; font-weight: normal; }}
QLabel#infoValue[kind="accent"] {{ color: {c['AccentDark']}; }}
QLabel#infoNote {{ font-size: 12px; color: {c['Muted']}; padding: 8px 10px; border: 1px dashed {c['Line']};
    border-radius: 7px; }}

/* ---- the Physics stage's report (a page, not a box) ---- */
QTextBrowser#phReport {{ background: transparent; border: none; padding: 0; }}

/* ---- the Fit stage's titled panels and read-outs ---- */
QLabel#panelTitle {{ font-weight: bold; font-size: 12px; padding: 2px 6px 2px 6px; }}
QLabel#paramsTitle {{ font-weight: bold; font-size: 13px; color: {heading}; }}
QLabel#paramsSub {{ font-weight: bold; color: {heading}; }}
QLabel#sectionBlue {{ font-weight: bold; color: {heading}; }}
QLabel#fitFlag {{ font-size: 11px; color: #BF3326; }}

/* ---- the theme tiles (Settings) ---- */
QFrame#themeTile {{ border: 1.5px solid {c['Soft']}; border-radius: 10px; background: {c['Card']}; }}
QFrame#themeTile:hover {{ border-color: {c['Line']}; }}
QFrame#themeTile[on="true"] {{ border: 2px solid {c['Accent']}; }}
QFrame#themeLabel {{ border: none; border-top: 1px solid {c['Soft']}; background: transparent; }}

/* ---- buttons ---- */
QPushButton, QToolButton {{ background: {c['Button']}; color: {c['Text']}; border: 1px solid {c['Line']};
    border-radius: 7px; padding: 4px 5px; min-height: 20px; }}
QPushButton:hover, QToolButton:hover {{ border-color: {c['Accent']}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {c['Tint']}; }}
QPushButton:checked, QToolButton:checked {{ background: {c['Tint']}; border-color: {c['Accent']}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {c['Muted']}; border-color: {c['Soft']}; }}
QPushButton[primary="true"] {{ background: {c['Accent']}; color: #ffffff; border: 1px solid {c['AccentDark']};
    font-weight: bold; }}
QPushButton[primary="true"]:hover {{ background: {c['AccentDark']}; }}
QPushButton[primary="true"]:disabled {{ background: {c['Soft']}; color: {c['Muted']}; }}
QToolButton#cardTool {{ padding: 2px 4px; min-height: 18px; min-width: 16px; font-size: 11px;
    border-radius: 7px; }}
QToolButton#cardTool[iconOnly="true"], QPushButton[iconOnly="true"] {{ padding: 0; }}
QToolButton#cardTool[primary="true"] {{ background: {c['Accent']}; color: #ffffff; font-weight: bold;
    border: 1px solid {c['AccentDark']}; }}
QPushButton#link {{ background: transparent; border: none; padding: 0; color: {c['Accent']}; }}
QPushButton#link:hover {{ text-decoration: underline; }}

/* ---- inputs: one shape for every box you type in or choose from ---- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QListWidget, QListView {{
    background: {c['Input']}; border: 1px solid {c['Line']}; border-radius: 7px; padding: 3px 6px;
    selection-background-color: {c['Tint']}; selection-color: {c['Text']}; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {c['Muted']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus,
QTextEdit:focus {{ border-color: {c['Accent']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {c['Muted']}; background: {c['Sub']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({down}); width: 12px; height: 12px; }}
/* the list a dropdown opens: under the field, as wide as it, flat rows with air */
QComboBox {{ combobox-popup: 0; }}
QComboBox QAbstractItemView {{ background: {c['Input']}; border: 1px solid {c['Line']}; border-radius: 0;
    padding: 4px; margin: 0; outline: none; color: {c['Text']};
    selection-background-color: {c['Tint']}; selection-color: {c['Text']}; }}
QComboBox QAbstractItemView::item {{ min-height: 24px; padding: 0 8px; border: none; border-radius: 5px;
    color: {c['Text']}; }}
QComboBox QAbstractItemView::item:hover {{ background: {c['Hover']}; }}
QComboBox QAbstractItemView::item:selected {{ background: {c['Tint']}; color: {c['Text']}; }}
QComboBox QAbstractItemView::item:disabled {{ color: {c['Muted']}; }}
QAbstractSpinBox {{ padding-right: 18px; }}
/* uidropdown and uispinner are as tall as uieditfield: one height for every field */
QComboBox, QAbstractSpinBox {{ padding-top: 2px; padding-bottom: 2px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 16px;
    border: none; border-left: 1px solid {c['Line']}; background: {c['Input']}; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 7px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 7px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {c['Tint']}; }}
QAbstractSpinBox::up-arrow {{ image: url({up}); width: 9px; height: 9px; }}
QAbstractSpinBox::down-arrow {{ image: url({down}); width: 9px; height: 9px; }}
QListWidget::item:selected, QListView::item:selected {{ background: {c['Tint']}; color: {c['Text']}; }}
QListWidget::item {{ padding: 2px 2px; }}  /* a uilistbox row: 19 px */

/* ---- tick boxes ---- */
QCheckBox, QRadioButton {{ spacing: 3px; background: transparent; }}
QCheckBox::indicator, QTableView::indicator {{ width: 12px; height: 12px; border: 1px solid {c['Muted']};
    border-radius: 4px; background: {c['Input']}; }}
QCheckBox::indicator:hover, QTableView::indicator:hover {{ border-color: {c['Accent']}; }}
QCheckBox::indicator:checked, QTableView::indicator:checked {{ image: url({tick}); }}

/* an HTML table's ticks (HtmlTable): filled with the accent */
QTableView[html="true"]::indicator:checked {{ background: {c['Accent']}; border-color: {c['Accent']};
    image: url({chk}); }}

/* ---- tables: no grid, rows parted by a hairline, a shaded header ---- */
QTableView, QTreeView, QListView {{ outline: none; }}  /* no dotted focus frame on the clicked cell */
QTableView {{ background: {c['Card']}; border: none; gridline-color: {hair};
    selection-background-color: {c['Tint']}; selection-color: {c['Text']}; alternate-background-color: {c['Sub']}; }}
QTableView::item {{ border-bottom: 1px solid {hair}; padding: 0 4px; }}
QHeaderView::section {{ background: {c['Sub']}; color: {c['Muted']}; font-weight: bold; border: none;
    border-left: 1px solid {hair}; border-bottom: 1px solid {c['Soft']}; padding: 4px 6px; }}
QHeaderView {{ background: {c['Sub']}; }}
QTableCornerButton::section {{ background: {c['Sub']}; border: none; }}

/* ---- tabs (MATLAB's uitabgroup) and pill tabs ---- */
QTabWidget::pane {{ border: 1px solid {c['Soft']}; background: {c['Card']}; top: -1px; }}
QTabWidget#cardTabs::pane {{ border: none; border-top: 1px solid {c['Soft']}; }}  /* inside a card: one edge, the card's */
QTabBar::tab {{ background: {c['Sub']}; color: {c['Muted']}; border: 1px solid {c['Soft']};
    border-bottom: none; border-top-left-radius: 7px; border-top-right-radius: 7px;
    padding: 4px 12px; margin-right: 1px; }}
QTabBar::tab:selected {{ background: {c['Card']}; color: {c['Text']}; font-weight: 600; }}
QWidget#pillBar {{ background: {c['Workspace']}; }}
QPushButton#pill {{ background: {c['Card']}; border: 1px solid {c['Line']}; border-radius: 7px;
    padding: 0 18px; font-size: 13px; min-height: 0; }}
QPushButton#pill:hover {{ background: {c['Hover']}; }}
QPushButton#pill:checked {{ background: {c['Tint']}; border-color: {c['Accent']}; color: {c['AccentDark']};
    font-weight: 600; }}

/* ---- scroll bars: a thin pill, no arrows, no track ---- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {thumb}; border-radius: 3px; margin: 3px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {over}; margin: 2px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; border: none; width: 0; height: 0; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 8px; }}
QSplitter::handle:vertical {{ height: 8px; }}
QAbstractSpinBox[plain="true"] {{ padding-right: 6px; }}
QAbstractSpinBox[plain="true"]::up-button, QAbstractSpinBox[plain="true"]::down-button {{ width: 0px;
    border: none; }}
QAbstractSpinBox[plain="true"]::up-arrow, QAbstractSpinBox[plain="true"]::down-arrow {{ width: 0px;
    height: 0px; image: none; }}
QProgressBar {{ border: 1px solid {c['Line']}; border-radius: 7px; text-align: center; height: 12px; }}
QProgressBar::chunk {{ background: {c['Accent']}; border-radius: 6px; }}
QMenuBar {{ background: #f0f0f0; color: #000000; }}
QMenuBar::item {{ color: #000000; padding: 2px 8px; background: transparent; }}
QMenuBar::item:selected {{ background: #dcdcdc; }}
QMenu {{ background: #ffffff; color: #000000; border: 1px solid #c8c8c8; }}
QMenu::item {{ color: #000000; padding: 4px 22px; }}
QMenu::item:selected {{ background: #e5f0fb; }}
QMenu::item:disabled {{ color: #9a9a9a; }}
"""


def _icon(name: str) -> str:
    from pathlib import Path
    return (Path(__file__).parent / "resources" / "icons" / name).as_posix()


def plot_colors() -> dict:
    """Colours for the live plots: white axes, muted ticks (Theme.styleOne, UIAxes)."""
    c = colors()
    return dict(background="#ffffff" if not is_dark() else hex(c["Card"]), foreground=hex(c["Text"]),
                grid=hex(c["Grid"]), accent=hex(c["Accent"]), muted=hex(c["Muted"]))


def apply(app) -> None:
    """The look for the whole application: Fusion, the palette, the style
    sheet, once per theme, since re-applying restyles every widget."""
    from PySide6.QtGui import QColor, QPalette
    if getattr(app, "_rs_theme", None) == resolved():
        return
    _padded_reset()
    first = getattr(app, "_rs_theme", None) is None
    app._rs_theme = resolved()
    if app.style().name().lower() != "fusion":
        app.setStyle("Fusion")
    # a change of theme restyles every widget: the dropdown watcher (Python,
    # called for every event) stands aside meanwhile, or it costs seconds
    styler = getattr(app, "_rs_dropdowns", None)
    if styler is not None:
        app.removeEventFilter(styler.f)
    c = colors()
    q = lambda k: QColor(hex(c[k]))  # noqa: E731
    pal = QPalette()
    for role, key in ((QPalette.Window, "Workspace"), (QPalette.Base, "Input"),
                      (QPalette.AlternateBase, "Sub"), (QPalette.Button, "Button"),
                      (QPalette.Text, "Text"), (QPalette.WindowText, "Text"),
                      (QPalette.ButtonText, "Text"), (QPalette.ToolTipBase, "Card"),
                      (QPalette.ToolTipText, "Text"), (QPalette.Highlight, "Tint"),
                      (QPalette.HighlightedText, "Text"), (QPalette.PlaceholderText, "Muted")):
        pal.setColor(role, q(key))
    app.setPalette(pal)
    # the style sheet reaches widgets only: plot legends and other drawn
    # text take the application's font, so it is the interface's too
    from PySide6.QtGui import QFont
    if first:
        f = QFont(font())
        f.setPixelSize(12)
        app.setFont(f)
    app.setStyleSheet(stylesheet())
    if styler is not None:
        app.installEventFilter(styler.f)
    _style_dropdowns(app)


def _padded_reset() -> None:
    """Padded button icons are cached by file: a new theme draws them anew."""
    import sys as _sys
    w = _sys.modules.get("ramansuite_app.widgets")
    if w is not None:
        w._padded_cache.clear()


class _DropdownStyler:
    """Gives every dropdown a styled delegate as it is made: Qt's own popup
    delegate ignores the style sheet's rows (padding, hover, the selection)."""

    def __init__(self, app):
        from PySide6.QtCore import QEvent, QObject, Qt

        class F(QObject):
            def eventFilter(self, o, e):  # noqa: N802 (Qt's name)
                if e.type() == QEvent.Polish:
                    from PySide6.QtWidgets import QComboBox, QStyledItemDelegate
                    if isinstance(o, QComboBox) and not o.property("_rsStyled"):
                        o.setProperty("_rsStyled", True)
                        o.setItemDelegate(QStyledItemDelegate(o))
                elif e.type() == QEvent.Show and o.metaObject().className() == "QComboBoxPrivateContainer":
                    # the list as wide as its longest item, never cut to the
                    # box's own width (a narrow box in a fixed column)
                    from PySide6.QtWidgets import QAbstractItemView
                    v = o.findChild(QAbstractItemView)
                    if v is not None and v.model() is not None and v.model().rowCount():
                        sb = v.verticalScrollBar()
                        need = (v.sizeHintForColumn(0) + 2 * v.frameWidth() + 2 * o.frameWidth() + 8
                                + (sb.sizeHint().width() if sb.isVisible() else 0))
                        if o.width() < need:
                            o.resize(need, o.height())
                elif e.type() == QEvent.Show and getattr(o, "isWindow", None) and o.isWindow() \
                        and o.windowType() in (Qt.Window, Qt.Dialog):
                    # every window whole on the screen, its title bar in view
                    from PySide6.QtCore import QTimer
                    from . import widgets
                    QTimer.singleShot(0, lambda w=o: widgets.keep_on_screen(w))
                return False

        self.f = F(app)
        app.installEventFilter(self.f)


def _style_dropdowns(app) -> None:
    if getattr(app, "_rs_dropdowns", None) is None:
        app._rs_dropdowns = _DropdownStyler(app)


def tinted(name: str, colour, size: int = 18):
    """An interface icon drawn in COLOUR (the raw line icon, whose strokes are
    currentColor, how HtmlList colours the rail's icons)."""
    from pathlib import Path

    from PySide6.QtCore import QByteArray, Qt
    from PySide6.QtGui import QIcon, QPainter, QPixmap
    from PySide6.QtSvg import QSvgRenderer
    f = Path(__file__).parent / "resources" / "icons" / "raw" / f"{name}.svg"
    if not f.is_file():
        return QIcon()
    col = colour if isinstance(colour, str) else hex(colour)
    svg = f.read_text(encoding="utf-8").replace("currentColor", col)
    r = QSvgRenderer(QByteArray(svg.encode()))
    icon = QIcon()
    for scale in (1, 2):
        pm = QPixmap(size * scale, size * scale)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        r.render(p)
        p.end()
        pm.setDevicePixelRatio(scale)
        icon.addPixmap(pm)
    return icon
