"""Updates: a quiet check at start, and the window that offers a new version.

A few seconds after the window opens (at most once a day, and only while
"Ask when a new version is out" is ticked in Settings) the newest release is
asked of GitHub in the background, so the window never waits for the network.
If it is newer than this copy, a window says so: Download, Release notes,
Later (asked again tomorrow) or Skip this version (asked again only for a
newer one). Help > Check for updates asks at once, whatever the settings.
"""

from __future__ import annotations

import threading
import urllib.parse
import urllib.request
import webbrowser
from datetime import date
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QMessageBox

from . import links, prefs


class UpdateService(QObject):
    """Checks for a new release in the background and offers it."""

    _answer = Signal(str, str, str)      # tag, release page, installer address

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._answer.connect(self._offer)

    def start(self, delay_ms: int = 5000) -> None:
        QTimer.singleShot(delay_ms, self._check)

    def _check(self) -> None:
        if not prefs.get("CheckUpdates", True) or not links.repository():
            return
        if links.store_package():      # the Microsoft Store updates its own copy
            return
        today = date.today().isoformat()
        if prefs.get("LastUpdateCheck", "") == today:
            return
        prefs.set("LastUpdateCheck", today)
        threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self) -> None:
        # away from the window: the answer comes back through the signal
        try:
            tag, page, asset = links.latest_release(timeout=8)
        except Exception:  # noqa: BLE001 (offline, private or no release yet: nothing to say)
            return
        self._answer.emit(tag, page, asset)

    def _offer(self, tag: str, page: str, asset: str) -> None:
        if not links.newer(tag, links.version()):
            return
        if prefs.get("SkipVersion", "") == tag:
            return
        offer_update(self.window, tag, page, asset, asked=False)


def offer_update(app, tag: str, page: str, asset: str, *, asked: bool = True) -> None:
    """The window that says a new version is out. ASKED: from Help > Check
    for updates (no Skip, since the person asked)."""
    have = links.version()
    box = QMessageBox(QMessageBox.Information, "Update available",
                      f"RamanSuite {tag.lstrip('vV')} is available (you have {have}).\n\n"
                      "Download it now? Your projects and settings are kept.", parent=app)
    dl = box.addButton("Download", QMessageBox.AcceptRole) if asset else None
    notes = box.addButton("Release notes", QMessageBox.ActionRole)
    skip = None if asked else box.addButton("Skip this version", QMessageBox.DestructiveRole)
    later = box.addButton("Later", QMessageBox.RejectRole)
    box.setDefaultButton(dl or notes)
    box.setEscapeButton(later)
    box.exec()
    c = box.clickedButton()
    if c is notes:
        webbrowser.open(page or links.repository() + "/releases/latest")
    elif skip is not None and c is skip:
        prefs.set("SkipVersion", tag)
    elif dl is not None and c is dl:
        download(app, asset)


def download(app, asset: str) -> None:
    """The installer into Downloads, then the folder opened."""
    from . import widgets as W
    dest = Path.home() / "Downloads"
    if not dest.is_dir():
        import tempfile
        dest = Path(tempfile.gettempdir())
    f = dest / Path(urllib.parse.urlparse(asset).path).name
    d = W.busy_dialog(app, "Downloading...", "Update")
    try:
        req = urllib.request.Request(asset, headers={"User-Agent": "RamanSuite"})
        with urllib.request.urlopen(req, timeout=120) as r, open(f, "wb") as out:
            out.write(r.read())
    except Exception as e:  # noqa: BLE001
        d.close()
        QMessageBox.warning(app, "Update", f"The download failed: {e}")
        return
    d.close()
    import sys
    how = {"win32": "double-click it to install the new version",
           "darwin": "open it and drag RamanSuite into Applications"}.get(
        sys.platform, "install it: double-click it, or run  sudo apt install ./ followed by its name")
    QMessageBox.information(app, "Downloaded", f"Saved to {f}.\n\nClose RamanSuite, then {how}.")
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(dest)))      # the folder, on any system
