"""Help > Uninstall RamanSuite: remove the program, and say what happens to
what you made.

Your projects are folders you chose: neither uninstalling nor updating ever
touches them. RamanSuite's own settings (preferences, recent projects, crash
reports, recovery backups made with no project open) live in its settings
folder; you choose whether they stay, for a later install, or go. An update
replaces the program only and keeps everything.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

from PySide6.QtWidgets import QApplication, QMessageBox


def product_code() -> str:
    """The installed RamanSuite's Windows Installer code ({GUID}), or ""."""
    if sys.platform != "win32":
        return ""
    import winreg
    keys = [(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall")]
    for root, path in keys:
        try:
            base = winreg.OpenKey(root, path)
        except OSError:
            continue
        for i in range(winreg.QueryInfoKey(base)[0]):
            try:
                name = winreg.EnumKey(base, i)
                k = winreg.OpenKey(base, name)
                shown = str(winreg.QueryValueEx(k, "DisplayName")[0])
            except OSError:
                continue
            if shown == "RamanSuite" and name.startswith("{"):
                return name
    return ""


def uninstall(window) -> bool:
    """Ask, then start the Windows uninstaller and close RamanSuite."""
    from ramansuite.util.perf import settings_folder
    code = product_code()
    if sys.platform != "win32":
        # a .dmg's app is moved to the Bin, a .deb removed with apt; the settings stay or go by hand
        where = ("Move RamanSuite from Applications to the Bin" if sys.platform == "darwin"
                 else "Run  sudo apt remove ramansuite-app ")
        QMessageBox.information(window, "Uninstall RamanSuite",
                                f"{where} to uninstall it. Your projects are your own folders and are "
                                f"kept. RamanSuite's settings are in\n{settings_folder()}\ndelete that "
                                "folder too if you want them gone.")
        return False
    from .links import store_package
    if store_package():
        # the Microsoft Store's copy: Windows removes it, with the settings it kept
        QMessageBox.information(window, "Uninstall RamanSuite",
                                "This copy of RamanSuite comes from the Microsoft Store. To remove it, "
                                "right-click RamanSuite in the Start menu and choose Uninstall, or use "
                                "Settings > Apps. Your projects are your own folders and are kept.")
        return False
    if not code:
        QMessageBox.information(window, "Uninstall RamanSuite",
                                "RamanSuite is not installed on this computer as a program (it runs "
                                "from its source), so there is nothing to uninstall.")
        return False
    folder = settings_folder()
    box = QMessageBox(QMessageBox.Question, "Uninstall RamanSuite",
                      "Remove RamanSuite from this computer?\n\n"
                      "Your projects are your own folders: they are always kept.\n\n"
                      "RamanSuite's settings (preferences, recent projects, crash reports and backups) "
                      "can stay, ready for a later install, or be removed.", parent=window)
    box.setDetailedText(f"Settings folder:\n{folder}")
    keep = box.addButton("Uninstall, keep my settings", QMessageBox.AcceptRole)
    wipe = box.addButton("Uninstall and remove my settings", QMessageBox.DestructiveRole)
    cancel = box.addButton("Cancel", QMessageBox.RejectRole)
    box.setDefaultButton(keep)
    box.setEscapeButton(cancel)
    box.exec()
    c = box.clickedButton()
    if c not in (keep, wipe):
        return False
    # unsaved work first: the window's own close asks, as it always does
    if not window.close():
        return False
    from . import crash
    crash.clean_exit()
    if c is wipe:
        shutil.rmtree(folder, ignore_errors=True)
    # the Windows uninstaller (it asks for permission), once RamanSuite has gone
    subprocess.Popen(["msiexec", "/x", code],
                     creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    QApplication.quit()
    return True
