"""Bring the installer definition (Briefcase's .wxs) in line with pyproject.toml,
and make the install quick. Run by tools/build_msi.ps1 before each build.

Briefcase writes the .wxs once, when the build folder is first made, and does
not write it again on an update; so a new version, publisher or web address
in pyproject.toml would otherwise not reach the installer. Also:

* MSIFASTINSTALL=7: no System Restore point before installing (that alone
  can take a minute or more), no full file costing, fewer progress messages.
* CompressionLevel mszip: the files unpack several times faster than with the
  default compression, for a somewhat larger installer.
* Running the installer of the version already installed: Briefcase goes
  straight to removing the program, so someone reinstalling ends up with
  nothing. Here they choose, Repair (install it again) or Remove.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = "https://ramansuite.github.io"


def tune(wxs: Path) -> list[str]:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    bc = cfg["tool"]["briefcase"]
    version, author = str(bc["version"]), str(bc["author"])
    s = wxs.read_text(encoding="utf-8")
    done = []
    m = re.search(r'Manufacturer="([^"]*)"', s)
    if m and m.group(1) != author:
        old = m.group(1)
        # the publisher, the folder under Program Files and the registry key
        s = s.replace(f'Manufacturer="{old}"', f'Manufacturer="{author}"')
        s = s.replace(f'<Directory Name="{old}">', f'<Directory Name="{author}">')
        s = s.replace(f"Software\\{old}\\", f"Software\\{author}\\")
        done.append(f"publisher {author}")
    # one folder, Program Files\RamanSuite, not RamanSuite\RamanSuite when the
    # publisher and the program have the same name
    s, n = re.subn(r'<Directory Name="([^"]+)">\s*<Directory Id="INSTALLFOLDER" Name="\1" />\s*</Directory>',
                   r'<Directory Id="INSTALLFOLDER" Name="\1" />', s)
    if n:
        done.append("one install folder")
    s, n = re.subn(r'(<Package\b[^>]*?\bVersion=")[^"]*(")', rf"\g<1>{version}\g<2>", s, count=1)
    if n:
        done.append(f"version {version}")
    s, n = re.subn(r'(<Property Id="ARPURLINFOABOUT" Value=")[^"]*(")', rf"\g<1>{WEBSITE}\g<2>", s)
    if n:
        done.append(f"web page {WEBSITE}")
    if 'Id="MSIFASTINSTALL"' not in s:
        s = s.replace('<Property Id="ARPNOMODIFY" Value="1" />',
                      '<Property Id="ARPNOMODIFY" Value="1" />\n'
                      '        <!-- no restore point, no full costing: a much quicker install -->\n'
                      '        <Property Id="MSIFASTINSTALL" Value="7" />', 1)
        done.append("fast install")
    if "CompressionLevel=" not in s:
        s = s.replace('<Media Id="1" Cabinet="product.cab" EmbedCab="yes" />',
                      '<Media Id="1" Cabinet="product.cab" EmbedCab="yes" CompressionLevel="mszip" />', 1)
        done.append("mszip compression")
    if 'Dialog="MaintenanceTypeDlg"' not in s:
        s = maintenance_choice(s)
        done.append("repair or remove when run again")
    wxs.write_text(s, encoding="utf-8")
    return done


def _publish(dialog: str, control: str, attrs: str) -> str:
    """A <Publish> element of Briefcase's installer, by dialog, control and the rest."""
    return (rf'[ \t]*<Publish\s+Dialog="{dialog}"\s+Control="{control}"\s+'
            + attrs + r'\s*/>[ \t]*\r?\n')


def maintenance_choice(s: str) -> str:
    """Run again on an installed copy: the Repair or Remove page (WiX's
    MaintenanceTypeDlg), not straight to removing it."""
    steps = [
        # Briefcase sets "remove" as soon as Next is pressed
        (_publish("MaintenanceWelcomeDlg", "Next",
                  r'Property="WixUI_InstallMode"\s+Value="Remove"\s+Order="98"'), ""),
        # Next leads to the choice; the choice to the confirmation page
        (_publish("MaintenanceWelcomeDlg", "Next",
                  r'Event="NewDialog"\s+Value="VerifyReadyDlg"\s+Order="99"'),
         '            <Publish Dialog="MaintenanceWelcomeDlg" Control="Next" Event="NewDialog"'
         ' Value="MaintenanceTypeDlg" Order="99" />\n'
         '            <Publish Dialog="MaintenanceTypeDlg" Control="RepairButton" Event="NewDialog"'
         ' Value="VerifyReadyDlg" />\n'
         '            <Publish Dialog="MaintenanceTypeDlg" Control="RemoveButton" Event="NewDialog"'
         ' Value="VerifyReadyDlg" />\n'
         '            <Publish Dialog="MaintenanceTypeDlg" Control="Back" Event="NewDialog"'
         ' Value="MaintenanceWelcomeDlg" />\n'),
        # Back from the confirmation page returns to the choice
        (_publish("VerifyReadyDlg", "Back",
                  r'Event="NewDialog"\s+Value="MaintenanceWelcomeDlg"\s+Order="2"\s+Condition="Installed"'),
         '            <Publish Dialog="VerifyReadyDlg" Control="Back" Event="NewDialog"'
         ' Value="MaintenanceTypeDlg" Order="2" Condition="Installed" />\n'),
    ]
    for pattern, new in steps:
        s, n = re.subn(pattern, new, s, count=1)
        if not n:
            raise SystemExit("tune_msi: Briefcase's installer has changed; "
                             "the maintenance pages were not found: " + pattern)
    # the choice page is WiX's own; Repair is greyed out while ARPNOREPAIR is set
    s = s.replace('<UIRef Id="WixUI_Common" />',
                  '<UIRef Id="WixUI_Common" />\n            <DialogRef Id="MaintenanceTypeDlg" />', 1)
    s = re.sub(r'[ \t]*<Property Id="ARPNOREPAIR" Value="1" />[ \t]*\r?\n', "", s, count=1)
    return s


def main() -> int:
    files = sorted((ROOT / "build").glob("*/windows/app/*.wxs"))
    if not files:
        print("no installer definition yet (run briefcase create first)")
        return 1
    for f in files:
        print(f.name + ":", ", ".join(tune(f)) or "already in line")
    return 0


if __name__ == "__main__":
    sys.exit(main())
