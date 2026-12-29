"""Bring the installer definition (Briefcase's .wxs) in line with pyproject.toml,
and make the install quick. Run by tools/build_msi.ps1 before each build.

Briefcase writes the .wxs once, when the build folder is first made, and does
not write it again on an update; so a new version, publisher or web address
in pyproject.toml would otherwise not reach the installer. Also:

* MSIFASTINSTALL=7: no System Restore point before installing (that alone
  can take a minute or more), no full file costing, fewer progress messages.
* CompressionLevel mszip: the files unpack several times faster than with the
  default compression, for a somewhat larger installer.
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
    wxs.write_text(s, encoding="utf-8")
    return done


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
