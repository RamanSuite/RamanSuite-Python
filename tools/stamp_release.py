"""Write a release's version and repository into the build, before packaging.

    python tools/stamp_release.py --version 2.0.1 --repository owner/RamanSuite

Updates, together, so they can never disagree:
  pyproject.toml            [project] version and [tool.briefcase] version / url
  src/ramansuite_app/resources/release.json     what the app reads at run time
  src/ramansuite_app/session.py VERSION         what the window shows
The GitHub workflow calls it with the tag being released and the repository
it runs in.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stamp(version: str, repository: str = "") -> None:
    version = version.lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit(f"A release version is three numbers, e.g. 2.0.1; got '{version}'.")
    py = ROOT / "pyproject.toml"
    t = py.read_text(encoding="utf-8")
    t = re.sub(r'(?m)^version = "[^"]*"', f'version = "{version}"', t)   # [project] and [tool.briefcase]
    if repository:
        url = repository if repository.startswith("http") else f"https://github.com/{repository}"
        t = re.sub(r'(?m)^url = "[^"]*"', f'url = "{url}"', t)
    py.write_text(t, encoding="utf-8")
    rel = ROOT / "src" / "ramansuite_app" / "resources" / "release.json"
    d = json.loads(rel.read_text(encoding="utf-8")) if rel.is_file() else {}
    d["Version"] = version
    if repository:
        d["Repository"] = repository
    rel.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    ses = ROOT / "src" / "ramansuite_app" / "session.py"
    s = ses.read_text(encoding="utf-8")
    ses.write_text(re.sub(r'(?m)^VERSION = "[^"]*"', f'VERSION = "{version}"', s), encoding="utf-8")
    print(f"stamped {version}" + (f" for {repository}" if repository else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--repository", default="")
    a = ap.parse_args()
    stamp(a.version, a.repository)
