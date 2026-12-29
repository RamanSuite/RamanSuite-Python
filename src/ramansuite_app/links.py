"""Where RamanSuite lives on the web (Links.m): its repository, its releases,
its issue tracker, one setting, used by Check for updates, Report a problem
and the home page.

The repository is written into resources/release.json when a release is
built (the GitHub workflow fills in the repository it runs in); a value in
Settings overrides it.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from . import prefs

RELEASE = Path(__file__).parent / "resources" / "release.json"
WEBSITE = "https://ramansuite.github.io"          # the official site


def release() -> dict:
    try:
        return json.loads(RELEASE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def version() -> str:
    from .session import VERSION
    return str(release().get("Version") or VERSION)


def repository() -> str:
    """"https://github.com/<owner>/<name>", or "" when none is set."""
    r = str(prefs.get("Repository", "") or release().get("Repository", "") or "").strip().rstrip("/")
    if r and not r.startswith("http"):
        r = "https://github.com/" + r            # "owner/name" is enough
    return r


def issue_url(title: str = "", body: str = "") -> str:
    r = repository()
    return r + "/issues/new?" + urllib.parse.urlencode(dict(title=title, body=body)) if r else ""


def latest_release(timeout: float = 10.0) -> tuple[str, str, str]:
    """The newest release (Links.latest): its tag ("v1.3.1"), its page, and
    the download address of its installer for this system (.msi on Windows,
    .dmg on macOS, .AppImage on Linux; "" if none). Raises if
    GitHub cannot be reached; ("", "", "") with no repository."""
    r = repository()
    if not r.startswith("https://github.com/"):
        return "", "", ""
    api = r.replace("https://github.com/", "https://api.github.com/repos/") + "/releases/latest"
    req = urllib.request.Request(api, headers={"User-Agent": "RamanSuite",
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        R = json.loads(f.read().decode())
    asset = next((str(a.get("browser_download_url", "")) for a in R.get("assets") or []
                  if str(a.get("name", "")).lower().endswith(installer_suffix())), "")
    return str(R.get("tag_name", "")), str(R.get("html_url", "")), asset


def latest(timeout: float = 10.0) -> str:
    """The tag of the latest release, "" if there is none or no repository."""
    return latest_release(timeout)[0]


def newer(tag: str, than: str) -> bool:
    def t(v):
        out = []
        for p in v.lstrip("v").split("."):
            n = "".join(ch for ch in p if ch.isdigit())
            out.append(int(n) if n else 0)
        return tuple(out)
    return bool(tag) and t(tag) > t(than)


def installer_suffix() -> str:
    """The kind of installer this system takes from a release."""
    return {"win32": ".msi", "darwin": ".dmg"}.get(sys.platform, ".appimage")
