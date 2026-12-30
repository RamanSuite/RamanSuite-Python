"""The release plumbing: where the app looks for updates, and the stamp that
writes one version everywhere."""

import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "settings"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    from ramansuite_app import prefs
    prefs.reset_cache()
    yield


def test_repository_and_versions(monkeypatch, tmp_path):
    from ramansuite_app import links, prefs
    rel = tmp_path / "release.json"
    rel.write_text(json.dumps(dict(Version="2.0.0", Repository="")))
    monkeypatch.setattr(links, "RELEASE", rel)
    assert links.repository() == "" and links.issue_url("x") == ""
    rel.write_text(json.dumps(dict(Version="2.0.0", Repository="someone/RamanSuite")))
    assert links.repository() == "https://github.com/someone/RamanSuite"
    assert links.issue_url("t", "b").startswith("https://github.com/someone/RamanSuite/issues/new?")
    prefs.set("Repository", "https://github.com/other/Fork/")
    assert links.repository() == "https://github.com/other/Fork"      # Settings wins
    assert links.newer("v2.0.1", "2.0.0") and not links.newer("v2.0.0", "2.0.0")
    assert links.newer("v2.10.0", "2.9.9") and not links.newer("", "2.0.0")


def test_stamp_writes_one_version_everywhere(tmp_path):
    root = tmp_path / "python"
    for rel in ("pyproject.toml", "src/ramansuite_app/resources/release.json",
                "src/ramansuite_app/session.py", "tools/stamp_release.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    import importlib.util
    spec = importlib.util.spec_from_file_location("stamp", root / "tools" / "stamp_release.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.stamp("v2.3.4", "someone/RamanSuite")
    t = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert re.findall(r'(?m)^version = "([^"]*)"', t) == ["2.3.4", "2.3.4"]
    assert 'url = "https://github.com/someone/RamanSuite"' in t
    d = json.loads((root / "src/ramansuite_app/resources/release.json").read_text())
    assert d == dict(Version="2.3.4", Repository="someone/RamanSuite")
    assert 'VERSION = "2.3.4"' in (root / "src/ramansuite_app/session.py").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        m.stamp("2.3", "")


def test_installer_config():
    import tomllib
    c = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    app = c["tool"]["briefcase"]["app"]["ramansuite-app"]
    assert app["formal_name"] == "RamanSuite"
    for ext in (".ico", ".icns", "-256.png", "-512.png"):
        assert (ROOT / (app["icon"] + ext)).is_file(), ext
    # one icon everywhere: the installer's, in every size, is the program's own
    # (src/ramansuite_app/resources/RamanSuite_*.png, the MATLAB app's icon unchanged);
    # only files inside this repository are compared, so the test runs on GitHub too
    from PIL import Image
    res = ROOT / "src/ramansuite_app/resources"
    ico = Image.open(ROOT / "packaging/icons/ramansuite.ico")
    for n in (16, 32, 256):
        ico.size = (n, n)
        want = Image.open(res / f"RamanSuite_{n}.png").convert("RGBA")
        assert list(ico.convert("RGBA").getdata()) == list(want.getdata()), n
    for n in (16, 256, 512):
        assert (ROOT / f"packaging/icons/ramansuite-{n}.png").read_bytes() ==             (res / f"RamanSuite_{n}.png").read_bytes()
    for wf in ("ci.yml", "release.yml"):
        assert (ROOT / ".github/workflows" / wf).is_file(), wf


def test_self_test(tmp_path, monkeypatch):
    """What the release workflow runs inside each built installer."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from ramansuite_app.app import self_test
    out = tmp_path / "selftest.txt"
    assert self_test(str(out)) == 0
    t = out.read_text(encoding="utf-8")
    assert t.startswith("OK") and "FAIL" not in t and "report and web engine" in t


def test_not_a_store_package():
    """Run from the source (or the .msi) RamanSuite is not the Store's copy, so it
    keeps its own update check and uninstaller."""
    from ramansuite_app import links
    links._STORE = None
    assert links.store_package() is False
    assert links.STORE_UPDATES.startswith("ms-windows-store://")
