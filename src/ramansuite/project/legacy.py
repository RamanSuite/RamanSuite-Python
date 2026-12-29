"""Opening RamanSuite 1.3.0 projects in RamanSuite 2.

Most of a project is plain text and is read directly: the spectra of every
section, metadata.csv, settings.json, model.json, peak names.json and the
measurement conditions. The fits, final fits, snapshots, fit-tree branches
and the recovery backup are MATLAB objects in .mat files; MATLAB writes each
as a portable .json twin (raman.project.exportPortable), which is read here.
``export_with_matlab`` runs that for you when MATLAB is installed.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .. import store
from ..fit.model import Model
from ..io.text import read_text
from ..model import ModelError
from ..model import get as get_component
from ..spectrum_set import SpectrumSet

MAT_FILES = ("fits.mat", "final_fits.mat", "snapshots.mat", "branch.mat", "tree_choice.mat",
             "recovery.mat", "recovery_previous.mat")


# =========================================================================
#  model.json  (ports of modelStruct.m / modelFromStruct.m)
# =========================================================================
def model_struct(M: Model) -> dict:
    """The model as plain data, as model.json holds it."""
    s = dict(Name=M.name, nTerms=M.n_terms,
             Terms=[dict(Label=t.label, Component=t.comp.name) for t in M.terms],
             Parameters=[])
    for r in M.param_table():
        s["Parameters"].append(dict(Name=f"{r['Term']}.{r['Parameter']}", Value=r["Value"],
                                    Lower=r["Lower"], Upper=r["Upper"], Fixed=r["Fixed"],
                                    Tie=r["Tie"]))
    return s


def model_from_struct(s) -> Model:
    """Rebuild a model from model.json, forgivingly: what cannot be read is
    skipped and everything else comes back."""
    M = Model()
    if not isinstance(s, dict) or "Terms" not in s:
        return M
    terms = s["Terms"] if isinstance(s["Terms"], list) else [s["Terms"]]
    for t in terms:
        if not isinstance(t, dict) or "Component" not in t:
            continue
        try:
            c = get_component(str(t["Component"]))
        except ModelError:
            continue
        label = str(t.get("Label", "") or "")
        try:
            M = M.add(c, label=label) if label else M.add(c)
        except ModelError:
            pass
    if M.n_terms == 0 or "Parameters" not in s:
        return M
    P = s["Parameters"] if isinstance(s["Parameters"], list) else [s["Parameters"]]
    known = M.param_names
    for p in P:
        if not isinstance(p, dict) or str(p.get("Name", "")) not in known:
            continue
        kw = {}
        v = p.get("Value")
        if isinstance(v, (int, float)) and math.isfinite(v):
            kw["value"] = float(v)
        # jsonencode writes an infinite bound as null; null leaves it as it was
        if isinstance(p.get("Lower"), (int, float)):
            kw["lower"] = float(p["Lower"])
        if isinstance(p.get("Upper"), (int, float)):
            kw["upper"] = float(p["Upper"])
        if isinstance(p.get("Fixed"), (bool, int)):
            kw["fixed"] = bool(p["Fixed"])
        if p.get("Tie"):
            kw["tie"] = str(p["Tie"])
        if not kw:
            continue
        try:
            M = M.set_param(str(p["Name"]), **kw)
        except ModelError:
            pass
    if "Name" in s:
        M = M._copy(name=str(s["Name"] or ""))
    return M


# =========================================================================
#  the project
# =========================================================================
class LegacyProject:
    """What a 1.3.0 project holds, read without MATLAB (once exported)."""

    def __init__(self, root):
        from . import Project, read_csv, read_json  # noqa: PLC0415
        self.project = Project(root)
        self.root = self.project.root
        self._read_csv = read_csv
        self._read_json = read_json

    #, what still needs MATLAB ---------------------------------------------------
    def needs_export(self) -> list[Path]:
        """.mat files with no .json twin, or an older one."""
        out = []
        for f in self.root.rglob("*.mat"):
            if f.name not in MAT_FILES:
                continue
            j = f.with_suffix(".json")
            if not j.is_file() or j.stat().st_mtime < f.stat().st_mtime:
                out.append(f)
        return sorted(out)

    #, spectra -----------------------------------------------------------------------
    def spectra(self, key: str) -> Optional[SpectrumSet]:
        """A section's spectra with their metadata (matched by SavedAs), or None."""
        p = self.project.folder(key, create=False)
        if not p.is_dir():
            return None
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".txt")
        if not files:
            return None
        meta = None
        if (p / "metadata.csv").is_file():
            meta = self._read_csv(p / "metadata.csv")
        by_name = {}
        if meta is not None and "SavedAs" in meta.columns:
            by_name = {str(n): i for i, n in enumerate(meta["SavedAs"].astype(str))}
        order = sorted(files, key=lambda f: by_name.get(f.stem, len(by_name) + files.index(f)))
        from ..util import busy
        spectra = []
        for f in order:
            busy.tick()
            s = read_text(f, sort=False)
            i = by_name.get(f.stem)
            if i is not None:
                row = meta.iloc[i]
                m = {c: (row[c].item() if hasattr(row[c], "item") else row[c])
                     for c in meta.columns if c != "SavedAs"}
                m = {k: ("" if isinstance(v, float) and math.isnan(v) and k in ("Name", "Source") else v)
                     for k, v in m.items()}
                s = s.with_(name=str(m.get("Name", s.name) or s.name), source=str(m.get("Source", "") or ""),
                            meta={k: v for k, v in m.items() if k not in ("Name", "Source")})
            spectra.append(s)
        return SpectrumSet(spectra, name=self.project.name)

    def raw(self):
        return self.spectra("raw.data")

    def corrected(self):
        return self.spectra("corrected.final")

    #, settings and text -------------------------------------------------------------
    def model(self) -> Model:
        return model_from_struct(self.project.load_settings("fit", name="model.json"))

    def peak_names(self) -> dict:
        s = self.project.load_settings("fit", name="peak names.json")
        L = s.get("Labels") or []
        N = s.get("Names") or []
        L = [L] if isinstance(L, str) else L
        N = [N] if isinstance(N, str) else N
        return {str(a): str(b) for a, b in zip(L, N)}

    def conditions(self) -> pd.DataFrame:
        return self.project.load_conditions()

    def session(self) -> dict:
        return self.project.load_session()

    #, the .mat contents, through their .json twins ------------------------------------
    def _portable(self, folder: Path, name: str) -> Optional[dict]:
        j = folder / name
        return store.load(j) if j.is_file() else None

    def fits(self):
        """(batch Series or None, {spectrum name: Result})."""
        d = self._portable(self.project.folder("fit", create=False), "fits.json")
        if d is None:
            return None, {}
        names = d.get("SingleNames") or []
        names = [names] if isinstance(names, str) else names
        single = d.get("SingleFits") or []
        single = single if isinstance(single, list) else [single]
        return d.get("Batch"), dict(zip(names, single))

    def final_fits(self):
        d = self._portable(self.project.folder("fit.final", create=False), "final_fits.json")
        return None if d is None else d.get("Final")

    def snapshots(self) -> list:
        d = self._portable(self.project.folder("fit", create=False), "snapshots.json")
        if d is None:
            return []
        s = d.get("Snapshots")
        return s if isinstance(s, list) else ([] if s is None else [s])

    def branches(self) -> list:
        root = self.project.folder("fit.final", create=False) / "branches"
        out = []
        if root.is_dir():
            for f in sorted(root.glob("*/branch.json")):
                b = store.load(f).get("Branch")
                if b is not None:
                    out.append(b)
        return out

    def recovery(self):
        d = self._portable(self.root / "Settings" / "recovery", "recovery.json")
        return None if d is None else d.get("B")


# =========================================================================
#  running the MATLAB export
# =========================================================================
def find_matlab() -> Optional[str]:
    """The newest MATLAB on this machine, or None."""
    exe = shutil.which("matlab")
    if exe:
        return exe
    roots = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "MATLAB",
             Path("/Applications"), Path("/usr/local/MATLAB"), Path("/opt/MATLAB")]
    found = []
    for r in roots:
        if not r.is_dir():
            continue
        for d in r.iterdir():
            for cand in (d / "bin" / "matlab.exe", d / "bin" / "matlab", d / "Contents" / "MacOS" / "MATLAB"):
                if cand.is_file():
                    found.append(cand)
    return str(sorted(found)[-1]) if found else None


def export_with_matlab(root, *, matlab: Optional[str] = None, ramansuite: Optional[str] = None,
                       timeout: float = 900) -> str:
    """Run raman.project.exportPortable on ROOT in a background MATLAB.
    RAMANSUITE is the folder of the 1.3.0 code, when it is not on MATLAB's path
    already (it is, once the add-on is installed). Returns MATLAB's output."""
    exe = matlab or find_matlab()
    if not exe:
        raise FileNotFoundError("MATLAB was not found. Open the project once in RamanSuite 1.3.0 "
                                "and run raman.project.exportPortable there.")
    q = str(Path(root).resolve()).replace("'", "''")
    cmd = ""
    if ramansuite:
        r = str(Path(ramansuite).resolve()).replace("'", "''")
        cmd += f"addpath('{r}'); "
    cmd += f"f = raman.project.exportPortable('{q}'); fprintf('%d file(s) written\\n', numel(f));"
    p = subprocess.run([exe, "-batch", cmd], capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"MATLAB could not export the project:\n{p.stdout}\n{p.stderr}")
    return p.stdout
