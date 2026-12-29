"""Projects: one folder holding everything an analysis produces (+raman/+project).

The same structure and file formats as RamanSuite 1.3.0: spectra as two-column
tab-separated text, metadata.csv, settings.json beside every section,
project.json and the measurement conditions at the root. The MATLAB app's
.mat files (fits, final fits, snapshots, branches, recovery) are read through
their portable .json twins, see ``legacy``.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..spectrum import SpectrumError
from ..spectrum_set import SpectrumSet
from .layout import LAYOUT, layout, rel_path

MANIFEST = "project.json"
SETTINGS_FILE = "settings.json"
SPECTRUM_EXT = ".txt"
CONDITIONS = "measurement conditions.csv"
_STAMP = "%Y-%m-%d %H:%M:%S"


class Project:
    """A project folder. Like the MATLAB handle class, it *is* the folder."""

    tool = "RamanSuite"

    def __init__(self, root, *, create: bool = False, name: str = ""):
        root = Path(root).resolve()
        if not root.is_dir():
            if not create:
                raise SpectrumError("raman:project:noRoot",
                                    f"No project folder at {root}. Pass create=True to make one.")
            root.mkdir(parents=True)
        self.root = root
        self.name = name or root.name
        self.created: Optional[datetime] = None
        man = root / MANIFEST
        if man.is_file():
            m = read_json(man)
            if "Created" in m:
                try:
                    self.created = datetime.strptime(str(m["Created"]), _STAMP)
                except ValueError:
                    pass
            if "Name" in m and not name:
                self.name = str(m["Name"])
        else:
            self.created = datetime.now()
        self._write_manifest()

    #, paths ------------------------------------------------------------------
    def folder(self, key: str, *, sub: str = "", create: bool = True) -> Path:
        p = self.root / rel_path(key)
        if sub:
            p = p / safe_name(sub)
        if create:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def count_files(self, key: str) -> int:
        p = self.folder(key, create=False)
        return sum(1 for f in p.rglob("*") if f.is_file()) if p.is_dir() else 0

    def has_output(self, key: str) -> bool:
        return self.count_files(key) > 0

    def build(self) -> "Project":
        for _, p, _ in LAYOUT:
            (self.root / p).mkdir(parents=True, exist_ok=True)
        self._write_manifest()
        return self

    def tree(self) -> pd.DataFrame:
        T = layout()
        exists, files = [], []
        for p in T["Path"]:
            d = self.root / p
            exists.append(d.is_dir())
            files.append(sum(1 for f in d.iterdir() if f.is_file()) if d.is_dir() else 0)
        T["Exists"] = exists
        T["Files"] = files
        return T

    #, saving data ----------------------------------------------------------------
    def save_set(self, S: SpectrumSet, key: str, *, settings: Optional[dict] = None, names=None,
                 suffix: str = "", offset: float = 0, metadata: bool = True,
                 fmt: str = "%.6f\t%.8g\n") -> list[str]:
        """One two-column tab-separated file per spectrum, metadata.csv beside them."""
        if not isinstance(S, SpectrumSet):
            raise SpectrumError("raman:project:notASet",
                                f"save_set writes a SpectrumSet; got a {type(S).__name__}.")
        if names is not None and len(names) != S.n_spectra:
            raise SpectrumError("raman:project:namesMismatch",
                                f"Names has {len(names)} entries for {S.n_spectra} spectra.")
        p = self.folder(key)
        files, saved = [], []
        for k in range(S.n_spectra):
            s = S.get(k)
            nm = s.name if names is None else str(names[k])
            if not nm:
                nm = f"spectrum_{k + 1:03d}"
            nm = safe_name(nm) + suffix
            f = p / (nm + SPECTRUM_EXT)
            y = s.y + k * offset
            write_spectrum(f, s.x, y, fmt)
            files.append(str(f))
            saved.append(nm)
        if metadata and not S.meta.empty:
            M = S.meta.copy()
            M["SavedAs"] = saved
            write_table(M, p / "metadata.csv")
        if settings:
            self.save_settings(key, settings)
        return files

    def save_table(self, T: pd.DataFrame, key: str, name: str, *, sub: str = "") -> Path:
        f = self.folder(key, sub=sub) / (safe_name(name) + ".csv")
        write_table(T, f)
        return f

    #, settings -------------------------------------------------------------------
    def save_settings(self, key: str, s: dict, *, sub: str = "", name: str = "") -> Path:
        s = dict(s)
        s["SavedAt"] = datetime.now().strftime(_STAMP)
        s["Tool"] = self.tool
        s["Section"] = key
        f = self.folder(key, sub=sub) / (name or SETTINGS_FILE)
        write_json(f, s)
        return f

    def load_settings(self, key: str, *, sub: str = "", name: str = "") -> dict:
        f = self.folder(key, sub=sub, create=False) / (name or SETTINGS_FILE)
        return read_json(f) if f.is_file() else {}

    def save_conditions(self, T: pd.DataFrame) -> Path:
        f = self.root / CONDITIONS
        write_table(T, f)
        self._write_manifest()
        return f

    def load_conditions(self) -> pd.DataFrame:
        f = self.root / CONDITIONS
        if not f.is_file():
            return pd.DataFrame({"Field": pd.Series(dtype=str), "Value": pd.Series(dtype=str)})
        T = read_csv(f, all_text=True)
        cols = list(T.columns)
        if len(cols) >= 2 and not {"Field", "Value"} <= set(cols):
            T = T.rename(columns={cols[0]: "Field", cols[1]: "Value"})
        T["Field"] = T["Field"].fillna("").astype(str)
        T["Value"] = T["Value"].fillna("").astype(str)
        return T

    def save_session(self, s: dict) -> Path:
        return self.save_settings("settings", s, name="session.json")

    def load_session(self) -> dict:
        return self.load_settings("settings", name="session.json")

    #, superseding output -------------------------------------------------------------
    def archive(self, keys=(), *, label: str = ""):
        """Move sections aside into Archive/<date>_<time>/, keeping their paths."""
        keys = [keys] if isinstance(keys, str) else list(keys)
        if not keys:
            keys = _top_level([k for k, _, _ in LAYOUT if k not in ("settings", "archive")])
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        if label:
            stamp += "_" + safe_name(label)
        dest = self.folder("archive") / stamp
        moved = []
        for key in keys:
            src = self.folder(key, create=False)
            if not src.is_dir() or not self.has_output(key):
                continue
            target = dest / rel_path(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(target))
            src.mkdir(parents=True, exist_ok=True)
            moved.append(rel_path(key))
        if not moved:
            if dest.is_dir():
                shutil.rmtree(dest)
            return "", []
        write_json(dest / "archived.json", dict(ArchivedAt=datetime.now().strftime(_STAMP),
                                                 Sections=moved, Label=label,
                                                 Reason="superseded by a later run"))
        return str(dest), moved

    def clear(self, keys) -> int:
        keys = [keys] if isinstance(keys, str) else list(keys)
        n = 0
        for key in keys:
            p = self.folder(key, create=False)
            if not p.is_dir():
                continue
            n += self.count_files(key)
            shutil.rmtree(p)
            p.mkdir(parents=True)
        return n

    def archives(self) -> pd.DataFrame:
        root = self.folder("archive", create=False)
        rows = []
        if root.is_dir():
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                when, sections = None, ""
                f = d / "archived.json"
                if f.is_file():
                    m = read_json(f)
                    if "ArchivedAt" in m:
                        when = datetime.strptime(m["ArchivedAt"], _STAMP)
                    if "Sections" in m:
                        s = m["Sections"]
                        sections = ", ".join(s if isinstance(s, list) else [s])
                rows.append(dict(Folder=d.name, When=when, Sections=sections))
        return pd.DataFrame(rows, columns=["Folder", "When", "Sections"])

    def __repr__(self):
        return f"Project '{self.name}'\n    {self.root}"

    def _write_manifest(self) -> None:
        m = dict(Name=self.name, Tool=self.tool,
                 Created=(self.created or datetime.now()).strftime(_STAMP),
                 LastOpened=datetime.now().strftime(_STAMP), Structure="raman.project.layout")
        if (self.root / CONDITIONS).is_file():
            m["Conditions"] = CONDITIONS
        write_json(self.root / MANIFEST, m)


# =========================================================================
#  helpers shared with the app
# =========================================================================
def safe_name(s) -> str:
    s = re.sub(r'[<>:"/\\|?*]', "_", str(s)).strip()
    return s or "unnamed"


def write_spectrum(file, x, y, fmt: str = "%.6f\t%.8g\n") -> None:
    with open(file, "w", encoding="utf-8", newline="") as f:
        for a, b in zip(np.asarray(x, float), np.asarray(y, float)):
            f.write(_c_format(fmt, a, b))


def _c_format(fmt, a, b) -> str:
    """C printf, as MATLAB's fprintf writes it (NaN and Inf spelt its way)."""
    def one(spec, v):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        return spec % v
    specs = re.findall(r"%[-+ #0]*\d*(?:\.\d+)?[fgeEG]", fmt)
    parts = re.split(r"%[-+ #0]*\d*(?:\.\d+)?[fgeEG]", fmt)
    out = parts[0]
    for spec, rest, v in zip(specs, parts[1:], (a, b)):
        out += one(spec, v) + rest
    return out


def _cell(v) -> str:
    """One value as MATLAB's writetable writes it."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        return f"{v:.15g}"
    if isinstance(v, datetime):
        return v.strftime("%d-%b-%Y %H:%M:%S")
    s = str(v)
    if any(c in s for c in ',"\n') or s != s.strip():
        s = '"' + s.replace('"', '""') + '"'
    return s


def write_table(T: pd.DataFrame, file) -> None:
    """CSV the way MATLAB's writetable writes it (header row, 15 significant digits)."""
    with open(file, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(_cell(str(c)) for c in T.columns) + "\n")
        for row in T.itertuples(index=False):
            f.write(",".join(_cell(v) for v in row) + "\n")


def read_csv(file, *, all_text: bool = False) -> pd.DataFrame:
    """A CSV the project wrote: comma-delimited, a header row."""
    if all_text:
        return pd.read_csv(file, dtype=str, keep_default_na=False, sep=",")
    return pd.read_csv(file, sep=",", keep_default_na=True, na_values=["NaN"])


def _json_ready(v):
    if isinstance(v, dict):
        return {str(k): _json_ready(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_ready(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json_ready(v.tolist())
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return v if math.isfinite(v) else None   # as MATLAB's jsonencode writes them
    if isinstance(v, datetime):
        return v.strftime(_STAMP)
    return v


def write_json(file, s) -> None:
    Path(file).write_text(json.dumps(_json_ready(s), indent=2) + "\n", encoding="utf-8")


def read_json(file) -> dict:
    try:
        s = json.loads(Path(file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return s if isinstance(s, dict) else {}


def _top_level(keys):
    return [k for k in keys if not any(k != j and k.startswith(j + ".") for j in keys)]


from .legacy import LegacyProject, export_with_matlab, find_matlab, model_from_struct, model_struct  # noqa: E402

__all__ = ["Project", "layout", "rel_path", "safe_name", "write_spectrum", "write_table", "read_csv",
           "write_json", "read_json", "LegacyProject", "export_with_matlab", "find_matlab",
           "model_struct", "model_from_struct"]
