"""Everything the window works on, and where it is saved (RamanApp's data,
Sources.m, ProjectIO.m, Recovery.m).

No Qt here: the window shows a Session, scripts and tests drive one directly.

    s = Session()
    s.new_project("D:/runs/TFO")
    s.adopt_raw(S)                       # what a scan produced
    s.save_raw()
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from ramansuite import store
from ramansuite.fit import Model, Result, Series
from ramansuite.io.rules import MetaRules
from ramansuite.project import LegacyProject, Project, model_from_struct, model_struct, safe_name
from ramansuite.spectrum_set import SpectrumSet
from ramansuite.util import mlab
from ramansuite.util import variables as V

VERSION = "0.1.1"

CATALOGUE = [("raw.data", "1  Raw, as loaded"), ("raw.norm", "1  Raw, normalised"),
             ("corrected.dark", "2  Dark subtracted"), ("corrected.si", "2  Si calibrated"),
             ("corrected.filter", "2  Filter corrected"),
             ("corrected.baseline", "2  Baseline subtracted"), ("corrected.norm", "2  Normalised"),
             ("corrected.bose", "2  Bose corrected"), ("corrected.final", "2  Final, end of the pipeline")]

RESOLUTION_FIELD = "Instrument resolution (cm⁻¹)"
CONDITION_FIELDS = ["Sample", "Instrument", "Laser wavelength (nm)", "Laser power (mW)",
                    "Grating (lines/mm)", "Objective", "Slit / pinhole (um)", RESOLUTION_FIELD,
                    "Acquisition time (s)", "Accumulations", "Cryostat / sample environment",
                    "Filter", "Polarization", "Geometry", "Detector temperature (C)", "Operator",
                    "Measured on", "Notes"]


# What a report cannot be written without (ProjectIO.REPORT_FIELDS).
REPORT_FIELDS = ["Sample", "Instrument", "Laser wavelength (nm)", "Laser power (mW)",
                 "Grating (lines/mm)", "Objective", "Acquisition time (s)", "Accumulations",
                 "Cryostat / sample environment"]


def label_for(key: str) -> str:
    return dict(CATALOGUE).get(key, key)


@dataclass
class _Step:
    """A step of another window in the one history (RamanApp.remember)."""
    label: str
    get: object
    set: object
    state: object


@dataclass
class Event:
    when: datetime
    text: str
    folder: str = ""


class EventList(list):
    """The session's messages; each is also kept on disk as it is said, so a
    crash report can say what was being done (crash.note)."""

    def append(self, e) -> None:
        super().append(e)
        try:
            from . import crash
            crash.note(e.text)
        except Exception:  # noqa: BLE001
            pass


class Sources:
    """The datasets a fit may be run on, and the folder each came from
    (Sources.m). Each stage leaves its output under its layout key; a source
    found on disk and not read yet has no set until it is chosen."""

    # Which source to fall back to, best first: Bose leads (Sources.PREFERRED).
    PREFERRED = ["corrected.bose", "corrected.final", "corrected.norm", "corrected.baseline",
                 "corrected.filter", "corrected.si", "corrected.dark", "raw.norm", "raw.data"]

    def __init__(self, session=None):
        self.session = session
        self.sets: dict[str, Optional[SpectrumSet]] = {}
        self.folders: dict[str, str] = {}
        self.notes: dict[str, str] = {}
        self.label_map: dict[str, str] = {}
        self.selected = ""
        self.quiet = False

    #, what is available ------------------------------------------------------------------
    def register(self, key: str, S: Optional[SpectrumSet] = None, *, folder: str = "",
                 note: str = "") -> None:
        """Add or replace one dataset: with the spectra in hand, or (S None)
        one that is only on disk so far."""
        new = key not in self.sets
        if not folder:
            folder = self.folders.get(key, "") or self.folder_for(key)
        if S is None and not new:
            S = self.sets.get(key)
        self.sets[key] = S
        self.folders[key] = folder
        if note or new:
            self.notes[key] = note or self.notes.get(key, "")
        self.label_map.setdefault(key, label_for(key))
        order = [k for k, _ in CATALOGUE]
        self.sets = dict(sorted(self.sets.items(),
                                key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))
        if self.selected == key and S is not None and self.session is not None:
            self.session.working = S
        if new or self.selected == key:
            self._changed()

    def register_stages(self, records) -> None:
        for r in records:
            self.register(r["Key"], r["S"])

    def forget(self, key: str) -> None:
        if key not in self.sets:
            return
        self.sets.pop(key, None)
        self.folders.pop(key, None)
        self.notes.pop(key, None)
        if self.selected == key:
            self.selected = ""
            self.ensure_selection()
        self._changed()

    def reset(self) -> None:
        self.sets.clear()
        self.folders.clear()
        self.notes.clear()
        self.label_map.clear()
        self.selected = ""

    def has(self, key: str) -> bool:
        return key in self.sets

    def keys(self) -> list[str]:
        return list(self.sets)

    def labels(self) -> list[str]:
        return [self.label_of(k) for k in self.sets]

    def label_of(self, key: str) -> str:
        return self.label_map.get(key) or label_for(key)

    def key_for_label(self, label: str) -> str:
        for k in self.sets:
            if self.label_of(k) == label:
                return k
        return ""

    def folder_of(self, key: str) -> str:
        return self.folders.get(key, "")

    #, getting the data ----------------------------------------------------------------------
    def get(self, key: str) -> Optional[SpectrumSet]:
        """The spectra for one source, read from its folder if need be."""
        if key not in self.sets:
            return None
        S = self.sets[key]
        if S is not None:
            return S
        f = self.folders.get(key, "")
        if not f or not Path(f).is_dir():
            return None
        S = self.load_folder(f, name=self.label_of(key))
        if S is not None and self.bose_applied(key):
            S.y_unit = "chi"
        self.sets[key] = S
        return S

    def bose_applied(self, key: str) -> bool:
        if key == "corrected.bose":
            return True
        if key != "corrected.final" or self.session is None or self.session.project is None:
            return False
        try:
            s = self.session.project.load_settings("corrected.final")
            return "corrected.bose" in str(s.get("Chain", ""))
        except Exception:  # noqa: BLE001
            return False

    def reload(self, key: str) -> Optional[SpectrumSet]:
        """Read a source from its folder again, dropping the copy held."""
        if key not in self.sets:
            return None
        f = self.folders.get(key, "")
        if not f or not Path(f).is_dir():
            return None
        self.sets[key] = None
        S = self.get(key)
        if S is not None and self.selected == key and self.session is not None:
            self.session.working = S
        self._changed()
        return S

    def current(self) -> Optional[SpectrumSet]:
        key = self.ensure_selection()
        return self.get(key) if key else None

    def select(self, key: str) -> bool:
        """Make one source the data the later stages work on."""
        S = self.get(key)
        if S is None:
            return False
        self.selected = key
        if self.session is not None:
            self.session.working = S
        self._changed()
        return True

    def ensure_selection(self) -> str:
        key = self.selected
        if key and key in self.sets:
            return key
        key = self.default()
        self.selected = key
        if key:
            S = self.get(key)
            if S is not None and self.session is not None:
                self.session.working = S
        return key

    def default(self) -> str:
        """Bose corrected when there is one; see PREFERRED."""
        k = self.keys()
        if not k:
            return ""
        for p in self.PREFERRED:
            if p in k:
                return p
        return k[-1]

    def describe(self, key: str) -> str:
        """One line saying what a source is and where it came from."""
        if key not in self.sets:
            return ""
        bits = [self.label_of(key)]
        S = self.sets[key]
        if S is not None:
            bits.append(f"{S.n_spectra} spectra")
        elif self.folders.get(key):
            bits.append("read from its folder when chosen")
        if self.notes.get(key):
            bits.append(self.notes[key])
        if self.folders.get(key):
            bits.append(self.folders[key])
        return "  ·  ".join(bits)

    #, sources on disk rather than in memory ----------------------------------------------
    def discover(self) -> int:
        """Offer the folders a project already holds, each read when chosen."""
        s = self.session
        if s is None or s.project is None:
            return 0
        had = bool(self.selected) and self.selected in self.sets
        self.quiet = True
        n = 0
        for key, _ in CATALOGUE:
            if key in self.sets and self.sets[key] is not None:
                continue
            try:
                if s.project.count_files(key) == 0:
                    continue
                folder = str(s.project.folder(key, create=False))
            except Exception:  # noqa: BLE001
                continue
            self.register(key, None, folder=folder, note="saved earlier")
            n += 1
        self.quiet = False
        if not had:
            self.selected = ""
        self.ensure_selection()
        self._changed()
        return n

    def add_folder(self, folder, *, select: bool = True, pattern: str = "") -> str:
        """A folder of spectra that is not one of the project's."""
        folder = str(folder)
        if not Path(folder).is_dir():
            return ""
        leaf = Path(folder).name
        S = self.load_folder(folder, name=leaf, pattern=pattern)
        if S is None:
            return ""
        key = "folder:" + folder
        self.sets[key] = S
        self.folders[key] = folder
        self.notes[key] = "chosen by hand"
        self.label_map[key] = "folder:  " + leaf
        if select:
            self.select(key)
        else:
            self._changed()
        return key

    def load_folder(self, folder, *, name: str = "", pattern: str = "") -> Optional[SpectrumSet]:
        """Read a folder of saved spectra back into a set, with the metadata.csv
        written beside them filling in what the filename rules did not find."""
        from ramansuite.io import scan_folder
        from ramansuite.project import SPECTRUM_EXT
        s = self.session
        pattern = pattern or "*" + SPECTRUM_EXT
        ui = (s.ui_settings() or {}) if s is not None else {}
        sort_by = str(ui.get("sortby", "") or "")
        if sort_by == "(none)":
            sort_by = ""
        regrid = bool(ui.get("regrid", False))
        try:
            S, _ = scan_folder(folder, pattern=pattern, rules=s.rules if s is not None else None,
                               sort_by=sort_by, regrid=regrid, name=name)
        except Exception as e:  # noqa: BLE001
            if s is not None:
                s.say("Could not read %s: %s", folder, e)
            return None
        S = merge_saved_meta(S, folder)
        if not sort_by and S is not None and "Temperature" in S.vars:
            t = S.meta["Temperature"]
            if pd.api.types.is_numeric_dtype(t) and np.isfinite(t.to_numpy(float)).all():
                S = S.sort_by("Temperature")
        return S

    def folder_for(self, key: str) -> str:
        """Where the project would have written this source."""
        s = self.session
        if s is None or s.project is None or key.startswith("folder:"):
            return ""
        try:
            f = s.project.folder(key, create=False)
        except Exception:  # noqa: BLE001
            return ""
        if key == "raw.norm":
            best, pick = -math.inf, ""
            for sub in ("max", "background"):
                d = list((Path(f) / sub).glob("*.txt"))
                if d:
                    t = max(x.stat().st_mtime for x in d)
                    if t > best:
                        best, pick = t, str(Path(f) / sub)
            if pick:
                return pick
        return str(f)

    def _changed(self) -> None:
        if self.quiet or self.session is None:
            return
        self.session.emit("sources", self.selected)


def merge_saved_meta(S, folder):
    """Put back metadata the filename rules did not find (Sources.mergeSavedMeta)."""
    if S is None:
        return S
    f = Path(folder) / "metadata.csv"
    if not f.is_file():
        return S
    try:
        from ramansuite.project import read_csv
        M = read_csv(f)
    except Exception:  # noqa: BLE001
        return S
    if len(M) != S.n_spectra:
        return S
    names = list(S.meta["Name"].astype(str))
    loc = None
    for col in ("SavedAs", "Name"):
        if col in M.columns:
            ref = list(M[col].astype(str))
            if all(n in ref for n in names):
                loc = [ref.index(n) for n in names]
                break
    if loc is None:
        return S
    M = M.iloc[loc].reset_index(drop=True)
    for c in M.columns:
        if c in ("Name", "Source", "SavedAs"):
            continue
        if c not in S.meta.columns:
            S.meta[c] = M[c].to_numpy()
        elif pd.api.types.is_numeric_dtype(S.meta[c]) and \
                not np.isfinite(S.meta[c].to_numpy(float)).any():
            S.meta[c] = M[c].to_numpy()
    return S


def _bose_applied(S) -> bool:
    return any(h.get("op") == "boseCorrect" for h in getattr(S, "history", []))



def tidy_line(t) -> str:
    """One status or log line, written as a sentence (RamanApp.tidyLine).

    Messages come from many places, so they are made consistent here and not
    at every call: a capital to start, a full stop to end, a comma for a dash
    left between words, and R² for R^2. The first word is only capitalised
    when it is a plain word, so a parameter (ph1.xc), a file name or a path
    keeps its spelling."""
    t = str(t).strip()
    if not t:
        return t
    for d in (" \x2d\x2d ", " \u2013 ", " \u2014 "):     # a double hyphen, an en and an em dash
        t = t.replace(d, ", ")
    t = t.replace("R^2", "R²")
    first = (t + " ").split(" ", 1)[0]
    if re.fullmatch(r"[a-z]+[,:;]?", first):
        t = t[0].upper() + t[1:]
    # no full stop after a path, where it would read as part of it
    last = re.findall(r"\S+$", t)
    last = last[0] if last else ""
    if not t.endswith((".", "!", "?", ":", "…")) and "\\" not in last and "/" not in last:
        t += "."
    return t


class Session:
    """The data every stage works on, the project it is saved in, and the
    log of what happened."""

    def __init__(self):
        self.raw: Optional[SpectrumSet] = None
        self.working: Optional[SpectrumSet] = None
        self.refs = dict(dark=None, white=None, whiteDark=None, si=None)
        self.rules = MetaRules.default()
        self.response = None
        self._model = Model()
        self.undo_stack: list[Model] = []
        self.redo_stack: list[Model] = []
        self._last_push = 0.0
        self.restoring = False
        self.fit_result: Optional[Result] = None
        self.single_fits: dict[str, Result] = {}
        self.fits: Optional[Series] = None
        self.final_fits: Optional[Series] = None
        self.tracks = None
        self.var_values = pd.DataFrame()
        self.custom_vars: list[dict] = []
        self.physics: Optional[Result] = None
        self.physics_source: dict = {}
        self.physics_data = None
        self.physics_axes = None
        self.weight = None
        self.external = None
        self.fig_data = None
        self.project: Optional[Project] = None
        self.conditions = pd.DataFrame({"Field": pd.Series(dtype=str), "Value": pd.Series(dtype=str)})
        self.peak_names: dict[str, str] = {}
        self.events: list[Event] = EventList()
        self.sources = Sources(self)
        self.snapshots: list[dict] = []
        self.branches: list[dict] = []        # snapshots fitted over the final fit's spectra
        self.root_choice: dict = dict(Use=[])  # components of the final fit in use (Fit tree)
        self.steps: list[dict] = []          # corrections applied, in order
        self.include = None                   # the spectra ticked in stage 1
        self.overwrite_policy = "ask"        # "ask" | "archive" | "replace" (RamanApp.OverwritePolicy)
        self.decided: dict[str, str] = {}     # the overwrite answer, per section, this session
        self.confirm_overwrite = None         # (what, n) -> "archive" | "replace" | "": the window asks
        self.auto_save = True
        self.version = VERSION
        self.listeners: list[Callable[[str, Any], None]] = []
        self.ui_settings: Callable[[], dict] = lambda: {}

    #, announcing --------------------------------------------------------------------
    def emit(self, what: str, value=None) -> None:
        for f in list(self.listeners):
            f(what, value)

    def say(self, text: str, *args) -> None:
        t = tidy_line(text % args if args else text)
        self.events.append(Event(datetime.now(), t))
        self.emit("status", t)

    def hint(self, text: str, *args) -> None:
        """A status line that is guidance, not an event (App.hint): it says
        what can be done next and is not written to the log."""
        self.emit("status", tidy_line(text % args if args else text))

    def wrote(self, folder, text: str, *args) -> None:
        t = tidy_line(text % args if args else text)
        self.events.append(Event(datetime.now(), t, str(folder)))
        self.emit("wrote", (t, str(folder)))

    def note(self, text: str, folder="") -> None:
        """Into the log only (RamanApp.note)."""
        self.events.append(Event(datetime.now(), tidy_line(text), str(folder)))

    def last_folder(self) -> str:
        for e in reversed(self.events):
            if e.folder:
                return e.folder
        return ""

    #, the model, with undo ------------------------------------------------------------
    @property
    def model(self) -> Model:
        return self._model

    @model.setter
    def model(self, M: Model) -> None:
        """Every change to the model is a step undo can take back; changes
        made within 0.4 s of each other are one step."""
        old = self._model
        if not self.restoring and old is not None:
            fresh = self._last_push == 0 or time.monotonic() - self._last_push > 0.4
            if fresh and not _same_model(old, M):
                self.undo_stack.append(old)
                del self.undo_stack[:-50]
                self.redo_stack.clear()
            self._last_push = time.monotonic()
        self._model = M
        self.emit("model", M)

    def remember(self, label: str, get, set_) -> None:
        """One history for every window (RamanApp.remember): a change about to
        be made to something other than the fit model (the background tool's
        model, its points, ...) is recorded here, so Ctrl+Z in any window takes
        back the last change made in any of them. GET() returns that thing's
        state now; SET_(state) puts a state back. Call it just before the
        change."""
        try:
            state = get()
        except Exception:  # noqa: BLE001
            return
        self.undo_stack.append(_Step(str(label), get, set_, state))
        del self.undo_stack[:-100]
        self.redo_stack.clear()
        self._last_push = 0

    def _step(self, src: list, dst: list, what: str) -> bool:
        """Undo (or redo) one step (stepHistory): another window's step puts
        its state back, one whose window has closed since is gone, and the
        step before it is taken instead; else the model as it was."""
        while src and isinstance(src[-1], _Step):
            e = src.pop()
            try:
                cur = e.get()
            except Exception:  # noqa: BLE001
                continue
            dst.append(_Step(e.label, e.get, e.set, cur))
            e.set(e.state)
            self.say("%s: %s.", what, e.label)
            return True
        if not src:
            return False
        dst.append(self._model)
        self.restoring = True
        try:
            self.model = src.pop()
        finally:
            self.restoring = False
        return True

    def undo(self) -> bool:
        return self._step(self.undo_stack, self.redo_stack, "Undo")

    def redo(self) -> bool:
        return self._step(self.redo_stack, self.undo_stack, "Redo")

    #, names and conditions -------------------------------------------------------------
    def peak_name(self, label):
        if isinstance(label, (list, tuple)):
            return [self.peak_name(x) for x in label]
        return self.peak_names.get(str(label), str(label))

    def set_peak_name(self, label: str, name: str) -> None:
        name = name.strip()
        if name and name != label:
            self.peak_names[label] = name
        else:
            self.peak_names.pop(label, None)
        if self.tracks is not None:
            self.tracks.names = dict(self.peak_names)
        self.emit("peakNames", self.peak_names)

    def conditions_table(self) -> pd.DataFrame:
        """Every condition field, with what has been entered."""
        have = dict(zip(self.conditions["Field"].astype(str), self.conditions["Value"].astype(str)))
        fields = CONDITION_FIELDS + [f for f in have if f not in CONDITION_FIELDS]
        return pd.DataFrame({"Field": fields, "Value": [have.get(f, "") for f in fields]})

    def condition(self, field: str) -> str:
        T = self.conditions_table()
        v = T.loc[T["Field"] == field, "Value"]
        return str(v.iloc[0]) if len(v) else ""

    def resolution(self) -> float:
        """The instrument resolution (Gaussian FWHM, cm⁻¹), NaN when not given."""
        v = mlab.str2double(self.condition(RESOLUTION_FIELD))
        return v if math.isfinite(v) and v > 0 else math.nan

    def set_resolution(self, r: float) -> None:
        T = self.conditions_table()
        T.loc[T["Field"] == RESOLUTION_FIELD, "Value"] = mlab.num2fmt("%g", r) \
            if math.isfinite(r) and r > 0 else ""
        self.conditions = T[T["Value"].astype(str) != ""].reset_index(drop=True)
        self.save_conditions()

    def sample_name(self) -> str:
        s = self.condition("Sample")
        if s:
            return s
        return self.project.name if self.project is not None else ""

    def series_var(self) -> str:
        S = self.working if self.working is not None else self.raw
        if S is None or S.meta.empty:
            return ""
        from ramansuite.figures import default_var
        return default_var(S)

    #, data ------------------------------------------------------------------------------
    def adopt_raw(self, S: SpectrumSet, *, folder: str = "") -> None:
        """Make S the loaded data, sorted by Temperature when it has one."""
        if "Temperature" in S.vars and pd.api.types.is_numeric_dtype(S.meta["Temperature"]) \
                and np.any(np.isfinite(S.meta["Temperature"].to_numpy(float))):
            S = S.sort_by("Temperature")
        self.raw = S
        self.working = S
        self.sources.reset()
        self.sources.register("raw.data", S, folder=folder)
        self.sources.select("raw.data")
        self.settle_constants()
        self.emit("raw", S)

    def settle_constants(self) -> None:
        """What every file shares (laser, sample, ...) fills an empty condition."""
        S = self.raw
        if S is None or S.meta.empty:
            return
        lookup = {"Laser": "Laser wavelength (nm)", "Power": "Laser power (mW)",
                  "Grating": "Grating (lines/mm)", "Sample": "Sample", "Objective": "Objective",
                  "Exposure": "Acquisition time (s)", "Polarization": "Polarization",
                  "Filter": "Filter", "Accumulations": "Accumulations"}
        T = self.conditions_table()
        changed = False
        for col, fld in lookup.items():
            if col not in S.meta.columns:
                continue
            col_ = S.meta[col].dropna()
            if pd.api.types.is_numeric_dtype(col_) and not pd.api.types.is_bool_dtype(col_):
                vals = list(dict.fromkeys(mlab.num2fmt("%g", v) for v in col_))
            else:
                vals = col_.astype(str).unique()
            if len(vals) == 1 and vals[0] and not self.condition(fld):
                T.loc[T["Field"] == fld, "Value"] = vals[0]
                changed = True
        if changed:
            self.conditions = T[T["Value"].astype(str) != ""].reset_index(drop=True)

    def missing_conditions(self) -> list[str]:
        return [f for f in REPORT_FIELDS if not self.condition(f).strip()]

    def included(self) -> np.ndarray:
        """Indices of the spectra ticked in the metadata table."""
        S = self.raw
        if S is None:
            return np.zeros(0, int)
        if self.include is not None and len(self.include) == S.n_spectra:
            return np.flatnonzero(self.include)
        return np.arange(S.n_spectra)

    def apply_variables(self) -> None:
        """Values typed in for variables join the spectra by Name."""
        if self.raw is None or self.var_values.empty:
            return
        for S in [self.raw] + list(self.sources.sets.values()):
            if S is not None and not S.meta.empty:
                S.meta = V.attach(S.meta, self.var_values)

    # =====================================================================================
    #  Projects
    # =====================================================================================
    def new_project(self, root, *, name: str = "") -> Project:
        self.project = Project(root, create=True, name=name or Path(root).name)
        self.project.build()            # every folder of the structure at once (ProjectIO)
        self._after_project()
        self.say("Project '%s' ready at %s. Everything is saved there from now on.", self.project.name,
                 self.project.root)
        if self.raw is not None and self.auto_save:
            self.save_raw()
        return self.project

    def open_project(self, root) -> dict:
        """Open a project folder (RamanSuite 2, or 1.3.0 once exported).
        Returns what was found, for the window to report."""
        from ramansuite.project import MANIFEST
        is_new = not (Path(root) / MANIFEST).is_file() and not any(Path(root).glob("*.mat"))
        L = LegacyProject(root)
        self.project = L.project
        try:
            self.project.build()
        except OSError:
            pass
        self._after_project()
        found = dict(raw=0, corrected=0, model=False, fits=0, final=False, mat=len(L.needs_export()))
        S = L.raw()
        if S is not None:
            self.adopt_raw(S, folder=str(self.project.folder("raw.data", create=False)))
            found["raw"] = S.n_spectra
        for key, _ in CATALOGUE[2:]:
            C = L.spectra(key)
            if C is not None:
                self.sources.register(key, C, folder=str(self.project.folder(key, create=False)))
                found["corrected"] += 1
        if self.sources.get("corrected.final") is not None:
            self.working = self.sources.get("corrected.final")
        self.sources.selected = ""
        self.sources.current()
        T = L.conditions()
        if not T.empty:
            self.conditions = T
        self.peak_names = L.peak_names()
        try:
            F, single = L.fits()
        except Exception as e:  # noqa: BLE001
            F, single = None, {}
            self.say("Could not read the saved fits: %s", e)
        if F is not None:
            self.fits = F
            self.restoring = True
            try:
                self.model = F.template if F.template is not None else self.model
            finally:
                self.restoring = False
            found["fits"] = F.n_fitted
            found["model"] = True
        self.single_fits = dict(single)
        if single:
            self.fit_result = list(single.values())[-1]
        if not found["model"]:
            s = self.project.load_settings("fit", name="model.json")
            if s:
                try:
                    self.restoring = True
                    self.model = model_from_struct(s)
                    found["model"] = True
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    self.restoring = False
        try:
            self.final_fits = L.final_fits()
            found["final"] = self.final_fits is not None
        except Exception:  # noqa: BLE001
            self.final_fits = None
        try:
            self.snapshots = [_snapshot(d) for d in L.snapshots()]
        except Exception:  # noqa: BLE001
            self.snapshots = []
        self.load_branches(L)
        vf = self.project.folder("settings", create=False) / "variables.json"
        if vf.is_file():
            from ramansuite.project import read_json
            d = read_json(vf)
            self.custom_vars = list(d.get("Custom", []) or [])
            vals = d.get("Values")
            if isinstance(vals, dict) and vals:
                self.var_values = pd.DataFrame(vals)
        self.emit("project", self.project)
        # what was found, as ProjectIO.openProject says it
        name, n_raw, n_saved = self.project.name, found["raw"], found["corrected"]
        if is_new:
            self.say("%s had no project in it, so the structure was created there.", root)
        elif n_raw > 0:
            self.say("Opened project '%s' · %d spectra loaded, %d saved folder(s) available.", name, n_raw,
                     n_saved)
        elif n_saved > 0:
            self.say("Opened project '%s' · %d saved folder(s) of spectra can be fitted; stage 3 says which.",
                     name, n_saved)
        else:
            self.say("Opened project '%s'.", name)
        n_fits = max(found["fits"], len(self.single_fits))
        if n_fits > 0:
            self.note("restored %d saved fit(s)" % n_fits)
            fin = (f"; final set of {self.final_fits.n_fitted} spectra loaded"
                   if self.final_fits is not None else "")
            self.say("Resumed '%s': %d fit(s) restored%s.", name, n_fits, fin)
        return found

    def _after_project(self) -> None:
        from . import prefs
        prefs.add_recent(self.project.root)
        self.emit("project", self.project)

    def session_settings(self) -> dict:
        s = dict(self.ui_settings() or {})
        s["Selected"] = self.sources.selected
        return s

    #, saving --------------------------------------------------------------------------
    def _ready(self) -> bool:
        return self.project is not None

    #, how spectra are named on disk (ProjectIO.stems, seriesVar, stripSuffix) ------------
    SERIES_UNITS = dict(Temperature="K", Pressure="GPa", Field="T", Position="um", X="um", Time="s")
    SUFFIX_TAILS = ["_Dark_Correct", "_Wavenumber_Correct", "_Filter_Correct", "_Normalized",
                    "_Bose_Correct", "_Final", "_Max_Normalized", "_Background_Normalized", "_Offset",
                    "_Baseline_Subtracted", "_BoseCorrected", "_DarkSubtracted", "_BaselineSubtracted",
                    "_Corrected"]

    @staticmethod
    def file_series_var(S) -> str:
        """The variable saved files are named after, or "": the first of
        Temperature, Pressure, Field, Position, X, Time that every spectrum has."""
        if S is None or S.meta.empty:
            return ""
        for cand in ("Temperature", "Pressure", "Field", "Position", "X", "Time"):
            if cand in S.vars:
                col = S.meta[cand]
                if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) \
                        and np.isfinite(col.to_numpy(float)).all():
                    return cand
        return ""

    @classmethod
    def strip_suffix(cls, name: str) -> str:
        """10K_Dark_Si_Corrected -> 10K: a name read back from a saved folder,
        before a new suffix is put on it."""
        import re
        stem = str(name)
        changed = True
        while changed:
            changed = False
            chained = re.sub(r"(_(Dark|Si|Filter|Baseline|Norm))+_Corrected$", "", stem)
            if chained != stem:
                stem, changed = chained, True
            for t in cls.SUFFIX_TAILS:
                if stem.endswith(t):
                    stem = stem[: len(stem) - len(t)]
                    changed = True
        return stem

    def _names(self, S: SpectrumSet) -> list[str]:
        """What each spectrum is called on disk, before any suffix: 11K, 300K,
        ... by the series variable, or the name it was read under; repeats get
        _2, _3 rather than overwriting each other."""
        n = S.n_spectra
        var = self.file_series_var(S)
        if var:
            v = S.meta[var].to_numpy(float)
            names = [mlab.num2fmt("%g", v[k]) + self.SERIES_UNITS[var] for k in range(n)]
        elif n:
            col = S.meta["Name"] if "Name" in S.meta.columns else [S.get(k).name for k in range(n)]
            names = [self.strip_suffix(str(x)) for x in col]
        else:
            names = []
        names = [x if x else "spectrum" for x in names]
        for k in range(1, n):
            stem, j = names[k], 2
            while names[k] in names[:k]:
                names[k] = f"{stem}_{j}"
                j += 1
        return names

    #, the four raw folders (ProjectIO.saveRawVariant) --------------------------------------
    def save_raw_variant(self, which: str = "all", *, offset: float = 0.0, norm: str = "none",
                         normalized=None, region=None, base: Optional[dict] = None) -> list[str]:
        """The raw data as loaded, with its offset, normalised, and both:
        WHICH is "data", "offset", "norm", "normOffset" or "all". NORMALIZED is
        the normalised set (when NORM is not "none"); BASE the section's
        settings (01 Raw Data/settings.json). Returns the folders written."""
        S = self.raw
        if not self._ready() or S is None:
            return []
        asked_offset = which in ("offset", "normOffset")
        asked_norm = which in ("norm", "normOffset")
        want_offset = asked_offset or (which == "all" and offset > 0)
        want_norm = asked_norm or (which == "all" and norm != "none")
        names = self._names(S)
        if base is not None:
            self.project.save_settings("raw", base)
        folders = []

        def write(key, X, suffix, off, settings):
            self.project.save_set(X, key, names=names, suffix=suffix, offset=off, settings=settings)
            f = self.project.folder(key)
            if key == "raw.data":
                self.sources.register(key, X, folder=str(f))
            elif key.startswith("raw.norm.") and not key.endswith(".offset"):
                self.sources.register("raw.norm", X, folder=str(f))
            folders.append(str(f))

        if which in ("data", "all"):
            write("raw.data", S, "", 0, dict(Source="as loaded", nSpectra=S.n_spectra))
        if want_offset and which in ("offset", "all"):
            write("raw.offset", S, "_Offset", offset, dict(Offset=offset, Source="raw.data"))
        if want_norm and normalized is not None:
            nkey, nlabel = ("raw.norm.max", "max") if norm == "max" else ("raw.norm.background",
                                                                         "background")
            nsuf = "_" + nlabel[:1].upper() + nlabel[1:] + "_Normalized"
            reg = list(region) if norm == "region" and region is not None else []
            write(nkey, normalized, nsuf, 0, dict(Method=nlabel, Region=reg, Source="raw.data"))
            if offset > 0:
                write(nkey + ".offset", normalized, nsuf + "_Offset", offset,
                      dict(Method=nlabel, Offset=offset, Source=nkey))
        if not folders:
            return folders
        self.save_conditions()
        self.save_session()
        leaves = ", ".join(Path(f).name for f in folders)
        self.wrote(folders[-1], "Wrote %d spectra to %s", S.n_spectra, leaves)
        for f in folders[:-1]:
            self.note(f"wrote {S.n_spectra} spectra to {Path(f).name}", f)
        return folders

    def save_raw(self) -> Optional[Path]:
        f = self.save_raw_variant("data")
        return Path(f[-1]) if f else None

    def _source_settings(self) -> dict:
        u = self.ui_settings() or {}
        return {k: u[k] for k in ("folder", "pattern", "recursive") if k in u}

    #, may we write over what is there? (ProjectIO.readyToSave) ----------------------------
    def ready_to_save(self, key: str, what: str) -> bool:
        """Is there a project, and may this section be written over? With
        auto-save each run replaces the last; otherwise the overwrite policy,
        or the question asked once per section per session."""
        if self.project is None:
            return False
        if not self.project.has_output(key):
            return True
        if self.auto_save and self.overwrite_policy != "archive":
            self.project.clear(key)
            return True
        how = self.decided.get(key) or (self.overwrite_policy
                                        if self.overwrite_policy in ("replace", "archive") else "")
        if not how:
            n = self.project.count_files(key)
            ask = self.confirm_overwrite
            how = ask(what, n) if ask is not None else "replace"
            if how in ("archive", "replace"):
                self.decided[key] = how
                if how == "archive":
                    dest = self.project.archive(key)
                    self.say("Previous %s moved to %s. Later saves this session will archive without "
                             "asking.", what, dest)
                    return True
                self.project.clear(key)
                self.say("Replaced %s. Later saves this session will replace it without asking.", what)
                return True
            return False
        if how == "archive":
            self.project.archive(key)
        else:
            self.project.clear(key)
        return True

    def step_unchanged(self, key: str, settings: dict) -> bool:
        """Does this section already hold exactly this result? (the settings
        recorded beside it are the ones about to make it again)."""
        if self.project is None or not self.project.has_output(key):
            return False
        try:
            old = self.project.load_settings(key)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(old, dict) or not old:
            return False

        def comparable(s):
            out = {}
            for k, v in s.items():
                if k in ("When", "Written", "SavedAt", "Tool", "Version", "Section", "Elapsed"):
                    continue
                if isinstance(v, (list, tuple, np.ndarray)):
                    v = [float(x) if isinstance(x, (int, float, np.number)) and not isinstance(x, bool)
                         else x for x in np.ravel(v).tolist()]
                elif isinstance(v, bool):
                    v = [float(v)]
                elif isinstance(v, (int, float, np.number)):
                    v = [float(v)]
                out[k] = v
            return out
        a, b = comparable(old), comparable(settings)
        if set(a) != set(b):
            return False
        for k in a:
            x, y = a[k], b[k]
            if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
                if all((isinstance(u, float) and isinstance(v, float) and
                        (u == v or (math.isnan(u) and math.isnan(v)))) or u == v for u, v in zip(x, y)):
                    continue
                return False
            if str(x) != str(y):
                return False
        return True

    #, what a correction folder's files are called (ProjectIO.chainTag) ---------------------
    KEY_TAGS = {"corrected.dark": "DarkSubtracted", "corrected.si": "Si_Corrected",
                "corrected.filter": "Filter_Corrected", "corrected.baseline": "BaselineSubtracted",
                "corrected.norm": "Normalized", "corrected.bose": "BoseCorrected",
                "corrected.final": "Corrected"}

    @classmethod
    def chain_tag(cls, S, key: str = "") -> str:
        """10K_DarkSubtracted, 10K_Dark_Si_Corrected, 10K_BoseCorrected: what
        has been done to the set, read from its history (or, for a set with
        none, from the folder it is in)."""
        ops = [h.get("op", "") for h in getattr(S, "history", []) or []]
        words = dict(darkSubtract="Dark", calibrateAxis="Si", applyResponse="Filter",
                     baseline="Baseline", normalize="Norm")
        parts = []
        for op in ops:
            w = words.get(op)
            if w and w not in parts:
                parts.append(w)
        if "boseCorrect" in ops:
            return "BoseCorrected"
        if not parts:
            return cls.KEY_TAGS.get(key, "")
        if parts == ["Dark"]:
            return "DarkSubtracted"
        if parts == ["Baseline"]:
            return "BaselineSubtracted"
        if parts == ["Norm"]:
            return "Normalized"
        return "_".join(parts) + "_Corrected"

    def display_names(self, S, key: str = "") -> list[str]:
        """Each spectrum as a picker shows it: 11K_BoseCorrected, the stem it
        is saved under, then what has been done to the set."""
        names = self._names(S)
        tag = self.chain_tag(S, key)
        return [n + "_" + tag for n in names] if tag else names

    def save_correction_step(self, key: str, S: SpectrumSet, settings: dict, what: str = "") -> str:
        """One correction's output and the settings used; the folder written,
        or "" (ProjectIO.saveCorrectionStep). Announcing it is the caller's job."""
        if self.project is None or S is None:
            return ""
        tag = self.chain_tag(S, key)
        settings = dict(settings)
        settings["FileSuffix"] = "_" + tag if tag else ""
        if self.step_unchanged(key, settings):
            return str(self.project.folder(key))
        if not self.ready_to_save(key, what or label_for(key)):
            return ""
        self.project.save_set(S, key, names=self._names(S), suffix=settings["FileSuffix"],
                              settings=settings)
        f = str(self.project.folder(key))
        self.sources.register(key, S, folder=f)
        return f

    def save_corrections(self, records, final) -> None:
        """Each correction's output in its own folder, and the end of the chain
        (ProjectIO.saveCorrectionsToProject)."""
        if self.project is None or not records:
            return
        for r in records:
            f = self.save_correction_step(r["Key"], r["S"], r["Settings"], r.get("What", ""))
            if f:
                self.note(f"wrote {r['S'].n_spectra} spectra to {Path(f).name}", f)
        self.save_correction_step("corrected.final", final,
                                  dict(Chain=" -> ".join(r["Key"] for r in records),
                                       nSpectra=final.n_spectra), "The final corrected folder")
        self.save_references()
        self.save_session()
        self.wrote(self.project.folder("corrected.final"),
                   "Corrected data saved: %d step folder(s) plus final.", len(records))

    #, the reference spectra (ProjectIO.saveReferencesToProject) ----------------------------
    REF_FILES = dict(dark="dark", white="white light", whiteDark="white light dark", si="si standard")

    def save_references(self, which=None) -> None:
        """The references into 01 Raw Data/references under plain names, with
        the file each came from in references.json; the response curve into
        02 Data Corrected/references."""
        if self.project is None:
            return
        from ramansuite.project import read_json, write_json, write_spectrum
        p = self.project.folder("raw.refs")
        f_json = p / "references.json"
        try:
            origin = read_json(f_json) if f_json.is_file() else {}
        except Exception:  # noqa: BLE001
            origin = {}
        wrote = False
        for n in (which or list(self.REF_FILES)):
            s = self.refs.get(n)
            f = p / (self.REF_FILES[n] + ".txt")
            if s is None:
                if f.is_file():
                    f.unlink()
                origin.pop(n, None)
                continue
            write_spectrum(f, s.x, s.y, "%.6f\t%.8g\n")
            origin[n] = str(getattr(s, "source", "") or "")
            wrote = True
        write_json(f_json, origin)
        if wrote:
            self.note("saved the reference spectra", str(p))
        R = getattr(self, "response", None)
        if R is not None:
            q = self.project.folder("corrected.refs")
            write_spectrum(q / "response curve.txt", R.x, R.y, "%.6f\t%.8g\n")

    def load_references(self) -> int:
        """The references back from 01 Raw Data/references, each named by the
        file it was first picked from."""
        if self.project is None:
            return 0
        from ramansuite.io import read
        from ramansuite.project import read_json
        p = self.project.folder("raw.refs", create=False)
        if not p.is_dir():
            return 0
        try:
            origin = read_json(p / "references.json") if (p / "references.json").is_file() else {}
        except Exception:  # noqa: BLE001
            origin = {}
        n = 0
        for k, name in self.REF_FILES.items():
            f = p / (name + ".txt")
            if not f.is_file():
                continue
            try:
                s = read(f)
                if isinstance(s, list):
                    s = s[0]
            except Exception:  # noqa: BLE001
                continue
            src = str(origin.get(k, "") or "")
            if src:
                s.source = src
                s.name = Path(src).stem
            self.refs[k] = s
            n += 1
        if n:
            self.emit("refs", n)
        return n

    def save_conditions(self) -> None:
        if not self._ready():
            return
        T = self.conditions_table()
        if (T["Value"].astype(str).str.len() == 0).all():
            return
        try:
            self.project.save_conditions(T)
        except OSError as e:
            self.say("Could not write the conditions file: %s", e)

    def save_peak_names(self) -> None:
        if not self._ready():
            return
        self.project.save_settings("fit", dict(Labels=list(self.peak_names),
                                               Names=list(self.peak_names.values())),
                                   name="peak names.json")

    def save_model(self) -> Optional[Path]:
        if not self._ready():
            return None
        return self.project.save_settings("fit", model_struct(self.model), name="model.json")

    def save_fits(self, settings: Optional[dict] = None) -> Optional[Path]:
        """Tables, one curve per spectrum, the model, and fits.json (exact)."""
        if not self._ready() or (self.fits is None and not self.single_fits):
            return None
        P = self.project
        F = self.fits
        if F is not None:
            P.save_table(F.gof_table(), "fit.parameters", "gof")
            P.save_table(F.param_table(), "fit.parameters", "params")
            K = F.peak_table()
            if not K.empty:
                P.save_table(K, "fit.parameters", "peaks")
            folder = P.folder("fit.spectra")
            S = self.sources.current()
            names = self._names(S) if S is not None and S.n_spectra == F.n_spectra else None
            from ramansuite.project import write_table
            for k, R in enumerate(F.results):
                if R is None:
                    continue
                D = pd.DataFrame({"x": R.x, "y": R.y, "fit": R.y_fit, "residual": R.residual})
                Tx = R.model.eval_terms(R.p, R.x)
                for j, lbl in enumerate(R.model.labels):
                    D[mlab.make_valid_name(lbl)] = Tx[:, j]
                nm = safe_name(names[k] if names else R.name)
                write_table(D, folder / f"{nm}_fit.csv")
            s = dict(Source=label_for(self.sources.selected), SourceKey=self.sources.selected,
                     SourceFolder=self.sources.folders.get(self.sources.selected, ""),
                     nFitted=F.n_fitted, nSpectra=F.n_spectra,
                     Terms=", ".join(F.template.labels) if F.template else "",
                     Components=", ".join(t.comp.name for t in F.template.terms) if F.template else "")
            s.update(settings or {})
            P.save_settings("fit", s)
        P.save_settings("fit", model_struct(self.model if F is None else F.template), name="model.json")
        self.save_peak_names()
        store.save(P.folder("fit") / "fits.json", Batch=F, SingleNames=list(self.single_fits),
                   SingleFits=list(self.single_fits.values()))
        self.save_session()
        f = P.folder("fit")
        self.wrote(f, "Fits, parameters and per-spectrum curves saved.")
        return f

    def save_final_fits(self, note: str = "") -> Optional[Path]:
        """The final set into 03 Fitting/final; NOTE is what the log says."""
        if not self._ready() or self.final_fits is None:
            return None
        f = self.project.folder("fit.final")
        store.save(f / "final_fits.json", Final=self.final_fits)
        self.project.save_table(self.final_fits.param_table(), "fit.final", "params")
        self.wrote(f, "%s", note or "Final fits saved.")
        return f

    def save_tracks(self) -> Optional[Path]:
        if not self._ready() or self.tracks is None:
            return None
        K = self.tracks
        K.names = dict(self.peak_names)
        f = self.project.folder("fit.peaks")
        K.write(f, prefix="tracks", flags=False)
        th = dict(K.thresholds, Excluded=K.n_excluded, Flagged=K.n_flagged, Variable=K.var)
        self.project.save_settings("fit.peaks", th)
        self.save_session()
        self.wrote(f, "Peak tracks saved, with the per-peak files.")
        return f

    def save_physics(self) -> Optional[Path]:
        if not self._ready() or self.physics is None:
            return None
        R = self.physics
        P = self.project
        key = "physics.order" if "OP" in (R.model.name or "") else "physics.anharmonic"
        fits = getattr(self, "physics_fits", None) or []
        src = dict(self.physics_source or {})
        if key == "physics.anharmonic" and fits and src.get("term"):
            # the Klemens fits, each by its peak, quantity and model; the data
            # they were fitted to beside them (PhysicsStage.saveToProject)
            from ramansuite.physics.core import param_struct
            from ramansuite.project import safe_name
            names = ["3+4-phonon"] if src.get("model") == "balkanski" else ["3-phonon", "3+4-phonon"]
            stem = f"{self.peak_name(src['term'])} {src.get('quantity', '')}"
            for k, Rk in enumerate(fits):
                base = safe_name(f"{stem} {names[min(k, len(names) - 1)]}")
                P.save_table(pd.DataFrame(Rk.param_table()), key, base + " parameters")
                s = param_struct(Rk)
                s.update(Track=src["term"], Quantity=src.get("quantity", ""), FitRange=src.get("FitRange", []))
                P.save_settings(key, s, name=base + ".json")
            D = getattr(self, "physics_data", None)
            if D is not None and not D.empty:
                P.save_table(D, key, safe_name(stem) + " data")
            if self.external is not None:
                P.save_table(self.external, "physics.external", "external")
            self.save_session()
            f = P.folder(key)
            self.wrote(f, "Physics results saved.")
            return f
        P.save_table(pd.DataFrame(R.param_table()), key, "parameters")
        x = np.linspace(np.min(R.x), np.max(R.x), 400)
        P.save_table(pd.DataFrame({"x": R.x, "y": R.y, "fit": R.y_fit}), key, "data")
        P.save_table(pd.DataFrame({"x": x, "fit": R.eval(x)}), key, "curve")
        s = dict(self.physics_source)
        s.update({k: v for k, v in R.gof.items() if isinstance(v, (int, float))})
        P.save_settings(key, s)
        if self.external is not None:
            P.save_table(self.external, "physics.external", "external")
        self.save_session()
        f = P.folder(key)
        self.wrote(f, "Physics results saved.")
        return f

    #, snapshots and the fit tree ------------------------------------------------------
    def save_snapshots(self) -> None:
        if self._ready():
            store.save(self.project.folder("fit") / "snapshots.json", Snapshots=list(self.snapshots))

    def branch_folder(self, name: str = "", create: bool = True) -> Optional[Path]:
        """"" is the final fit's own folder; a branch is a child of it."""
        if not self._ready():
            return None
        root = self.project.folder("fit.final", create=create)
        if not name:
            return root
        import re
        f = root / "branches" / re.sub(r'[\\/:*?"<>|]', "_", name)
        if create:
            f.mkdir(parents=True, exist_ok=True)
        return f

    def branch_index(self, name: str):
        for i, b in enumerate(self.branches):
            if b["Name"] == name:
                return i
        return None

    def save_branch(self, name: str = "") -> None:
        """A branch into its folder (branch.json, its peaks, settings.json);
        "" saves the final fit's choice of components."""
        f = self.branch_folder(name)
        if f is None:
            return
        if not name:
            store.save(f / "tree_choice.json", C=dict(self.root_choice))
            return
        i = self.branch_index(name)
        if i is None:
            return
        B = self.branches[i]
        store.save(f / "branch.json", Branch={k: v for k, v in B.items() if k != "Tracks"})
        try:
            K = B["Tracks"]
            K.names = dict(self.peak_names)
            K.write(f, prefix="branch", flags=False)
            old = f / "branch_tracks.csv"
            if old.is_file():
                old.replace(f / "branch_peaks.csv")
        except Exception:  # noqa: BLE001
            pass
        from ramansuite.project import write_json
        S = B["Series"]
        write_json(f / "settings.json", dict(
            Snapshot=B["Name"], Terms=", ".join(B["Model"].labels), Use=", ".join(B["Use"]),
            Range=list(B["Range"]), Background=B["Bg"], Weights=B["Weights"], nFitted=S.n_fitted,
            nSpectra=len(S.order), Saved=datetime.now().strftime("%Y-%m-%d %H:%M")))

    def load_branches(self, L=None) -> None:
        if not self._ready():
            return
        from ramansuite import peaks
        L = L or LegacyProject(self.project.root)
        self.branches = []
        for B in L.branches():
            try:
                B = dict(B)
                B["Use"] = _strs(B.get("Use"))
                B["Tracks"] = peaks.track(B["Series"])
                self.branches.append(B)
            except Exception:  # noqa: BLE001
                continue
        f = self.branch_folder("", create=False)
        c = f / "tree_choice.json" if f is not None else None
        try:
            if c is not None and c.is_file():
                C = store.load(c).get("C") or {}
                self.root_choice = dict(C)
                self.root_choice["Use"] = _strs(C.get("Use"))
        except Exception:  # noqa: BLE001
            pass

    def save_variables(self) -> None:
        if not self._ready():
            return
        from ramansuite.project import write_json
        vals = {c: self.var_values[c].tolist() for c in self.var_values.columns} \
            if not self.var_values.empty else {}
        write_json(self.project.folder("settings") / "variables.json",
                   dict(Custom=self.custom_vars, Values=vals))

    def save_session(self) -> None:
        if self._ready():
            self.project.save_session(self.session_settings())

    def save_all(self) -> list[str]:
        """Everything into the project now."""
        done = []
        if not self._ready():
            return done
        for name, fn in (("raw", self.save_raw), ("fits", self.save_fits),
                         ("final", self.save_final_fits), ("tracks", self.save_tracks),
                         ("physics", self.save_physics)):
            try:
                if fn() is not None:
                    done.append(name)
            except Exception as e:  # noqa: BLE001
                self.say("Could not save the %s: %s", name, e)
        self.save_conditions()
        self.save_peak_names()
        self.save_variables()
        self.save_session()
        self.say("Saved: %s", ", ".join(done) if done else "settings")
        return done


def _strs(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    return [str(t) for t in np.ravel(np.asarray(v, dtype=object))]


def _snapshot(d) -> dict:
    """A snapshot read back: the fields every window expects."""
    d = dict(d)
    r = d.get("Range")
    d["Range"] = list(np.ravel(r).astype(float)) if r is not None and np.size(r) == 2         else [-math.inf, math.inf]
    pn = d.get("PeakNames")
    d["PeakNames"] = {str(k): str(v) for k, v in pn.items()} if isinstance(pn, dict) else {}
    for k in ("Name", "Spectrum", "Bg", "Weights"):
        d[k] = str(d.get(k, "") or "")
    return d


def _same_model(a: Model, b: Model) -> bool:
    try:
        return (a.param_names == b.param_names and np.array_equal(a.start(), b.start(), equal_nan=True)
                and np.array_equal(a.lower(), b.lower(), equal_nan=True)
                and np.array_equal(a.upper(), b.upper(), equal_nan=True)
                and np.array_equal(a.fixed(), b.fixed()) and a.ties() == b.ties())
    except Exception:  # noqa: BLE001
        return False


# =========================================================================================
#  Recovery: a backup every few minutes, offered back after a crash
# =========================================================================================
class Recovery:
    """Settings/recovery/recovery.json in the project (or the user's settings
    folder with no project), and session.lock while the window is open."""

    def __init__(self, session: Session):
        self.s = session
        self.lock: Optional[Path] = None

    def folder(self) -> Path:
        if self.s.project is not None:
            return self.s.project.root / "Settings" / "recovery"
        from ramansuite.util.perf import settings_folder
        return settings_folder() / "recovery"

    def crashed(self) -> bool:
        """A lock left behind by a window that did not close cleanly."""
        lk = self.folder() / "session.lock"
        if not lk.is_file():
            return False
        try:
            pid = int(lk.read_text().strip() or 0)
        except (OSError, ValueError):
            return True
        return pid != os.getpid() and not _alive(pid)

    def take_lock(self) -> None:
        f = self.folder()
        f.mkdir(parents=True, exist_ok=True)
        self.lock = f / "session.lock"
        self.lock.write_text(str(os.getpid()))

    def release(self) -> None:
        if self.lock is not None and self.lock.is_file():
            try:
                self.lock.unlink()
            except OSError:
                pass
        self.lock = None

    def backup_now(self) -> Optional[Path]:
        s = self.s
        if s.raw is None and s.fits is None:
            return None
        f = self.folder()
        f.mkdir(parents=True, exist_ok=True)
        out = f / "recovery.json"
        B = dict(When=datetime.now(), Project=str(s.project.root) if s.project else "",
                 Raw=s.raw, Working=s.working, Model=s.model, PeakNames=dict(s.peak_names),
                 FitResult=s.fit_result, Fits=s.fits, FinalFits=s.final_fits,
                 Session=s.session_settings())
        store.save(out, B=B)
        return out

    def load(self) -> Optional[dict]:
        f = self.folder() / "recovery.json"
        if not f.is_file():
            return None
        try:
            return store.load(f).get("B")
        except Exception:  # noqa: BLE001
            return None

    def restore(self, B: dict) -> None:
        s = self.s
        if B.get("Raw") is not None:
            s.adopt_raw(B["Raw"])
        if B.get("Working") is not None:
            s.working = B["Working"]
        if isinstance(B.get("Model"), Model):
            s.model = B["Model"]
        pn = B.get("PeakNames")
        if isinstance(pn, dict):
            s.peak_names = {str(k): str(v) for k, v in pn.items()}
        s.fit_result = B.get("FitResult")
        s.fits = B.get("Fits")
        s.final_fits = B.get("FinalFits")
        w = B.get("When")
        s.say("Restored the work backed up at %s.", f"{w:%H:%M}" if hasattr(w, "strftime") else w)
        s.emit("restored", B)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
