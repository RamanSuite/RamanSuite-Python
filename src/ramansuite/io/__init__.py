"""Reading spectra: format detection, importers, filename rules, folders (+raman/+io)."""

from __future__ import annotations

import importlib.util
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from ..spectrum import SpectrumError
from ..spectrum_set import SpectrumSet
from .rules import MetaRules, Rule, peek_header, resolve_files, rows_to_table
from .text import TextFormat, read_text, sniff_text

__all__ = ["read", "scan_folder", "importers", "Importer", "MetaRules", "Rule", "TextFormat",
           "read_text", "sniff_text", "resolve_files", "peek_header", "set_userlib"]


@dataclass(frozen=True)
class Importer:
    name: str
    extensions: tuple
    priority: float
    can_read: Callable[[str], bool]
    read: Callable
    description: str


_CACHE: Optional[list] = None
_USERLIB: Optional[Path] = None


def set_userlib(folder) -> None:
    """Where reader_*.py plugins live; the next importers() call rescans."""
    global _USERLIB, _CACHE
    _USERLIB = Path(folder) if folder else None
    _CACHE = None


def importers(*, refresh: bool = False) -> list[Importer]:
    """Every reader, highest priority first (text is the fallback)."""
    global _CACHE
    if _CACHE is None or refresh:
        _CACHE = _build()
    return list(_CACHE)


def _can_read_text(f):
    try:
        sniff_text(f, sample_lines=60)
        return True
    except Exception:  # noqa: BLE001
        return False


def _stub(name, ext, desc, hint):
    def not_implemented(f, **kw):
        raise SpectrumError("raman:io:formatNotImplemented",
                            f"{f} is a {desc} file. That reader is registered but not implemented "
                            f"yet.\nWorkaround: {hint}\nYou can also supply your own reader.")
    return Importer(name, tuple(ext), 5, lambda f: True, not_implemented, f"{desc} (not yet implemented)")


def _build() -> list[Importer]:
    L = [Importer("text", (".txt", ".csv", ".dat", ".asc", ".prn", ".tsv", ".xy", ".spa"), 0,
                  _can_read_text, read_text, "Any delimited text; layout auto-detected")]
    L.append(_stub("labspec6", [".l6s"], "HORIBA LabSpec6 native",
                   "Export to .txt from LabSpec6 (File > Save As > Text) and load that."))
    L.append(_stub("renishaw", [".wdf"], "Renishaw WiRE",
                   "Export to .txt from WiRE, or use a .wdf reader from File Exchange."))
    L.append(_stub("witec", [".wip", ".wid"], "WITec Project", "Export to ASCII from WITec Project."))
    L.append(_stub("bruker", [".opus", ".0"], "Bruker OPUS", "Export to .dpt or .csv from OPUS."))
    L.append(_stub("spc", [".spc"], "Thermo Galactic SPC",
                   "Convert to text, or use an SPC reader from File Exchange."))
    L.append(_stub("jcamp", [".jdx", ".dx"], "JCAMP-DX", "Convert to text."))
    L.append(_stub("spe", [".spe"], "Princeton Instruments WinSpec/LightField",
                   "Export to text from LightField."))
    if _USERLIB is not None and _USERLIB.is_dir():
        for f in sorted(_USERLIB.glob("reader_*.py")):
            try:
                spec = importlib.util.spec_from_file_location(f"ramansuite_userlib.{f.stem}", f)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                r = getattr(mod, f.stem)()
                L.append(Importer(str(r["Name"]), tuple(e.lower() for e in _as_list(r["Extensions"])),
                                  float(r.get("Priority", 10)), r.get("CanRead", lambda f: True),
                                  r["Read"], str(r.get("Description", f"user reader ({f.name})"))))
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Skipping reader plugin '{f.name}': {e}", stacklevel=3)
    order = sorted(range(len(L)), key=lambda i: -L[i].priority)  # stable, as MATLAB's sort
    return [L[i] for i in order]


def _as_list(v):
    return [v] if isinstance(v, str) else list(v)


def read(file, *, reader: str = "", x_column: int = 1, y_column=None, delimiter: str = "",
         header_lines: int = -1, sort: bool = True, name: str = "",
         format: Optional[TextFormat] = None):
    """A Spectrum (or a list, for a multi-column file), reader chosen by
    extension and a content check. Column numbers are 1-based."""
    file = str(file)
    if not Path(file).is_file():
        raise SpectrumError("raman:io:fileNotFound", f"No such file: {file}")
    fwd = dict(x_column=x_column, y_column=y_column, delimiter=delimiter,
               header_lines=header_lines, sort=sort, name=name)
    L = importers()

    def args_for(r):
        return dict(fwd, format=format) if r.name == "text" and format is not None else fwd

    if reader:
        hit = [r for r in L if r.name == reader]
        if not hit:
            raise SpectrumError("raman:io:unknownReader",
                                f"No importer named '{reader}'. Available: {', '.join(r.name for r in L)}")
        return hit[0].read(file, **args_for(hit[0]))
    ext = Path(file).suffix.lower()
    claimants = [r for r in L if ext in r.extensions]
    if not claimants:
        claimants = [r for r in L if r.name == "text"]
    last_err = None
    for r in claimants:
        if r.name == "text" and (format is not None or len(claimants) == 1):
            ok = True
        else:
            try:
                ok = bool(r.can_read(file))
            except Exception:  # noqa: BLE001
                ok = False
        if not ok:
            continue
        try:
            return r.read(file, **args_for(r))
        except Exception as e:  # noqa: BLE001
            last_err = e
    if last_err is None:
        raise SpectrumError("raman:io:noReader",
                            f"No registered importer could read {file} (extension '{ext}').\n"
                            f"Registered: {', '.join(r.name for r in L)}")
    raise last_err


_SKIP = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf", ".fig", ".mat", ".m", ".mlx",
         ".mlapp", ".docx", ".pptx", ".rar", ".zip", ".opju")


def scan_folder(target, *, pattern: str = "*.*", recursive: bool = False,
                rules: Optional[MetaRules] = None, read_header: bool = False, sort_by: str = "",
                regrid: bool = False, name: str = "", verbose: bool = False, reader: str = "",
                x_column: int = 1, y_column=None, delimiter: str = "", header_lines: int = -1):
    """(SpectrumSet, report): every readable file, with metadata from RULES.
    The report lists every file considered and what happened to it."""
    rules = MetaRules.default() if rules is None else rules
    files = [f for f in resolve_files(target, pattern, recursive) if not f.lower().endswith(_SKIP)]
    if not files:
        raise SpectrumError("raman:io:noFiles", f"No candidate files in {target} matching '{pattern}'.")
    if not name and isinstance(target, (str, Path)) and Path(target).is_dir():
        name = Path(target).name
    fwd = {}
    if reader:
        fwd["reader"] = reader
    if x_column != 1:
        fwd["x_column"] = x_column
    if y_column is not None and len(y_column):
        fwd["y_column"] = y_column
    if delimiter:
        fwd["delimiter"] = delimiter
    if header_lines >= 0:
        fwd["header_lines"] = header_lines

    shared = None
    if not reader or reader == "text":
        try:
            shared = sniff_text(files[0], delimiter=delimiter)
        except Exception:  # noqa: BLE001
            shared = None
    fwd_shared = dict(fwd, format=shared) if shared is not None else fwd

    from ..util import busy
    spectra, rows = [], []
    for k, f in enumerate(files):
        busy.tick()
        try:
            try:
                s = read(f, **fwd_shared)
            except Exception:  # noqa: BLE001 - not laid out like the first file
                s = read(f, **fwd)
            s = s if isinstance(s, list) else [s]
            hdr = peek_header(f) if read_header else ""
            m = rules.apply(f, hdr)
            for j, sj in enumerate(s):
                mj = dict(m)
                if len(s) > 1:
                    mj["Column"] = float(j + 1)
                for key, v in mj.items():
                    sj = sj.set_meta(key, v)
                spectra.append(sj)
            detail = (f"{len(s)} spectra" if len(s) > 1
                      else (", ".join(m) if m else "no metadata matched"))
            rows.append(dict(File=Path(f).name, Status="ok", Points=float(s[0].n), Detail=detail))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(File=Path(f).name, Status="skipped", Points=float("nan"),
                             Detail=str(e).split("\n")[0].strip()))
        if verbose and (k + 1) % 25 == 0:
            print(f"  scanned {k + 1}/{len(files)}")
    report = pd.DataFrame(rows, columns=["File", "Status", "Points", "Detail"])
    n_ok = int((report["Status"] == "ok").sum())
    if n_ok == 0:
        raise SpectrumError("raman:io:nothingLoaded",
                            f"None of the {len(files)} candidate files could be read.\n"
                            f"First problem: {report['Detail'].iat[0]}")
    S = SpectrumSet(spectra, name=name)
    if regrid:
        S = S.regrid()
    if sort_by:
        S = S.sort_by(sort_by)
    S = S.add_history("scanFolder", dict(target=str(target), pattern=pattern, nFiles=len(files),
                                         nLoaded=n_ok))
    if verbose:
        print(f"Loaded {n_ok} of {len(files)} file(s) from {target}")
    return S, report
