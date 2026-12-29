"""Compare a project written by RamanSuite 1.3.0 (MATLAB) with one written by
RamanSuite 2 from the same data and the same steps: which files each has,
and, file by file, where the contents differ, numbers to a tolerance,
everything else exactly. Times, paths and the tool's own bookkeeping are
left out.

    uv run python tools/compare_projects.py MATLAB_PROJECT PYTHON_PROJECT

Used by tests/test_ui_parity.py on the projects tools/shoot_matlab_ui.m and
tools/shoot_python_ui.py leave behind.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

# MATLAB keeps its objects as .mat; RamanSuite 2 keeps the same as JSON.
EQUIVALENT = {".mat": ".json"}
# What differs by nature: when it was written, where the data was read from.
VOLATILE = {"SavedAt", "Saved", "Created", "Modified", "Tool", "Version", "Seconds", "Folder",
            "Root", "Source"}
PATHISH = re.compile(r"[A-Za-z]:\\|/tmp/|\\Temp\\|rs_ui_ref")


def files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _num(s):
    try:
        v = float(s)
        return v
    except (TypeError, ValueError):
        return None


def same_value(a, b, rtol=1e-6, atol=1e-9) -> bool:
    x, y = _num(a), _num(b)
    if x is not None and y is not None:
        if math.isnan(x) and math.isnan(y):
            return True
        return math.isclose(x, y, rel_tol=rtol, abs_tol=atol)
    if isinstance(a, str) and isinstance(b, str) and PATHISH.search(a) and PATHISH.search(b):
        return True
    return a == b


def compare_json(a, b, path="") -> list[str]:
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE:
                continue
            if k not in a:
                out.append(f"{path}.{k}: only in Python ({_short(b[k])})")
            elif k not in b:
                out.append(f"{path}.{k}: only in MATLAB ({_short(a[k])})")
            else:
                out += compare_json(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} items in MATLAB, {len(b)} in Python")
        for i, (x, y) in enumerate(zip(a, b)):
            out += compare_json(x, y, f"{path}[{i}]")
    elif isinstance(a, list) and not isinstance(b, list) and len(a) == 1:
        out += compare_json(a[0], b, path)
    elif isinstance(b, list) and not isinstance(a, list) and len(b) == 1:
        out += compare_json(a, b[0], path)
    elif not same_value(a, b):
        out.append(f"{path}: MATLAB {_short(a)}  Python {_short(b)}")
    return out


def _short(v) -> str:
    s = json.dumps(v, default=str) if not isinstance(v, str) else repr(v)
    return s if len(s) <= 70 else s[:67] + "..."


def _rows(p: Path):
    txt = p.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n").rstrip("\n")
    sep = "," if p.suffix == ".csv" else ("\t" if "\t" in txt else None)
    return [ln.split(sep) if sep else ln.split() for ln in txt.split("\n")]


def compare_table(a: Path, b: Path) -> list[str]:
    A, B = _rows(a), _rows(b)
    out = []
    if len(A) != len(B):
        out.append(f"{len(A)} lines in MATLAB, {len(B)} in Python")
    head = A[0] if A else []
    skip = {i for i, h in enumerate(head) if h in VOLATILE}
    for i, (x, y) in enumerate(zip(A, B)):
        if len(x) != len(y):
            out.append(f"line {i + 1}: {len(x)} fields in MATLAB, {len(y)} in Python")
            if i == 0:
                out.append(f"   MATLAB {','.join(x)}")
                out.append(f"   Python {','.join(y)}")
            continue
        for j, (u, v) in enumerate(zip(x, y)):
            if j in skip:
                continue
            if not same_value(u.strip('"'), v.strip('"')):
                col = head[j] if j < len(head) else str(j + 1)
                out.append(f"line {i + 1}, {col}: MATLAB {u!r}  Python {v!r}")
                break
        if len(out) > 12:
            out.append("...")
            break
    return out


def compare(m: Path, p: Path) -> dict:
    fm, fp = files(m), files(p)
    eq = {}
    for f in fm:
        q = Path(f)
        if q.suffix in EQUIVALENT:
            eq[f] = q.with_suffix(EQUIVALENT[q.suffix]).as_posix()
    only_m = sorted(f for f in fm - fp if eq.get(f) not in fp)
    only_p = sorted(f for f in fp - fm if f not in eq.values())
    diffs = {}
    for f in sorted(fm & fp):
        a, b = m / f, p / f
        try:
            if a.suffix == ".json":
                d = compare_json(json.loads(a.read_text(encoding="utf-8")),
                                 json.loads(b.read_text(encoding="utf-8")))
            elif a.suffix in (".csv", ".txt"):
                d = compare_table(a, b)
            else:
                continue
        except Exception as e:  # noqa: BLE001
            d = [f"could not compare: {e}"]
        if d:
            diffs[f] = d
    return dict(only_matlab=only_m, only_python=only_p, differ=diffs)


def report(r: dict) -> str:
    L = []
    if r["only_matlab"]:
        L.append("Only in MATLAB's project:")
        L += ["  " + f for f in r["only_matlab"]]
    if r["only_python"]:
        L.append("Only in Python's project:")
        L += ["  " + f for f in r["only_python"]]
    for f, d in r["differ"].items():
        L.append(f"Differs: {f}")
        L += ["  " + x for x in d]
    return "\n".join(L) or "The two projects agree."


if __name__ == "__main__":
    print(report(compare(Path(sys.argv[1]), Path(sys.argv[2]))))
