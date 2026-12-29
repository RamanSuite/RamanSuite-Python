"""Tables as text for the clipboard (copyTable.m).

The text is built here; the desktop app puts it on the clipboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import mlab


def table_text(*tables) -> tuple[str, int]:
    """(text, rows): the tables tab-separated, names first, a blank line between.

    Numbers keep 8 significant figures (NaN is left empty); text as it is.
    """
    lines: list[str] = []
    n = 0
    for T in tables:
        if T is None or not isinstance(T, pd.DataFrame) or T.empty:
            continue
        if lines:
            lines.append("")
        lines.append("\t".join(str(c) for c in T.columns))
        cols = []
        for c in T.columns:
            v = T[c]
            if pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v):
                a = v.to_numpy(float)
                cols.append(["" if np.isnan(t) else mlab.num2fmt("%.8g", t) for t in a])
            else:
                cols.append(["" if (t is None or (isinstance(t, float) and np.isnan(t))) else str(t)
                             for t in v])
        for r in range(len(T)):
            lines.append("\t".join(col[r] for col in cols))
        n += len(T)
    return "\n".join(lines), n
