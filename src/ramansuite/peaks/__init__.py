"""Peaks followed across a series, with quality flags (+raman/+peaks).

    K = track(F)                       # F from fit_set
    K.qc()                             # the flagged rows, and why
    x, y, e, rows = K.curve("p1", "FWHM")
"""

from .flag import flag
from .relative import relative_to
from .track import track
from .tracks import Tracks

__all__ = ["track", "flag", "relative_to", "Tracks"]
