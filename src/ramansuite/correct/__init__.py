"""Corrections: dark, response, Bose factor, axis, baseline, normalisation (+raman/+correct).

Every function accepts a Spectrum or a SpectrumSet and returns the same kind.
"""

from .basic import (apply_response, bose_correct, dark_polynomial, dark_subtract, match_grid,
                    normalize)
from .baseline import baseline
from .calibrate import calibrate_axis
from .response import instrument_response

__all__ = ["apply_response", "bose_correct", "dark_polynomial", "dark_subtract", "match_grid",
           "normalize", "baseline", "calibrate_axis", "instrument_response"]
