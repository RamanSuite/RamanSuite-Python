"""Physics laws fitted to what the spectral fits produced (+raman/+physics).

    K = peaks.track(F)
    R, p = anharmonic(K, "p1", "Centre")             # Klemens / Balkanski
    R, p = order_parameter(K, "p1", "Area")           # Landau / power law
    R, p = trend_fit(K, "p1", "Centre", component="arrhenius")
    W = spectral_weight(S, region=(180, 232), reference=300)
    E = external("chi.txt", onto=W["Temperature"])
"""

from .core import (axis_label, external, param_struct, pull_curve, target_for, weights_from)
from .laws import anharmonic, order_parameter, trend_fit
from .weight import spectral_weight

__all__ = ["anharmonic", "order_parameter", "trend_fit", "spectral_weight", "external",
           "pull_curve", "weights_from", "target_for", "axis_label", "param_struct"]
