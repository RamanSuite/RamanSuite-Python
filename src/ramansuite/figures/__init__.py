"""Publication figures on matplotlib (+raman/+figures).

    ax, d = waterfall(S, range=(240, 450), color_by="Temperature")
    export(ax, "out/waterfall", data=d)
    out = studio(spec, fig)             # what the Figures stage draws
"""

from .basic import (colormap, colours, default_var, normalize_trace, saved, select_spectra, style,
                    tex, trace_table, x_label, y_label)
from .draggable import draggable
from .recipes import dual_axis, export, fit_panel, overlay, trend_panel, waterfall
from .studio import defaults, draw_shape, studio

__all__ = ["colormap", "colours", "default_var", "normalize_trace", "saved", "select_spectra",
           "style", "tex", "trace_table", "x_label", "y_label", "draggable", "dual_axis",
           "export", "fit_panel", "overlay", "trend_panel", "waterfall", "studio", "defaults", "draw_shape"]
