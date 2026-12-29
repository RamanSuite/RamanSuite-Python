"""The folder structure a project writes into (port of +project/layout.m).

The structure lives here, as data: a short KEY the code uses, the PATH on
disk and what belongs there. The same tree as RamanSuite 1.3.0, so a project
made by either opens in the other.
"""

from __future__ import annotations

import pandas as pd

LAYOUT: tuple[tuple[str, str, str], ...] = (
    ("settings", "Settings", "The window's own settings, reloaded when the app opens"),
    ("archive", "Archive", "Superseded output, one dated folder per supersession, same structure inside"),
    ("raw", "01 Raw Data", "The spectra as loaded, and the display variants of them"),
    ("raw.data", "01 Raw Data/data", "Exactly what was read from the source files"),
    ("raw.refs", "01 Raw Data/references", "The dark, white light, its dark and Si standard, as picked"),
    ("raw.offset", "01 Raw Data/data offset", "The same, with the waterfall offset added, ready to plot elsewhere"),
    ("raw.norm", "01 Raw Data/normalized", "Normalised spectra, one folder per kind of normalisation"),
    ("raw.norm.max", "01 Raw Data/normalized/max", "Each spectrum divided by its own maximum"),
    ("raw.norm.max.offset", "01 Raw Data/normalized/max/offset", "The same, with the waterfall offset added"),
    ("raw.norm.background", "01 Raw Data/normalized/background",
     "Each spectrum divided by its mean over the background range"),
    ("raw.norm.background.offset", "01 Raw Data/normalized/background/offset",
     "The same, with the waterfall offset added"),
    ("corrected", "02 Data Corrected", "One folder per correction step, in the order the pipeline applies them"),
    ("corrected.dark", "02 Data Corrected/01 dark subtracted",
     "After the dark or background reference was subtracted"),
    ("corrected.si", "02 Data Corrected/02 si corrected",
     "After the wavenumber axis was calibrated against the Si standard"),
    ("corrected.filter", "02 Data Corrected/03 filter corrected",
     "After the instrument response curve was divided out"),
    ("corrected.baseline", "02 Data Corrected/03b baseline subtracted",
     "After a smooth baseline (fluorescence, a substrate) was subtracted by asymmetric least squares"),
    ("corrected.norm", "02 Data Corrected/04 normalized",
     "After the corrected spectra were normalised, by whichever convention was chosen"),
    ("corrected.bose", "02 Data Corrected/05 bose corrected", "After the thermal population factor was removed"),
    ("corrected.final", "02 Data Corrected/final", "The end of the chain: what the fitting stage actually works on"),
    ("corrected.refs", "02 Data Corrected/references",
     "The dark, white-light, its dark, and Si reference spectra used"),
    ("corrected.calibration", "02 Data Corrected/calibration",
     "The wavenumber standard, the line fitted to it, and the shift it implies"),
    ("fit", "03 Fitting", "The model that was fitted and everything it produced"),
    ("fit.parameters", "03 Fitting/parameters", "Goodness of fit, every parameter with its error, every peak"),
    ("fit.spectra", "03 Fitting/per spectrum", "One file per spectrum: data, total fit, each component, residual"),
    ("fit.final", "03 Fitting/final", "The fits you accepted with Final fit: what stage 4 plots and stage 5 fits"),
    ("fit.peaks", "03 Fitting/peaks", "Peaks followed across the series, with the quality flags"),
    ("fit.aggregated", "03 Fitting/peaks/aggregated", "One file per peak in the older Aggregated_Peaks layout"),
    ("physics", "04 Physics", "Temperature dependences fitted to the tracked peaks"),
    ("physics.anharmonic", "04 Physics/anharmonic", "Klemens and Balkanski fits of frequency and linewidth"),
    ("physics.order", "04 Physics/order parameter", "Critical fits: transition temperature and exponent"),
    ("physics.weight", "04 Physics/spectral weight", "Region integrals, a folder per region, with their fits"),
    ("physics.external", "04 Physics/external", "Bulk measurements brought onto the same temperature axis"),
    ("physics.custom", "04 Physics/your analysis", "Your own plots, columns and model fits, from Your analysis"),
    ("figures", "05 Figures", "Every figure, with the numbers behind it and a note saying what made it"),
    ("figures.raw", "05 Figures/01 Raw Data", "Figures of the raw and normalised spectra, one folder per figure"),
    ("figures.corrected", "05 Figures/02 Data Corrected", "Before and after each correction, and the response curve"),
    ("figures.fit", "05 Figures/03 Fitting", "Fitted spectra and residuals, one folder per figure"),
    ("figures.physics", "05 Figures/04 Physics",
     "Shift, linewidth, order parameter and spectral weight against temperature"),
    ("report", "06 Report", "What was done, in order, with the numbers and the warnings"),
)


def layout() -> pd.DataFrame:
    return pd.DataFrame(LAYOUT, columns=["Key", "Path", "What"])


def rel_path(key: str) -> str:
    for k, p, _ in LAYOUT:
        if k == key:
            return p
    from ..spectrum import SpectrumError
    raise SpectrumError("raman:project:unknownSection",
                        f"No section '{key}'. Available: {', '.join(k for k, _, _ in LAYOUT)}.")
