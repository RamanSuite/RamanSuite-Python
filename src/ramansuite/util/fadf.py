"""Faddeeva (complex error) function, w(z) = exp(-z^2) erfc(-iz).

Line-for-line port of ``+raman/+util/fadf.m``. The formulas, constants,
region boundaries and the order of every arithmetic operation are kept
exactly as in the MATLAB file, so both give the same numbers to rounding.

    This program file computes the complex error function, also known as
the Faddeeva function. The algorithmic implementation utilizes the
approximations based on the Fourier expansion [1, 2] and the Laplace
continued fraction [3]. The code covers with high-accuracy the entire
complex plain required for practical applications (see also optimized C++
source code from the RooFit package in the work [4]).
    The code remains highly accurate even at vanishing imaginary argument
y -> 0, where y = Im[z]. The worst detected accuracy is ~10^-13.

REFERENCES
[1] S. M. Abrarov and B. M. Quine, Efficient algorithmic implementation
    of the Voigt/complex error function based on exponential series
    approximation, Appl. Math. Comput., 218 (2011) 1894-1902.
    http://doi.org/10.1016/j.amc.2011.06.072

[2] S. M. Abrarov and B. M. Quine, On the Fourier expansion method
    for highly accurate computation of the Voigt/complex error function
    in a rapid algorithm, arXiv:1205.1768v1 (2012).
    http://arxiv.org/abs/1205.1768

[3] W. Gautschi, Efficient computation of the complex error function,
    SIAM J. Numer. Anal., 7 (1970) 187-198.
    http://www.jstor.org/stable/2949591

[4] T. M. Karbach, G. Raven and M. Schiller, Decay time integrals in
    neutral meson mixing and their efficient evaluation,
    arXiv:1407.0748v1 (2014).
    http://arxiv.org/abs/1407.0748

    The code is written by Sanjar M. Abrarov and Brendan M. Quine, York
University, Canada, September 2014. Last modifications to the code were
made on July 2016 (see the file 'readme.txt' for more information).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["fadf"]

_PI = math.pi
_SQRT_PI = math.sqrt(math.pi)


def fadf(z):
    """Faddeeva function of a complex scalar or array; keeps the input shape."""
    z_in = np.asarray(z)
    z = np.array(z_in, dtype=complex).ravel()  # a copy: the input is never changed

    with np.errstate(all="ignore"):  # MATLAB computes silently; so do we
        ind_neg = z.imag < 0  # if some imag(z) values are negative, then ...
        z[ind_neg] = np.conj(z[ind_neg])  # ... bring them to the upper-half plane

        FF = np.zeros(z.shape, dtype=complex)  # define array

        ind_ext = np.abs(z) > 8  # external indices
        ind_band = ~ind_ext & (z.imag < 5 * 10**-3)  # narrow band indices

        inner = ~ind_ext & ~ind_band
        FF[inner] = _fexp(z[inner])  # internal area. This area is ...
        # ... the most difficult for accurate computation
        FF[ind_ext] = _contfr(z[ind_ext])  # external area
        FF[ind_band] = _smallim(z[ind_band])  # narrow band

        # Convert for negative imag(z) values
        FF[ind_neg] = np.conj(2 * np.exp(-z[ind_neg] ** 2) - FF[ind_neg])

    if z_in.ndim == 0:
        return complex(FF[0])
    return FF.reshape(z_in.shape)


def _fexp(z, tauM=12, maxN=23):
    """Fourier expansion approximation, see [1, 2] for more information."""
    n = np.arange(1, maxN + 1)  # initiate an array
    aN = 2 * _SQRT_PI / tauM * np.exp(-n**2 * _PI**2 / tauM**2)  # Fourier coefficients

    z1 = np.exp(1j * tauM * z)  # define first repeating array
    z2 = tauM**2 * z**2  # define second repeating array

    FE = _SQRT_PI / tauM * (1 - z1) / z2  # initiate array FE
    for n in range(1, maxN + 1):
        FE = FE + (aN[n - 1] * ((-1) ** n * z1 - 1) / (n**2 * _PI**2 - z2))
    FE = 1j * tauM**2 * z / _SQRT_PI * FE
    return FE


def _contfr(z):
    """The Laplace continued fraction approximation."""
    bN = 11  # initial integer
    bN = np.arange(1, bN + 1)
    bN = bN / 2

    CF = bN[-1] / z  # start computing from the last bN
    for k in range(1, len(bN)):
        CF = bN[-1 - k] / (z - CF)
    CF = 1j / _SQRT_PI / (z - CF)
    return CF


def _smallim(z):
    """Approximation at small imag(z)."""
    SIm = np.zeros(z.shape, dtype=complex)

    ind_0 = np.abs(z.real) < 5 * 1e-3

    # If |Re[z]| < 5*1e-3, then:
    SIm[ind_0] = _small_z(z[ind_0])

    x = z.real  # define the repeating array
    ind_poles = np.zeros(x.shape, dtype=bool)  # initiate the array of indices

    k = 1  # the counter
    while k <= 23:
        # These indices are to avoid the poles that can strongly ...
        # ... deteriorate the accuracy in computation
        ind_poles = ind_poles | (np.abs(x - k * _PI / 12) < 1e-4)
        k = k + 1  # just to increment the counter

    # Else if |Re[z]| >= 5*1e-3, then:
    SIm[~ind_0 & ~ind_poles] = _narr_band(z[~ind_0 & ~ind_poles])
    # -----------------------------------------------------------------
    # Note that the margin value tauM in the line below is taken as ...
    # 12.1 instead of the default value 12. This excludes all poles ...
    # in computation even if Im[z] -> 0.
    SIm[~ind_0 & ind_poles] = _narr_band(z[~ind_0 & ind_poles], 12.1, 23)
    # -----------------------------------------------------------------
    return SIm


def _small_z(z):
    # This equation improves accuracy near the origin. It is ...
    # obtained by the Maclaurin series expansion.

    # Define the repeating arrays
    zP2 = z**2
    zP4 = zP2**2
    zP6 = zP2 * zP4

    SZ = ((6 - 6 * zP2 + 3 * zP4 - zP6) * (15 * _SQRT_PI
          + 1j * z * (30 + 10 * zP2 + 3 * zP4))) / (90 * _SQRT_PI)
    return SZ


def _narr_band(z, tauM=12, maxN=23):
    """The narrow band.

    This is just an alternative representation of the equation (14) from [1].
    """
    n = np.arange(1, maxN + 1)  # initiate an array
    aN = 2 * _SQRT_PI / tauM * np.exp(-n**2 * _PI**2 / tauM**2)  # The Fourier ...
    # ... expansion coeffisients

    z1 = np.cos(tauM * z)  # define first repeating array
    z2 = tauM**2 * z**2  # define second repeating array

    NB = 0  # initiate the array NB
    for n in range(1, maxN + 1):
        NB = NB + (aN[n - 1] * ((-1) ** n * z1 - 1) / (n**2 * _PI**2 - z2))
    NB = np.exp(-z**2) - 1j * ((z1 - 1) / (tauM * z)
                               - tauM**2 * z / _SQRT_PI * NB)
    return NB
