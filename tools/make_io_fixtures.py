"""Writes tests/data/io_files: awkward text exports for the reader tests.

Run once from python/:  uv run python tools/make_io_fixtures.py
Then tools/make_io_reference.m reads the same files in MATLAB.
"""

import math
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "tests" / "data" / "io_files"
BOM = chr(0xFEFF)
XS = [100 + 2.5 * k for k in range(40)]


def y(x, a=1.0):
    return a * (50 + 400 / (1 + ((x - 150) / 4) ** 2) + 3 * math.sin(x))


def f(v):
    return f"{v:.6f}"


def w(name, text, nl="\n"):
    with open(D / name, "w", encoding="utf-8", newline="") as h:
        h.write(text.replace("\n", nl))


def main():
    (D / "sub").mkdir(parents=True, exist_ok=True)
    w("tab_header.txt", "Raman Shift (cm-1)\tIntensity\n"
      + "".join(f"{f(x)}\t{f(y(x))}\n" for x in reversed(XS)))
    w("comma.csv", "shift,int A,int B\n" + "".join(f"{f(x)},{f(y(x))},{f(y(x, 2))}\n" for x in XS))
    w("decimal_comma.csv", "x;y\n" + "".join(
        f"{f(x).replace('.', ',')};{f(y(x)).replace('.', ',')}\n" for x in XS))
    w("preamble.txt", "#Acq. time (s)=1\n#Accumulations=3\n#Laser=633 nm\n#Grating=1800\n"
      + "".join(f"  {f(x)}   {f(y(x))}\n" for x in XS))
    w("crlf_bom.txt", BOM + "".join(f"{f(x)} {f(y(x))}\n" for x in XS), nl="\r\n")
    w("dupes.txt", "".join(f"{f(x)}\t{f(y(x))}\n" for x in XS[:10])
      + "".join(f"{f(x)}\t{f(y(x) + 10)}\n" for x in XS[5:15]))
    w("nan_rows.txt", "".join(
        (f"NaN\t{f(y(x))}\n" if i % 9 == 4 else f"{f(x)}\t{('Inf' if i == 7 else f(y(x)))}\n")
        for i, x in enumerate(XS)))
    w("multicol_ws.txt", "shift a b c\n" + "".join(
        f"{f(x)} {f(y(x))} {f(y(x, 2))} {f(y(x, 3))}\n" for x in XS))
    w("trailing_text.txt", "Wavenumber Counts\n" + "".join(f"{f(x)}\t{f(y(x))}\n" for x in XS)
      + "End of data\n")
    w("empty_field.csv", "a,b,c\n" + "".join(
        (f"{f(x)},,{f(y(x))}\n" if i == 3 else f"{f(x)},{f(y(x))},{f(y(x, 2))}\n")
        for i, x in enumerate(XS)))
    w("pipe.dat", "x|y\n" + "".join(f"{f(x)}|{f(y(x))}\n" for x in XS))
    w("prose.txt", "This file is a note about the measurement.\nNothing numeric here at all.\n")
    w("README", "".join(f"{f(x)} {f(y(x))}\n" for x in XS))
    w("picture.png", "not really a png")
    w("comment_pct.txt", "% exported by the spectrometer\n% columns: shift intensity\n"
      + "".join(f"{f(x)}\t{f(y(x))}\n" for x in XS))
    w("sub/TFO_11_6K_633nm.txt", "".join(f"{f(x)}\t{f(y(x))}\n" for x in XS))
    names = ["TFO_6_120 s_1200_633nm_3_Filter_11_6K.txt", "Sample_300K.txt", "x_T=80.txt",
             "a_T_12.5_b.txt", "BFO_532nm_10mW_50x_2acc.txt", "map_x-12.5_y3_z0.txt",
             "LCMO_5GPa_HV.txt", "film_20min_2.5%.txt", "run_1200gr_4.2K.txt", "Si 11p6K.txt",
             "_1200_100K.txt", "S_12kV_cm.txt", "Ni_3T_10K.txt", "nothing.txt",
             "CRO_-5kV-cm_VV.txt", "T300.dat", "TFO_6_1200_11_6K_x.txt"]
    (D.parent / "io_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    print("fixtures in", D)


if __name__ == "__main__":
    main()
