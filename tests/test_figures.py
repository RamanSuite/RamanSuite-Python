"""raman.figures against MATLAB (tools/make_figures_reference.m): the numbers
behind every recipe and studio layout, the helpers, the colour maps."""

import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ramansuite import figures, store  # noqa: E402
from ramansuite.spectrum import Spectrum  # noqa: E402
from ramansuite.spectrum_set import SpectrumSet  # noqa: E402

DATA = Path(__file__).parent / "data"
REF = store.decode(json.loads((DATA / "figures_reference.json").read_text(encoding="utf-8")))


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def S():
    x = np.linspace(150, 450, 301)
    sp = []
    for k, t in enumerate([10, 60, 120, 180, 240, 300], start=1):
        lor = lambda xc, A, w: A / (1 + 4 * ((x - xc) / w) ** 2)  # noqa: E731
        y = (lor(200 - t / 80, 800, 7 + t / 60) + lor(330 - t / 100, 400, 10 + t / 50) + 40
             + 0.03 * x + 4 * np.sin(x * 1.3 + k) * np.cos(x * 0.21))
        sp.append(Spectrum(x, y, name=f"TFO_{t}K", meta={"Temperature": t, "Pol": "HV"}))
    return SpectrumSet(sp, name="set")


def same(got: pd.DataFrame, want: pd.DataFrame, rtol=1e-12):
    assert list(got.columns) == list(want.columns)
    assert len(got) == len(want)
    for c in want.columns:
        b = want[c]
        if pd.api.types.is_bool_dtype(b):
            assert got[c].tolist() == b.tolist(), c
        elif pd.api.types.is_numeric_dtype(b):
            np.testing.assert_allclose(got[c].to_numpy(float), b.to_numpy(float), rtol=rtol,
                                       atol=1e-12, equal_nan=True, err_msg=c)
        else:
            assert [str(v) for v in got[c]] == [str(v) for v in b], c


def test_helpers(S):
    assert figures.default_var(S) == REF["defaultVar"]
    assert figures.select_spectra(S, [2, 4]).tolist() == np.ravel(REF["selIdx"]).astype(int).tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = figures.select_spectra(S, [60, 250, 300], "Temperature")
    assert k.tolist() == np.ravel(REF["selVal"]).astype(int).tolist()
    assert figures.x_label("cm^-1") == REF["xLabel"]
    assert figures.x_label("cm^{-1}", text=True) == REF["xText"]
    assert figures.y_label("chi") == REF["yChi"]
    s = S.get(0)
    for how, key in (("max", "normMax"), ("area", "normArea"), ("minmax", "normMinmax")):
        np.testing.assert_allclose(figures.normalize_trace(s.x, s.y, how), np.ravel(REF[key]),
                                   rtol=1e-14)
    # turbo(5) is interpolated from MATLAB's 256-row table: within a shade
    np.testing.assert_allclose(figures.colours("turbo", 5), np.asarray(REF["colours"]), atol=2e-3)
    np.testing.assert_allclose(figures.colormap("parula", 256)[[0, 100, 255]],
                               figures.basic._maps()["parula"][[0, 100, 255]])


def test_recipes(S):
    _, d = figures.waterfall(S, range=(180, 420), normalize="max", label="right")
    same(d, REF["waterfall"])
    _, d = figures.waterfall(S, offset=100, select=[1, 3])
    same(d, REF["waterfall2"])
    _, d = figures.overlay(S, range=(300, 360), select=[60, 300], normalize="area")
    same(d, REF["overlay"])
    _, d = figures.fit_panel(REF["R"])
    same(d["curve"], REF["fitCurve"])
    _, d = figures.trend_panel(np.ravel(REF["Tl"]), np.ravel(REF["yl"]), "Centre",
                               errors=np.ravel(REF["el"]), fit=REF["Rk"])
    same(d, REF["trend"])
    _, d = figures.dual_axis(np.ravel(REF["Tl"]), np.ravel(REF["yl"]), y2=np.ravel(REF["yl"]) / 2,
                             err1=np.ravel(REF["el"]))
    same(d, REF["dual"])


def test_studio(S):
    data = [dict(x=S.get(k).x, y=S.get(k).y, name=S.get(k).name,
                 value=float(S.meta["Temperature"].iloc[k])) for k in (0, 2, 4)]
    o = figures.studio(dict(kind="spectra", layout="stack", data=data), plt.figure())
    same(o["data"], REF["studioSpectra"])
    Tl, yl, el = np.ravel(REF["Tl"]), np.ravel(REF["yl"]), np.ravel(REF["el"])
    pk = [dict(x=Tl, y=yl, e=el, name="P1"), dict(x=Tl, y=yl + 1, e=el, name="P2")]
    o = figures.studio(dict(kind="peaks", layout="subplots", data=pk), plt.figure())
    same(o["data"], REF["studioPeaks"])
    assert o["shared"] and len(o["axes"]) == 2
    o = figures.studio(dict(kind="fit", data=REF["R"], termNames=["A1g", "B2g", "bg"]), plt.figure())
    same(o["data"], REF["studioFit"])
    assert len(o["axes"]) == 2      # the residual strip


def test_studio_every_option_draws(S, tmp_path):
    data = [dict(x=S.get(k).x, y=S.get(k).y, name=S.get(k).name,
                 value=float(S.meta["Temperature"].iloc[k])) for k in range(6)]
    style = dict(Font="DejaVu Sans", Marker="o", MarkerSize=3, Grid="minor", MinorTicks=True,
                 TickDir="out", Fill=True, ColorMode="single", BoldNumbers=True)
    labels = dict(Title="T_{N} = 180 K", XLabel="Raman shift (cm^{-1})", YLabel="\\chi''",
                  Legend="northeast", LogY=True, ReverseX=True, XLim=(160, 440),
                  Notes=[dict(text="\\alpha mode", pos=(200, 900), box=True)],
                  Rename=[["TFO_10K", "10 K"]])
    for layout in ("overlay", "stack", "subplots", "heatmap"):
        fig = plt.figure()
        o = figures.studio(dict(kind="spectra", layout=layout, data=data, style=style,
                                labels=labels,
                                extra=[["lines", "LineWidth", "2"], ["axes", "XDir", "'reverse'"],
                                       ["nothing", "x", "1"]]), fig)
        want = ["nothing: there is none on this figure"]
        if layout == "heatmap":       # a colour map, no lines
            want = ["lines: there is none on this figure"] + want
        assert o["problems"] == want
        fig.savefig(tmp_path / f"{layout}.png", dpi=60)
    # a moved legend and note come back where they were left
    fig = plt.figure()
    o = figures.studio(dict(kind="spectra", layout="overlay", data=data[:2],
                            labels=dict(Legend="northeast",
                                        Moved=[dict(tag="rs:legend:1", pos=[0.1, 0.2, 0.3, 0.2])])),
                       fig)
    assert o["axes"][0].get_legend()._loc == (0.1, 0.2)
    # the user's own script
    fig = plt.figure()
    o = figures.studio(dict(kind="script", data=dict(
        Code="a = panels(2, 1)\na[0].plot(T, w, label='w')\na[1].plot(T, w*2)",
        Vars=dict(T=np.arange(5.0), w=np.arange(5.0) ** 2))), fig)
    assert len(o["axes"]) == 2 and len(o["data"]) == 10


def test_export_writes_image_data_and_note(S, tmp_path):
    ax, d = figures.waterfall(S, range=(180, 420))
    files = figures.export(ax, tmp_path / "fig1", data=d, formats=("png", "svg"), resolution=100,
                           size=(4, 3), notes="test")
    names = sorted(Path(f).name for f in files)
    assert names == ["fig1.png", "fig1.svg", "fig1_about.txt", "fig1_data.csv"]
    back = pd.read_csv(tmp_path / "fig1_data.csv")
    np.testing.assert_allclose(back["y"], d["y"], rtol=1e-14)
    assert "test" in (tmp_path / "fig1_about.txt").read_text()
    T = figures.saved(tmp_path)
    assert T["Name"].tolist() == ["fig1"]


def test_tex():
    assert figures.tex("cm^{-1}") == "cm$^{-1}$"
    assert figures.tex("TFO\\_10K") == "TFO_10K"
    assert figures.tex("\\alpha mode") == "$\\alpha$ mode"
    assert figures.tex("a_b $5", "none") == "a_b \\$5"
