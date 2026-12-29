function make_figures_reference()
% 1. src/ramansuite/figures/colormaps.json: MATLAB's colour maps at 256 rows
%    (and lines(7)), so the Python figures use the same colours.
% 2. tests/data/figures_reference.json: the numbers behind every figure
%    recipe and studio layout, for python/tests/test_figures.py.

here = fileparts(mfilename("fullpath"));
addpath(fileparts(fileparts(here)));
warning("off", "all");
set(groot, "DefaultFigureVisible", "off");
py = fileparts(here);

% ---- colour maps ---------------------------------------------------------------
C = struct();
for m = ["turbo" "parula" "jet" "hot" "cool" "winter" "copper" "gray" "spring" "summer" ...
         "autumn" "bone" "pink" "hsv"]
    C.(m) = feval(char(m), 256);
end
C.lines = lines(7);
fid = fopen(fullfile(py, "src", "ramansuite", "figures", "colormaps.json"), "w");
fprintf(fid, "%s", jsonencode(C));
fclose(fid);

% ---- a set and a fit -------------------------------------------------------------
x = linspace(150, 450, 301)';
T = [10 60 120 180 240 300];
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
sp = cell(1, numel(T));
for k = 1:numel(T)
    t = T(k);
    y = lor(x, 200 - t/80, 800, 7 + t/60) + lor(x, 330 - t/100, 400, 10 + t/50) + 40 + 0.03*x ...
        + 4*sin(x*1.3 + k) .* cos(x*0.21);
    sp{k} = raman.Spectrum(x, y, Name=sprintf("TFO_%dK", t), Meta=struct("Temperature", t, ...
        "Pol", "HV"));
end
S = raman.SpectrumSet(sp, Name="set");
M = raman.fit.Model();
M = M.add("lorentzian", Label="p1", P0=[199 800 8]);
M = M.add("lorentzian", Label="p2", P0=[329 400 10]);
M = M.add("linear", Label="bg");
R = raman.fit.fitSpectrum(S.get(2), M, Range=[160 440]);
Tl = (20:20:300)'; yl = 200 - 1.1*(1 + 2./(exp(1.4387768775039337*200./(2*Tl)) - 1)) + 0.05*sin(Tl);
el = 0.1 + 0.01*cos(Tl);
Rk = raman.physics.anharmonic(Tl, yl, "Centre", Errors=el, Range=[100 300]);

ref = struct();
ref.R = raman.project.toPortable(R);
ref.Rk = raman.project.toPortable(Rk);
ref.Tl = Tl; ref.yl = yl; ref.el = el;
ref.defaultVar = raman.figures.defaultVar(S);
ref.selIdx = raman.figures.selectSpectra(S, [2 4]) - 1;
ref.selVal = raman.figures.selectSpectra(S, [60 250 300], "Temperature") - 1;
ref.xLabel = raman.figures.xLabel("cm^-1");
ref.xText = raman.figures.xLabel("cm^{-1}", Text=true);
ref.yChi = raman.figures.yLabel("chi");
ref.normMax = raman.figures.normalizeTrace(x, S.get(1).y, "max");
ref.normArea = raman.figures.normalizeTrace(x, S.get(1).y, "area");
ref.normMinmax = raman.figures.normalizeTrace(x, S.get(1).y, "minmax");
ref.colours = raman.figures.colours("turbo", 5);

[~, d] = raman.figures.waterfall(S, Range=[180 420], Normalize="max", Label="right");
ref.waterfall = raman.project.toPortable(d);
[~, d] = raman.figures.waterfall(S, Offset=100, Select=[1 3]);
ref.waterfall2 = raman.project.toPortable(d);
[~, d] = raman.figures.overlay(S, Range=[300 360], Select=[60 300], Normalize="area");
ref.overlay = raman.project.toPortable(d);
[~, d] = raman.figures.fitPanel(R);
ref.fitCurve = raman.project.toPortable(d.curve);
[~, d] = raman.figures.trendPanel(Tl, yl, "Centre", Errors=el, Fit=Rk);
ref.trend = raman.project.toPortable(d);
[~, d] = raman.figures.dualAxis(Tl, yl, Y2=yl/2, Err1=el);
ref.dual = raman.project.toPortable(d);

% studio
data = struct('x', {}, 'y', {}, 'name', {}, 'value', {});
for k = [1 3 5]
    s = S.get(k);
    data(end+1) = struct('x', s.x, 'y', s.y, 'name', s.name, 'value', S.meta.Temperature(k)); %#ok<AGROW>
end
spec = struct('kind', "spectra", 'layout', "stack", 'data', data);
o = raman.figures.studio(spec, figure);
ref.studioSpectra = raman.project.toPortable(o.data);
pk = struct('x', {Tl, Tl}, 'y', {yl, yl + 1}, 'e', {el, el}, 'name', {"P1", "P2"});
o = raman.figures.studio(struct('kind', "peaks", 'layout', "subplots", 'data', pk), figure);
ref.studioPeaks = raman.project.toPortable(o.data);
o = raman.figures.studio(struct('kind', "fit", 'data', R, 'termNames', {{'A1g', 'B2g', 'bg'}}), figure);
ref.studioFit = raman.project.toPortable(o.data);
close all

fid = fopen(fullfile(py, "tests", "data", "figures_reference.json"), "w");
fprintf(fid, "%s", jsonencode(ref));
fclose(fid);
fprintf("figures reference written\n");
end
