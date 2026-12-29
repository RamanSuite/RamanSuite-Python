function make_correct_reference()
% Writes python/tests/data/correct_reference.json: raman.correct and
% raman.clean on fixed synthetic data.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");
warning("off", "all");

x = linspace(-100, 900, 801)';
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
noise = 4*sin(x*2.3) .* cos(x*0.7) + 3*sin(x*7.1);
y = lor(x, 200, 900, 8) + lor(x, 520, 1500, 5) + 300*exp(-((x - 450)/300).^2) + 60 + noise;
T = [11 80 300];
sp = cell(1, 3);
for k = 1:3
    sp{k} = raman.Spectrum(x, y * (1 + 0.1*k), Name="s" + k, Meta=struct("Temperature", T(k)));
end
S = raman.SpectrumSet(sp);
D = struct("x", enc(x), "y", enc(y), "hasSmooth", exist("smooth", "file") == 2);

% ---- Bose -------------------------------------------------------------------
b = struct();
B = raman.correct.boseCorrect(S);                          b.set = enc(B.Y);
B = raman.correct.boseCorrect(S, Branch="auto", Frequency=true);  b.auto = enc(B.Y);
B = raman.correct.boseCorrect(S, Branch="antistokes", Fourth=true, MinShift=20); b.anti = enc(B.Y);
o = raman.correct.boseCorrect(sp{2});                      b.one = enc(o.y);
D.bose = b;

% ---- normalize --------------------------------------------------------------
nm = struct();
for m = ["max" "area" "range" "region" "vector" "snv"]
    o = raman.correct.normalize(sp{1}, Method=m, Region=[100 600]);
    nm.(m) = enc(o.y);
end
o = raman.correct.normalize(sp{1}, Method="atX", NormX=520.3); nm.atX = enc(o.y);
o = raman.correct.normalize(sp{1}, Method="value", Value=7);   nm.value = enc(o.y);
D.normalize = nm;

% ---- dark, response ---------------------------------------------------------
xd = linspace(-120, 950, 300)';
yd = 50 + 0.01*xd + 2*sin(xd/40) + 0.5*cos(xd*3.1);
dark = raman.Spectrum(xd, yd, Name="dark");
dk = struct();
o = raman.correct.darkSubtract(sp{1}, dark);                          dk.raw = enc(o.y);
o = raman.correct.darkSubtract(S, dark, Method="polynomial", Order=4); dk.poly = enc(o.Y);
o = raman.correct.darkSubtract(sp{1}, dark, Smooth=5, Scale=0.5, ClipNegative=true); dk.smooth = enc(o.y);
[f, info] = raman.correct.darkPolynomial(dark, 3);
dk.polyAt = enc(f([-500; 0; 400; 2000])); dk.polyRMS = info.RMS; dk.polyR2 = info.R2;
D.dark = dk;

xw = linspace(-150, 1000, 900)';
white = 1000 * (1 - exp(-((xw + 150)/120))) .* exp(-((xw - 600)/900).^2) + 80 + 5*sin(xw*1.9);
wd = raman.Spectrum(xw, 80 + 0*xw);
rs = struct();
[R1, i1] = raman.correct.instrumentResponse(raman.Spectrum(xw, white), Dark=wd);
rs.smooth = enc(R1.y); rs.smoothed = enc(i1.smoothed);
[R2, ~] = raman.correct.instrumentResponse(raman.Spectrum(xw, white), Dark=wd, ResponseFit="polynomial", PolyOrder=5);
rs.poly = enc(R2.y);
[R3, ~] = raman.correct.instrumentResponse(raman.Spectrum(xw, white), Dark=wd, DarkFit=2, ...
    PlateauAbove=500, FloorScale=0.3, SmoothStage="after", Normalize="atX", NormX=400);
rs.plateau = enc(R3.y);
[R4, ~] = raman.correct.instrumentResponse(raman.Spectrum(xw, white), Dark=wd, Smooth=0.1, Range=[0 800]);
rs.range = enc(R4.y); rs.rangeX = enc(R4.x);
xi = sort([xw(1:3:end); xw(2:7:end) + 0.37]);            % uneven grid
yi = interp1(xw, white, xi);
[R5, ~] = raman.correct.instrumentResponse(raman.Spectrum(xi, yi), Dark=wd, Smooth=0.05);
rs.uneven = enc(R5.y); rs.unevenX = enc(xi);
o = raman.correct.applyResponse(S, R1);    rs.applied = enc(o.Y);
D.response = rs;

% ---- baseline ---------------------------------------------------------------
bl = struct();
[o, z] = raman.correct.baseline(sp{1});                              bl.arpls = enc(o.y); bl.base = enc(z.y);
[o, ~] = raman.correct.baseline(sp{1}, Method="als", Lambda=1e5, P=0.02);  bl.als = enc(o.y);
[o, ~] = raman.correct.baseline(sp{1}, Region=[100 700], Lambda=1e4);       bl.region = enc(o.y);
D.baseline = bl;

% ---- calibrate --------------------------------------------------------------
si = raman.Spectrum(x, lor(x, 521.9, 3000, 4) + lor(x, 302.1, 500, 6) + 20 + noise/4, Name="Si");
cb = struct();
[o, c] = raman.correct.calibrateAxis(sp{1}, Reference=si, Known=520.7);
cb.shift = c.offset; cb.found = c.found; cb.err = c.error; cb.x = enc(o.x);
[~, c] = raman.correct.calibrateAxis(sp{1}, Reference=si, Known=520.7, Method="voigt");
cb.voigt = c.found; cb.voigtErr = c.error;
[~, c] = raman.correct.calibrateAxis(sp{1}, Reference=si, Known=[301.5 520.7], Model="linear");
cb.linOffset = c.offset; cb.linScale = c.scale;
[~, c] = raman.correct.calibrateAxis(sp{1}, Reference=si, Known=520.7, Method="centroid");
cb.centroid = c.found;
[~, c] = raman.correct.calibrateAxis(sp{1}, Reference=si, Known=520.7, Window=[510 535], ...
    Params=struct('Name', "line.w", 'Value', 4.5, 'Fixed', true, 'Lower', NaN, 'Upper', NaN));
cb.override = c.found;
o = raman.correct.calibrateAxis(S, Offset=-1.25); cb.setX = enc(o.x);
D.calibrate = cb;

% ---- clean ------------------------------------------------------------------
ys = y; ys(300) = ys(300) + 800; ys(500:501) = ys(500:501) + [600; 700]; ys(650) = ys(650) + 90;
Sc = raman.SpectrumSet({raman.Spectrum(x, ys, Name="spiky"), sp{2}});
[C1, f1] = raman.clean.cosmic(Sc);
[C2, f2] = raman.clean.cosmic(Sc, Threshold=3, Width=1);
cl = struct("cosmic", enc(C1.Y), "found", enc([f1.Spectrum - 1, f1.Position, f1.Points, f1.Height]), ...
    "cosmic2", enc(C2.Y), "found2", enc([f2.Spectrum - 1, f2.Position, f2.Points, f2.Height]));
P1 = raman.clean.deletePoints(Sc, [495 505]);                 cl.bridge = enc(P1.Y);
P2 = raman.clean.deletePoints(Sc, [505 495], How="cut");      cl.cut = enc(P2.Y); cl.cutX = enc(P2.x);
P3 = raman.clean.deletePoints(Sc, [100 120], Spectra=2);      cl.bridge2 = enc(P3.Y);
xa = linspace(80, 800, 500)'; xb = linspace(700, 1500, 450)'; xc2 = linspace(1400, 2000, 200)';
g = @(x) 100 + lor(x, 750, 400, 10) + lor(x, 1450, 300, 12) + 0.05*x;
St = raman.SpectrumSet({raman.Spectrum(xb, 1.3*g(xb), Name="b"), raman.Spectrum(xa, g(xa), Name="a"), ...
    raman.Spectrum(xc2, 0.8*g(xc2), Name="c")});
for how = ["scale" "average" "first"]
    [J, info] = raman.clean.stitch(St, Overlap=how);
    s1 = J.get(1);
    cl.("stitch_" + how) = enc(s1.y); cl.("stitchX_" + how) = enc(s1.x);
    cl.("factor_" + how) = enc(info.Factor); cl.("overlap_" + how) = enc(info.Overlap);
end
[J, info] = raman.clean.stitch(St, Groups={[1 2]});
cl.groupN = J.nSpectra; cl.groupFactor = enc(info.Factor);
D.clean = cl;

% ---- loess directly ---------------------------------------------------------
if D.hasSmooth
    D.loess = struct("u04", enc(smooth(xw, white, 0.04, "loess")), ...
        "u15", enc(smooth(xw, white, 15, "loess")), ...
        "uneven", enc(smooth(xi, yi, 0.05, "loess")));
end

out = fullfile(fileparts(here), "tests", "data", "correct_reference.json");
fid = fopen(out, "w");
fprintf(fid, "%s", jsonencode(D));
fclose(fid);
fprintf("wrote %s (smooth available: %d)\n", out, D.hasSmooth);
end
