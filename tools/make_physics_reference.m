function make_physics_reference()
% Reference values for raman.peaks and raman.physics, written for
% python/tests/test_physics.py.
%
% The fitted Series goes out through raman.project.toPortable, so Python
% runs track / flag / the physics fits on exactly MATLAB's numbers and the
% comparison is of the logic, not of two solvers.

here = fileparts(mfilename("fullpath"));
addpath(fileparts(fileparts(here)));
warning("off", "all");
dataDir = fullfile(fileparts(here), "tests", "data");
outDir = fullfile(dataDir, "physics_out");
if isfolder(outDir), rmdir(outDir, "s"); end

% ---- a series: two modes, a weak third, one jump, one forced failure -------
x = linspace(150, 450, 301)';
T = [10 40 80 120 160 200 240 280 300];
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
sp = cell(1, numel(T));
for k = 1:numel(T)
    t = T(k);
    u = 1.4387768775039337*200/(2*t);
    xc1 = 201 - 1.2*(1 + 2/(exp(u) - 1));
    if t == 200, xc1 = xc1 - 6; end                 % a jump in p1
    y = lor(x, xc1, 800, 6 + 0.01*t) + lor(x, 330 - t/100, 400 - t/2, 10 + t/50) ...
        + lor(x, 400, 3, 6) + 40 + 3*sin(x*1.3 + k).*cos(x*0.21);
    sp{k} = raman.Spectrum(x, y, Name=sprintf("S_%dK", t), ...
        Meta=struct("Temperature", t, "Polarization", "HV"));
end
S = raman.SpectrumSet(sp, Name="series");
M = raman.fit.Model(Name="three");
M = M.add("lorentzian", Label="p1", P0=[200 800 7]);
M = M.add("voigt", Label="p2", P0=[329 4000 2 10], Fixed=[false false true false]);
M = M.add("lorentzian", Label="p3", P0=[400 3 6], Lower=[395 0 1], Upper=[405 Inf 20]);
M = M.add("constant", Label="bg");
F = raman.fit.fitSet(S, M, Range=[160 440], Verbose=false);
F.Results{4} = []; F.OK(4) = false; F.Errors(4) = "forced for the test";

% ---- peaks ------------------------------------------------------------------
K = raman.peaks.track(F);
K2 = K.reflag(JumpFactor=2, R2Min=0.9999);
[fl3, why3] = raman.peaks.flag(K.Data, K.Var, JumpFactor=3, ErrFactor=2, NarrowFactor=0.9);
[rv, re] = raman.peaks.relativeTo(K.Data, "Area", "p2");
[cx, cy, ce, crows] = K.exclude([2 5]).curve("p1", "FWHM", DropFlagged=true);
K.Names = struct('p1', "A1g");
files = K.write(outDir); %#ok<NASGU>

% ---- physics ------------------------------------------------------------------
[~, pS] = raman.physics.anharmonic(K, "p1", "Centre", Range=[10 300]);
[~, pW] = raman.physics.anharmonic(K, "p1", "FWHM");
[~, pB] = raman.physics.anharmonic(K, "p2", "Centre", Model="balkanski", Weights="none");
Tl = (20:20:300)';
Il = 5*max(180 - Tl, 0).^(2*0.18) + 2 + 0.05*sin(Tl);
[~, pL] = raman.physics.orderParameter(Tl, Il, "Area", Weights="none");
[~, pP] = raman.physics.orderParameter(Tl, Il, "Area", Model="powerLaw", Tc=185, FixTc=true, ...
    Weights="none");
c = raman.model.fromExpression("trend", "arrh", "w0 - A*exp(-Ea/(8.617e-5*x))", ...
    Defaults=[500 20 0.02], Lower=[0 0 0], Upper=[Inf Inf 5]);
yA = 500 - 30*exp(-0.03./(8.617e-5*Tl)) + 0.02*cos(Tl);
[~, pT] = raman.physics.trendFit(Tl, yA, "Centre", Component=c, Weights="none");
W = raman.physics.spectralWeight(S, Region=[180 232], Reference=300, Baseline="endpoints");
W2 = raman.physics.spectralWeight(S, Region=[300 360], Baseline="linear", Normalize="max");
E = raman.physics.external([300 1; 100 2; 200 1.5; 50 3; 250 1.2], Onto=[60 120 280 320], ...
    Reference=200);
wts = raman.physics.weightsFrom("errors", [1; 2; NaN; 4; 0.5], 5);

ref = struct();
ref.Series = raman.project.toPortable(F);
ref.Tracks = raman.project.toPortable(K.Data);
ref.TracksVar = K.Var;
ref.Flag2 = raman.project.toPortable(K2.Data.Flag);
ref.Reason2 = raman.project.toPortable(K2.Data.Reason);
ref.Flag3 = raman.project.toPortable(fl3);
ref.Reason3 = raman.project.toPortable(why3);
ref.RelV = raman.project.toPortable(rv);
ref.RelE = raman.project.toPortable(re);
ref.CurveX = raman.project.toPortable(cx); ref.CurveY = raman.project.toPortable(cy);
ref.CurveE = raman.project.toPortable(ce); ref.CurveRows = raman.project.toPortable(crows - 1);
ref.QC = raman.project.toPortable(K.qc());
ref.pS = raman.project.toPortable(pS);
ref.pW = raman.project.toPortable(pW);
ref.pB = raman.project.toPortable(pB);
ref.pL = raman.project.toPortable(pL);
ref.pP = raman.project.toPortable(pP);
ref.pT = raman.project.toPortable(pT);
ref.W = raman.project.toPortable(W);
ref.W2 = raman.project.toPortable(W2);
ref.E = raman.project.toPortable(E);
ref.wts = raman.project.toPortable(wts);
ref.Tl = raman.project.toPortable(Tl); ref.Il = raman.project.toPortable(Il);
ref.yA = raman.project.toPortable(yA);
fid = fopen(fullfile(dataDir, "physics_reference.json"), "w");
fprintf(fid, "%s", jsonencode(ref));
fclose(fid);
fprintf("physics reference written\n");
end
