function make_legacy_project()
% Builds python/tests/data/legacy_project the way RamanSuite 1.3.0 saves a
% project (text sections, model.json, fits.mat, final_fits.mat,
% snapshots.mat, a fit-tree branch, a recovery backup), runs
% raman.project.exportPortable on it, and writes legacy_reference.json with
% what Python must find there.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
warning("off", "all");
enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");
dataDir = fullfile(fileparts(here), "tests", "data");
proj = fullfile(dataDir, "legacy_project");
if isfolder(proj), rmdir(proj, "s"); end

% ---- data -----------------------------------------------------------------
x = linspace(150, 450, 301)';
T = [11 80 160 300];
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
sp = cell(1, 4);
for k = 1:4
    t = T(k);
    y = lor(x, 200 - t/80, 800, 7 + t/60) + lor(x, 330 - t/100, 400, 10 + t/50) + 40 + 0.03*x ...
        + 4*sin(x*1.3 + k) .* cos(x*0.21);
    sp{k} = raman.Spectrum(x, y, Name=sprintf("TFO_%dK", t), Source="C:\data\TFO_" + t + "K.txt", ...
        Meta=struct("Temperature", t, "Laser", 633, "Polarization", "HV"));
end
S = raman.SpectrumSet(sp, Name="series");
B = raman.correct.boseCorrect(S);

P = raman.project.Project(proj, Create=true, Name="Legacy test");
P.saveSet(S, "raw.data", Settings=struct('Folder', "C:\data", 'Pattern', "*.txt"));
P.saveSet(B, "corrected.final", Settings=struct('Steps', "bose"));
P.saveConditions(table(["Laser"; "Grating"; "Filter"], ["633 nm"; "1800"; "2 (25%)"], ...
    VariableNames=["Field" "Value"]));

% ---- model ------------------------------------------------------------------
c = raman.model.fromExpression("background", "tail", "A*exp(-x/tau) + c0", ...
    Defaults=[50 200 30], Lower=[0 1 -Inf], Upper=[1e4 1e4 Inf]);
M = raman.fit.Model(Name="two modes");
M = M.add("lorentzian", Label="p1", P0=[199 800 8], Lower=[190 0 1], Upper=[210 Inf 30]);
M = M.add("voigt", Label="p2", P0=[329 4000 2 10], Fixed=[false false true false]);
M = M.add(c, Label="bg");
M = M.setParam("p2.xc", Lower=315, Upper=345);
M = M.lockBounds("p1.xc", true);
P.saveSettings("fit", modelStructCopy(M), Name="model.json");
P.saveSettings("fit", struct('Labels', {{'p1'; 'p2'}}, 'Names', {{'A1g'; 'B2g'}}), ...
    Name="peak names.json");

% ---- fits ----------------------------------------------------------------------
Mt = M.setParam("p2.wL", Tie="p1.w");
F = raman.fit.fitSet(B, Mt, Range=[160 440], Order="descending", Verbose=false);
R1 = raman.fit.fitSpectrum(B.get(2), M, Range=[170 400]);
R2 = raman.fit.fitSpectrum(B.get(3), M, Range=[170 400], Background="pos");
Batch = F; SingleNames = [string(B.get(2).name) string(B.get(3).name)]; SingleFits = {R1, R2};
save(fullfile(P.folder("fit"), "fits.mat"), "Batch", "SingleNames", "SingleFits", "-v7");
Final = F;
save(fullfile(P.folder("fit.final"), "final_fits.mat"), "Final", "-v7");
Snapshots = struct('Name', {"first", "second"}, 'When', {datetime(2026,11,20,10,0,0), datetime(2026,11,21,11,30,0)}, ...
    'Spectrum', {"TFO_80K", "TFO_160K"}, 'Model', {M, Mt}, 'PeakNames', {struct('p1', "A1g"), struct()}, ...
    'Range', {[170 400], [160 440]}, 'Bg', {"free", "pos"}, 'Weights', {"none", "poisson"}, ...
    'Result', {R1, R2});
save(fullfile(P.folder("fit"), "snapshots.mat"), "Snapshots");
bf = fullfile(P.folder("fit.final"), "branches", "narrow");
mkdir(bf);
Branch = struct('Name', "narrow", 'When', datetime(2026,11,22,9,15,0), 'Model', Mt, ...
    'Range', [160 440], 'Bg', "free", 'Weights', "none", 'Series', F, ...
    'Use', ["p1" "p2"], 'Physics', []);
save(fullfile(bf, "branch.mat"), "Branch", "-v7");
C = struct('Use', ["p1"], 'Mode', "physics"); %#ok<NASGU>
save(fullfile(P.folder("fit.final"), "tree_choice.mat"), "C");
Bose = B;
rf = fullfile(proj, "Settings", "recovery"); mkdir(rf);
Rec = struct('When', datetime(2026,11,22,12,0,0), 'Project', string(proj), 'Folder', "C:\data", ...
    'Raw', S, 'Working', Bose, 'Steps', struct('Key', {"bose"}, 'On', {true}), 'Model', M, ...
    'PeakNames', struct('p1', "A1g"), 'FitResult', R1, 'Fits', F, 'FinalFits', F, ...
    'Snapshots', Snapshots, 'Branches', Branch, 'RootChoice', struct('Use', "p1"), ...
    'Session', struct('Range', [160 440], 'Weights', "none"));
Bk = Rec; %#ok<NASGU>
save(fullfile(rf, "recovery.mat"), "Bk", "-v7");
movefile(fullfile(rf, "recovery.mat"), fullfile(rf, "tmp.mat"));
B_ = load(fullfile(rf, "tmp.mat")); delete(fullfile(rf, "tmp.mat"));
B = B_.Bk; save(fullfile(rf, "recovery.mat"), "B", "-v7");

files = raman.project.exportPortable(proj);

% ---- what Python must find ----------------------------------------------------------
K = F.peakTable();
PT = F.paramTable();
pcols = string(PT.Properties.VariableNames);
pcols = pcols(varfun(@isnumeric, PT, OutputFormat="uniform"));
ref = struct( ...
    "exported", numel(files), ...
    "rawY", enc(S.Y), "rawNames", strjoin(S.meta.Name, "|"), "rawT", enc(S.meta.Temperature), ...
    "rawPol", strjoin(S.meta.Polarization, "|"), "corrY", enc(Bose.Y), ...
    "modelNames", strjoin(M.paramNames, ","), "modelStart", enc(M.start()), ...
    "modelLower", enc(M.lower()), "modelUpper", enc(M.upper()), "modelFixed", enc(double(M.fixed())), ...
    "jsonModelStart", enc(modelFromStructCopy(M).start()), ...
    "tieNames", strjoin(Mt.ties(), ","), "locked", strjoin(Mt.LockedBounds, ","), ...
    "seriesOrder", enc(F.Order - 1), "seriesOK", enc(double(F.OK)), ...
    "peakTerm", strjoin(K.Term, ","), "peakCentre", enc(K.Centre), "peakFWHM", enc(K.FWHM), ...
    "peakArea", enc(K.Area), "peakCentreErr", enc(K.Centre_err), ...
    "paramCols", strjoin(pcols, ","), "params", enc(table2array(PT(:, pcols))), ...
    "r1P", enc(R1.P), "r1SE", enc(R1.SE), "r1yFit", enc(R1.yFit), "r1x", enc(R1.x), ...
    "r1Cov", enc(R1.Cov), "r1R2", R1.GOF.R2, "r2P", enc(R2.P), "r2Msg", R2.Message, ...
    "r1EvalAt", enc(R1.eval([180; 250.5; 333])), ...
    "singleNames", strjoin(SingleNames, ","));
fid = fopen(fullfile(dataDir, "legacy_reference.json"), "w");
fprintf(fid, "%s", jsonencode(ref));
fclose(fid);
fprintf("legacy project written, %d portable file(s)\n", numel(files));
end

function s = modelStructCopy(M)
% +raman/+app/private/modelStruct.m, which a script outside the app cannot call.
s = struct();
s.Name = M.Name;
s.nTerms = M.nTerms;
T = M.paramTable();
s.Terms = struct('Label', {}, 'Component', {});
for k = 1:M.nTerms
    s.Terms(k).Label = M.Terms(k).Label;
    s.Terms(k).Component = M.Terms(k).Comp.Name;
end
s.Parameters = struct('Name', {}, 'Value', {}, 'Lower', {}, 'Upper', {}, 'Fixed', {}, 'Tie', {});
for k = 1:height(T)
    s.Parameters(k).Name  = T.Term(k) + "." + T.Parameter(k);
    s.Parameters(k).Value = T.Value(k);
    s.Parameters(k).Lower = T.Lower(k);
    s.Parameters(k).Upper = T.Upper(k);
    s.Parameters(k).Fixed = T.Fixed(k);
    s.Parameters(k).Tie   = T.Tie(k);
end
end

function M = modelFromStructCopy(M0)
% What 1.3.0 restores from model.json: it goes through the text file.
f = string(tempname) + ".json";
fid = fopen(f, "w"); fprintf(fid, "%s", jsonencode(modelStructCopy(M0))); fclose(fid);
s = jsondecode(fileread(f)); delete(f);
M = raman.fit.Model();
for k = 1:numel(s.Terms)
    try, M = M.add(raman.model.get(string(s.Terms(k).Component)), Label=string(s.Terms(k).Label)); catch, end
end
known = M.paramNames;
for k = 1:numel(s.Parameters)
    p = s.Parameters(k);
    if ~any(known == string(p.Name)), continue, end
    args = {};
    if isscalar(p.Value) && isfinite(p.Value), args = [args, {"Value", double(p.Value)}]; end %#ok<AGROW>
    if isscalar(p.Lower), args = [args, {"Lower", double(p.Lower)}]; end %#ok<AGROW>
    if isscalar(p.Upper), args = [args, {"Upper", double(p.Upper)}]; end %#ok<AGROW>
    if isscalar(p.Fixed), args = [args, {"Fixed", logical(p.Fixed)}]; end %#ok<AGROW>
    if strlength(string(p.Tie)) > 0, args = [args, {"Tie", string(p.Tie)}]; end %#ok<AGROW>
    if isempty(args), continue, end
    try, M = M.setParam(string(p.Name), args{:}); catch, end
end
end
