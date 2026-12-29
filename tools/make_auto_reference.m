function make_auto_reference()
% Writes python/tests/data/auto_reference.json: what detectPeaks, autoModel,
% seedPeak, seedPeaks, autoBounds, seedShape, setResolution, keepHeight and
% termShape give on fixed synthetic spectra.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");

x = linspace(100, 800, 1401)';
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
noise = 3*sin(x*2.3) .* cos(x*0.7) + 2*sin(x*7.1);
y1 = lor(x, 220, 900, 8) + lor(x, 236, 350, 10) + lor(x, 410, 600, 25) + ...
     lor(x, 520, 1200, 6) + lor(x, 650, 150, 40) + 80 + 0.04*x + noise;   % 236: a shoulder
y2 = 200*exp(-x/150) + lor(x, 300, 400, 12) + lor(x, 600, 250, 20) + 20 + noise/2;

D = struct();
% ---- detectPeaks -------------------------------------------------------------
cfg = {{}, {"Sigma", 5}, {"Shoulders", false}, {"MaxPeaks", 3}, {"Range", [150 480]}, ...
       {"Smooth", 9, "Scales", 2}};
D.detect = {};
for i = 1:numel(cfg)
    T = raman.fit.detectPeaks(x, y1, cfg{i}{:});
    D.detect{end+1} = struct("args", jsonencode(struct(cfg{i}{:})), ...
        "Position", enc(T.Position), "Height", enc(T.Height), "Width", enc(T.Width), ...
        "Prominence", enc(T.Prominence), "SNR", enc(T.SNR), "Kind", strjoin(T.Kind, ","), ...
        "sigma", T.Properties.UserData.Sigma, "windows", enc(T.Properties.UserData.Windows));
end

% ---- autoModel ---------------------------------------------------------------
s1 = raman.Spectrum(x, y1);
am = {{}, {"Shape", "voigt", "Background", "quadratic", "Peaks", 3}, ...
      {"Peaks", [220 410 520]}, {"Range", [150 480], "Shape", "gaussian"}};
D.automodel = {};
for i = 1:numel(am)
    M = raman.fit.autoModel(s1, am{i}{:});
    D.automodel{end+1} = struct("args", jsonencode(struct(am{i}{:})), ...
        "names", strjoin(M.paramNames, ","), "start", enc(M.start()), ...
        "lower", enc(M.lower()), "upper", enc(M.upper()));
end

% ---- seedPeak ----------------------------------------------------------------
D.seedpeak = {};
for comp = ["lorentzian" "gaussian" "voigt" "pseudoVoigt" "fano" "dho" "breitWigner"]
    [p0, lb, ub] = raman.fit.seedPeak(comp, 310, 450, 14);
    [p1, lb1, ub1] = raman.fit.seedPeak(comp, 310, -200, 3, CentreWindow=5, WidthFactor=2);
    D.seedpeak{end+1} = struct("comp", comp, "p0", enc(p0), "lb", enc(lb), "ub", enc(ub), ...
        "p1", enc(p1), "lb1", enc(lb1), "ub1", enc(ub1));
end

% ---- seedPeaks (findpeaks) ---------------------------------------------------
sp = {{}, {"N", 3}, {"MinProminence", 0.1}, {"Baseline", "none", "Smooth", 1}, ...
      {"MinSeparation", 40}, {"Range", [150 480], "Smooth", 4}};
D.seedpeaks = {};
for i = 1:numel(sp)
    T = raman.fit.seedPeaks(x, y1, sp{i}{:});
    D.seedpeaks{end+1} = struct("args", jsonencode(struct(sp{i}{:})), ...
        "Position", enc(T.Position), "Height", enc(T.Height), "Width", enc(T.Width), ...
        "Prominence", enc(T.Prominence));
end

% ---- autoBounds --------------------------------------------------------------
M = raman.fit.Model();
M = M.add("lorentzian", Label="p1", P0=[221 850 9]);
M = M.add("voigt", Label="v", P0=[519 6000 3 4]);
M = M.add("gaussian", Label="w", P0=[700 20 10]);        % too weak to measure
M = M.add("quadratic", Label="bg", P0=[80 0.04 0]);
M = M.add("expTail", Label="tail");
M = M.add("logisticPlateau", Label="plat");
Mf = M.setParam("p1.xc", Lower=215, Upper=228);
Mf = Mf.lockBounds("p1.xc", true);
Mf = Mf.setParam("bg.a2", Fixed=true);
[B1, n1] = raman.fit.autoBounds(M, x, y1);
[B2, n2] = raman.fit.autoBounds(Mf, x, y1, Mode="fill");
[B3, ~] = raman.fit.autoBounds(M, x, y1, Only=["v" "bg"]);
D.autobounds = struct("names", strjoin(M.paramNames, ","), ...
    "lo1", enc(B1.lower()), "hi1", enc(B1.upper()), "notes1", strjoin(n1, "|"), ...
    "lo2", enc(B2.lower()), "hi2", enc(B2.upper()), "notes2", strjoin(n2, "|"), ...
    "lo3", enc(B3.lower()), "hi3", enc(B3.upper()), "start1", enc(B1.start()));

% ---- seedShape ---------------------------------------------------------------
Ms = raman.fit.Model();
Ms = Ms.add("expTail", Label="tail", P0=[10 1000 0]);
Ms = Ms.add("lorentzian", Label="p1", P0=[300 380 12]);
Ms = Ms.add("lorentzian", Label="p2", P0=[600 240 20]);
Ms = raman.fit.autoBounds(Ms, x, y2);
S1 = raman.fit.seedShape(Ms, "tail", x, y2);
Mp = raman.fit.Model();
Mp = Mp.add("logisticPlateau", Label="plat");
Mp = Mp.add("linear", Label="bg");
yp = 300 ./ (1 + exp(-(x - 250)/8)) - 300 ./ (1 + exp(-(x - 520)/15)) + 30 + noise;
Mp = raman.fit.autoBounds(Mp, x, yp);
S2 = raman.fit.seedShape(Mp, "plat", x, yp);
D.seedshape = struct("start1", enc(S1.start()), "start2", enc(S2.start()), ...
    "names2", strjoin(Mp.paramNames, ","), "lo2", enc(Mp.lower()), "hi2", enc(Mp.upper()), ...
    "y2", enc(y2), "yp", enc(yp));

% ---- setResolution / keepHeight / termShape ---------------------------------
Mv = raman.fit.Model();
Mv = Mv.add("voigt", Label="v1", P0=[300 2000 4 6]);
Mv = Mv.add("voigt", Label="v2", P0=[500 900 1 1]);
Mv = Mv.add("lorentzian", Label="l", P0=[600 100 10]);
R1 = raman.fit.setResolution(Mv, 3);
R2 = raman.fit.setResolution(Mv, 8, Fix=false, Labels="v2");
K1 = raman.fit.keepHeight(Mv.setParam("v1.wG", Value=1), "v1", 150);
ts = zeros(0, 3);
for c = {{"voigt", [300 2000 4 6]}, {"lorentzian", [200 50 7]}, {"fano", [250 100 10 5]}, ...
        {"dho", [200 1e4 10]}, {"gaussian", [0 -5 3]}}
    [a, b, h] = raman.fit.termShape(c{1}{1}, c{1}{2});
    ts(end+1, :) = [a b h]; %#ok<AGROW>
end
rs = RandStream("mt19937ar", Seed=1);
D.misc = struct("names", strjoin(Mv.paramNames, ","), ...
    "res1", enc(R1.start()), "fixed1", enc(double(R1.fixed())), "lo1", enc(R1.lower()), "hi1", enc(R1.upper()), ...
    "res2", enc(R2.start()), "fixed2", enc(double(R2.fixed())), ...
    "keep", enc(K1.start()), "keepHi", enc(K1.upper()), "termshape", enc(ts), ...
    "randi", enc(randi(rs, 4096, 20, 1)));

D.x = enc(x); D.y1 = enc(y1);
out = fullfile(fileparts(here), "tests", "data", "auto_reference.json");
fid = fopen(out, "w");
fprintf(fid, "%s", jsonencode(D));
fclose(fid);
fprintf("wrote %s\n", out);
end
