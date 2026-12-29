function make_fitset_reference()
% Writes python/tests/data/fitset_reference.json: raman.fit.fitSet on a fixed
% synthetic temperature series, order, seeding, bounds that follow, the
% Series tables, for the Python port to reproduce.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");

x = linspace(150, 450, 301)';
T = [300 11 80 160 240 40];                     % deliberately out of order
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
sp = cell(1, numel(T));
Y = zeros(numel(T), numel(x));
for k = 1:numel(T)
    t = T(k);
    xc1 = 200 - 4 * (1 + 2 ./ (exp(1.4387768775*200/(2*t)) - 1));
    w1 = 6 + 3 * (1 + 2 ./ (exp(1.4387768775*200/(2*t)) - 1));
    y = lor(x, xc1, 800, w1) + lor(x, 330 - t/100, 400, 10 + t/60) + 40 + 0.03*x ...
        + 5*sin(x*1.3 + k) .* cos(x*0.21);
    Y(k, :) = y';
    sp{k} = raman.Spectrum(x, y, Name=sprintf("S_%dK", t), Meta=struct("Temperature", t));
end
S = raman.SpectrumSet(sp, Name="series");

M = raman.fit.Model();
M = M.add("lorentzian", Label="p1", P0=[196 700 9], Lower=[185 0 1], Upper=[205 Inf 40]);
M = M.add("lorentzian", Label="p2", P0=[328 350 12], Lower=[315 0 1], Upper=[340 Inf 40]);
M = M.add("linear", Label="bg");

runs = {};
runs{end+1} = one("descending_previous", {"Order", "descending"});
runs{end+1} = one("asis_model", {"Seed", "model"});
runs{end+1} = one("follow_outward", {"Order", "outward", "Bounds", "follow"});
runs{end+1} = one("custom_order", {"Order", [5 2 4]});

out = fullfile(fileparts(here), "tests", "data", "fitset_reference.json");
fid = fopen(out, "w");
fprintf(fid, "%s", jsonencode(struct("x", enc(x), "Y", enc(Y), "T", enc(T), ...
    "runs", {runs}, "matlab", version)));
fclose(fid);
fprintf("wrote %d series fits to %s\n", numel(runs), out);

    function R = one(name, args)
        F = raman.fit.fitSet(S, M, args{:}, Range=[160 440], Verbose=false);
        P = F.paramTable();
        G = F.gofTable();
        K = F.peakTable();
        cols = string(P.Properties.VariableNames);
        R = struct("name", name, "args", jsonencode(struct(args{:})), ...
            "order", enc(F.Order - 1), "ok", enc(double(F.OK)), ...
            "errors", strjoin(F.Errors, "|"), ...
            "paramCols", strjoin(cols, ","), ...
            "params", enc(table2array(P(:, ~ismember(cols, ["Name"])))), ...
            "R2", enc(G.R2), "peakTerm", strjoin(K.Term, ","), ...
            "peakT", enc(K.Temperature), "Centre", enc(K.Centre), "FWHM", enc(K.FWHM));
    end
end
