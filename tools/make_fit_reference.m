function make_fit_reference()
% Writes python/tests/data/fit_reference.json: fits done by MATLAB's
% raman.fit.fitSpectrum on fixed synthetic spectra, for the Python port to
% reproduce, parameters, errors, bound flags, goodness of fit, peak table.
% The data are written too, so both sides fit exactly the same points.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");

x = linspace(100, 700, 601)';
noise = 6*sin(x*1.7) .* cos(x*0.31) + 4*sin(x*5.3);   % fixed "noise"
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);

cases = {};

% 1. two Lorentzians on a quadratic, no weights
y = lor(x, 300, 900, 9) + lor(x, 335, 500, 14) + 60 + 0.05*x + 2e-5*x.^2 + noise;
M = raman.fit.Model();
M = M.add("lorentzian", Label="ph1", P0=[298 800 10]);
M = M.add("lorentzian", Label="ph2", P0=[338 400 12]);
M = M.add("quadratic", Label="bg");
cases{end+1} = run("two_lorentz", x, y, M, {});

% 2. the same, Poisson weights and a range
cases{end+1} = run("two_lorentz_poisson_range", x, y, M, {"Weights", "poisson", "Range", [200 450]});

% 3. tied widths and a fixed parameter
Mt = M.setParam("ph2.w", Tie="ph1.w");
Mt = Mt.setParam("bg.a2", Value=2e-5, Fixed=true);
cases{end+1} = run("tied_fixed", x, y, Mt, {});

% 4. Voigt with fixed Gaussian width, on a linear background
sig = 4/(2*sqrt(2*log(2)));
yv = 3000/(sig*sqrt(2*pi)) * real(raman.util.fadf(((x - 420) + 1i*3)/(sig*sqrt(2)))) + 30 + 0.02*x + noise/2;
Mv = raman.fit.Model();
Mv = Mv.add("voigt", Label="v", P0=[418 2500 4 5], Fixed=[false false true false]);
Mv = Mv.add("linear", Label="bg");
cases{end+1} = run("voigt_fixed_wG", x, yv, Mv, {"Range", [330 520]});

% 5. a peak at a bound
Mb = M.setParam("ph1.w", Upper=8);
cases{end+1} = run("at_bound", x, y, Mb, {});

% 6. background held under the data
cases{end+1} = run("background_le", x, y, M, {"Background", "le"});

% 7. fminsearch on a small problem
yg = 700*exp(-4*log(2)*((x - 500)/20).^2) + 40 + noise/3;
Mg = raman.fit.Model();
Mg = Mg.add("gaussian", Label="g", P0=[495 600 25]);
Mg = Mg.add("constant", Label="c");
cases{end+1} = run("fminsearch", x, yg, Mg, {"Solver", "fminsearch", "Range", [400 600]});
cases{end+1} = run("lsq_same_problem", x, yg, Mg, {"Range", [400 600]});

% 8. multi-start
cases{end+1} = run("multistart", x, y, M, {"MultiStart", 5});

% 9. a formula component and a pseudo-Voigt
c = raman.model.fromExpression("background", "expTail", "A*exp(-x/tau) + c0", ...
    Defaults=[200 150 20], Lower=[0 1 -Inf], Upper=[1e5 1e4 Inf]);
ye = 400*exp(-x/120) + 25 + lor(x, 450, 300, 11) + noise/2;
Me = raman.fit.Model();
Me = Me.add(c, Label="tail");
Me = Me.add("pseudoVoigt", Label="pv", P0=[452 250 12 0.5]);
cases{end+1} = run("formula_pseudovoigt", x, ye, Me, {});

out = fullfile(fileparts(here), "tests", "data", "fit_reference.json");
fid = fopen(out, "w");
fprintf(fid, "%s", jsonencode(struct("cases", {cases}, "matlab", version)));
fclose(fid);
fprintf("wrote %d fits to %s\n", numel(cases), out);

    function S = run(name, x, y, M, args)
        s = raman.Spectrum(x, y, Name=name);
        R = raman.fit.fitSpectrum(s, M, args{:});
        T = R.peakTable();
        S = struct("name", name, "x", enc(x), "y", enc(y), ...
            "args", jsonencode(struct(args{:})), ...
            "start", enc(M.start()), "names", strjoin(M.paramNames, ","), ...
            "P", enc(R.P), "SE", enc(R.SE), "CIlo", enc(R.CI(:,1)), "CIhi", enc(R.CI(:,2)), ...
            "AtBound", enc(double(R.AtBound)), "Free", enc(double(R.Free)), ...
            "Cov", enc(R.Cov), "yFit", enc(R.yFit), ...
            "R2", R.GOF.R2, "adjR2", R.GOF.adjR2, "RMSE", R.GOF.RMSE, ...
            "chi2red", R.GOF.chi2red, "AIC", R.GOF.AIC, "BIC", R.GOF.BIC, ...
            "SSE", R.GOF.SSE, "nFree", R.GOF.nFree, "dof", R.GOF.dof, ...
            "BgAbove", R.GOF.BgAbove, "exitflag", R.ExitFlag, "solver", R.Solver, ...
            "peakTerm", strjoin(T.Term, ","), "Centre", enc(T.Centre), ...
            "Centre_err", enc(T.Centre_err), "Height", enc(T.Height), ...
            "Height_err", enc(T.Height_err), "FWHM", enc(T.FWHM), ...
            "FWHM_err", enc(T.FWHM_err), "Area", enc(T.Area), ...
            "Area_err", enc(T.Area_err), "Fraction", enc(T.Fraction));
    end
end
