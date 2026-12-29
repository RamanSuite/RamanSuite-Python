function make_model_reference()
% Writes python/tests/data/model_reference.json: what the MATLAB model layer
% computes, for the Python port to reproduce.
%   - every built-in and trend component: Fcn values (real and imaginary
%     parts), eval errors, Jacobians and Guess, at fixed parameter sets
%   - formula components: symbolsIn, parameter defaults, values
%   - raman.fit.Model: labels, reduce/expand with ties and fixed, evalTerms,
%     displayTerms

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);

enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");
rng(7, "twister");

xs = [-50 -1 0 1e-3 linspace(5, 1200, 240)]';
xt = [0 1 5 linspace(10, 600, 60)]';

% data for the guesses
ys = 400 ./ (1 + 4*((xs - 520)/9).^2) + 0.05*xs + 30 + 3*sin(xs/7);
yt = 300 - 4 * (1 + 2 ./ (exp(1.4387768775039337*300 ./ (2*max(xt, eps))) - 1)) + 0.2*sin(xt/9);

L = raman.model.library();
names = sort(string(keys(L)));
comps = {};
for name = names
    c = L(char(name));
    if c.Kind == "trend", x = xt; y = yt; else, x = xs; y = ys; end
    d = reshape(c.Params.Default, 1, []);
    lb = reshape(c.Params.Lower, 1, []); ub = reshape(c.Params.Upper, 1, []);
    sets = d;
    for k = 1:3
        q = d .* (1 + 0.3*randn(size(d)));
        z = q == 0; q(z) = 10*randn(1, nnz(z));
        q = min(max(q, lb), ub);
        sets(end+1, :) = q; %#ok<AGROW>
    end
    S = struct("name", c.Name, "kind", c.Kind, "nparams", c.nParams, ...
        "params", strjoin(c.paramNames, ","), ...
        "default", enc(d), "lower", enc(lb), "upper", enc(ub), ...
        "fixed", enc(double(c.Params.Fixed)), "x", enc(x), "y", enc(y));
    S.sets = {};
    for r = 1:size(sets, 1)
        p = sets(r, :);
        v = c.Fcn(p, x);
        e = struct("p", enc(p), "re", enc(real(v)), "im", enc(imag(v)), "evalError", "");
        try, c.eval(p, x); catch ME, e.evalError = string(ME.identifier); end
        if ~isempty(c.Jac)
            e.jac = enc(c.Jac(p, x));   % column-major
        else
            e.jac = "";
        end
        S.sets{end+1} = e;
    end
    if ~isempty(c.Guess)
        S.guess = enc(c.initial(x, y));
    else
        S.guess = "";
    end
    comps{end+1} = S; %#ok<AGROW>
end

% ---- formula components ------------------------------------------------------
formulas = ["A*exp(-x/tau) + c0", "a*x^2 + b*x + c", "A/(1+((x-xc)/w)^2)", ...
    "2^-2^2*A + 0*x", "A*x^b^2", "A*sqrt(x - x0)", "A*max(x - b, 0)", ...
    "A*(x > b) + c*x", "-A*x^2", "A*1e3*x", "A*mod(x, b)", "A*round(x/b)", ...
    "A*log(x)", "A*tanh(x./w).*x", "A.*x.\b", "A*exp(-(x/x0)^beta)", ...
    "A*erf((x - c)/w)", "a*gamma(x/w)", "A*atan2(x, b)", "A*abs(x - b)^0.5", ...
    "A*exp(-x/tau)*cos(2*pi*x/T)", "(A - x)/(B + x) * x", "A*x^(-n)", ...
    "A*min(x, b) - 2.5e-1*x", "A*x/(1 - exp(-x/xT))", "A * x .^ 2 ./ 3", ...
    "gamma*x + A", "A*hypot(x, b)", "A*(x < b | x > c)", "A*~(x > b)"];
xf = [-20 -3 0 0.5 1 2 linspace(3, 400, 40)]';
F = {};
for f = formulas
    s = struct("expr", f, "symbols", strjoin(raman.model.symbolsIn(f), ","), ...
        "error", "", "default", "", "values", "", "im", "");
    try
        c = raman.model.fromExpression("background", "f", f);
        n = c.nParams;
        p = 1 + 0.5*(1:n);                 % fixed, simple values
        v = c.Fcn(p, xf);
        s.params = strjoin(c.paramNames, ",");
        s.default = enc(c.Params.Default);
        s.p = enc(p);
        s.values = enc(real(v));
        s.im = enc(imag(v));
        s.numel = numel(v);
    catch ME
        s.error = string(ME.identifier);
    end
    F{end+1} = s; %#ok<AGROW>
end
% defaults nudged into user bounds
c = raman.model.fromExpression("background", "g", "A*x + B + C", Lower=[2 -Inf -5], Upper=[Inf -3 -4]);
nudged = enc(c.Params.Default);

% ---- Model -------------------------------------------------------------------
M = raman.fit.Model();
M = M.add("lorentzian", Label="ph1", P0=[195 500 8]);
M = M.add("lorentzian", Label="ph2", P0=[233 300 12]);
M = M.add("voigt", Label="v1", P0=[300 2000 4 3]);
M = M.add("quadratic");
M = M.add("logisticPlateau");
M = M.setParam("ph2.w", Tie="ph1.w");
M = M.setParam("v1.wG", Fixed=true);
M = M.setParam("ph1.xc", Lower=190, Upper=200, Value=250);
M = M.setParam("quadratic1.a2", Value=1e-4);
M = M.setParam("quadratic1.a0", Value=20);
[q0, ql, qu, expand, rootIdx] = M.reduce();
xm = linspace(100, 450, 351)';
Yt = M.evalTerms(M.start(), xm);
[Yd, base, floors] = M.displayTerms(Yt, xm);
[Ys, ~, floorsS] = M.displayTerms(Yt, xm, Mode="stacked");
auto = raman.fit.Model(["lorentzian" "lorentzian" "linear"]);
Mr = M.remove("ph1");
Mod = struct("names", strjoin(M.paramNames, ","), "start", enc(M.start()), ...
    "lower", enc(M.lower()), "upper", enc(M.upper()), "fixed", enc(double(M.fixed())), ...
    "q0", enc(q0), "ql", enc(ql), "qu", enc(qu), "root", enc(rootIdx - 1), ...
    "expanded", enc(expand(q0 * 1.1)), "x", enc(xm), "Yt", enc(Yt), ...
    "Yd", enc(Yd), "base", enc(base), "floors", enc(floors), ...
    "Ys", enc(Ys), "floorsS", enc(floorsS), ...
    "autoLabels", strjoin(auto.labels, ","), ...
    "removedTies", strjoin(Mr.ties(), ","), "removedLabels", strjoin(Mr.labels, ","));

out = fullfile(fileparts(here), "tests", "data", "model_reference.json");
fid = fopen(out, "w");
fprintf(fid, "%s", jsonencode(struct("components", {comps}, "formulas", {F}, ...
    "nudged", nudged, "model", Mod, "matlab", version)));
fclose(fid);
fprintf("wrote %d components, %d formulas to %s\n", numel(comps), numel(F), out);
end
