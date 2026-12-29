function make_report_reference()
% Reference output of raman.report for python/tests/test_report.py:
%  - a document with every block type and the awkward markup, as HTML,
%    LaTeX, outline and saved JSON;
%  - raman.report.draft of a session (fits, tracks, physics) whose objects
%    go out through toPortable, so Python drafts from the same numbers.

here = fileparts(mfilename("fullpath"));
addpath(fileparts(fileparts(here)));
warning("off", "all");
set(groot, "DefaultFigureVisible", "off");
dataDir = fullfile(fileparts(here), "tests", "data");

% ---- a hand-made document --------------------------------------------------------
d = raman.report.Document(Title="Phonons in TbFeO$_3$ & **friends**");
d.Authors = "A. Author, B. Author"; d.Affiliation = "Lab <1>"; d.Date = "1 January 2026";
d.Abstract = "First para with $x_1^2$ and \cite{k1}." + newline + newline + ...
    "Second *para* -- with ``quotes'' and 50\% ~ok.";
d.Keywords = "Raman; χ″; 2 cm⁻¹";
txt = "Text with **bold**, *italic*, \textbf{tb}, \emph{em}, \textsc{sc}, \texttt{tt}, " + ...
    "\ref{fig1}, x\textsuperscript{2}, [[TODO: fill this]] and [[gap]]." + newline + ...
    "Same para line two --- dash, a_b, 5 % & # ^ and $$E = mc^2$$ and \(a<b\) and \[c\]." + ...
    newline + newline + "Para 2: ω = 300 cm⁻¹ ± 2, T ≤ 10 K, 5×10³, Δ, Å, “q” – ok.\\ new";
d = d.add("heading", Text="Intro & scope");
d = d.add("text", Text=txt);
d = d.add("heading", Text="Sub one", Level=2);
d = d.add("equation", Text="$$\omega(T) = \omega_0 - A < B$$");
d = d.add("figure", File="figures\a b.png", Caption="A *figure* with $\chi''$", Width=0.55);
d = d.add("figure", Caption="No file yet", Span=true, Width=0.1);
d = d.add("table", Table={'Mode', '$\omega_0$'; 'A_{1g}', '350.1(2)'; 'B & 2', '−'}, ...
    Caption="A table", Span=true);
d = d.add("table");
d = d.add("heading", Text="Two");
d = d.add("heading", Text="Two a", Level=2);
d = d.add("pagebreak");
d = d.add("references", Text="[1] Ref one, Phys. Rev. 1 (2000)." + newline + ...
    "2. Ref two_x" + newline + newline + "Ref three");
d = d.add("text", Text="inserted first", At=0);
for k = 1:numel(d.Blocks), d.Blocks(k).Id = "id" + k; end
ref = struct();
ref.html = d.toHTML(Selected="id3");
ref.body = d.toHTML(Page=false);
ref.tex = d.toLaTeX();
ref.outline = strjoin(d.outline(), newline);
d.Style = "magazine"; d.Paper = "Letter";
ref.texMag = d.toLaTeX();
d.Style = "thesis"; d.Columns = 1;
ref.texThesis = d.toLaTeX();
ref.htmlThesis = d.toHTML(Page=false);
d.save(fullfile(dataDir, "report_doc.json"));

% ---- a session to draft from ------------------------------------------------------
x = linspace(150, 450, 301)';
T = [10 80 160 240 300];
lor = @(x, xc, A, w) A ./ (1 + 4*((x - xc)/w).^2);
sp = cell(1, numel(T));
for k = 1:numel(T)
    t = T(k);
    u = 1.4387768775039337*200/(2*t);
    y = lor(x, 201 - 1.2*(1 + 2/(exp(u) - 1)), 800, 6 + 0.01*t) + ...
        lor(x, 330 - t/100, 400, 10 + t/50) + 40 + 3*sin(x*1.3 + k).*cos(x*0.21);
    sp{k} = raman.Spectrum(x, y, Name=sprintf("S_%dK", t), Meta=struct("Temperature", t));
end
S = raman.SpectrumSet(sp, Name="series");
B = raman.correct.boseCorrect(S);
M = raman.fit.Model();
M = M.add("lorentzian", Label="p1", P0=[200 800 7]);
M = M.add("voigt", Label="p2", P0=[329 4000 2 10], Fixed=[false false true false]);
M = M.add("constant", Label="bg");
F = raman.fit.fitSet(B, M, Range=[160 440], Verbose=false);
K = raman.peaks.track(F);
P = raman.physics.anharmonic(K, "p1", "Centre");
cond = table(["Sample"; "Instrument"; "Laser wavelength (nm)"; "Laser power (mW)"; ...
    "Accumulations"; "Polarization"; "Filter"; "Slit / pinhole (um)"], ...
    ["TbFeO_3"; "a LabRAM HR"; "633"; "none"; "1"; "HV"; "n/a"; "100"], ...
    VariableNames=["Field" "Value"]);
app = struct('Working', B, 'Raw', S, 'FinalFits', F, 'Fits', [], 'FitResult', [], ...
    'Tracks', K, 'Physics', P, ...
    'PhysicsSource', struct('term', "p1", 'model', "klemens", 'quantity', "Centre"), ...
    'Project', [], 'CustomVars', struct('Var', {}, 'Label', {}, 'Unit', {}), ...
    'Version', "1.3.0", 'Ax', struct('physics', []));
app.peakName = @(t) replace(replace(string(t), "p1", "A_{1g}"), "p2", "B2g");
app.IO = struct('conditionsTable', @() cond);
tmp = tempname; mkdir(tmp);
dr = raman.report.draft(app, tmp);
dr.Date = "1 January 2026";
for k = 1:numel(dr.Blocks), dr.Blocks(k).Id = "id" + k; end
ref.draftHtml = dr.toHTML(Page=false);
ref.draftTex = dr.toLaTeX();
ref.draftFigs = strjoin(string({dir(fullfile(tmp, "figures", "*.png")).name}), ",");
rmdir(tmp, "s");
ref.cond = raman.project.toPortable(cond);
ref.S = raman.project.toPortable(S);
ref.B = raman.project.toPortable(B);
ref.F = raman.project.toPortable(F);
ref.P = raman.project.toPortable(P);

fid = fopen(fullfile(dataDir, "report_reference.json"), "w", "n", "UTF-8");
fprintf(fid, "%s", jsonencode(ref));
fclose(fid);
fprintf("report reference written\n");
end
