function shoot_matlab_ui()
% Screenshots of the RamanSuite 1.3.0 window, every stage, every tab, the
% windows it opens, with data in it, into python/design_ref/matlab: the
% reference the Python window is built to match. Run in a separate
% "matlab -batch"; it never touches a MATLAB already open.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
warning("off", "all");
outDir = fullfile(fileparts(here), "design_ref", "matlab");
if ~isfolder(outDir), mkdir(outDir); end

work = fullfile(tempdir, "rs_ui_ref");
if isfolder(work), rmdir(work, "s"); end
data = fullfile(work, "data"); mkdir(data);
x = linspace(150, 450, 301)';
T = [10 50 100 150 200 250 300];
for k = 1:numel(T)
    t = T(k);
    u = 1.4387768775039337*200/(2*t);
    y = 800 ./ (1 + 4*((x - (201 - 1.2*(1 + 2/(exp(u) - 1))))/(6 + 0.01*t)).^2) + ...
        400 ./ (1 + 4*((x - (330 - t/100))/(10 + t/50)).^2) + 40 + 2*sin(x*1.3 + k).*cos(x*0.21);
    writematrix([x y], fullfile(data, sprintf("TFO_633nm_%dK.txt", t)), Delimiter="tab", FileType="text");
end

app = RamanApp;
c = onCleanup(@() delete(app));
app.Fig.Position = [40 40 1360 830];
proj = fullfile(work, "TFO");
raman.project.Project(proj, Create=true, Name="TFO");
app.OverwritePolicy = "replace";
app.openProject(string(proj), LoadSession="false");

% ---- 1 Data, 2 Correct
app.showStage("data");
app.Ctrl.folder.Value = data; app.doScan();
shot("1_data");
app.showStage("correct"); shot("2_correct");

% ---- 3 Fit: a model, a fit, every tab
app.showStage("fit");
app.addTerm("linear");
shape = raman.model.get("lorentzian");
for c0 = [200 330]
    [p0, lb, ub] = raman.fit.seedPeak(shape, c0, 700, 8);
    app.Model = app.Model.add(shape, P0=p0, Lower=lb, Upper=ub);
end
app.refreshParamTable(); app.doFit();
shot("3_fit");
tabs = app.Ctrl.fitTabs;
names = ["3b_fit_options" "3c_fit_batch" "3d_fit_results" "3e_fit_snapshots"];
for k = 2:min(5, numel(tabs.Children))
    tabs.SelectedTab = tabs.Children(k); drawnow; shot(names(k-1));
end
tabs.SelectedTab = tabs.Children(1);
app.doFitAll(); app.Stages.fit.doFinalFit(Confirm=false);

% ---- 4 Peaks
app.doTrack(); app.showStage("peaks"); shot("4_peaks");

% ---- 5 Physics, its three tabs
app.showStage("physics");
K = app.Tracks; terms = K.terms;
app.Ctrl.phTerm.Value = char(terms(1)); app.Ctrl.phQty.Value = 'Centre';
app.updatePhysicsControls(); app.physicsFullRange(); app.Stages.physics.fitKlemens();
shot("5_physics");
P = app.Stages.physics.Tabs;
P.SelectedTab = P.Children(2); drawnow; shot("5b_physics_weight");
P.SelectedTab = P.Children(3); drawnow; shot("5c_physics_analysis");
P.SelectedTab = P.Children(1);

% ---- 6 Figures, its tabs
app.showStage("figures"); app.drawFigure(); shot("6_figures");
F = app.Ctrl.figTabs;
for k = 2:numel(F.Children)
    F.SelectedTab = F.Children(k); drawnow; shot(sprintf("6%c_figures_tab%d", 'a' + k - 1, k));
end
F.SelectedTab = F.Children(1);

% ---- 7 Report, its tabs
app.showStage("report");
try, app.Stages.report.writeDraft(Confirm=false); catch, end
pause(2); shot("7_report");
R = app.Ctrl.repTabs;
for k = 2:numel(R.Children)
    R.SelectedTab = R.Children(k); drawnow; pause(1); shot(sprintf("7%c_report_tab%d", 'a' + k - 1, k));
end
R.SelectedTab = R.Children(1);

% ---- the windows
app.showStage("fit");
try, app.Stages.fit.showSnapshots(); shotWin("Snapshots", "w_snapshots"); catch, end
try, app.Stages.fit.showFitTree(); shotWin("Fit tree", "w_fittree"); catch, end
try, app.showSettings(); shotWin("Settings", "w_settings"); catch, end
try, app.showPerformance(); shotWin("Hardware", "w_hardware"); catch, end
try, app.Stages.data.showConditions(); shotWin("onditions", "w_conditions"); catch, end
try, app.Stages.data.showRules(); shotWin("ules", "w_rules"); catch, end
try, app.showEvents(); shotWin("og", "w_log"); catch, end
try, raman.app.ui.HelpWindow(app, "fit"); shotWin("elp", "w_help"); catch, end
fprintf("screenshots in %s\n", outDir);

    function shot(name)
        drawnow; pause(1.0);
        exportapp(app.Fig, fullfile(outDir, name + ".png"));
    end
    function shotWin(title, name)
        drawnow; pause(1.5);
        f = findall(groot, Type="figure");
        f = f(contains(string({f.Name}), title) & f ~= app.Fig);
        if isempty(f), return, end
        exportapp(f(1), fullfile(outDir, name + ".png")); delete(f(1));
    end
end
