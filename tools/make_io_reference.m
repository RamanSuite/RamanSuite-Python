function make_io_reference()
% Writes python/tests/data/io_reference.json: what raman.io makes of the
% fixture files in tests/data/io_files (from tools/make_io_fixtures.py).

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);
warning("off", "all");
enc = @(v) strjoin(compose("%.17g", double(v(:)')), ",");
dataDir = fullfile(fileparts(here), "tests", "data");
d = fullfile(dataDir, "io_files");

files = dir(d); files = files(~[files.isdir]);
D = struct();
D.files = {};
for f = reshape(files, 1, [])
    p = fullfile(d, f.name);
    r = struct("file", f.name, "error", "", "sniffError", "");
    try
        fm = raman.io.sniffText(p);
        r.fmt = struct("Delimiter", fm.Delimiter, "HeaderLines", fm.HeaderLines, ...
            "CommentChar", fm.CommentChar, "DecimalComma", fm.DecimalComma, ...
            "nColumns", fm.nColumns, "ColumnNames", strjoin(fm.ColumnNames, "|"), ...
            "nDataLines", fm.nDataLines);
    catch ME
        r.sniffError = string(ME.identifier);
    end
    try
        s = raman.io.read(p);
        if ~iscell(s), s = {s}; end
        r.spectra = cellfun(@(q) struct("name", q.name, "xUnit", q.xUnit, "x", enc(q.x), ...
            "y", enc(q.y)), s, UniformOutput=false);
    catch ME
        r.error = string(ME.identifier);
    end
    D.files{end+1} = r;
end

% forced options
s = raman.io.read(fullfile(d, "comma.csv"), YColumn=3, XColumn=1);
D.forced = struct("y", enc(s.y));
s = raman.io.read(fullfile(d, "multicol_ws.txt"), HeaderLines=1, YColumn=[2 4], Sort=false);
D.forced2 = cellfun(@(q) struct("name", q.name, "y", enc(q.y)), s, UniformOutput=false);

% rules
names = splitlines(strtrim(string(fileread(fullfile(dataDir, "io_names.txt")))));
R = raman.io.MetaRules.default();
D.rules = {};
for nm = reshape(names, 1, [])
    m = R.apply(fullfile("C:\data\run 5", nm));
    D.rules{end+1} = struct("name", nm, "meta", jsonencode(m));
end
R.save(fullfile(dataDir, "rules_matlab.json"));
R2 = R.add("Run", "run[ _](\d+)", Source="path").add("Sample", "^(\w+?)_", Type="string", First=true);
D.rules2 = cellfun(@(nm) jsonencode(R2.apply(fullfile("C:\data\run 5", nm))), cellstr(names), UniformOutput=false);
D.hdr = jsonencode(raman.io.MetaRules.default().add("LaserH", "Laser=(\d+)", Source="header") ...
    .apply(fullfile(d, "preamble.txt"), raman.io.MetaRules.peekHeader(fullfile(d, "preamble.txt"))));

% folders
[S, rep] = raman.io.scanFolder(d, Verbose=false);
D.scan = struct("files", strjoin(rep.File, "|"), "status", strjoin(rep.Status, "|"), ...
    "points", enc(rep.Points), "detail", strjoin(rep.Detail, "|"), ...
    "names", strjoin(S.meta.Name, "|"), "vars", strjoin(S.vars, "|"), "n", S.nSpectra);
[S, rep] = raman.io.scanFolder(d, Pattern="*.txt", Recursive=true, Verbose=false);
D.scanRec = struct("files", strjoin(rep.File, "|"), "status", strjoin(rep.Status, "|"), ...
    "names", strjoin(S.meta.Name, "|"), "vars", strjoin(S.vars, "|"));
T = S.meta; tcol = T.Temperature;
D.scanRec.T = enc(tcol);

fid = fopen(fullfile(dataDir, "io_reference.json"), "w");
fprintf(fid, "%s", jsonencode(D));
fclose(fid);
fprintf("wrote io reference: %d files\n", numel(D.files));
end
