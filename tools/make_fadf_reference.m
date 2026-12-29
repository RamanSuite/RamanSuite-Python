function make_fadf_reference()
% Writes raman.util.fadf values to python/tests/data/fadf_reference.csv so the
% Python port can be checked against MATLAB itself. Covers every branch of
% fadf: the internal Fourier area, the continued fraction (|z| > 8), the
% narrow band (Im z < 5e-3), the origin series, the pole guard near
% Re z = k*pi/12, negative Im z, and the boundaries between them.

here = fileparts(mfilename("fullpath"));
root = fileparts(fileparts(here));
addpath(root);

% a broad grid across all areas, both half planes
[X, Y] = meshgrid(linspace(-15, 15, 61), [-6 -1 -1e-3 0 1e-6 1e-3 4.9e-3 5.1e-3 0.05 0.5 1 3 6 10]);
z = X(:) + 1i*Y(:);

% the pole guard: Re z within 1e-4 of k*pi/12, tiny Im z
k = (1:23)';
z = [z; k*pi/12 + 5e-5 + 1e-4i; k*pi/12 - 2e-5; k*pi/12 + 3e-4 + 2e-3i];

% near the origin (Maclaurin branch) and just outside it
z = [z; [0; 1e-4; -1e-4; 4.9e-3; -4.9e-3; 5.1e-3; 2e-3 + 1e-3i; -3e-3 + 4e-3i]];

% around |z| = 8
t = linspace(0, pi, 13)';
z = [z; 7.999*exp(1i*t); 8.001*exp(1i*t); 7.999*exp(-1i*t)];

% Voigt-like arguments as the fit uses them: (x - xc + i*gamma)/(sigma*sqrt(2))
x = linspace(-60, 60, 241)';
for s = [0.5 2 8]
    for g = [0.01 1 5]
        z = [z; (x + 1i*g) / (s*sqrt(2))]; %#ok<AGROW>
    end
end

w = raman.util.fadf(z);
out = fullfile(fileparts(here), "tests", "data", "fadf_reference.csv");
if ~isfolder(fileparts(out)), mkdir(fileparts(out)); end
fid = fopen(out, "w");
fprintf(fid, "re_z,im_z,re_w,im_w\n");
fprintf(fid, "%.17g,%.17g,%.17g,%.17g\n", [real(z) imag(z) real(w) imag(w)].');
fclose(fid);
fprintf("wrote %d points to %s\n", numel(z), out);
end
