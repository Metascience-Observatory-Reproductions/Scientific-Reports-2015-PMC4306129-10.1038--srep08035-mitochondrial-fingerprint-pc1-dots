% Regenerate the PC1 value of every dot of Figure 2A of Blanchet et al., "Quantifying small molecule
% phenotypic effects using mitochondrial morpho-functional fingerprinting and machine learning",
% Scientific Reports 5: 8035 (2015), https://doi.org/10.1038/srep08035, from MATLAB's default random
% stream, and compare them with the values read from the article PDF.  Runs in MATLAB and in GNU Octave.
%
%   rng('default'); z = randn(589, 1);
%   dot k (PDF drawing order) = z(order(k)), order = [setdiff(1:589, [189 296 501]) 189 296 501]
%
% MATLAB: rng('default'); randn is MATLAB's own.  Octave's randn is a different algorithm, so there the
% same Mersenne Twister state (mt19937_seed5489_state.txt: 624 words, then a position line) is loaded
% into zig_randn_from_state.m, which rebuilds MATLAB's ziggurat transform.
% The points file is read by this script and written by extract_figure_points.py; the tolerance is
% 0.003 axis units, as in replay.py.

nz = 589;
tol = 0.003;
if exist('OCTAVE_VERSION', 'builtin')
  z = zig_randn_from_state(nz, 'mt19937_seed5489_state.txt');
else
  rng('default');
  z = randn(nz, 1);
end
printf('first draws: %.4f %.4f %.4f %.4f  (MATLAB: 0.5377 1.8339 -2.2588 0.8622)\n', z(1:4));

skip = [189 296 501];
order = [setdiff(1:nz, skip) skip];

fid = fopen('Scientific-Reports-2015-PMC4306129-10.1038--srep08035-mitochondrial-fingerprint-pc1-dots.csv', 'r');
fgetl(fid);                                   % header
pub = zeros(nz, 1);
k = 0;
while true
  line = fgetl(fid);
  if ~ischar(line), break; end
  f = strsplit(line, ',');
  k = k + 1;
  pub(k) = str2double(f{end});                % last column: PC1 (a.u.)
end
fclose(fid);
if k ~= nz, error('expected %d dots, read %d', nz, k); end

gen = z(order);
d = pub - gen;
nok = sum(abs(d) <= tol);
printf('largest |published - generated| = %.5f axis units (tolerance %g)\n', max(abs(d)), tol);
printf('%d of %d dots reproduced within %g axis units by randn(589,1) after rng(''default'')\n', nok, nz, tol);
if nok < nz, exit(1); end
