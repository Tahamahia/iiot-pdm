function T = verify_phase1(dataRoot, outCsv)
%VERIFY_PHASE1 Independent MATLAB re-computation of the Phase-1 results (envelope analysis on CWRU).
%
%   T = verify_phase1()                  data in ../data/cwru, writes ../results/phase1/matlab_phase1.csv
%   T = verify_phase1(dataRoot, outCsv)  e.g. verify_phase1('D:\cwru\Data')
%
%   For every CWRU 12 kHz drive-end record and the 4 healthy baselines this computes,
%   independently of the Python code:
%     1. theoretical defect frequencies (closed form; and bearingFaultBands when the
%        Predictive Maintenance Toolbox is installed),
%     2. the squared envelope spectrum after cepstral pre-whitening, with the same
%        settings as Python (Welch, ~5 s periodic-Hann segments, 50 % overlap),
%     3. the 3-harmonic evidence score at BPFO / BPFI / 2xBSF and the diagnosis,
%     4. a second, fully MATLAB-native route: kurtogram band -> envspectrum.
%   It then compares everything with ../results/phase1/records.csv produced by Python.
%
%   Requires: Signal Processing Toolbox R2018a+ (pwelch, hilbert, resample, kurtogram, envspectrum).
%   Optional: Predictive Maintenance Toolbox R2019b+ (bearingFaultBands).

here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(dataRoot), dataRoot = fullfile(here, '..', 'data', 'cwru'); end
if nargin < 2 || isempty(outCsv), outCsv = fullfile(here, '..', 'results', 'phase1', 'matlab_phase1.csv'); end
resDir = fullfile(here, '..', 'results', 'phase1');
thr = readThreshold(fullfile(resDir, 'thresholds_db.txt'), 'cpw');
fprintf('Decision threshold (cepstral route): %.2f dB\n', thr);

% SKF 6205-2RS JEM, drive end (inches)
nb = 9; d = 0.3126; D = 1.537; phi = 0;
r = d / D * cosd(phi);
ordBPFO = nb / 2 * (1 - r);
ordBPFI = nb / 2 * (1 + r);
ordBSF  = D / (2 * d) * (1 - r^2);
fprintf('Orders: BPFO %.4f  BPFI %.4f  2BSF %.4f  (CWRU table: 3.5848 5.4152 4.7135)\n', ...
        ordBPFO, ordBPFI, 2 * ordBSF);
hasPdM = ~isempty(ver('predmaint'));

files = [dir(fullfile(dataRoot, 'Normal', '*.mat')); dir(fullfile(dataRoot, '12k_DE', '*.mat'))];
if isempty(files), error('No .mat files found under %s', dataRoot); end
nominal = [1797 1772 1750 1730];
fs = 12000;
labels = {'OR', 'IR', 'B'};
rows = {};
for k = 1:numel(files)
    [~, stem] = fileparts(files(k).name);
    tok = regexp(stem, '^(IR|OR|B|Normal)(\d{3})?(@\d+)?_(\d)$', 'tokens', 'once');
    if isempty(tok), continue; end
    fault = tok{1};
    loadHp = str2double(tok{4});
    [x, rpm] = readRecord(fullfile(files(k).folder, files(k).name));
    if isnan(rpm) || rpm < 1500 || rpm > 1900, rpm = nominal(loadHp + 1); end
    if strcmp(fault, 'Normal'), x = resample(x, 1, 4); end   % 48 kHz baseline -> 12 kHz
    fr = rpm / 60;
    f0 = [ordBPFO, ordBPFI, 2 * ordBSF] * fr;                  % OR, IR, B

    % Route 1: cepstral pre-whitening + squared envelope spectrum (same as Python)
    [fq, S] = sesCPW(x, fs);
    sc = zeros(1, 3); fm = zeros(1, 3);
    for c = 1:3
        [sc(c), fm(c)] = defectScore(fq, S, f0(c));
    end
    [best, iBest] = max(sc);
    pred = 'Normal';
    if best >= thr, pred = labels{iBest}; end

    % Route 2: MATLAB built-ins only (kurtogram -> band-pass envelope spectrum).
    % Route 2 uses the same admissible-band rule as the Python route (select_band in
    % src/pdm/dsp/envelope.py): bandwidth >= 2.2 x BPFI, band between 500 Hz and
    % 0.9 x Nyquist. MATLAB's default kurtogram pick was used before; it chose 6-47 Hz
    % wide bands (often near 0 Hz) that cannot carry the defect modulation, and crashed
    % envspectrum on Normal_3 and OR014@6_1.
    band = kurtogramBand(x, fs, 2.2 * f0(2), 500, 0.9 * fs / 2);
    [es, fe] = envspectrum(x, fs, 'Method', 'hilbert', 'Band', band);
    fk = zeros(1, 3);
    for c = 1:3
        fk(c) = peakIn(fe, abs(es), f0(c), 0.02);
    end

    % Optional: toolbox fault frequencies
    pdm = [NaN NaN NaN];
    if hasPdM
        try
            [~, info] = bearingFaultBands(fr, nb, d, D, phi);
            lab = string(info.Labels);
            pdm = [info.Centers(lab == "1Fo"), info.Centers(lab == "1Fi"), 2 * info.Centers(lab == "1Fb")];
        catch err
            warning('bearingFaultBands failed: %s', err.message);
        end
    end

    rows(end + 1, :) = {stem, fault, loadHp, rpm, f0(1), f0(2), f0(3), pdm(1), pdm(2), pdm(3), ...
                        fm(1), fm(2), fm(3), sc(1), sc(2), sc(3), pred, band(1), band(2), ...
                        fk(1), fk(2), fk(3)}; %#ok<AGROW>
end

T = cell2table(rows, 'VariableNames', {'record', 'fault', 'load_hp', 'rpm', ...
    'ftheo_OR', 'ftheo_IR', 'ftheo_B', 'fpdm_OR', 'fpdm_IR', 'fpdm_B', ...
    'fmeas_OR', 'fmeas_IR', 'fmeas_B', 'score_OR', 'score_IR', 'score_B', 'pred', ...
    'kgram_lo', 'kgram_hi', 'fenv_OR', 'fenv_IR', 'fenv_B'});
writetable(T, outCsv);
fprintf('Wrote %s (%d records)\n', outCsv, height(T));

% Accuracy of the MATLAB diagnosis
fprintf('\nMATLAB diagnosis (cepstral route): %d / %d correct\n', sum(strcmp(T.pred, T.fault)), height(T));

% Route-2 check: on faulty records that route 1 diagnosed correctly, the envspectrum
% peak near the true defect frequency (fenv_<fault>) should coincide with the route-1
% peak (fmeas_<fault>). Agreement within 0.2 Hz (~one Welch bin of route 1) means the
% MATLAB-native kurtogram route finds the same spectral line.
ok = strcmp(T.pred, T.fault) & ~strcmp(T.fault, 'Normal');
dEnv = zeros(nnz(ok), 1);
idx = find(ok);
for i = 1:numel(idx)
    flt = T.fault{idx(i)};
    dEnv(i) = abs(T.(['fenv_' flt])(idx(i)) - T.(['fmeas_' flt])(idx(i)));
end
fprintf('Route 2 (kurtogram -> envspectrum) vs route 1 peak, %d correctly diagnosed faulty records:\n', numel(idx));
fprintf('  %.1f %% within 0.2 Hz, max difference %.3f Hz\n', 100 * mean(dEnv <= 0.2), max(dEnv));
if any(dEnv > 0.2)
    disp('  Records beyond 0.2 Hz (record, |diff| Hz):');
    far = find(dEnv > 0.2);
    for i = far(:)'
        fprintf('    %-12s %.3f\n', T.record{idx(i)}, dEnv(i));
    end
end

% Comparison with the Python results
pyFile = fullfile(resDir, 'records.csv');
if isfile(pyFile)
    P = readtable(pyFile, 'TextType', 'char');
    [~, ia, ib] = intersect(T.record, P.record, 'stable');
    A = T(ia, :); B = P(ib, :);
    df = 12000 / 65536;   % Welch bin width
    if ~isempty(pdm) && hasPdM
        fprintf('Max |bearingFaultBands - closed form|: %.2e Hz\n', ...
            max(abs([A.fpdm_OR - A.ftheo_OR; A.fpdm_IR - A.ftheo_IR; A.fpdm_B - A.ftheo_B])));
    end
    fprintf('Max |theoretical f (MATLAB - Python)|: %.2e Hz\n', ...
        max(abs([A.ftheo_OR - B.ftheo_OR; A.ftheo_IR - B.ftheo_IR; A.ftheo_B - B.ftheo_B])));
    dF = abs([A.fmeas_OR - B.fmeas_cpw_OR; A.fmeas_IR - B.fmeas_cpw_IR; A.fmeas_B - B.fmeas_cpw_B]);
    fprintf('Measured peak frequency: %.1f %% within one bin (%.3f Hz), max diff %.3f Hz\n', ...
        100 * mean(dF <= df + 1e-9), df, max(dF));
    dS = abs([A.score_OR - B.score_cpw_OR; A.score_IR - B.score_cpw_IR; A.score_B - B.score_cpw_B]);
    fprintf('Evidence score: median |diff| %.2f dB, max %.2f dB\n', median(dS), max(dS));
    agree = strcmp(A.pred, B.pred_cpw);
    fprintf('Diagnosis agreement MATLAB vs Python: %d / %d\n', sum(agree), numel(agree));
    if any(~agree)
        disp('Records where the diagnosis differs:'); disp(A.record(~agree));
    end
else
    fprintf('Python results not found (%s): run scripts/phase1_verify.py first to compare.\n', pyFile);
end
end

% ---------------------------------------------------------------------------------------
function [x, rpm] = readRecord(path)
% Drive-end channel of a CWRU file; if a file holds several recordings, take the one
% whose record number occurs most often (the record the file is named after).
S = load(path);
fn = fieldnames(S);
de = fn(endsWith(fn, '_DE_time'));
pref = regexp(fn, '^X\d+', 'match', 'once');
cnt = zeros(numel(de), 1);
for i = 1:numel(de)
    cnt(i) = sum(strcmp(pref, regexp(de{i}, '^X\d+', 'match', 'once')));
end
[~, i] = max(cnt);
rec = regexp(de{i}, '^X\d+', 'match', 'once');
x = double(S.(de{i})(:));
rpmKey = [rec 'RPM'];
if isfield(S, rpmKey), rpm = double(S.(rpmKey)(1)); else, rpm = NaN; end
end

function [f, S] = sesCPW(x, fs)
% Cepstral pre-whitening, squared envelope, Welch spectrum (periodic Hann, 50 % overlap).
x = x - mean(x);
X = fft(x);
xw = real(ifft(X ./ (abs(X) + 1e-12)));
e2 = abs(hilbert(xw)).^2;
e2 = e2 - mean(e2);
nper = min(numel(e2), 2^ceil(log2(5 * fs)));
[P, f] = pwelch(e2, hann(nper, 'periodic'), floor(nper / 2), nper, fs);
S = sqrt(P);
end

function [score, f1] = defectScore(f, S, f0)
% Mean prominence (dB) of the fundamental (searched within +/-2 %) and 2 harmonics.
df = f(2) - f(1);
[f1, p] = prominence(f, S, f0, 0.02 * f0);
for h = 2:3
    [~, ph] = prominence(f, S, h * f1, max(2.5 * df, 0.004 * h * f1));
    p(end + 1) = ph; %#ok<AGROW>
end
score = mean(p);
end

function [fpk, pdb] = prominence(f, S, fc, halfWin)
win = abs(f - fc) <= halfWin;
idx = find(win);
[~, j] = max(S(idx));
i = idx(j);
ring = abs(f - f(i)) <= 12 & ~win;
fpk = f(i);
pdb = 20 * log10(S(i) / (median(S(ring)) + 1e-30));
end

function band = kurtogramBand(x, fs, minBW, fLo, fHi)
% Band of maximum spectral kurtosis from MATLAB's kurtogram, restricted to admissible bands.
% Row r of the kurtogram map splits [0, fs/2] into bands of width fs / w(r), centred at
% (k + 1/2) * bw. A band of width B can only carry envelope modulation up to about B/2,
% so bands narrower than minBW (about twice the highest defect frequency) are excluded,
% as are bands below fLo or above fHi (anti-aliasing roll-off).
[kgram, f, w] = kurtogram(x, fs);
best = -Inf; band = [fLo, fHi];
for r = 1:numel(w)
    bw = fs / w(r);
    if bw < minBW, continue; end
    centres = ((0:round(fs / 2 / bw) - 1) + 0.5) * bw;
    for c = centres(centres - bw / 2 >= fLo & centres + bw / 2 <= fHi)
        [~, j] = min(abs(f - c));
        if kgram(r, j) > best
            best = kgram(r, j); band = [c - bw / 2, c + bw / 2];
        end
    end
end
end

function fpk = peakIn(f, S, f0, tol)
idx = find(abs(f - f0) <= tol * f0);
[~, j] = max(S(idx));
fpk = f(idx(j));
end

function thr = readThreshold(file, name)
thr = 11.63;   % value from the Python run, used if the file is missing
if isfile(file)
    tok = regexp(fileread(file), [name '\s+([-\d.]+)'], 'tokens', 'once');
    if ~isempty(tok), thr = str2double(tok{1}); end
end
end
