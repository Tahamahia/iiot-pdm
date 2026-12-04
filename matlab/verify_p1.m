function R = verify_p1(paramsFile, listFile, outPrefix, precision)
%VERIFY_P1 Independent MATLAB re-implementation of the P1 envelope rule (E10 / 1.3, 4.2).
%
%   R = verify_p1(paramsFile, listFile, outPrefix, precision)
%
%   Written from the specification ("Proposed frozen configuration", e8_dev_summary.md), not
%   translated from the Python code. It reads the ORIGINAL Paderborn .mat files (channel
%   vibration_1 and the speed channel), so the Python converter is checked as well.
%
%   For each record (vibration x, fs = 64 kHz, N samples, T = N/fs):
%     rpm   mean of the measured speed channel; fr = rpm/60 (Hz)
%     1. cepstral pre-whitening: X = FFT(x - mean x), xw = IFFT(X ./ |X|) (unit magnitude:
%        every tone and the transfer path's colour are flattened, impacts remain)
%     2. squared envelope e2 = |xw + j H{xw}|^2 (instantaneous energy of the impacts)
%     3. S(f) = |FFT( hann(N) .* (e2 - mean e2), nfft )|, nfft = 2^ceil(log2(8N)) (zero padding:
%        interpolates the spectrum, does not add resolution)
%     4. L(f) = log( S / median(S over 0.5 fr <= f <= 25 fr) ): 0 = typical background level
%     5. tooth evidence, channel d (BPFI, BPFO, 2BSF), harmonic h = 1..3: max of L over
%        lo*fr <= f < hi*fr, lo = h o_d (1 - s_max) - D, hi = h o_d (1 + eps) + D (orders),
%        D = 1/(T fr) = one spectral bin in orders; clipped to [-3, 8]
%     6. channel value = mean over the teeth that the gate table marks separable (NaN if none)
%     7. z = (channel - mean_c) ./ sd_c with the condition's healthy calibration statistics;
%        faulty if max z > threshold_c, class = channel of the largest z (1 inner, 2 outer,
%        3 ball); otherwise healthy (0)
%   Separately, the calibration (mean, population SD + 1e-6, 99th percentile of max z with
%   numpy's linear interpolation: value at rank p/100*(n-1) of the sorted sample, 0-based) is
%   recomputed from the calibration records and compared with the Python numbers.
%
%   precision: 'double' (default, the reference) or 'single' (the vibration is converted to
%   single before step 1, as the Python pipeline stores it; diagnostic only).
%
%   Outputs: <outPrefix>_matlab.csv (per record: evidence, channels, max z, decision) and
%   <outPrefix>_matlab_calibration.csv (per condition: mean, SD, threshold recomputed).

if nargin < 1, paramsFile = fullfile('results', 'phase3', 'e10_matlab_params.json'); end
if nargin < 2, listFile = fullfile('configs', 'e10_matlab_records.json'); end
if nargin < 3, outPrefix = fullfile('results', 'phase3', 'e10_matlab'); end
if nargin < 4, precision = 'double'; end

P = jsondecode(fileread(paramsFile));
Lst = jsondecode(fileread(listFile));
stems = [Lst.calibration; Lst.check];
isCal = [true(numel(Lst.calibration), 1); false(numel(Lst.check), 1)];
conds = cellstr(P.conditions);
o = P.orders(:)';                          % BPFI, BPFO, 2BSF in shaft orders
nRec = numel(stems);
E = nan(nRec, 9); Ch = nan(nRec, 3); maxz = nan(nRec, 1); pred = nan(nRec, 1);
rpmAll = nan(nRec, 1); nAll = nan(nRec, 1); ci = nan(nRec, 1);

for k = 1:nRec
    stem = stems{k};
    parts = strsplit(stem, '_');
    S = load(fullfile('data', 'paderborn_mat_subset', parts{4}, [stem '.mat']));
    rec = S.(stem);
    x = channel(rec, 'vibration_1');
    spd = channel(rec, 'speed');
    rpm = mean(spd); fr = rpm / 60;
    if strcmp(precision, 'single'), x = single(x); end
    N = numel(x); T = N / P.fs;
    % 1-3: pre-whitening, squared envelope, spectrum
    X = fft(x - mean(x));
    xw = real(ifft(X ./ (abs(X) + 1e-12)));
    e2 = double(abs(hilbert(xw)) .^ 2);
    e2 = (e2 - mean(e2)) .* hann(N);
    nfft = 2 ^ ceil(log2(8 * N));
    Sp = abs(fft(e2, nfft));
    f = (0:nfft/2)' * (P.fs / nfft);
    Sp = Sp(1:nfft/2 + 1);
    % 4: level
    band = f >= 0.5 * fr & f <= 25 * fr;
    Lv = log(Sp / (median(Sp(band)) + 1e-12) + 1e-12);
    % 5: teeth
    Dl = 1 / (T * fr);
    for d = 1:3
        for h = 1:3
            lo = h * o(d) * (1 - P.s_max) - Dl;
            hi = h * o(d) * (1 + P.eps) + Dl;
            in = f >= lo * fr & f < hi * fr;
            if ~any(in), in = find(f >= lo * fr, 1); end
            E(k, 3 * (d - 1) + h) = min(max(max(Lv(in)), P.clip(1)), P.clip(2));
        end
    end
    % 6-7: gates, z, decision (Python calibration taken as numbers)
    c = find(strcmp(conds, [parts{1} '_' parts{2} '_' parts{3}]));
    G = logical(squeeze(P.gates(c, :, :)));
    Ch(k, :) = chanmean(reshape(E(k, :), 3, 3)', G);
    z = (Ch(k, :) - P.mean(c, :)) ./ P.sd(c, :);
    z(isnan(z)) = -Inf;
    [maxz(k), j] = max(z);
    pred(k) = (maxz(k) > P.threshold(c)) * j;
    rpmAll(k) = rpm; nAll(k) = N; ci(k) = c;
end

% recomputed calibration
nc = numel(conds);
muR = nan(nc, 3); sdR = nan(nc, 3); thrR = nan(nc, 1);
bearing = cellfun(@(s) subsref(strsplit(s, '_'), substruct('{}', {4})), stems, 'UniformOutput', false);
for c = 1:nc
    sel = isCal & ci == c;
    C = Ch(sel, :);
    muR(c, :) = mean(C, 1, 'omitnan');
    sdR(c, :) = std(C, 1, 1, 'omitnan') + 1e-6;
    if strcmp(P.calibration_method, 'C1')
        b = bearing(sel); ub = unique(b); mz = [];
        for i = 1:numel(ub)
            in = strcmp(b, ub{i});
            mu_o = mean(C(~in, :), 1, 'omitnan'); sd_o = std(C(~in, :), 1, 1, 'omitnan') + 1e-6;
            mz = [mz; rowmaxz(C(in, :), mu_o, sd_o)]; %#ok<AGROW>
        end
    else
        mz = rowmaxz(C, muR(c, :), sdR(c, :));
    end
    thrR(c) = np_percentile(mz, P.percentile);
end

R = table(stems, isCal, rpmAll, nAll, E, Ch, maxz, pred);
out = [stems, num2cell([isCal, rpmAll, nAll, E, Ch, maxz, pred])];
hdr = {'record', 'is_cal', 'rpm', 'n', 'E_BPFI_h1', 'E_BPFI_h2', 'E_BPFI_h3', 'E_BPFO_h1', 'E_BPFO_h2', ...
       'E_BPFO_h3', 'E_2BSF_h1', 'E_2BSF_h2', 'E_2BSF_h3', 'C_BPFI', 'C_BPFO', 'C_2BSF', 'maxz', 'pred'};
writecell([hdr; out], [outPrefix '_matlab.csv']);
cal = [conds, num2cell([muR, sdR, thrR])];
writecell([{'condition', 'mean_BPFI', 'mean_BPFO', 'mean_2BSF', 'sd_BPFI', 'sd_BPFO', 'sd_2BSF', 'threshold'}; cal], ...
          [outPrefix '_matlab_calibration.csv']);
fprintf('verify_p1 (%s): %d records written to %s_matlab.csv\n', precision, nRec, outPrefix);
end

function v = channel(rec, name)
%CHANNEL data of the named channel, searched in X and Y of a Paderborn measurement struct.
for grp = {'X', 'Y'}
    s = rec.(grp{1});
    for i = 1:numel(s)
        if strcmp(strtrim(char(s(i).Name)), name)
            v = double(s(i).Data(:));
            return
        end
    end
end
error('channel %s not found', name);
end

function c = chanmean(E3, G)
%CHANMEAN mean of the separable teeth per channel (rows = BPFI, BPFO, 2BSF), NaN if none.
c = nan(1, 3);
for d = 1:3
    if any(G(d, :)), c(d) = mean(E3(d, G(d, :))); end
end
end

function m = rowmaxz(C, mu, sd)
z = (C - mu) ./ sd; z(isnan(z)) = -Inf; m = max(z, [], 2);
end

function q = np_percentile(v, p)
%NP_PERCENTILE numpy's default (linear) percentile: rank r = p/100*(n-1) (0-based) of the sorted
%sample, interpolated linearly between the two neighbouring order statistics.
v = sort(v(:)); n = numel(v);
r = p / 100 * (n - 1); lo = floor(r); fr = r - lo;
if lo + 1 >= n, q = v(n); else, q = v(lo + 1) + fr * (v(lo + 2) - v(lo + 1)); end
end
