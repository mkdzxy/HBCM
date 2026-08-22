function [sdi, C, info] = computeClassicalSDI(SC, signal, mode)
% computeClassicalSDI  Structural Decoupling Index (Preti & Van De Ville, 2019).
%
%   [sdi, C, info] = computeClassicalSDI(SC, signal, mode)
%
%   Field-standard graph-spectral coupling measure, provided as a comparison
%   baseline for the HBCM regional coupling metric (reviewer R1.4). It decomposes
%   functional signals on the harmonics of the STRUCTURAL connectome and, per
%   region, forms the ratio of structurally-liberal ("decoupled", high graph
%   frequency) to structurally-aligned ("coupled", low graph frequency) energy.
%
%   INPUTS
%     SC     : N x N structural connectivity (nonnegative, symmetric; diagonal
%              ignored). Use the RAW/untransformed connectome (not log-SC).
%     signal : the functional graph signal, either
%                - N x N functional connectivity matrix          (mode='fc'), or
%                - N x T BOLD time series (regions x timepoints)  (mode='ts').
%     mode   : 'ts' (canonical Preti & Van De Ville, time series) or 'fc'
%              (FC-matrix variant, used when time series are unavailable).
%              Default 'ts' if signal is non-square, else 'fc'.
%
%   The two modes share identical spectral machinery; they differ only in what
%   is graph-Fourier transformed (BOLD time series vs FC profiles). The
%   time-series form is the canonical definition and is preferred when the raw
%   BOLD is available.
%
%   Reference: Preti MG, Van De Ville D. Nature Communications, 2019.

    if nargin < 3 || isempty(mode)
        if size(signal,1) == size(signal,2)
            mode = 'fc';
        else
            mode = 'ts';
        end
    end

    N = size(SC, 1);

    % --- structural graph, cleaned ---
    SC = (SC + SC') / 2;          % enforce symmetry
    SC(1:N+1:end) = 0;            % zero the diagonal
    SC(SC < 0) = 0;              % nonnegative weights

    d = sum(SC, 2);
    d(d == 0) = 1e-12;           % isolate-safe
    Dinv2 = diag(1 ./ sqrt(d));

    L = eye(N) - Dinv2 * SC * Dinv2;
    L = (L + L') / 2;            % numerical symmetry before eig

    % --- connectome harmonics (ascending eigenvalues) ---
    [U, Lam] = eig(L);
    [evals, order] = sort(diag(Lam), 'ascend');
    U = U(:, order);

    % --- graph Fourier transform of the functional signal ---
    % 'ts': signal is N x T (each column a brain map at one timepoint)
    % 'fc': signal is N x N (each column a region's FC profile)
    Xhat = U' * signal;

    % --- energy-median cutoff ---
    power = sum(Xhat .^ 2, 2);           % energy per harmonic (summed over columns)
    cum = cumsum(power);
    total = cum(end);
    C = find(cum >= total / 2, 1, 'first');
    if isempty(C), C = 1; end
    C = max(1, min(N - 1, C));

    % --- split and reconstruct ---
    U_low  = U(:, 1:C);
    U_high = U(:, C+1:end);
    X_coupled   = U_low  * Xhat(1:C, :);
    X_decoupled = U_high * Xhat(C+1:end, :);

    norm_coupled   = sqrt(sum(X_coupled   .^ 2, 2));
    norm_decoupled = sqrt(sum(X_decoupled .^ 2, 2));

    sdi = norm_decoupled ./ (norm_coupled + 1e-12);

    info = struct();
    info.mode = mode;
    info.evals = evals;
    info.cutoff_C = C;
    info.energy_fraction_low = cum(C) / total;
end