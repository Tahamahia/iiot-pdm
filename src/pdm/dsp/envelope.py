"""Envelope analysis for bearing diagnostics.

Two pre-processing routes are provided, both ending in the squared envelope
spectrum (SES):

1. Spectral-kurtosis band selection (simplified kurtogram, Antoni 2006):
   find the frequency band where the signal is most impulsive, band-pass it,
   then demodulate.
2. Cepstral pre-whitening (Sawalhi & Randall; used in the Smith & Randall
   2015 CWRU benchmark): flatten the spectrum so discrete gear/shaft tones are
   removed and impulsive content is enhanced, then demodulate the full band.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, stft, welch


@dataclass
class Band:
    f_low: float
    f_high: float
    sk: float
    nperseg: int

    @property
    def center(self) -> float:
        return 0.5 * (self.f_low + self.f_high)


def spectral_kurtosis(x: np.ndarray, fs: float, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    """Spectral kurtosis SK(f) = <|X(t,f)|^4> / <|X(t,f)|^2>^2 - 2.

    X(t,f) is the short-time Fourier transform. SK is ~0 for stationary
    Gaussian noise and becomes large in frequency bands that carry repetitive
    transients, i.e. the structural resonances excited by bearing impacts.
    """
    f, _, Z = stft(x, fs=fs, nperseg=nperseg, noverlap=int(0.75 * nperseg), window="hann")
    p2 = np.abs(Z) ** 2
    sk = np.mean(p2**2, axis=1) / (np.mean(p2, axis=1) ** 2 + 1e-30) - 2.0
    return f, sk


def select_band(
    x: np.ndarray,
    fs: float,
    min_bandwidth: float = 400.0,
    f_min: float = 500.0,
    f_max_frac: float = 0.9,
) -> Band:
    """Pick the band with the largest spectral kurtosis over several resolutions.

    Each STFT window length nperseg gives a band width fs/nperseg around the SK
    maximum (a coarse kurtogram). A band of width B can only carry envelope
    modulation up to about B/2, so bands narrower than ``min_bandwidth``
    (about twice the highest defect frequency of interest) are not allowed.
    The top 10 % of the spectrum is excluded because it sits on the
    acquisition system's anti-aliasing filter roll-off.
    """
    best: Band | None = None
    n = 4
    while fs / n >= min_bandwidth:
        f, sk = spectral_kurtosis(x, fs, n)
        df = fs / n
        valid = (f - df / 2 >= f_min) & (f + df / 2 <= f_max_frac * fs / 2)
        if valid.any():
            i = np.flatnonzero(valid)[np.argmax(sk[valid])]
            cand = Band(f[i] - df / 2, f[i] + df / 2, float(sk[i]), n)
            if best is None or cand.sk > best.sk:
                best = cand
        n *= 2
    assert best is not None, "no admissible band"
    return best


def bandpass(x: np.ndarray, fs: float, f_low: float, f_high: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [f_low, f_high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def cepstral_prewhiten(x: np.ndarray) -> np.ndarray:
    """x_w = IFFT( X(f) / |X(f)| ).

    Dividing the spectrum by its own magnitude keeps only phase, which sets
    the real cepstrum to zero except at quefrency 0. Discrete tones and the
    transfer-path colouring are removed, leaving impulses whitened.
    """
    X = np.fft.fft(x - np.mean(x))
    return np.real(np.fft.ifft(X / (np.abs(X) + 1e-12)))


def squared_envelope_spectrum(
    x: np.ndarray, fs: float, seg_seconds: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum of the squared envelope e^2(t) = |x(t) + j H{x(t)}|^2.

    H{.} is the Hilbert transform, so |x + jH{x}| is the instantaneous
    amplitude. Squaring and taking its spectrum reveals the repetition rate of
    the impacts (BPFO, BPFI, ...) and their harmonics. Welch averaging over
    ~5 s segments gives ~0.2 Hz resolution with reduced variance.
    """
    env2 = np.abs(hilbert(x)) ** 2
    env2 = env2 - env2.mean()
    nper = int(min(len(env2), 2 ** int(np.ceil(np.log2(seg_seconds * fs)))))
    f, p = welch(env2, fs=fs, nperseg=nper, noverlap=nper // 2, window="hann")
    return f, np.sqrt(p)  # amplitude-like scale


def ses_sk(x: np.ndarray, fs: float, min_bandwidth: float = 400.0) -> tuple[np.ndarray, np.ndarray, Band]:
    band = select_band(x, fs, min_bandwidth=min_bandwidth)
    f, s = squared_envelope_spectrum(bandpass(x, fs, band.f_low, band.f_high), fs)
    return f, s, band


def ses_cpw(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    return squared_envelope_spectrum(cepstral_prewhiten(x), fs)


def ses_window(x: np.ndarray, fs: float, nfft: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """SES of one short window (e.g. 2048 points): pre-whitened, Hann-tapered, zero-padded.

    Zero-padding to ``nfft`` only interpolates the spectrum (it adds no resolution);
    it lets peak positions be read between the coarse fs/len(x) bins.
    """
    e2 = np.abs(hilbert(cepstral_prewhiten(x))) ** 2
    e2 = (e2 - e2.mean()) * np.hanning(len(e2))
    return np.fft.rfftfreq(nfft, 1 / fs), np.abs(np.fft.rfft(e2, nfft))
