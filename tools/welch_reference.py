"""NumPy references for the two native Welch densities (QO contract v1.0)."""

import numpy as np


def periodic_hann(width):
    return np.hanning(width + 1)[:-1] if width > 1 else np.ones(1)


def welch_reference(fields, fs, width, overlap, *, cross_power, detrend):
    """Input shape (segments, 2, samples), already cropped and template-subtracted."""
    data = np.asarray(fields, dtype=np.complex128)
    if cross_power:
        data = data[:, :1].conj() * data[:, 1:]
    frames = np.lib.stride_tricks.sliding_window_view(data, width, axis=-1)
    frames = frames[:, :, :: width - overlap]
    if detrend:
        frames = frames - frames.mean(axis=-1, keepdims=True)
    w = periodic_hann(width)
    spectra = np.fft.fft(frames * w)
    products = abs(spectra[:, 0]) ** 2 if cross_power else spectra[:, 0].conj() * spectra[:, 1]
    return np.fft.fftshift(products.mean(axis=(0, 1))) / (fs * (w @ w))


def csd_from_g1(g1, fs, width, overlap, detrend):
    """Use unsymmetrized G1[i,j] = mean(conj(B[i]) A[j]) over the same crop."""
    w = periodic_hann(width)
    total = np.zeros(width, dtype=np.complex128)
    starts = range(0, len(g1) - width + 1, width - overlap)
    for s in starts:
        g = g1[s : s + width, s : s + width].astype(np.complex128)
        if detrend:
            g -= g.mean(axis=0, keepdims=True)
            g -= g.mean(axis=1, keepdims=True)
        # Sum w_i w_j G1[i,j] by (j-i) mod width, then conjugate its DFT.
        g *= w[:, None] * w
        for lag in range(1 - width, width):
            total[lag % width] += g.diagonal(lag).sum()
    return np.fft.fftshift(np.fft.fft(total).conj()) / (len(starts) * fs * (w @ w))
