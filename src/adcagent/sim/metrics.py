"""Spectral metrics: SNDR and SFDR from an FFT of the converter output."""

from __future__ import annotations

import math

import numpy as np


def coherent_bin(f_target_hz: float, fs_hz: float, n: int, max_bin: int | None = None) -> int:
    """Largest odd FFT bin at or below ``f_target`` (odd => coprime with a power-of-two ``n``)."""
    top = max_bin if max_bin is not None else n // 2 - 1
    j = min(int(f_target_hz * n / fs_hz), top)
    if j % 2 == 0:
        j -= 1
    return max(j, 1)


def sndr_sfdr(x: np.ndarray, signal_bin: int, band_bins: int | None = None, window: str = "rect",
              exclude_dc_bins: int = 1) -> tuple[float, float]:
    """SNDR and SFDR (dB) of a single-tone record.

    ``rect`` assumes coherent sampling (signal in one bin). ``hann`` spreads the tone over
    +-3 bins, used when out-of-band noise is large (delta-sigma).
    """
    n = len(x)
    if window == "hann":
        w = np.hanning(n)
        half = 3
    else:
        w = np.ones(n)
        half = 0
    spec = np.abs(np.fft.rfft((x - np.mean(x)) * w)) ** 2
    top = band_bins if band_bins is not None else n // 2 - 1
    sig_lo, sig_hi = signal_bin - half, signal_bin + half
    p_sig = spec[sig_lo:sig_hi + 1].sum()
    mask = np.zeros(len(spec), dtype=bool)
    mask[exclude_dc_bins:top + 1] = True
    mask[sig_lo:sig_hi + 1] = False
    p_noise = spec[mask].sum()
    if p_noise <= 0:
        return math.inf, math.inf
    spur = spec[mask].max() if half == 0 else _max_spur(spec, mask, half)
    return 10 * math.log10(p_sig / p_noise), 10 * math.log10(p_sig / spur)


def _max_spur(spec: np.ndarray, mask: np.ndarray, half: int) -> float:
    # With a window, a spur also spreads over +-half bins: compare like with like.
    idx = np.flatnonzero(mask)
    k = idx[np.argmax(spec[idx])]
    lo, hi = max(k - half, 0), min(k + half, len(spec) - 1)
    return spec[lo:hi + 1][mask[lo:hi + 1]].sum()
