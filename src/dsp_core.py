"""
src/dsp_core.py — From-scratch Signal Processing Algorithms (Materi 1–3)
for EAS Sistem Pengolahan Sinyal 2026/2027.

STRICT RULE:
  All core DSP algorithms below are implemented purely with NumPy / standard math.
  `scipy.signal` / `scipy.special` are NEVER called inside core functions;
  SciPy is imported ONLY inside `verify_all_against_scipy()` for mandatory error verification.

Implemented algorithms:
  1. Windows: Hann, Hamming, Blackman, Kaiser (with pure-NumPy Bessel I_0).
  2. Convolution & cross-correlation (direct & radix-2 FFT overlap-add) + lag estimation.
  3. Radix-2 Cooley-Tukey FFT/IFFT, direct arbitrary-length DFT, detrending, Welch PSD.
  4. Window-method linear-phase FIR low-pass design, frequency response, zero-phase FIR
     filtering, single-stage & two-stage anti-aliasing decimation (100 -> 10 -> 1 Hz).
  5. Savitzky-Golay polynomial smoothing & differentiation (with exact 'interp' boundaries).
  6. Butterworth IIR filter design (arbitrary order, LP/HP, bilinear transform + prewarping),
     Direct Form II Transposed `lfilter_1d`, step steady-state `lfilter_zi_step`, and
     zero-phase `filtfilt_zero_phase` supporting both odd-reflection padding ('pad') and
     Gustafsson (1996) optimal initial states ('gust').
  7. Median filter for spike removal (UCI 308).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


# ===========================================================================
# 1. Window Functions & Pure-NumPy Modified Bessel Function I_0
# ===========================================================================
def bessel_i0(x: Union[float, np.ndarray], n_terms: int = 35) -> np.ndarray:
    """Modified Bessel function of the first kind, order 0, via power series.

    I_0(x) = sum_{k=0}^{inf} ((x/2)^{2k}) / (k!)^2
    Converges to float64 machine precision for |x| <= 25 with n_terms=35.
    """
    arr = np.asarray(x, dtype=np.float64)
    half_sq = (0.5 * arr) ** 2
    term = np.ones_like(arr, dtype=np.float64)
    total = np.ones_like(arr, dtype=np.float64)
    for k in range(1, n_terms + 1):
        term = term * half_sq / (k * k)
        total = total + term
        if np.max(np.abs(term)) <= 1e-17 * np.max(np.abs(total)):
            break
    return total


def hann_window(n: int, sym: bool = False) -> np.ndarray:
    """Hann window (periodic by default for spectral analysis; sym=True for FIR)."""
    if n <= 0:
        raise ValueError("Window length must be positive")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    denom = float(n - 1) if sym else float(n)
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / denom)


def hamming_window(n: int, sym: bool = True) -> np.ndarray:
    """Hamming window."""
    if n <= 0:
        raise ValueError("Window length must be positive")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    denom = float(n - 1) if sym else float(n)
    k = np.arange(n, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * k / denom)


def blackman_window(n: int, sym: bool = True) -> np.ndarray:
    """Blackman window."""
    if n <= 0:
        raise ValueError("Window length must be positive")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    denom = float(n - 1) if sym else float(n)
    k = np.arange(n, dtype=np.float64)
    ang = 2.0 * np.pi * k / denom
    return 0.42 - 0.5 * np.cos(ang) + 0.08 * np.cos(2.0 * ang)


def kaiser_window(n: int, beta: float = 8.6, sym: bool = True) -> np.ndarray:
    """Kaiser window using pure-NumPy Bessel I_0."""
    if n <= 0:
        raise ValueError("Window length must be positive")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    M = float(n - 1) if sym else float(n)
    alpha = 0.5 * M
    k = np.arange(n, dtype=np.float64)
    ratio = (k - alpha) / alpha
    radicand = np.maximum(0.0, 1.0 - ratio * ratio)
    return bessel_i0(beta * np.sqrt(radicand)) / float(bessel_i0(beta))


def get_window(
    window: str,
    n: int,
    sym: bool = False,
    kaiser_beta: float = 8.6,
) -> np.ndarray:
    """Dispatch window function by name."""
    w = window.strip().lower()
    if w in {"rect", "boxcar", "rectangular"}:
        return np.ones(n, dtype=np.float64)
    if w == "hann":
        return hann_window(n, sym=sym)
    if w == "hamming":
        return hamming_window(n, sym=sym)
    if w == "blackman":
        return blackman_window(n, sym=sym)
    if w == "kaiser":
        return kaiser_window(n, beta=kaiser_beta, sym=sym)
    raise ValueError(f"Unsupported window: {window!r}")


# ===========================================================================
# 2. Radix-2 Cooley-Tukey FFT/IFFT, Direct DFT & Detrending
# ===========================================================================
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fft_radix2(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Iterative Cooley-Tukey radix-2 FFT/IFFT along axis -1 (pure NumPy).

    Input length N along the last axis must be a power of 2.
    Vectorized across all leading batch dimensions.
    """
    arr = np.asarray(x, dtype=np.complex128)
    n = arr.shape[-1]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"fft_radix2 requires power-of-2 length, got {n}")
    if n == 1:
        return arr.copy()

    log2_n = int(round(math.log2(n)))
    # Bit-reversal permutation indices
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(log2_n):
        rev = (rev << 1) | ((idx >> b) & 1)

    lead_shape = arr.shape[:-1]
    y = arr.reshape(-1, n)[:, rev].copy()

    sign = 1.0 if inverse else -1.0
    m = 2
    while m <= n:
        half = m >> 1
        k = np.arange(half, dtype=np.float64)
        twiddle = np.exp(1j * sign * 2.0 * np.pi * k / m)  # (half,)
        y_view = y.reshape(-1, n // m, m)
        u = y_view[:, :, :half].copy()
        v = y_view[:, :, half:] * twiddle[None, None, :]
        y_view[:, :, :half] = u + v
        y_view[:, :, half:] = u - v
        m <<= 1

    if inverse:
        y /= float(n)
    return y.reshape(*lead_shape, n)


def ifft_radix2(X: np.ndarray) -> np.ndarray:
    """Inverse radix-2 FFT along axis -1."""
    return fft_radix2(X, inverse=True)


def dft_direct(x: np.ndarray, one_sided: bool = False) -> np.ndarray:
    """Exact arbitrary-length DFT along axis -1 via direct complex exponentials.

    Chunks frequency bins so memory stays bounded even for N ~ 10,000.
    """
    arr = np.asarray(x, dtype=np.complex128)
    n = arr.shape[-1]
    lead_shape = arr.shape[:-1]
    x2 = arr.reshape(-1, n)  # (B, N)
    n_k = (n // 2 + 1) if one_sided else n

    out = np.empty((x2.shape[0], n_k), dtype=np.complex128)
    n_idx = np.arange(n, dtype=np.float64)
    chunk = 512
    for k0 in range(0, n_k, chunk):
        k1 = min(k0 + chunk, n_k)
        k_idx = np.arange(k0, k1, dtype=np.float64)[:, None]  # (C, 1)
        W = np.exp(-2j * np.pi * k_idx * n_idx[None, :] / float(n))  # (C, N)
        out[:, k0:k1] = x2 @ W.T

    return out.reshape(*lead_shape, n_k)


def detrend_signal(x: np.ndarray, mode: str = "constant", axis: int = -1) -> np.ndarray:
    """Remove mean ('constant') or OLS linear trend ('linear') along `axis`."""
    arr = np.asarray(x, dtype=np.float64)
    if mode in {None, "none", False}:
        return arr.copy()
    if mode == "constant":
        return arr - np.mean(arr, axis=axis, keepdims=True)
    if mode == "linear":
        n = arr.shape[axis]
        if n <= 1:
            return np.zeros_like(arr)
        # Move target axis to last
        moved = np.moveaxis(arr, axis, -1)
        t = np.arange(n, dtype=np.float64)
        t_c = t - 0.5 * (n - 1)
        denom = float(np.dot(t_c, t_c))
        mean_y = np.mean(moved, axis=-1, keepdims=True)
        slope = np.sum((moved - mean_y) * t_c, axis=-1, keepdims=True) / denom
        detrended = moved - (mean_y + slope * t_c)
        return np.moveaxis(detrended, -1, axis)
    raise ValueError(f"Unsupported detrend mode: {mode!r}")


def dft_spectrum(
    x: np.ndarray,
    fs: float = 1.0,
    window: str = "hann",
    detrend: str = "linear",
    nfft: Optional[int] = None,
    one_sided: bool = True,
) -> Dict[str, Any]:
    """Compute windowed DFT spectrum along axis -1 using custom FFT/DFT.

    Uses `fft_radix2` when `nfft` is a power of 2, and `dft_direct` otherwise.
    Returns frequencies, complex DFT, amplitude spectrum, and frequency resolution df.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[-1]
    xw = detrend_signal(arr, mode=detrend, axis=-1)
    w = get_window(window, n, sym=False)
    xw = xw * w

    n_use = n if nfft is None else int(nfft)
    if n_use < n:
        raise ValueError(f"nfft ({n_use}) cannot be smaller than signal length ({n})")
    if n_use > n:
        pad_shape = list(xw.shape)
        pad_shape[-1] = n_use - n
        xw = np.concatenate([xw, np.zeros(pad_shape, dtype=np.float64)], axis=-1)

    is_pow2 = (n_use & (n_use - 1)) == 0
    if is_pow2:
        X_full = fft_radix2(xw)
        X = X_full[..., : (n_use // 2 + 1)] if one_sided else X_full
    else:
        X = dft_direct(xw, one_sided=one_sided)

    if one_sided:
        freqs = np.arange(n_use // 2 + 1, dtype=np.float64) * (fs / float(n_use))
    else:
        freqs = np.arange(n_use, dtype=np.float64) * (fs / float(n_use))

    # Coherent-gain normalized amplitude (one-sided)
    cg = float(np.sum(w))
    mag = np.abs(X) / cg
    if one_sided and n_use > 2:
        mag = mag.copy()
        end_idx = -1 if (n_use % 2 == 0) else None
        mag[..., 1:end_idx] *= 2.0

    return {
        "freqs": freqs,
        "X": X,
        "mag": mag,
        "df_hz": float(fs / n_use),
        "n_signal": int(n),
        "nfft": int(n_use),
        "window": window,
        "enbw_bins": float(n * np.sum(w * w) / (np.sum(w) ** 2)),
    }


def welch_psd(
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 16384,
    noverlap: Optional[int] = None,
    window: str = "hann",
    detrend: str = "constant",
    axis: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided Welch Power Spectral Density (density scaling, unit^2/Hz).

    Pure-NumPy implementation using custom radix-2 FFT / direct DFT.
    Matches `scipy.signal.welch(..., scaling='density', return_onesided=True)`.
    """
    arr = np.asarray(x, dtype=np.float64)
    moved = np.moveaxis(arr, axis, -1)
    n = moved.shape[-1]
    L = min(int(nperseg), n)
    nover = (L // 2) if noverlap is None else int(noverlap)
    step = L - nover
    if step <= 0:
        raise ValueError("noverlap must be strictly smaller than nperseg")

    starts = np.arange(0, n - L + 1, step, dtype=np.int64)
    if len(starts) == 0:
        starts = np.array([0], dtype=np.int64)

    w = get_window(window, L, sym=False)
    scale = 1.0 / (float(fs) * float(np.sum(w * w)))
    n_freqs = L // 2 + 1
    freqs = np.arange(n_freqs, dtype=np.float64) * (float(fs) / float(L))
    is_pow2 = (L & (L - 1)) == 0

    lead_shape = moved.shape[:-1]
    x2 = moved.reshape(-1, n)  # (C, N)
    n_ch = x2.shape[0]
    psd_acc = np.zeros((n_ch, n_freqs), dtype=np.float64)

    # Process segments in modest batches to keep memory low
    batch_segs = 32
    for c in range(n_ch):
        sig = x2[c]
        acc = np.zeros(n_freqs, dtype=np.float64)
        for s0 in range(0, len(starts), batch_segs):
            st_batch = starts[s0 : s0 + batch_segs]
            segs = np.stack([sig[st : st + L] for st in st_batch], axis=0)  # (B, L)
            segs = detrend_signal(segs, mode=detrend, axis=-1) * w[None, :]
            if is_pow2:
                Xf = fft_radix2(segs)[:, :n_freqs]
            else:
                Xf = dft_direct(segs, one_sided=True)
            acc += np.sum(Xf.real * Xf.real + Xf.imag * Xf.imag, axis=0)
        psd_acc[c] = (acc / float(len(starts))) * scale

    # Double interior bins for one-sided real PSD
    if L % 2 == 0:
        psd_acc[:, 1:-1] *= 2.0
    else:
        psd_acc[:, 1:] *= 2.0

    out = psd_acc.reshape(*lead_shape, n_freqs)
    return freqs, np.moveaxis(out, -1, axis)


# ===========================================================================
# 3. Convolution, Overlap-Add FFT Convolution & Cross-Correlation
# ===========================================================================
def convolve_1d_direct(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Exact 1D direct convolution sum_{k} x[n-k] h[k] (pure NumPy)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(h, dtype=np.float64)
    na, nb = a.shape[0], b.shape[0]
    if na == 0 or nb == 0:
        raise ValueError("Inputs to convolve_1d_direct must be non-empty")
    # Ensure shorter array is the loop kernel for speed
    if nb > na:
        a, b = b, a
        na, nb = nb, na

    n_full = na + nb - 1
    out = np.zeros(n_full, dtype=np.float64)
    for k in range(nb):
        bk = b[k]
        if bk != 0.0:
            out[k : k + na] += bk * a

    return _slice_conv_mode(out, len(x), len(h), mode)


def _slice_conv_mode(full: np.ndarray, na: int, nb: int, mode: str) -> np.ndarray:
    if mode == "full":
        return full
    if mode == "same":
        start = (nb - 1) // 2
        return full[start : start + na]
    if mode == "valid":
        m = min(na, nb)
        n_valid = max(na, nb) - m + 1
        start = m - 1
        return full[start : start + n_valid]
    raise ValueError(f"Unsupported convolution mode: {mode!r}")


def convolve_1d(x: np.ndarray, h: np.ndarray, mode: str = "same") -> np.ndarray:
    """1D linear convolution using direct sum (short) or custom radix-2 FFT overlap-add."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(h, dtype=np.float64)
    na, nb = a.shape[0], b.shape[0]
    if na == 0 or nb == 0:
        raise ValueError("Inputs to convolve_1d must be non-empty")

    # Direct sum is faster and exact for short inputs or small kernels
    if min(na, nb) <= 64 or (na * nb <= 200_000):
        return convolve_1d_direct(a, b, mode=mode)

    # Ensure `b` is the shorter kernel
    swapped = False
    if nb > na:
        a, b = b, a
        na, nb = nb, na
        swapped = True

    # Overlap-add using our own fft_radix2 / ifft_radix2
    n_fft = _next_pow2(max(4 * nb, 4096))
    # Cap block FFT size for cache friendliness
    if n_fft > 65536 and 2 * nb <= 65536:
        n_fft = 65536
    elif n_fft < nb:
        n_fft = _next_pow2(2 * nb)

    step = n_fft - nb + 1
    b_pad = np.zeros(n_fft, dtype=np.float64)
    b_pad[:nb] = b
    B_fft = fft_radix2(b_pad)  # (n_fft,)

    n_full = na + nb - 1
    out = np.zeros(n_full, dtype=np.float64)

    # Batch blocks so Python loop overhead is minimal while memory stays modest
    starts = list(range(0, na, step))
    batch_size = max(1, min(32, 2_000_000 // n_fft))
    for i0 in range(0, len(starts), batch_size):
        st_chunk = starts[i0 : i0 + batch_size]
        blk = np.zeros((len(st_chunk), n_fft), dtype=np.float64)
        for j, st in enumerate(st_chunk):
            end = min(st + step, na)
            blk[j, : end - st] = a[st:end]
        conv_blk = ifft_radix2(fft_radix2(blk) * B_fft[None, :]).real
        for j, st in enumerate(st_chunk):
            end_out = min(st + n_fft, n_full)
            out[st:end_out] += conv_blk[j, : end_out - st]

    orig_na = len(x) if not swapped else len(x)
    orig_nb = len(h) if not swapped else len(h)
    return _slice_conv_mode(out, orig_na, orig_nb, mode)


def correlate_1d(x: np.ndarray, y: np.ndarray, mode: str = "full") -> np.ndarray:
    """1D cross-correlation c[k] = sum_n x[n + k] * y[n] (matches scipy.signal.correlate)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    return convolve_1d(a, b[::-1], mode=mode)


def estimate_lag_xcorr(
    x_ref: np.ndarray,
    y_resp: np.ndarray,
    fs: float = 1.0,
    max_lag_s: Optional[float] = None,
    detrend: str = "constant",
    normalize: bool = True,
) -> Dict[str, Any]:
    """Estimate time delay `lag_s` of response `y_resp` relative to reference `x_ref`.

    Convention: positive `lag_s` means `y_resp` lags `x_ref`, i.e.,
      y_resp(t) ~ x_ref(t - lag_s)  =>  peak of correlate_1d(y_resp, x_ref) at k = +lag_samples.
    """
    xr = detrend_signal(np.asarray(x_ref, dtype=np.float64), mode=detrend, axis=0)
    yr = detrend_signal(np.asarray(y_resp, dtype=np.float64), mode=detrend, axis=0)
    n = len(xr)
    if len(yr) != n:
        raise ValueError("x_ref and y_resp must have equal length")

    raw_cc = correlate_1d(yr, xr, mode="full")
    lags = np.arange(-(n - 1), n, dtype=np.int64)
    lags_s = lags / float(fs)

    if normalize:
        denom = float(np.sqrt(np.dot(xr, xr) * np.dot(yr, yr)))
        cc = raw_cc / denom if denom > 0.0 else np.zeros_like(raw_cc)
    else:
        cc = raw_cc

    if max_lag_s is not None:
        mask = np.abs(lags_s) <= float(max_lag_s) + 1e-12
        lags_sub = lags[mask]
        lags_s_sub = lags_s[mask]
        cc_sub = cc[mask]
    else:
        lags_sub = lags
        lags_s_sub = lags_s
        cc_sub = cc

    best_idx = int(np.argmax(cc_sub))
    return {
        "lag_s": float(lags_s_sub[best_idx]),
        "lag_samples": int(lags_sub[best_idx]),
        "peak_corr": float(cc_sub[best_idx]),
        "lags_s": lags_s_sub,
        "corr": cc_sub,
    }


# ===========================================================================
# 4. FIR Low-Pass Window Method & Two-Stage Decimation (100 -> 10 -> 1 Hz)
# ===========================================================================
def design_fir_lowpass(
    numtaps: int,
    cutoff_hz: float,
    fs: float,
    window: str = "kaiser",
    kaiser_beta: float = 8.6,
) -> np.ndarray:
    """Design Type I linear-phase low-pass FIR filter by the window method.

    Matches `scipy.signal.firwin(numtaps, cutoff_hz, fs=fs, window=...)`.
    """
    if numtaps < 3 or numtaps % 2 == 0:
        raise ValueError(f"numtaps must be an odd integer >= 3, got {numtaps}")
    nyq = 0.5 * float(fs)
    if not (0.0 < cutoff_hz < nyq):
        raise ValueError(f"cutoff_hz ({cutoff_hz}) must lie in (0, fs/2={nyq})")

    fn = float(cutoff_hz) / float(fs)  # normalized cutoff in (0, 0.5)
    alpha = 0.5 * (numtaps - 1)
    m = np.arange(numtaps, dtype=np.float64) - alpha
    # Ideal low-pass impulse response: 2 * fn * sinc(2 * fn * m)
    h_ideal = 2.0 * fn * np.sinc(2.0 * fn * m)
    w = get_window(window, numtaps, sym=True, kaiser_beta=kaiser_beta)
    h = h_ideal * w
    # Normalize DC gain to exactly 1.0
    h /= float(np.sum(h))
    return h


def freq_response(
    b: np.ndarray,
    a: Optional[np.ndarray] = None,
    fs: float = 1.0,
    worN: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate digital filter frequency response H(e^{j*2*pi*f/fs}) directly."""
    b_arr = np.asarray(b, dtype=np.float64)
    a_arr = np.array([1.0], dtype=np.float64) if a is None else np.asarray(a, dtype=np.float64)
    w = np.linspace(0.0, np.pi, int(worN), endpoint=False)
    freqs = w * (float(fs) / (2.0 * np.pi))

    kb = np.arange(len(b_arr), dtype=np.float64)
    ka = np.arange(len(a_arr), dtype=np.float64)
    num = np.exp(-1j * np.outer(w, kb)) @ b_arr
    den = np.exp(-1j * np.outer(w, ka)) @ a_arr
    return freqs, num / den


def apply_fir_zero_phase(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Apply symmetric odd-length Type I FIR filter with exact zero phase (no delay).

    Uses odd-reflected boundary padding of length M = (len(b) - 1) // 2 so edge
    transients are suppressed cleanly. Accepts 1D (N,) or 2D (N, C) along axis 0.
    """
    h = np.asarray(b, dtype=np.float64)
    if len(h) % 2 == 0:
        raise ValueError("apply_fir_zero_phase requires odd-length symmetric FIR")
    M = (len(h) - 1) // 2

    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x2 = arr[:, None] if is_1d else arr
    n, n_ch = x2.shape
    pad = min(M, n - 1)

    out = np.empty((n, n_ch), dtype=np.float64)
    for c in range(n_ch):
        col = x2[:, c]
        if pad > 0:
            left = 2.0 * col[0] - col[pad:0:-1]
            right = 2.0 * col[-1] - col[-2 : -pad - 2 : -1]
            padded = np.concatenate([left, col, right])
        else:
            padded = col
        y_pad = convolve_1d(padded, h, mode="same")
        out[:, c] = y_pad[pad : pad + n]

    return out[:, 0] if is_1d else out


def decimate_fir(
    x: np.ndarray,
    q: int,
    fs: float,
    cutoff_hz: Optional[float] = None,
    numtaps: int = 161,
    window: str = "kaiser",
    kaiser_beta: float = 8.6,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Single-stage anti-aliased FIR low-pass filtering + downsampling by integer `q`."""
    if q < 1 or int(q) != q:
        raise ValueError(f"Decimation factor q must be integer >= 1, got {q}")
    q = int(q)
    nyq_new = 0.5 * float(fs) / float(q)
    fc = (0.60 * nyq_new) if cutoff_hz is None else float(cutoff_hz)
    b = design_fir_lowpass(
        numtaps=numtaps,
        cutoff_hz=fc,
        fs=fs,
        window=window,
        kaiser_beta=kaiser_beta,
    )
    y_filt = apply_fir_zero_phase(x, b)
    y_dec = np.ascontiguousarray(y_filt[::q])

    if not return_info:
        return y_dec

    freqs, H = freq_response(b, fs=fs, worN=4096)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-15))
    sb_mask = freqs >= nyq_new
    worst_sb_db = float(np.max(mag_db[sb_mask])) if np.any(sb_mask) else float("nan")
    info = {
        "q": q,
        "fs_in": float(fs),
        "fs_out": float(fs / q),
        "nyq_new_hz": float(nyq_new),
        "cutoff_hz": float(fc),
        "numtaps": int(numtaps),
        "window": window,
        "kaiser_beta": float(kaiser_beta),
        "worst_stopband_db": worst_sb_db,
        "b": b,
        "freqs": freqs,
        "mag_db": mag_db,
    }
    return y_dec, info


def decimate_two_stage(
    x: np.ndarray,
    fs_in: float = 100.0,
    q1: int = 10,
    q2: int = 10,
    numtaps1: int = 161,
    numtaps2: int = 161,
    cutoff1_hz: float = 3.0,
    cutoff2_hz: float = 0.30,
    window: str = "kaiser",
    kaiser_beta: float = 8.6,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Two-stage anti-aliasing FIR decimation: 100 Hz -> 10 Hz -> 1 Hz.

    Stage 1: cutoff=3.0 Hz, 161-tap Kaiser (beta=8.6) => >85 dB rejection at/above 5 Hz.
    Stage 2: cutoff=0.30 Hz, 161-tap Kaiser (beta=8.6) => >85 dB rejection at/above 0.5 Hz,
             flat passband (<0.001 dB ripple) up to >0.12 Hz (>2x the 99.97% signal bandwidth).
    """
    y1, info1 = decimate_fir(
        x,
        q=q1,
        fs=fs_in,
        cutoff_hz=cutoff1_hz,
        numtaps=numtaps1,
        window=window,
        kaiser_beta=kaiser_beta,
        return_info=True,
    )
    y2, info2 = decimate_fir(
        y1,
        q=q2,
        fs=fs_in / float(q1),
        cutoff_hz=cutoff2_hz,
        numtaps=numtaps2,
        window=window,
        kaiser_beta=kaiser_beta,
        return_info=True,
    )
    if not return_info:
        return y2
    return y2, {"stage1": info1, "stage2": info2}


# ===========================================================================
# 5. Savitzky-Golay Polynomial Smoothing & Differentiation
# ===========================================================================
def savgol_coeffs(
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    pos: Optional[int] = None,
    use: str = "conv",
) -> np.ndarray:
    """Compute Savitzky-Golay filter coefficients via polynomial least squares.

    Matches `scipy.signal.savgol_coeffs` to machine precision.
    """
    if window_length < 1 or window_length % 2 == 0:
        raise ValueError(f"window_length must be positive odd integer, got {window_length}")
    if polyorder >= window_length:
        raise ValueError("polyorder must be strictly less than window_length")
    if deriv < 0:
        raise ValueError("deriv must be non-negative")

    halflen = (window_length - 1) // 2
    p_pos = halflen if pos is None else int(pos)
    if not (0 <= p_pos < window_length):
        raise ValueError("pos out of range [0, window_length)")

    if deriv > polyorder:
        return np.zeros(window_length, dtype=np.float64)

    # Coordinate offsets relative to evaluation point `p_pos`
    if use == "conv":
        # Flip sign so direct convolution sum_k c[k] y[n - k] evaluates at `p_pos`
        x = np.arange(p_pos, p_pos - window_length, -1, dtype=np.float64)
    elif use == "dot":
        x = np.arange(-p_pos, window_length - p_pos, 1, dtype=np.float64)
    else:
        raise ValueError("use must be 'conv' or 'dot'")

    # Vandermonde matrix A[j, i] = x[i]^j, shape (polyorder + 1, window_length)
    order = np.arange(polyorder + 1, dtype=np.float64)[:, None]
    A = x[None, :] ** order  # (p+1, W)

    # Right-hand side selects `deriv`-th polynomial derivative at 0: d! / delta^d
    y = np.zeros(polyorder + 1, dtype=np.float64)
    y[deriv] = math.factorial(deriv) / (float(delta) ** deriv)

    # Minimum-norm solution to A @ c = y  =>  c = A^T (A A^T)^{-1} y (via lstsq)
    coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return coeffs


def savgol_filter(
    x: np.ndarray,
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    axis: int = 0,
    mode: str = "interp",
) -> np.ndarray:
    """Apply Savitzky-Golay filter / derivative along `axis`.

    mode='interp' fits exact degree-`polyorder` polynomials on the first/last
    `window_length` samples to evaluate edge points — matching `scipy.signal.savgol_filter`.
    """
    arr = np.asarray(x, dtype=np.float64)
    moved = np.moveaxis(arr, axis, 0)
    n = moved.shape[0]
    if window_length > n:
        raise ValueError(f"window_length ({window_length}) exceeds signal length ({n})")

    orig_shape = moved.shape
    x2 = moved.reshape(n, -1)
    n_cols = x2.shape[1]

    c_conv = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta, use="conv")
    half = (window_length - 1) // 2

    out = np.empty_like(x2)
    for j in range(n_cols):
        out[:, j] = convolve_1d(x2[:, j], c_conv, mode="same")

    if mode == "interp" and half > 0:
        # Exact polynomial fit on left window [0 : W] and right window [n-W : n]
        t_win = np.arange(window_length, dtype=np.float64)
        V = np.vander(t_win, N=polyorder + 1, increasing=True)  # (W, p+1)
        pinv_V = np.linalg.pinv(V)  # (p+1, W)

        # Derivative evaluation matrix D_eval[pos, r] = (r! / (r-d)!) * pos^(r-d) / delta^d
        def _eval_deriv_matrix(positions: np.ndarray) -> np.ndarray:
            M = np.zeros((len(positions), polyorder + 1), dtype=np.float64)
            scale = 1.0 / (float(delta) ** deriv)
            for r in range(deriv, polyorder + 1):
                fac = math.factorial(r) / math.factorial(r - deriv)
                M[:, r] = fac * (positions ** (r - deriv)) * scale
            return M

        left_pos = np.arange(0, half, dtype=np.float64)
        right_pos = np.arange(window_length - half, window_length, dtype=np.float64)
        W_left = _eval_deriv_matrix(left_pos) @ pinv_V    # (half, W)
        W_right = _eval_deriv_matrix(right_pos) @ pinv_V  # (half, W)

        out[:half, :] = W_left @ x2[:window_length, :]
        out[n - half :, :] = W_right @ x2[n - window_length :, :]
    elif mode != "interp":
        raise ValueError(f"Unsupported savgol mode {mode!r}; use 'interp'.")

    return np.moveaxis(out.reshape(orig_shape), 0, axis)


# ===========================================================================
# 6. Butterworth IIR Filter Design & Zero-Phase filtfilt (Pad + Gustafsson)
# ===========================================================================
def butterworth_design(
    order: int,
    cutoff_hz: float,
    fs: float,
    btype: str = "low",
) -> Tuple[np.ndarray, np.ndarray]:
    """Design digital Butterworth IIR filter via analog prototype + bilinear transform.

    Supports arbitrary order (including order=3) and btype in {'low', 'high'}.
    Matches `scipy.signal.butter(order, cutoff_hz, btype=btype, fs=fs)` to ~1e-15.
    """
    if order < 1:
        raise ValueError("Filter order must be >= 1")
    nyq = 0.5 * float(fs)
    if not (0.0 < cutoff_hz < nyq):
        raise ValueError(f"cutoff_hz ({cutoff_hz}) must lie in (0, fs/2={nyq})")

    # 1. Normalized analog low-pass Butterworth prototype poles on left half unit circle
    k = np.arange(1, order + 1, dtype=np.float64)
    p_analog = np.exp(1j * np.pi * (2.0 * k + order - 1.0) / (2.0 * order))

    # 2. Prewarping: K = tan(pi * fc / fs)
    K = math.tan(math.pi * float(cutoff_hz) / float(fs))

    btype_l = btype.strip().lower()
    if btype_l in {"low", "lowpass", "lp"}:
        # s / Omega_c = (1/K) * (z - 1)/(z + 1) = p_k  =>  z_k = (1 + K*p_k)/(1 - K*p_k)
        z_poles = (1.0 + K * p_analog) / (1.0 - K * p_analog)
        z_zeros = -np.ones(order, dtype=np.complex128)
        b_raw = np.real(np.poly(z_zeros))
        a = np.real(np.poly(z_poles))
        # Normalize DC gain H(z=1) = 1
        gain = float(np.sum(a) / np.sum(b_raw))
        b = b_raw * gain
    elif btype_l in {"high", "highpass", "hp"}:
        # Omega_c / s = K * (z + 1)/(z - 1) = p_k  =>  z_k = (p_k + K)/(p_k - K)
        z_poles = (p_analog + K) / (p_analog - K)
        z_zeros = np.ones(order, dtype=np.complex128)
        b_raw = np.real(np.poly(z_zeros))
        a = np.real(np.poly(z_poles))
        # Normalize Nyquist gain H(z=-1) = 1
        alt = (-1.0) ** np.arange(len(a), dtype=np.float64)
        gain = float(np.dot(a, alt) / np.dot(b_raw, alt))
        b = b_raw * gain
    else:
        raise ValueError(f"Unsupported btype {btype!r}; use 'low' or 'high'.")

    # Ensure a[0] == 1.0
    b = b / a[0]
    a = a / a[0]
    return np.ascontiguousarray(b, dtype=np.float64), np.ascontiguousarray(a, dtype=np.float64)


def _pad_ba(b: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    b = np.asarray(b, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    if a[0] == 0.0:
        raise ValueError("a[0] cannot be zero")
    b = b / a[0]
    a = a / a[0]
    n = max(len(b), len(a))
    if len(b) < n:
        b = np.concatenate([b, np.zeros(n - len(b), dtype=np.float64)])
    if len(a) < n:
        a = np.concatenate([a, np.zeros(n - len(a), dtype=np.float64)])
    return b, a


def lfilter_zi_step(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Compute step-response steady-state initial state for Direct Form II Transposed.

    Solves (I - A) zi = b[1:] - a[1:] * b[0]. Matches `scipy.signal.lfilter_zi`.
    """
    b, a = _pad_ba(b, a)
    m = len(a) - 1
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    A = np.zeros((m, m), dtype=np.float64)
    A[:, 0] = -a[1:]
    if m > 1:
        A[:-1, 1:] = np.eye(m - 1, dtype=np.float64)
    rhs = b[1:] - a[1:] * b[0]
    return np.linalg.solve(np.eye(m, dtype=np.float64) - A, rhs)


def lfilter_1d(
    b: np.ndarray,
    a: np.ndarray,
    x: np.ndarray,
    zi: Optional[np.ndarray] = None,
    return_zf: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Direct Form II Transposed IIR/FIR digital filter along axis 0.

    Vectorized across trailing channel dimensions (handles (N,) or (N, C) in one pass).
    Matches `scipy.signal.lfilter`.
    """
    b, a = _pad_ba(b, a)
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x2 = arr[:, None] if is_1d else arr
    n, n_ch = x2.shape
    m = len(a) - 1

    if m == 0:
        y2 = b[0] * x2
        zf = np.zeros((0, n_ch), dtype=np.float64)
        out = y2[:, 0] if is_1d else y2
        return (out, zf[:, 0] if is_1d else zf) if return_zf else out

    if zi is None:
        z = np.zeros((m, n_ch), dtype=np.float64)
    else:
        zi_arr = np.asarray(zi, dtype=np.float64)
        if zi_arr.ndim == 1:
            z = np.broadcast_to(zi_arr[:, None], (m, n_ch)).copy()
        else:
            z = zi_arr.copy()

    y2 = np.empty((n, n_ch), dtype=np.float64)
    b0 = b[0]
    for k in range(n):
        xk = x2[k]
        yk = b0 * xk + z[0]
        y2[k] = yk
        for j in range(m - 1):
            z[j] = b[j + 1] * xk - a[j + 1] * yk + z[j + 1]
        z[m - 1] = b[m] * xk - a[m] * yk

    out = y2[:, 0] if is_1d else y2
    if return_zf:
        return out, (z[:, 0] if is_1d else z)
    return out


def _estimate_irlen(b: np.ndarray, a: np.ndarray, eps: float = 1e-9, max_len: int = 8192) -> int:
    """Estimate effective impulse-response length where |h[n]| decays below `eps`."""
    imp = np.zeros(max_len, dtype=np.float64)
    imp[0] = 1.0
    h = lfilter_1d(b, a, imp)
    peak = float(np.max(np.abs(h)))
    if peak == 0.0:
        return len(a)
    above = np.flatnonzero(np.abs(h) > eps * peak)
    return int(above[-1] + 1) if len(above) > 0 else len(a)


def filtfilt_zero_phase(
    b: np.ndarray,
    a: np.ndarray,
    x: np.ndarray,
    method: str = "gust",
    padlen: Optional[int] = None,
    irlen: Optional[int] = None,
) -> np.ndarray:
    """Zero-phase forward-backward IIR filtering along axis 0.

    Methods:
      - 'gust': Exact Gustafsson (1996) optimal initial states (minimizing ||y_fb - y_bf||^2).
                Matches `scipy.signal.filtfilt(..., method='gust')`.
      - 'pad' : Odd-reflected boundary padding + step steady-state `lfilter_zi_step`.
                Matches `scipy.signal.filtfilt(..., method='pad')`.
    Accepts 1D (N,) or 2D (N, C) along axis 0.
    """
    b, a = _pad_ba(b, a)
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x2 = arr[:, None] if is_1d else arr
    n, n_ch = x2.shape
    m = len(a) - 1

    if method == "pad":
        edge = (3 * max(len(a), len(b))) if padlen is None else int(padlen)
        if edge >= n:
            raise ValueError(f"padlen ({edge}) must be less than signal length ({n})")
        zi = lfilter_zi_step(b, a)[:, None]  # (m, 1)

        if edge > 0:
            left = 2.0 * x2[0:1, :] - x2[edge:0:-1, :]
            right = 2.0 * x2[-1:, :] - x2[-2 : -edge - 2 : -1, :]
            ext = np.concatenate([left, x2, right], axis=0)
        else:
            ext = x2

        y_fwd = lfilter_1d(b, a, ext, zi=zi * ext[0:1, :])
        y_rev = y_fwd[::-1, :]
        y_bwd = lfilter_1d(b, a, y_rev, zi=zi * y_rev[0:1, :])
        out = y_bwd[::-1, :]
        if edge > 0:
            out = out[edge : edge + n, :]
        return out[:, 0] if is_1d else np.ascontiguousarray(out)

    if method == "gust":
        # Exact Gustafsson (1996) IEEE TSP 44(4):988-992 without N x N matrices:
        #   y_fb = P H P H x + (P H P O) z_f + (P O) z_b
        #   y_bf = H P H P x + O z_f + (H P O) z_b
        # Minimize ||y_fb - y_bf||_2^2 over [z_f; z_b] in R^{2m}.
        if m == 0:
            y = (b[0] * b[0]) * x2
            return y[:, 0] if is_1d else y

        # Use full signal length or truncated impulse horizon L (as in Gustafsson 1996)
        L = n if irlen is None else min(n, int(irlen))
        # Basis zero-input responses O: shape (L, m)
        zeros_L = np.zeros((L, m), dtype=np.float64)
        O = lfilter_1d(b, a, zeros_L, zi=np.eye(m, dtype=np.float64))  # (L, m)
        # Forward-backward observability: P H P O (backward zero-state filtering of O)
        PHPO = lfilter_1d(b, a, O[::-1, :])[::-1, :]  # (L, m)
        # Reversed observability and forward filtering of it: P O and H P O
        PO = O[::-1, :]  # (L, m)
        HPO = lfilter_1d(b, a, PO)  # (L, m)

        # Design matrix S = [PHPO - O, PO - HPO] of shape (L, 2m)
        S = np.concatenate([PHPO - O, PO - HPO], axis=1)  # (L, 2m)

        # Forward-backward and backward-forward zero-state responses of x2
        y_f0 = lfilter_1d(b, a, x2)
        y_fb0 = lfilter_1d(b, a, y_f0[::-1, :])[::-1, :]

        y_b0 = lfilter_1d(b, a, x2[::-1, :])[::-1, :]
        y_bf0 = lfilter_1d(b, a, y_b0)

        # Solve least squares for all channels simultaneously: S @ Z = y_bf0 - y_fb0
        if L == n:
            rhs = y_bf0 - y_fb0  # (n, n_ch)
            Z, _, _, _ = np.linalg.lstsq(S, rhs, rcond=None)  # (2m, n_ch)
        else:
            # Boundary-coupled solve using first L and last L samples (matching Gustafsson)
            rhs = y_bf0[:L, :] - y_fb0[:L, :]
            Z, _, _, _ = np.linalg.lstsq(S, rhs, rcond=None)

        z_f = Z[:m, :]  # (m, n_ch)
        z_b = Z[m:, :]  # (m, n_ch)

        # Final forward-backward pass with optimal initial states z_f, z_b
        y_fwd = lfilter_1d(b, a, x2, zi=z_f)
        y_bwd = lfilter_1d(b, a, y_fwd[::-1, :], zi=z_b)[::-1, :]
        return y_bwd[:, 0] if is_1d else np.ascontiguousarray(y_bwd)

    raise ValueError(f"Unsupported filtfilt method {method!r}; use 'gust' or 'pad'.")


# ===========================================================================
# 7. Median Filter (Pure NumPy, for UCI 308 Spike Removal)
# ===========================================================================
def median_filter_1d(
    x: np.ndarray,
    kernel_size: int = 5,
    pad_mode: str = "edge",
    axis: int = -1,
) -> np.ndarray:
    """1D sliding median filter along `axis` (pure NumPy)."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be positive odd integer, got {kernel_size}")
    if kernel_size == 1:
        return np.asarray(x, dtype=np.float64).copy()

    arr = np.asarray(x, dtype=np.float64)
    moved = np.moveaxis(arr, axis, -1)
    pad = (kernel_size - 1) // 2

    pad_width = [(0, 0)] * moved.ndim
    pad_width[-1] = (pad, pad)
    if pad_mode == "zero":
        padded = np.pad(moved, pad_width, mode="constant", constant_values=0.0)
    elif pad_mode in {"edge", "reflect", "symmetric"}:
        padded = np.pad(moved, pad_width, mode=pad_mode)
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode!r}")

    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel_size, axis=-1)
    out = np.median(windows, axis=-1)
    return np.moveaxis(out, -1, axis)


# ===========================================================================
# 8. Mandatory SciPy Verification Suite (SciPy used ONLY here!)
# ===========================================================================
def verify_all_against_scipy(seed: int = 2026) -> Dict[str, Any]:
    """Verify every custom algorithm in `src/dsp_core.py` against SciPy.

    SciPy is imported strictly inside this function for verification only.
    Returns dictionary of maximum absolute and relative errors.
    """
    from scipy import signal as sp_sig
    from scipy import special as sp_spec

    rng = np.random.default_rng(seed)
    report: Dict[str, Any] = {}

    # 1. Bessel I0 & Kaiser/Hann windows
    xv = np.linspace(0.0, 15.0, 500)
    err_i0 = float(np.max(np.abs(bessel_i0(xv) - sp_spec.i0(xv))))
    err_kaiser = float(np.max(np.abs(kaiser_window(161, 8.6, sym=True) - sp_sig.windows.kaiser(161, 8.6, sym=True))))
    err_hann = float(np.max(np.abs(hann_window(1024, sym=False) - sp_sig.windows.hann(1024, sym=False))))
    report["windows"] = {
        "bessel_i0_max_abs_err": err_i0,
        "kaiser_161_max_abs_err": err_kaiser,
        "hann_1024_max_abs_err": err_hann,
    }

    # 2. Convolution & Cross-correlation
    sig_a = rng.standard_normal(10000)
    ker_b = rng.standard_normal(161)
    err_conv_same = float(np.max(np.abs(convolve_1d(sig_a, ker_b, mode="same") - sp_sig.convolve(sig_a, ker_b, mode="same"))))
    err_conv_full = float(np.max(np.abs(convolve_1d(sig_a[:500], ker_b, mode="full") - sp_sig.convolve(sig_a[:500], ker_b, mode="full"))))
    sig_x = rng.standard_normal(2000)
    sig_y = np.roll(sig_x, 17)
    err_xcorr = float(np.max(np.abs(correlate_1d(sig_y, sig_x, mode="full") - sp_sig.correlate(sig_y, sig_x, mode="full"))))
    lag_res = estimate_lag_xcorr(sig_x, sig_y, fs=1.0, max_lag_s=50.0)
    report["convolution_and_xcorr"] = {
        "convolve_same_max_abs_err": err_conv_same,
        "convolve_full_max_abs_err": err_conv_full,
        "correlate_full_max_abs_err": err_xcorr,
        "lag_recovery_true_17_est": lag_res["lag_s"],
    }

    # 3. FIR Window Design & Frequency Response (Stage 1 & Stage 2)
    b1_own = design_fir_lowpass(161, 3.0, fs=100.0, window="kaiser", kaiser_beta=8.6)
    b1_sp = sp_sig.firwin(161, 3.0, fs=100.0, window=("kaiser", 8.6))
    b2_own = design_fir_lowpass(161, 0.30, fs=10.0, window="kaiser", kaiser_beta=8.6)
    b2_sp = sp_sig.firwin(161, 0.30, fs=10.0, window=("kaiser", 8.6))
    f1_own, H1_own = freq_response(b1_own, fs=100.0, worN=2048)
    f1_sp, H1_sp = sp_sig.freqz(b1_sp, worN=2048, fs=100.0)
    report["fir_design"] = {
        "stage1_taps_max_abs_err": float(np.max(np.abs(b1_own - b1_sp))),
        "stage2_taps_max_abs_err": float(np.max(np.abs(b2_own - b2_sp))),
        "freqz_mag_max_abs_err": float(np.max(np.abs(np.abs(H1_own) - np.abs(H1_sp)))),
    }

    # 4. Two-stage Decimation vs SciPy on realistic low-freq + 40 Hz interference signal
    t_syn = np.arange(0, 600.0, 0.01)  # 60,000 samples @ 100 Hz
    x_low_true = (
        1500.0
        + 400.0 * np.sin(2.0 * np.pi * 0.01 * t_syn)
        + 120.0 * np.cos(2.0 * np.pi * 0.03 * t_syn + 0.4)
    )
    x_syn = x_low_true + 15.0 * np.sin(2.0 * np.pi * 40.0 * t_syn)  # 40 Hz interference line
    x_true_1hz = x_low_true[::100]

    # (a) Exact same-kernel engine check vs scipy.signal.convolve (same odd-reflected padding)
    M1 = (len(b1_own) - 1) // 2
    x_pad = np.concatenate([2.0 * x_syn[0] - x_syn[M1:0:-1], x_syn, 2.0 * x_syn[-1] - x_syn[-2 : -M1 - 2 : -1]])
    y_s1_own = apply_fir_zero_phase(x_syn, b1_own)
    y_s1_sp_same_kernel = sp_sig.convolve(x_pad, b1_sp, mode="same")[M1 : M1 + len(x_syn)]
    err_same_kernel = float(np.max(np.abs(y_s1_own - y_s1_sp_same_kernel)))

    # (b) Two-stage decimation vs ground-truth & vs scipy.signal.decimate(ftype='fir', zero_phase=True)
    y_own, dec_info = decimate_two_stage(x_syn, return_info=True)
    y_sp_s1 = sp_sig.decimate(x_syn, 10, ftype="fir", zero_phase=True)
    y_sp = sp_sig.decimate(y_sp_s1, 10, ftype="fir", zero_phase=True)
    sl = slice(20, -20)  # interior away from SciPy's zero-padded edge drop
    report["decimation_synthetic"] = {
        "same_kernel_fir_engine_max_abs_err": err_same_kernel,
        "own_vs_true_lowfreq_interior_max_abs_err": float(np.max(np.abs(y_own[sl] - x_true_1hz[sl]))),
        "scipy_fir_vs_true_lowfreq_interior_max_abs_err": float(np.max(np.abs(y_sp[sl] - x_true_1hz[sl]))),
        "own_vs_scipy_decimate_interior_max_abs_err": float(np.max(np.abs(y_own[sl] - y_sp[sl]))),
        "own_vs_scipy_decimate_interior_rmse": float(np.sqrt(np.mean((y_own[sl] - y_sp[sl]) ** 2))),
        "stage1_worst_stopband_db": dec_info["stage1"]["worst_stopband_db"],
        "stage2_worst_stopband_db": dec_info["stage2"]["worst_stopband_db"],
    }

    # 5. Savitzky-Golay (deriv=0 & deriv=1, windows 11 & 31)
    t_sg = np.arange(500, dtype=np.float64)
    x_sg = np.sin(0.05 * t_sg) + 0.05 * rng.standard_normal(500)
    sg_errs: Dict[str, float] = {}
    for wlen in (11, 31):
        for drv in (0, 1):
            c_own = savgol_coeffs(wlen, 3, deriv=drv, delta=1.0, use="conv")
            c_sp = sp_sig.savgol_coeffs(wlen, 3, deriv=drv, delta=1.0, use="conv")
            y_sg_own = savgol_filter(x_sg, wlen, 3, deriv=drv, delta=1.0, mode="interp")
            y_sg_sp = sp_sig.savgol_filter(x_sg, wlen, 3, deriv=drv, delta=1.0, mode="interp")
            sg_errs[f"w{wlen}_d{drv}_coeffs_max_abs_err"] = float(np.max(np.abs(c_own - c_sp)))
            sg_errs[f"w{wlen}_d{drv}_signal_max_abs_err"] = float(np.max(np.abs(y_sg_own - y_sg_sp)))
    report["savgol"] = sg_errs

    # 6. FFT / DFT & Welch PSD
    x_fft = rng.standard_normal(2048)
    err_radix2 = float(np.max(np.abs(fft_radix2(x_fft) - np.fft.fft(x_fft))))
    x_nonpow2 = rng.standard_normal(375)
    err_dft_direct = float(np.max(np.abs(dft_direct(x_nonpow2, one_sided=True) - np.fft.rfft(x_nonpow2))))

    x_w = rng.standard_normal(50000) + 2.0 * np.sin(2.0 * np.pi * 0.25 * np.arange(50000) / 100.0)
    fw_own, pw_own = welch_psd(x_w, fs=100.0, nperseg=4096, noverlap=2048, window="hann", detrend="constant")
    fw_sp, pw_sp = sp_sig.welch(x_w, fs=100.0, nperseg=4096, noverlap=2048, window="hann", detrend="constant")
    report["dft_and_welch"] = {
        "fft_radix2_2048_max_abs_err": err_radix2,
        "dft_direct_375_max_abs_err": err_dft_direct,
        "welch_freqs_max_abs_err": float(np.max(np.abs(fw_own - fw_sp))),
        "welch_psd_max_abs_err": float(np.max(np.abs(pw_own - pw_sp))),
        "welch_psd_max_rel_err": float(np.max(np.abs(pw_own - pw_sp) / np.maximum(pw_sp, 1e-30))),
    }

    # 7. Butterworth order 3 (0.01 Hz LP & 0.07 Hz HP @ 25 Hz) + lfilter + filtfilt (pad & gust)
    t_b = np.arange(7500, dtype=np.float64) / 25.0
    x_b = (
        1.2 * (1.0 - np.exp(-t_b / 40.0))
        + 0.08 * np.sin(2.0 * np.pi * 0.075 * t_b)
        + 0.005 * rng.standard_normal(7500)
    )
    butter_rep: Dict[str, Any] = {}
    for label, fc, btype in [("lp_0p01hz", 0.01, "low"), ("hp_0p07hz", 0.07, "high")]:
        b_own, a_own = butterworth_design(3, fc, fs=25.0, btype=btype)
        b_sp, a_sp = sp_sig.butter(3, fc, btype=btype, fs=25.0)
        zi_own = lfilter_zi_step(b_own, a_own)
        zi_sp = sp_sig.lfilter_zi(b_sp, a_sp)
        lf_own = lfilter_1d(b_own, a_own, x_b, zi=zi_own * x_b[0])
        lf_sp, _ = sp_sig.lfilter(b_sp, a_sp, x_b, zi=zi_sp * x_b[0])
        ff_pad_own = filtfilt_zero_phase(b_own, a_own, x_b, method="pad")
        ff_pad_sp = sp_sig.filtfilt(b_sp, a_sp, x_b, method="pad")
        ff_gust_own = filtfilt_zero_phase(b_own, a_own, x_b, method="gust")
        ff_gust_sp = sp_sig.filtfilt(b_sp, a_sp, x_b, method="gust")
        butter_rep[label] = {
            "b_max_abs_err": float(np.max(np.abs(b_own - b_sp))),
            "a_max_abs_err": float(np.max(np.abs(a_own - a_sp))),
            "zi_max_abs_err": float(np.max(np.abs(zi_own - zi_sp))),
            "lfilter_max_abs_err": float(np.max(np.abs(lf_own - lf_sp))),
            "filtfilt_pad_max_abs_err": float(np.max(np.abs(ff_pad_own - ff_pad_sp))),
            "filtfilt_gust_max_abs_err": float(np.max(np.abs(ff_gust_own - ff_gust_sp))),
        }
    report["butterworth_and_filtfilt"] = butter_rep

    # 8. Median Filter
    x_med = x_b.copy()
    x_med[[100, 2000, 5000]] += 10.0  # synthetic spikes
    med_own = median_filter_1d(x_med, kernel_size=5, pad_mode="zero")
    med_sp = sp_sig.medfilt(x_med, kernel_size=5)
    report["median_filter"] = {
        "medfilt_k5_max_abs_err": float(np.max(np.abs(med_own - med_sp))),
    }

    return report


if __name__ == "__main__":
    import json

    res = verify_all_against_scipy()
    print(json.dumps(res, indent=2))
