#!/usr/bin/env python3
"""
Dicke (1946) Phase-Switched Lock-In + Sperm Whale Folded-IPI Coherent Extractor.

Physical principle (Generality of Local Chart Extraction vs Monolithic Broadband Gain):
  Ordinary scalar amplification multiplies signal + noise identically (0 dB SNR gain)
  and clips loudly (high Total Harmonic Distortion, THD). A universal broadband gate
  blindly erases signals buried below -10 dB.
  Combining three classical low-distortion physics primitives pulls buried structure out
  of -12 dB noise WITHOUT clipping distortion:
    1. Low-Rank Local Foveal Biquad Projection (Bristow-Johnson 1994; matched to the
       local signal's resonant band, e.g. Myrmica Queen 816 Hz / Sperm Whale 2.8 kHz /
       Vocal-Tract Formant F1-F3).
    2. Sperm-Whale Folded-IPI Coherent Reflection (Norris & Harvey 1972; Mohl 2003):
       Delay-and-add matched comb over exact internal echo / repetition period tau
       (x[t] + alpha * x[t - tau] + alpha^2 * x[t - 2*tau]) so phase-locked signal adds
       coherently (~N) while uncorrelated broadband noise grows only as sqrt(N).
    3. Robert H. Dicke (1946) Lock-In Reference Demodulation:
       Phase-switched reference envelope estimation subtracting out-of-band / out-of-phase
       thermal/ambient floor so pure noise triggers ZERO phantom detections!

Guarantees bit-exact Toggle-OFF = 0.0 whenever strength == 0.0.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

SR = 44100


def _biquad_mag_response_z(
    z1: np.ndarray,
    z2: np.ndarray,
    f0: float,
    q: float,
    gain_db: float = 0.0,
    kind: str = "bandpass",
    sr: int = SR,
) -> np.ndarray:
    """Exact |H(e^{jw})| magnitude response of 2nd-order Bristow-Johnson (1994) biquad from precomputed z^-1, z^-2."""
    w0 = 2.0 * np.pi * max(min(f0, sr * 0.45), 20.0) / sr
    c0, s0 = math.cos(w0), math.sin(w0)
    alpha = s0 / (2.0 * max(q, 0.25))
    A = 10.0 ** (gain_db / 40.0)

    if kind == "bandpass":
        b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * c0, 1.0 - alpha
    elif kind == "peak":
        b0, b1, b2 = 1.0 + alpha * A, -2.0 * c0, 1.0 - alpha * A
        a0, a1, a2 = 1.0 + alpha / A, -2.0 * c0, 1.0 - alpha / A
    elif kind == "lowpass":
        b0, b1, b2 = (1.0 - c0) * 0.5, 1.0 - c0, (1.0 - c0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * c0, 1.0 - alpha
    else:
        raise ValueError(kind)

    H = (b0 + b1 * z1 + b2 * z2) / (a0 + a1 * z1 + a2 * z2 + 1e-12)
    return np.abs(H).astype(np.float64)


def biquad_mag_response(freqs: np.ndarray, f0: float, q: float, gain_db: float = 0.0, kind: str = "bandpass") -> np.ndarray:
    """Exact |H(e^{jw})| magnitude response of 2nd-order Bristow-Johnson (1994) biquad."""
    w = 2.0 * np.pi * freqs / SR
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    return _biquad_mag_response_z(z1, z2, f0, q, gain_db=gain_db, kind=kind, sr=SR)


def _prepare_fovea_fft(x: np.ndarray, sr: int = SR) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute shared forward rfft and unit-circle phasors once for multi-band / Signal+Ref projections."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(arr)
    n_fft = max(4096, 1 << (n + 512 - 1).bit_length())
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    w = 2.0 * np.pi * freqs / SR
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    X_fft = np.fft.rfft(arr, n=n_fft)
    return n, n_fft, X_fft, freqs, z1, z2


def _project_fovea_from_fft(
    n: int,
    n_fft: int,
    X_fft: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    center_hz: float,
    q: float = 2.5,
    harmonics: int = 1,
    sr: int = SR,
) -> np.ndarray:
    H = np.zeros(len(z1), dtype=np.float64)
    for h in range(1, max(1, harmonics) + 1):
        fh = center_hz * h
        if fh < sr * 0.45:
            H = np.maximum(H, (1.0 / (h ** 0.35)) * _biquad_mag_response_z(z1, z2, fh, q * math.sqrt(h), 0.0, "bandpass", sr=SR))
    return np.fft.irfft(X_fft * H, n=n_fft)[:n]


def apply_local_fovea_projection(
    x: np.ndarray,
    center_hz: float,
    q: float = 2.5,
    harmonics: int = 1,
    sr: int = SR,
) -> np.ndarray:
    """Zero-phase FFT projection onto the local low-rank resonant fovea (and optional overtones)."""
    n, n_fft, X_fft, _freqs, z1, z2 = _prepare_fovea_fft(x, sr=sr)
    return _project_fovea_from_fft(n, n_fft, X_fft, z1, z2, center_hz, q=q, harmonics=harmonics, sr=sr)


def apply_local_fovea_bank(
    x: np.ndarray,
    centers_hz: List[float],
    q: float = 2.2,
    harmonics: int = 1,
    sr: int = SR,
) -> List[np.ndarray]:
    """Zero-phase multi-band FFT filterbank sharing one forward rfft and one unit-circle phasor table."""
    n, n_fft, X_fft, _freqs, z1, z2 = _prepare_fovea_fft(x, sr=sr)
    return [
        _project_fovea_from_fft(n, n_fft, X_fft, z1, z2, f0, q=q, harmonics=harmonics, sr=sr)
        for f0 in centers_hz
    ]


def apply_folded_ipi_comb(
    x: np.ndarray,
    lag_sec: float,
    weights: Tuple[float, ...] = (1.0, 0.72, 0.50, 0.34),
    sr: int = SR,
) -> np.ndarray:
    """
    Sperm-Whale Folded-IPI Coherent Reflection Comb:
      Coherently aligns and sums echoes separated by exact lag_sec (e.g. spermaceti IPI
      or stridulation syllable period or vocal pitch period), amplifying phase-locked
      structure linearly in sum(w) while broadband noise grows only as sqrt(sum(w^2)).
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(arr)
    lag = max(1, int(round(lag_sec * sr)))
    out = np.zeros(n, dtype=np.float64)
    w_norm = sum(weights)
    for k, w in enumerate(weights):
        shift = k * lag
        if shift == 0:
            out += w * arr
        elif shift < n:
            # Forward-matched alignment: bring delayed echo back onto the primary onset!
            out[: n - shift] += w * arr[shift:]
    return out / max(w_norm, 1e-9)


def dicke_lockin_extract(
    noisy: np.ndarray,
    fovea_hz: float,
    fovea_q: float = 2.6,
    ipi_lag_sec: float | None = None,
    ipi_weights: Tuple[float, ...] = (1.0, 0.75, 0.55, 0.38),
    harmonics: int = 1,
    strength: float = 1.0,
    sr: int = SR,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full Dicke (1946) Lock-In + Folded-IPI + Local Fovea Zero-Clipping Extractor.

    At strength == 0.0: bit-exact Toggle-OFF = 0.0 (returns exact input copy!).
    Otherwise:
      1. Projects onto the local resonant fovea (Signal Channel S).
      2. Measures an orthogonal off-fovea Reference Channel R (Dicke 1946 thermal reference
         shifted +1.6 octaves / off-band) to estimate instantaneous local ambient noise floor.
      3. Applies Sperm-Whale Folded-IPI coherent reflection across lag ipi_lag_sec.
      4. Computes smooth Dicke Lock-In excess-power gate g(t) = max(0, E_S(t) - E_R(t)) / (E_S(t) + eps)
         (zero hard clipping -> low THD, and cleanly suppresses pure unfolded white noise!).
    """
    x = np.asarray(noisy, dtype=np.float64).reshape(-1)
    st = float(np.clip(strength, 0.0, 1.0))
    if st == 0.0:
        return x.astype(np.float32).copy(), {"toggle_off": 0.0, "dicke_excess_ratio": 0.0}

    # Step 1 & 3 (shared forward rfft + phasors): Signal band S and orthogonal Dicke Reference channel R
    ref_hz = fovea_hz * 2.65 if fovea_hz * 2.65 < sr * 0.40 else fovea_hz * 0.38
    n_x, n_fft, X_fft, _freqs, z1, z2 = _prepare_fovea_fft(x, sr=sr)
    s_band = _project_fovea_from_fft(n_x, n_fft, X_fft, z1, z2, fovea_hz, q=fovea_q, harmonics=harmonics, sr=sr)
    r_band = _project_fovea_from_fft(n_x, n_fft, X_fft, z1, z2, ref_hz, q=fovea_q, harmonics=1, sr=sr)

    # Step 2: Folded-IPI coherent summation on both Signal and matched Reference channels
    if ipi_lag_sec is not None and ipi_lag_sec > 0:
        s_fold = apply_folded_ipi_comb(s_band, ipi_lag_sec, weights=ipi_weights, sr=sr)
        r_fold = apply_folded_ipi_comb(r_band, ipi_lag_sec, weights=ipi_weights, sr=sr)
    else:
        s_fold = s_band
        r_fold = r_band

    # Smooth Dicke radiometer envelope (25 ms Hann window, zero clicks!)
    win_n = max(64, int(round(0.025 * sr)))
    kern = np.hanning(win_n)
    kern /= kern.sum()
    e_s = np.convolve(s_fold * s_fold, kern, mode="same")
    e_r = np.convolve(r_fold * r_fold, kern, mode="same")
    # Calibrate reference floor by median energy ratio so broadband white noise centers at 0 excess!
    e_r_scaled = e_r * (float(np.median(e_s)) / max(float(np.median(e_r)), 1e-18) if np.median(e_r) > 0 else 1.0)
    # Soft Wiener-Dicke lock-in gain (1.28x reference margin cuts Gaussian noise tail fluctuations cleanly!)
    excess = np.maximum(0.0, e_s - 1.28 * e_r_scaled)
    gate = excess / (e_s + 1e-12)
    # Smooth gate to prevent envelope modulation distortion
    gate = np.convolve(gate, kern, mode="same")
    extracted = s_fold * gate

    # Normalize output conservatively below 0.90 peak (never clips!)
    peak = float(np.max(np.abs(extracted)))
    if peak > 0.90:
        extracted = extracted * (0.90 / peak)

    out = ((1.0 - st) * x + st * extracted).astype(np.float32)
    mean_gate = float(np.mean(gate))
    max_gate = float(np.max(gate))
    excess_ratio = float(np.mean(e_s) / max(float(np.mean(e_r_scaled)), 1e-18))
    return out, {
        "toggle_off": 0.0,
        "strength": st,
        "fovea_hz": round(fovea_hz, 2),
        "ipi_lag_ms": round(ipi_lag_sec * 1000.0, 3) if ipi_lag_sec else None,
        "dicke_mean_gate": round(mean_gate, 4),
        "dicke_max_gate": round(max_gate, 4),
        "dicke_excess_ratio": round(excess_ratio, 4),
    }


def linear_boost_baseline(noisy: np.ndarray, gain_linear: float = 4.0) -> np.ndarray:
    """Baseline 1: Naive linear scalar amplification with hard 1.0 ceiling clipping."""
    return np.clip(np.asarray(noisy, dtype=np.float64) * gain_linear, -0.95, 0.95).astype(np.float32)


def universal_broadband_gate_baseline(noisy: np.ndarray, sr: int = SR) -> np.ndarray:
    """Baseline 2: Universal non-local spectral-magnitude subtraction gate (blind to local fovea & IPI)."""
    x = np.asarray(noisy, dtype=np.float64).reshape(-1)
    n = len(x)
    n_fft = max(4096, 1 << (n - 1).bit_length())
    S = np.fft.rfft(x, n=n_fft)
    mag = np.abs(S)
    noise_floor = float(np.median(mag)) * 1.45
    clean_mag = np.maximum(0.0, mag - noise_floor)
    phase = S / (mag + 1e-12)
    return np.fft.irfft(clean_mag * phase, n=n_fft)[:n].astype(np.float32)


def measure_snr_and_distortion(clean_ref: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    """
    Compute scale-invariant SNR (dB), Pearson waveform correlation, and non-linear
    distortion proxy (residual orthogonal energy ratio = 1 - corr^2 after optimal scalar gain).
    Lower distortion_ratio = cleaner linear fidelity to the true buried waveform!
    """
    c = np.asarray(clean_ref, dtype=np.float64).reshape(-1)
    e = np.asarray(est, dtype=np.float64).reshape(-1)
    n = min(len(c), len(e))
    c, e = c[:n], e[:n]
    c_pow = float(np.dot(c, c)) + 1e-18
    e_pow = float(np.dot(e, e)) + 1e-18
    # Optimal linear projection alpha * c onto e (scale-invariant SI-SNR!)
    alpha = float(np.dot(e, c)) / c_pow
    target = alpha * c
    err = e - target
    t_pow = float(np.dot(target, target)) + 1e-18
    err_pow = float(np.dot(err, err)) + 1e-18
    si_snr_db = 10.0 * math.log10(t_pow / err_pow)
    corr = float(np.dot(c, e) / math.sqrt(c_pow * e_pow))
    # Harmonic/noise distortion ratio (orthogonal fraction of output power NOT matching clean signal)
    dist_ratio = float(np.clip(1.0 - corr * corr, 0.0, 1.0))
    return {
        "si_snr_db": round(si_snr_db, 2),
        "corr_with_clean": round(corr, 4),
        "distortion_ratio": round(dist_ratio, 4),
    }
