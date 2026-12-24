#!/usr/bin/env python3
"""
Blind 3D Product-Subspace Atlas Sieve (DFI-T6) for Realistic Ocean Hydrophones:
    Subspace Atlas A = (Local Frequency Band f_j  x  Micro-Delay tau_IPI in [1.8, 8.5] ms  x  Macro-Rhythm dt_ICI in [120, 1100] ms)

Zero oracle frequency, zero oracle IPI, and zero oracle ICI are provided.
Separates three physically overlapping ocean regimes blindly:
  1. Colored shipping noise (1/f^2): trapped in low-f (< 500 Hz), Gaussian kurtosis (~3), zero IPI, zero ICI.
  2. Snapping shrimp cavitation pops: high-f & high-kurtosis, but single-spike tau_IPI = 0 and Poisson-random ICI.
  3. Sperm whale clicks:
       - On-axis: distinct occupied cell in BOTH (f_j, tau_IPI in [2, 8] ms) AND (f_j, dt_ICI).
       - Severely off-axis (smeared IPI): honest physical collapse of tau_IPI -> rescued cleanly by
         the 3rd orthogonal subspace axis (f_j, dt_ICI) while Poisson snapping shrimp remain rejected.

Prior art credited: Norris & Harvey (1972), Gordon (1991), Mohl et al. (2003), Teloni/Zimmer/Madsen/Johnson/Beslin/Nosal/Miller (PAMGuard),
North (1943) matched filtering, and Dicke (1946) phase-switched lock-in radiometry.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .core import SR, apply_local_fovea_bank, apply_local_fovea_projection, dicke_lockin_extract

SUBSPACE_BANDS_HZ = [180.0, 420.0, 950.0, 1800.0, 2900.0, 4600.0, 7200.0, 11000.0]


def analytic_envelope(x: np.ndarray) -> np.ndarray:
    """Exact FFT Hilbert analytic envelope |x + i H(x)| using real-input rfft (half forward FFT cost)."""
    n = len(x)
    n_fft = 1 << (n - 1).bit_length()
    Xr = np.fft.rfft(x, n=n_fft)
    Z = np.zeros(n_fft, dtype=np.complex128)
    Z[0] = Xr[0]
    if n_fft % 2 == 0:
        half = n_fft // 2
        Z[1:half] = 2.0 * Xr[1:half]
        Z[half] = Xr[half]
    else:
        half = (n_fft + 1) // 2
        Z[1:half] = 2.0 * Xr[1:half]
    return np.abs(np.fft.ifft(Z, n=n_fft)[:n])


def normalized_autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    n = len(y)
    n_fft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(y, n=n_fft)
    ac = np.fft.irfft(F * np.conj(F), n=n_fft)[: max_lag + 1]
    return ac / (float(ac[0]) + 1e-18)


def find_interior_prominent_peak(seg: np.ndarray, min_half_width: int = 4) -> Tuple[int, float, float]:
    """Return (idx, peak_val, prominence) for the highest true interior local maximum in O(m) via prefix/suffix mins."""
    m = len(seg)
    if m < 2 * min_half_width + 3:
        return -1, 0.0, 0.0
    prefix_min = np.minimum.accumulate(seg)
    suffix_min = np.minimum.accumulate(seg[::-1])[::-1]
    mid = seg[min_half_width : m - min_half_width]
    cand_rel = np.flatnonzero((mid > seg[min_half_width - 1 : m - min_half_width - 1]) & (mid >= seg[min_half_width + 1 : m - min_half_width + 1]))
    best_i, best_val, best_prom = -1, 0.0, 0.0
    for rel in cand_rel:
        i = int(rel) + min_half_width
        v = float(seg[i])
        if v < float(np.max(seg[i - min_half_width : i + min_half_width + 1])) - 1e-12:
            continue
        prom = v - max(float(prefix_min[i - 1]), float(suffix_min[i + 1]))
        if prom > best_prom:
            best_i, best_val, best_prom = i, v, prom
    return best_i, best_val, best_prom


def blind_subspace_scan(
    x: np.ndarray,
    sr: int = SR,
    bands_hz: List[float] = SUBSPACE_BANDS_HZ,
    ipi_min_ms: float = 1.8,
    ipi_max_ms: float = 8.5,
    ici_min_ms: float = 120.0,
    ici_max_ms: float = 1100.0,
    ipi_score_thresh: float = 0.85,
    ici_score_thresh: float = 0.52,
) -> Dict[str, object]:
    """
    100% blind 3D subspace sieve over (f_j x tau_IPI x dt_ICI).
    Thresholds calibrated above 10-seed shipping+shrimp null maxima (ipi null max 0.679, ici null max 0.465).
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(arr)
    lag_min = int(round(ipi_min_ms * 1e-3 * sr))
    lag_max = int(round(ipi_max_ms * 1e-3 * sr))
    ref_lo = int(round(12.0 * 1e-3 * sr))
    ref_hi = min(n // 2, int(round(25.0 * 1e-3 * sr)))

    hop = max(1, int(round(0.005 * sr)))
    ici_lag_min = max(2, int(round((ici_min_ms * 1e-3 * sr) / hop)))
    ici_lag_max = min((n // hop) // 2, int(round((ici_max_ms * 1e-3 * sr) / hop)))

    band_signals = apply_local_fovea_bank(arr, bands_hz, q=2.2, harmonics=1, sr=sr)
    tot_pow = sum(float(np.mean(y * y)) for y in band_signals) + 1e-18

    band_reports = []
    ici_consensus_curve = None
    ici_consensus_w = 0.0

    for f0, yb in zip(bands_hz, band_signals):
        bp = float(np.mean(yb * yb))
        energy_share = bp / tot_pow
        std = math.sqrt(bp) + 1e-12
        kurt = float(np.mean(((yb - np.mean(yb)) / std) ** 4))

        eff_lag_min = max(lag_min, int(round((3.5 / f0) * sr)))
        env = analytic_envelope(yb)
        env_med = float(np.median(env))
        env_mad = float(np.median(np.abs(env - env_med))) + 1e-12
        env_exc = np.maximum(0.0, env - (env_med + 1.5 * env_mad))

        if eff_lag_min < lag_max - 15 and float(np.sum(env_exc * env_exc)) > 1e-18:
            ac_env = normalized_autocorr(env_exc, max(lag_max + 10, ref_hi))
            scan_start = max(int(round(1.1 * 1e-3 * sr)), eff_lag_min - int(round(0.5 * 1e-3 * sr)))
            seg = ac_env[scan_start : lag_max + 1]
            sm_w = max(3, int(round(0.00025 * sr)))
            seg_sm = np.convolve(seg, np.ones(sm_w) / sm_w, mode="same")
            pk_i, peak_ac, prom = find_interior_prominent_peak(seg_sm, min_half_width=max(4, sm_w))
            if pk_i >= 0 and (scan_start + pk_i) >= eff_lag_min:
                best_lag = scan_start + pk_i
                ref_vals = ac_env[ref_lo:ref_hi] if ref_hi > ref_lo + 10 else seg_sm
                bg_std = float(np.std(ref_vals)) + 1e-6
                win_med = float(np.median(seg_sm))
                win_mad = float(np.median(np.abs(seg_sm - win_med))) * 1.4826 + 1e-6
                ipi_z_local = float(prom / win_mad)
                ipi_z_ref = float(prom / bg_std)
                ipi_score = float(min(ipi_z_local, ipi_z_ref) * prom)
                ac_wav = normalized_autocorr(yb * (env_exc > 0), best_lag + 8)
                rad = max(1, int(round(0.00015 * sr)))
                sub_w = ac_wav[max(1, best_lag - rad) : min(len(ac_wav), best_lag + rad + 1)]
                w_val = float(sub_w[int(np.argmax(np.abs(sub_w)))])
                ipi_polarity = 1.0 if w_val >= 0 else -1.0
            else:
                best_lag, peak_ac, prom, ipi_z_local, ipi_z_ref, ipi_score, ipi_polarity = lag_min, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
        else:
            best_lag, peak_ac, prom, ipi_z_local, ipi_z_ref, ipi_score, ipi_polarity = lag_min, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

        n_bins = n // hop
        if n_bins > ici_lag_max + 8:
            e_bins = env_exc[: n_bins * hop].reshape(n_bins, hop).max(axis=1)
            e_scale = float(np.percentile(e_bins, 88)) + 1e-12
            e_comp = np.log1p(e_bins / e_scale)
            if float(np.std(e_comp)) > 1e-9:
                ac_ici = normalized_autocorr(e_comp, ici_lag_max)
                seg_ici = ac_ici[ici_lag_min : ici_lag_max + 1]
                ici_best_idx = int(np.argmax(seg_ici))
                ici_best_lag_ms = (ici_lag_min + ici_best_idx) * hop / sr * 1000.0
                ici_peak = float(seg_ici[ici_best_idx])
                ici_med = float(np.median(seg_ici))
                ici_mad = float(np.median(np.abs(seg_ici - ici_med))) * 1.4826 + 1e-6
                ici_z = float((ici_peak - ici_med) / ici_mad)
                ici_score = float(ici_z * max(0.0, ici_peak - ici_med))
                if f0 >= 1500.0:
                    z_curve = (seg_ici - ici_med) / ici_mad
                    ici_consensus_curve = z_curve.copy() if ici_consensus_curve is None else (ici_consensus_curve + z_curve)
                    ici_consensus_w += 1.0
            else:
                ici_best_lag_ms, ici_peak, ici_z, ici_score = 0.0, 0.0, 0.0, 0.0
        else:
            ici_best_lag_ms, ici_peak, ici_z, ici_score = 0.0, 0.0, 0.0, 0.0

        band_reports.append({
            "f_hz": f0,
            "energy_share": round(energy_share, 4),
            "kurtosis": round(kurt, 2),
            "ipi_hat_ms": round(best_lag / sr * 1000.0, 3),
            "ipi_peak_ac": round(peak_ac, 4),
            "ipi_prom": round(prom, 4),
            "ipi_z_local": round(ipi_z_local, 2),
            "ipi_score": round(ipi_score, 3),
            "ipi_polarity": ipi_polarity,
            "ici_hat_ms": round(ici_best_lag_ms, 1),
            "ici_peak_ac": round(ici_peak, 4),
            "ici_z": round(ici_z, 2),
            "ici_score": round(ici_score, 3),
        })

    hi_bands = [b for b in band_reports if b["f_hz"] >= 900.0]
    best_ipi_band = max(hi_bands, key=lambda b: b["ipi_score"])
    best_ici_band = max(hi_bands, key=lambda b: b["ici_score"])

    cons_ici_ms, cons_ici_z = None, 0.0
    if ici_consensus_curve is not None and ici_consensus_w > 0:
        avg_z = ici_consensus_curve / ici_consensus_w
        ci = int(np.argmax(avg_z))
        cons_ici_z = float(avg_z[ci])
        cons_ici_ms = round((ici_lag_min + ci) * hop / sr * 1000.0, 1)

    ipi_locked = (
        best_ipi_band["ipi_score"] >= ipi_score_thresh
        and best_ipi_band["ipi_z_local"] >= 4.0
        and best_ipi_band["ipi_prom"] >= 0.06
    )
    ici_locked = (
        best_ici_band["ici_score"] >= ici_score_thresh
        and best_ici_band["ici_z"] >= 3.8
        and best_ici_band["ici_peak_ac"] >= 0.12
    )

    if ipi_locked and ici_locked:
        regime = "BLIND_WHALE_JOINT_IPI_ICI_LOCKED"
        selected = best_ici_band if best_ici_band["energy_share"] >= best_ipi_band["energy_share"] else best_ipi_band
    elif ipi_locked:
        regime = "BLIND_WHALE_IPI_SUBSPACE_LOCKED"
        selected = best_ipi_band
    elif ici_locked:
        regime = "BLIND_OFFAXIS_WHALE_ICI_SUBSPACE_RESCUED"
        selected = best_ici_band
    else:
        regime = "NO_WHALE_SUBSPACE_FOUND_NULL_OR_SHRIMP_SHIPPING"
        selected = best_ipi_band

    return {
        "regime": regime,
        "ipi_locked": ipi_locked,
        "ici_locked": ici_locked,
        "selected_f_hz": selected["f_hz"],
        "selected_ipi_ms": best_ipi_band["ipi_hat_ms"] if ipi_locked else None,
        "selected_ipi_polarity": best_ipi_band["ipi_polarity"] if ipi_locked else 1.0,
        "selected_ici_ms": best_ici_band["ici_hat_ms"] if ici_locked else None,
        "consensus_ici_ms": cons_ici_ms,
        "consensus_ici_z": round(cons_ici_z, 2),
        "best_ipi_band": best_ipi_band,
        "best_ici_band": best_ici_band,
        "bands": band_reports,
    }


def blind_extract_from_subspace(
    x: np.ndarray,
    scan: Dict[str, object],
    strength: float = 1.0,
    sr: int = SR,
) -> np.ndarray:
    """
    Zero-oracle extraction driven strictly by the blindly discovered 3D subspace cell.
    Preserves bit-exact Toggle-OFF = 0.0 when strength == 0.0.
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    st = float(np.clip(strength, 0.0, 1.0))
    if st == 0.0:
        return arr.astype(np.float32).copy()
    if not scan["ipi_locked"] and not scan["ici_locked"]:
        return ((1.0 - st) * arr).astype(np.float32)

    f_hat = float(scan["selected_f_hz"])
    if scan["ipi_locked"]:
        ipi_s = float(scan["selected_ipi_ms"]) * 1e-3
        pol = float(scan["selected_ipi_polarity"])
        w = (1.0, 0.72 * pol, 0.48, 0.30 * pol)
        base, _ = dicke_lockin_extract(arr, fovea_hz=f_hat, fovea_q=2.4, ipi_lag_sec=ipi_s, ipi_weights=w, sr=sr)
        base64 = base.astype(np.float64)
    else:
        base64 = apply_local_fovea_projection(arr, f_hat, q=2.2, harmonics=1, sr=sr)

    # Apply rhythmic ICI coincidence gate whenever ICI subspace is locked (eliminates Poisson snapping shrimp!)
    if scan["ici_locked"]:
        ici_s = float(scan["selected_ici_ms"]) * 1e-3
        env = analytic_envelope(base64)
        w8 = max(8, int(round(0.008 * sr)))
        kern = np.hanning(w8)
        kern /= kern.sum()
        es = np.convolve(env, kern, mode="same")
        lag = max(1, int(round(ici_s * sr)))
        es_prev = np.zeros_like(es)
        es_prev[lag:] = es[:-lag]
        es_next = np.zeros_like(es)
        es_next[:-lag] = es[lag:]
        coinc = np.sqrt(es * np.maximum(es_prev, es_next))
        med = float(np.median(coinc))
        mad = float(np.median(np.abs(coinc - med))) + 1e-12
        gate = np.clip((coinc - (med + 2.8 * mad)) / (coinc + 1e-9), 0.0, 1.0)
        gate = np.convolve(gate, kern, mode="same")
        out = base64 * gate
    else:
        out = base64

    pk = float(np.max(np.abs(out)))
    if pk > 0.90:
        out = out * (0.90 / pk)
    return ((1.0 - st) * arr + st * out).astype(np.float32)


def make_colored_shipping_noise(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """1/f^2 low-frequency ocean shipping noise concentrated in 20..450 Hz + propeller tones."""
    w = rng.normal(0.0, 1.0, size=n)
    W = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    H = np.where(freqs > 15.0, 1.0 / (1.0 + (freqs / 95.0) ** 2.0), 0.0)
    H *= 1.0 / np.sqrt(1.0 + (freqs / 380.0) ** 6.0)
    y = np.fft.irfft(W * H, n=n)
    t = np.arange(n) / sr
    y += 0.18 * np.std(y) * (np.sin(2 * np.pi * 62.0 * t) + 0.6 * np.sin(2 * np.pi * 124.0 * t))
    return y / (float(np.sqrt(np.mean(y * y))) + 1e-12)


def make_snapping_shrimp_noise(n: int, rng: np.random.Generator, rate_hz: float = 42.0, sr: int = SR) -> np.ndarray:
    """Poisson Alpheus/Synalpheus snapping shrimp cavitation pops (tau_IPI = 0, broadband 2..15 kHz)."""
    buf = np.zeros(n, dtype=np.float64)
    n_pops = int(rng.poisson(rate_hz * (n / sr)))
    pop_len = int(0.002 * sr)
    tp = np.arange(pop_len) / sr
    for _ in range(n_pops):
        idx = int(rng.integers(0, max(1, n - pop_len)))
        amp = float(rng.lognormal(mean=0.0, sigma=0.55)) * (1.0 if rng.random() > 0.5 else -1.0)
        f_pop = float(rng.uniform(2200.0, 14500.0))
        buf[idx : idx + pop_len] += amp * np.exp(-tp / 0.00018) * np.sin(2 * np.pi * f_pop * tp + rng.uniform(0, 2 * np.pi))
    return buf / (float(np.sqrt(np.mean(buf * buf))) + 1e-12)
