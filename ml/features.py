"""Physics-informed & Matched-Filter TDR feature extraction supporting varying line params."""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate, find_peaks

FEATURE_NAMES: list[str] = [
    "tau_first_echo",
    "first_echo_signed_peak",
    "first_echo_abs_peak",
    "first_echo_area_gamma",
    "first_echo_bipolar_ratio",
    "mf_max_zscore",
    "mf_first_tau",
    "mf_second_zscore",
    "mf_second_tau",
    "mf_num_fault_peaks",
    "fz_pos_peak",
    "fz_neg_peak",
    "fz_max_abs",
    "fz_energy_ratio",
    "fz_area_gamma",
    "fz_zero_crossings",
    "lz_signed_peak",
    "lz_abs_peak",
    "lz_area_gamma",
    "lz_energy_ratio",
    "total_refl_energy_ratio",
    "snr_est_db",
    "inc_fwhm_norm",
    "gamma_load_physics_est",
]


def compute_matched_filter(
    refl: np.ndarray,
    incident: np.ndarray,
    tau: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Cross-correlate reflected signal with unit-norm incident template.

    Returns (mf_norm, sigma_mf, mf_inc_self_peak).
    """
    inc_idx = int(np.argmax(incident))
    inc_peak = max(float(incident[inc_idx]), 1e-9)
    half_mask = incident >= 0.05 * inc_peak
    lo = max(0, int(np.argmax(half_mask)) - 2)
    hi = min(len(incident), len(incident) - int(np.argmax(half_mask[::-1])) + 2)
    template = incident[lo:hi].astype(np.float64)
    t_norm = max(float(np.linalg.norm(template)), 1e-9)
    template_u = template / t_norm

    mf = correlate(refl.astype(np.float64), template_u, mode="same")
    # Self-response amplitude for unit Gamma=1 echo
    mf_inc_peak = max(float(np.max(correlate(incident.astype(np.float64), template_u, mode="same"))), 1e-9)

    quiet_mask = (tau < -0.04) | (tau > 1.14)
    if np.sum(quiet_mask) >= 6:
        q = mf[quiet_mask]
        mad = float(np.median(np.abs(q - np.median(q))))
        sigma_mf = max(1.4826 * mad, 1e-6)
    else:
        sigma_mf = max(float(np.std(mf[-16:])), 1e-6)

    return mf, sigma_mf, mf_inc_peak


def extract_features_single(
    sensor_v: np.ndarray,
    incident_v: np.ndarray,
    t: np.ndarray,
    length_m: float,
    v_p: float,
) -> np.ndarray:
    """Extract 24 dimensionless physics-informed + matched-filter features."""
    refl = (sensor_v - incident_v).astype(np.float64)
    inc = incident_v.astype(np.float64)
    inc_idx = int(np.argmax(inc))
    t_inc = float(t[inc_idx])
    inc_peak = max(float(np.max(inc)), 1e-9)
    inc_energy = max(float(np.sum(inc ** 2)), 1e-12)
    inc_area = max(float(np.sum(np.maximum(inc, 0.0))), 1e-9)

    t_rt = 2.0 * length_m / v_p
    tau = (t - t_inc) / t_rt
    dt_samp = float(t[1] - t[0])
    inc_fwhm_norm = float(np.sum(inc >= 0.5 * inc_peak) * dt_samp / t_rt)

    quiet_mask = (tau < -0.04) | (tau > 1.14)
    if np.sum(quiet_mask) >= 6:
        q_raw = refl[quiet_mask]
        noise_std = max(1.4826 * float(np.median(np.abs(q_raw - np.median(q_raw)))), 1e-6)
    else:
        noise_std = max(float(np.std(refl[-16:])), 1e-6)
    snr_est_db = float(np.clip(10.0 * np.log10((inc_energy / len(inc)) / (noise_std ** 2)), -10.0, 60.0))

    # Matched-filter detection across fault zone
    mf, sigma_mf, mf_inc_peak = compute_matched_filter(refl, inc, tau)
    mf_norm = mf / mf_inc_peak
    z_mf = np.abs(mf) / sigma_mf

    fault_mask = (tau >= 0.08) & (tau <= 0.91)
    load_mask = (tau > 0.91) & (tau <= 1.13)
    search_mask = (tau >= 0.08) & (tau <= 1.13)

    fz_indices = np.where(fault_mask)[0]
    min_dist = max(4, int(round(0.08 * t_rt / dt_samp)))
    if len(fz_indices) > 4:
        fz_z = z_mf[fz_indices]
        # Candidate matched-filter peaks (above 3.4 sigma AND 0.022 relative amp)
        min_rel = 0.022 * (mf_inc_peak / sigma_mf)
        peaks_local, _ = find_peaks(fz_z, height=max(3.4, min_rel), distance=min_dist)
        if len(peaks_local) == 0:
            # Record strongest candidate anyway for soft RF splits
            top_loc = int(np.argmax(fz_z))
            mf_max_z = float(fz_z[top_loc])
            mf_first_tau = float(tau[fz_indices[top_loc]])
            mf_sec_z = 0.0
            mf_sec_tau = 1.0
            n_peaks = 0.0
        else:
            # Sort peaks in time order, also track amplitudes
            p_global = fz_indices[peaks_local]
            p_z = z_mf[p_global]
            mf_max_z = float(np.max(p_z))
            mf_first_tau = float(tau[p_global[0]])
            n_peaks = float(len(p_global))
            if len(p_global) >= 2:
                # Second strongest peak (sorted by amplitude or arrival)
                order_amp = np.argsort(p_z)[::-1]
                p2 = p_global[order_amp[1]]
                mf_sec_z = float(z_mf[p2])
                mf_sec_tau = float(tau[p2])
            else:
                mf_sec_z = 0.0
                mf_sec_tau = 1.0
    else:
        mf_max_z = mf_sec_z = n_peaks = 0.0
        mf_first_tau = mf_sec_tau = 1.0

    # Primary echo window around strongest fault/search peak
    win_half = max(4, int(round(1.6 * inc_fwhm_norm * t_rt / dt_samp)))
    search_indices = np.where(search_mask)[0]
    z_search = z_mf[search_indices]
    above = search_indices[z_search > max(3.4, 0.022 * mf_inc_peak / sigma_mf)]

    if len(above) > 0:
        first_start = int(above[0])
        local_end = min(len(refl), first_start + 2 * win_half)
        idx1 = first_start + int(np.argmax(np.abs(mf[first_start:local_end])))
        tau_first = float(tau[idx1])
        echo1_signed = float(mf_norm[idx1])
        echo1_abs = abs(echo1_signed)

        w_lo = max(0, idx1 - win_half)
        w_hi = min(len(refl), idx1 + win_half + 1)
        win1 = refl[w_lo:w_hi]
        echo1_area = float(np.sum(win1) / inc_area)

        pos_p = max(float(np.max(win1)), 0.0)
        neg_p = max(float(-np.min(win1)), 0.0)
        bipolar_ratio = float(min(pos_p, neg_p) / max(pos_p, neg_p, 1e-9))
    else:
        tau_first = 1.0
        echo1_signed = echo1_abs = echo1_area = bipolar_ratio = 0.0

    fz = refl[fault_mask]
    fz_pos = float(np.max(fz) / inc_peak) if len(fz) else 0.0
    fz_neg = float(np.min(fz) / inc_peak) if len(fz) else 0.0
    fz_max_abs = max(abs(fz_pos), abs(fz_neg))
    fz_energy = float(np.sum(fz ** 2) / inc_energy)
    fz_area = float(np.sum(fz) / inc_area)
    fz_clean = np.where(np.abs(fz) > 2.5 * noise_std, fz, 0.0)
    nz_signs = np.sign(fz_clean[fz_clean != 0.0])
    fz_zc = float(np.sum(nz_signs[1:] * nz_signs[:-1] < 0)) if len(nz_signs) > 1 else 0.0

    lz = refl[load_mask]
    if len(lz):
        lz_mf = mf_norm[load_mask]
        lz_idx = int(np.argmax(np.abs(lz_mf)))
        lz_signed = float(lz_mf[lz_idx])
        lz_abs = abs(lz_signed)
        lz_area = float(np.sum(lz) / inc_area)
        lz_energy = float(np.sum(lz ** 2) / inc_energy)
    else:
        lz_signed = lz_abs = lz_area = lz_energy = 0.0

    total_energy = float(np.sum(refl[search_mask] ** 2) / inc_energy)

    # Physics-informed load Gamma compensating for partial reflection at bump(s)
    if abs(echo1_abs) > 0.03 and abs(echo1_abs) < 0.72:
        trans_sq = max(1.0 - min(echo1_abs, 0.75) ** 2, 0.25)
        gamma_load_phys = float(np.clip(lz_area / trans_sq, -1.0, 1.0))
    else:
        gamma_load_phys = float(np.clip(lz_area, -1.0, 1.0))

    return np.array(
        [
            tau_first,
            echo1_signed,
            echo1_abs,
            echo1_area,
            bipolar_ratio,
            mf_max_z,
            mf_first_tau,
            mf_sec_z,
            mf_sec_tau,
            n_peaks,
            fz_pos,
            fz_neg,
            fz_max_abs,
            fz_energy,
            fz_area,
            fz_zc,
            lz_signed,
            lz_abs,
            lz_area,
            lz_energy,
            total_energy,
            snr_est_db,
            inc_fwhm_norm,
            gamma_load_phys,
        ],
        dtype=np.float32,
    )


def extract_features_batch(
    sensor_waveforms: np.ndarray,
    incident_waveforms: np.ndarray,
    t_or_dt: np.ndarray | float,
    length_m: np.ndarray | float,
    v_p: np.ndarray | float,
) -> np.ndarray:
    """Extract physics-informed feature matrix (N, F) supporting scalar or per-sample params."""
    n, l_wave = sensor_waveforms.shape
    feats = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)

    t_arr = np.asarray(t_or_dt)
    len_arr = np.broadcast_to(np.asarray(length_m, dtype=np.float64), (n,))
    vp_arr = np.broadcast_to(np.asarray(v_p, dtype=np.float64), (n,))

    if t_arr.ndim == 1 and len(t_arr) == l_wave:
        for i in range(n):
            feats[i] = extract_features_single(
                sensor_waveforms[i], incident_waveforms[i], t_arr, float(len_arr[i]), float(vp_arr[i])
            )
    else:
        dt_arr = np.broadcast_to(np.asarray(t_or_dt, dtype=np.float64), (n,))
        for i in range(n):
            t_vec = np.arange(l_wave, dtype=np.float64) * float(dt_arr[i])
            feats[i] = extract_features_single(
                sensor_waveforms[i], incident_waveforms[i], t_vec, float(len_arr[i]), float(vp_arr[i])
            )
    return feats
