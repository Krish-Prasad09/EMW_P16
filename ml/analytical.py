"""Matched-Filter CFAR Analytical Baseline (no ML).

Upgrades the rule-based baseline with a true Matched-Filter echo detector
using MAD noise estimation and multi-peak detection (handling subtle bumps
and two-fault waveforms fairly against ML).
"""

from __future__ import annotations

import numpy as np

from data.generate_dataset import FAULT_TO_IDX
from ml.features import extract_features_batch


def gamma_to_load_r(gamma: np.ndarray | float, z0: np.ndarray | float) -> np.ndarray | float:
    """Convert reflection coefficient Gamma in [-1, 1] to load resistance R_L (Ohms)."""
    g = np.clip(gamma, -0.999, 0.999)
    return z0 * (1.0 + g) / (1.0 - g)


def predict_analytical(
    sensor_waveforms: np.ndarray,
    incident_waveforms: np.ndarray,
    t_or_dt: np.ndarray | float,
    length_m: np.ndarray | float,
    v_p: np.ndarray | float,
    z0: np.ndarray | float,
) -> dict[str, np.ndarray]:
    """Matched-filter analytical baseline for fault type, location, and load Gamma."""
    feats = extract_features_batch(sensor_waveforms, incident_waveforms, t_or_dt, length_m, v_p)

    tau_first = feats[:, 0]
    echo1_signed = feats[:, 1]
    echo1_abs = feats[:, 2]
    bipolar = feats[:, 4]
    mf_max_z = feats[:, 5]
    mf_first_tau = feats[:, 6]
    mf_sec_z = feats[:, 7]
    n_peaks = feats[:, 9]
    fz_area = feats[:, 14]
    gamma_load_phys = feats[:, 23]

    n = len(sensor_waveforms)
    pred_fault = np.full(n, FAULT_TO_IDX["none"], dtype=np.int64)
    pred_pos = np.ones(n, dtype=np.float32)
    pred_gamma = np.clip(gamma_load_phys, -1.0, 1.0).astype(np.float32)

    for i in range(n):
        # Matched-filter CFAR threshold: > 3.6 sigma AND > 2.2% of incident amplitude
        if mf_max_z[i] < 3.6 or n_peaks[i] < 1.0 or mf_first_tau[i] > 0.91:
            pred_fault[i] = FAULT_TO_IDX["none"]
            pred_pos[i] = 1.0
        elif n_peaks[i] >= 2.0 and mf_sec_z[i] >= 3.8 and abs(fz_area[i]) < 0.72:
            pred_fault[i] = FAULT_TO_IDX["two_faults"]
            pred_pos[i] = float(np.clip(mf_first_tau[i], 0.05, 0.92))
        else:
            pred_pos[i] = float(np.clip(tau_first[i], 0.05, 0.92))
            if abs(fz_area[i]) > 0.72 and bipolar[i] < 0.35 and echo1_abs[i] > 0.65:
                pred_fault[i] = FAULT_TO_IDX["open"] if echo1_signed[i] >= 0 else FAULT_TO_IDX["short"]
            else:
                pred_fault[i] = FAULT_TO_IDX["bump"]

    return {
        "fault_label": pred_fault,
        "fault_pos_frac": pred_pos,
        "gamma_load": pred_gamma,
        "load_r": gamma_to_load_r(pred_gamma, z0),
    }
