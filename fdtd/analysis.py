"""Frequency-domain and analytical comparison utilities for 1D FDTD simulations.

Implements:
  - Reference-run subtraction FFT for Gamma(f) and T(f)
  - Analytic Airy / Fresnel slab reflection & transmission spectra
  - Lossy medium attenuation constant alpha(f)
  - Phase-difference extraction of dispersion beta(omega) inside Drude media
"""

from __future__ import annotations

import numpy as np

from fdtd.solver import C0, EPS0, ETA0


def compute_reflection_transmission_spectrum(
    probe_refl_struct: np.ndarray,
    probe_refl_ref: np.ndarray,
    dt: float,
    probe_trans_struct: np.ndarray | None = None,
    probe_trans_ref: np.ndarray | None = None,
    n_fft: int | None = None,
    energy_thresh_rel: float = 0.02,
) -> dict[str, np.ndarray]:
    """Compute Gamma(f) and optional T(f) via reference-run subtraction and zero-padded FFT."""
    n = len(probe_refl_struct)
    if n_fft is None:
        n_fft = int(2 ** np.ceil(np.log2(max(4 * n, 4096))))

    e_inc = probe_refl_ref
    e_refl = probe_refl_struct - probe_refl_ref

    freqs = np.fft.rfftfreq(n_fft, d=dt)
    fft_inc = np.fft.rfft(e_inc, n=n_fft)
    fft_refl = np.fft.rfft(e_refl, n=n_fft)

    inc_mag = np.abs(fft_inc)
    valid = inc_mag >= (energy_thresh_rel * np.max(inc_mag))

    gamma_f = np.zeros_like(fft_inc, dtype=np.complex128)
    gamma_f[valid] = fft_refl[valid] / fft_inc[valid]

    out = {
        "freqs": freqs,
        "valid": valid,
        "inc_spectrum": inc_mag,
        "refl_spectrum": np.abs(fft_refl),
        "gamma": gamma_f,
    }

    if probe_trans_struct is not None and probe_trans_ref is not None:
        fft_t_ref = np.fft.rfft(probe_trans_ref, n=n_fft)
        fft_t_str = np.fft.rfft(probe_trans_struct, n=n_fft)
        t_mag = np.abs(fft_t_ref)
        valid_t = t_mag >= (energy_thresh_rel * np.max(t_mag))
        t_f = np.zeros_like(fft_t_ref, dtype=np.complex128)
        t_f[valid_t] = fft_t_str[valid_t] / fft_t_ref[valid_t]
        out["trans_spectrum"] = np.abs(fft_t_str)
        out["T"] = t_f
        out["valid"] = valid & valid_t

    return out


def analytic_slab_spectrum(
    freqs: np.ndarray,
    thickness_m: float,
    n1: float | np.ndarray = 1.0,
    n2: float | np.ndarray = 2.0,
    n3: float | np.ndarray = 1.0,
    eta1: float | np.ndarray | None = None,
    eta2: float | np.ndarray | None = None,
    eta3: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact normal-incidence Airy reflection Gamma(f) and transmission T(f) for a slab.

    Supports both non-magnetic dielectrics (specify n1, n2, n3) and dispersive
    magnetic/metamaterial slabs (specify complex eta1, eta2, eta3 and n2).
    """
    if eta1 is None:
        eta1 = ETA0 / np.asarray(n1, dtype=np.complex128)
    if eta2 is None:
        eta2 = ETA0 / np.asarray(n2, dtype=np.complex128)
    if eta3 is None:
        eta3 = ETA0 / np.asarray(n3, dtype=np.complex128)

    r12 = (eta2 - eta1) / (eta2 + eta1)
    r23 = (eta3 - eta2) / (eta3 + eta2)
    t12 = 1.0 + r12
    t23 = 1.0 + r23

    k2 = 2.0 * np.pi * freqs * np.asarray(n2, dtype=np.complex128) / C0
    # When Im(n2) >= 0 (e^{-j*w*t} convention as in Drude eps=1-wp^2/(w*(w+j*gamma))),
    # passive forward propagation is exp(+1j * k2 * d) so Im(k2) >= 0 produces attenuation.
    exp_prop = np.exp(1j * k2 * thickness_m)
    exp_prop2 = np.exp(2j * k2 * thickness_m)

    denom = 1.0 + r12 * r23 * exp_prop2
    gamma = (r12 + r23 * exp_prop2) / denom
    trans = (t12 * t23 * exp_prop) / denom
    k1 = 2.0 * np.pi * freqs * np.asarray(n1, dtype=np.complex128) / C0
    trans_rel = trans * np.exp(-1j * k1 * thickness_m)
    return gamma, trans_rel


def analytic_lossy_alpha(freqs: float | np.ndarray, epsr: float, sigma: float) -> np.ndarray:
    """Compute exact electromagnetic attenuation constant alpha (Np/m) in a lossy medium."""
    w = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64)
    eps_abs = EPS0 * epsr
    term = np.sqrt(1.0 + (sigma / np.maximum(w * eps_abs, 1e-30)) ** 2)
    return w * np.sqrt((epsr / (C0 ** 2)) * 0.5 * (term - 1.0))


def extract_beta_from_probes(
    probe1: np.ndarray,
    probe2: np.ndarray,
    dt: float,
    dist_m: float,
    n_fft: int | None = None,
    energy_thresh_rel: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract propagation constant beta(f) = -angle(F2/F1)/dz across the valid band."""
    n = len(probe1)
    if n_fft is None:
        n_fft = int(2 ** np.ceil(np.log2(max(4 * n, 4096))))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    f1 = np.fft.rfft(probe1, n=n_fft)
    f2 = np.fft.rfft(probe2, n=n_fft)
    valid = np.abs(f1) >= (energy_thresh_rel * np.max(np.abs(f1)))

    beta = np.zeros_like(freqs)
    if np.any(valid):
        ratio = f2[valid] / f1[valid]
        phase = np.unwrap(np.angle(ratio))
        beta[valid] = -phase / dist_m
    return freqs, beta, valid
