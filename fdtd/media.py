"""Material profiles and Stage 6 Drude Negative-Index Metamaterial ADE-FDTD solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from fdtd.solver import C0, EPS0, MU0, SourceType


def dielectric_half_space(
    nz: int,
    interface_idx: int,
    epsr_left: float = 1.0,
    epsr_right: float = 4.0,
    sigma_right: float = 0.0,
    subcell_avg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Create material arrays for a planar half-space interface placed on an Ex node.

    When subcell_avg=True, the interface Ex node receives the arithmetic cell average
    0.5*(epsr_left + epsr_right) so the effective boundary aligns with the node and
    preserves second-order O(dz^2) spatial convergence.
    """
    epsr = np.full(nz, epsr_left, dtype=np.float64)
    sigma = np.zeros(nz, dtype=np.float64)
    if subcell_avg and 0 <= interface_idx < nz:
        epsr[interface_idx] = 0.5 * (epsr_left + epsr_right)
        epsr[interface_idx + 1 :] = epsr_right
        sigma[interface_idx] = 0.5 * sigma_right
        sigma[interface_idx + 1 :] = sigma_right
    else:
        epsr[interface_idx:] = epsr_right
        sigma[interface_idx:] = sigma_right
    return epsr, sigma


def dielectric_slab(
    nz: int,
    start_idx: int,
    thickness_cells: int,
    epsr_slab: float = 4.0,
    epsr_bg: float = 1.0,
    sigma_slab: float = 0.0,
    subcell_avg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Create material arrays for a finite dielectric slab embedded in a background."""
    epsr = np.full(nz, epsr_bg, dtype=np.float64)
    sigma = np.zeros(nz, dtype=np.float64)
    end_idx = min(nz - 1, start_idx + thickness_cells)
    if subcell_avg and thickness_cells >= 2:
        epsr[start_idx] = 0.5 * (epsr_bg + epsr_slab)
        epsr[start_idx + 1 : end_idx] = epsr_slab
        epsr[end_idx] = 0.5 * (epsr_bg + epsr_slab)
        sigma[start_idx] = 0.5 * sigma_slab
        sigma[start_idx + 1 : end_idx] = sigma_slab
        sigma[end_idx] = 0.5 * sigma_slab
    else:
        epsr[start_idx:end_idx] = epsr_slab
        sigma[start_idx:end_idx] = sigma_slab
    return epsr, sigma


def drude_permittivity_permeability(
    omega: np.ndarray | float,
    wp_e: float,
    wp_m: Optional[float] = None,
    gamma_e: float = 0.0,
    gamma_m: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute complex Drude eps(w), mu(w), and branch-selected refractive index n(w).

    eps(w) = 1 - wp_e^2 / (w*(w + j*gamma_e))
    mu(w)  = 1 - wp_m^2 / (w*(w + j*gamma_m))

    Branch selection guarantees passive causality Im(n) >= 0 and negative refraction
    Re(n) < 0 whenever the double-negative criterion (Re(eps) < 0 and Re(mu) < 0)
    or general passive criterion Re(eps)*|mu| + Re(mu)*|eps| < 0 holds.
    """
    wp_m_val = wp_e if wp_m is None else wp_m
    gamma_m_val = gamma_e if gamma_m is None else gamma_m
    w = np.asarray(omega, dtype=np.float64)
    w_safe = np.where(w == 0.0, 1e-30, w)

    eps = 1.0 - (wp_e ** 2) / (w_safe * (w_safe + 1j * gamma_e))
    mu = 1.0 - (wp_m_val ** 2) / (w_safe * (w_safe + 1j * gamma_m_val))

    n_raw = np.sqrt(eps * mu + 0j)
    # Enforce passive causal sign Im(n) >= 0; if lossless and DNG, enforce Re(n) < 0
    dng = (np.real(eps) < 0.0) & (np.real(mu) < 0.0)
    neg_crit = (np.real(eps) * np.abs(mu) + np.real(mu) * np.abs(eps)) < 0.0
    n = np.where(np.imag(n_raw) < 0.0, -n_raw, n_raw)
    n = np.where(neg_crit & (np.real(n) > 0.0), -n, n)
    # In lossless DNG limit (gamma == 0), Im(n_raw) == 0 so ensure Re(n) < 0
    n = np.where(dng & (np.real(n) > 0.0), -np.abs(np.real(n)) + 1j * np.abs(np.imag(n)), n)
    return eps, mu, n


@dataclass
class DrudeConfig:
    """Configuration for 1D ADE-FDTD simulation with a Drude negative-index slab."""

    nz: int = 600
    nt: int = 2600
    dz: float = 0.5e-3
    courant: float = 0.5
    slab_start: int = 240
    slab_cells: int = 120
    fp_e_hz: float = 12.0e9
    fp_m_hz: Optional[float] = None
    gamma_hz: float = 0.2e9
    source_type: SourceType = "modulated_gaussian"
    src_pos: int = 60
    f0_hz: float = 8.485e9  # ~ fp / sqrt(2), where Re(n) ~ -1
    t0_steps: float = 180.0
    spread_steps: float = 55.0
    snapshot_stride: int = 12
    probe_refl_pos: int = 150
    probe_trans_pos: int = 430
    probe_in1_pos: int = 255
    probe_in2_pos: int = 265
    enable_slab: bool = True


@dataclass
class DrudeResult:
    """Outputs from 1D ADE-FDTD Drude metamaterial simulation."""

    z: np.ndarray
    t: np.ndarray
    dt: float
    dz: float
    frames_t: np.ndarray
    frames_E: np.ndarray
    frames_H: np.ndarray
    probe_refl: np.ndarray
    probe_trans: np.ndarray
    probe_in1: np.ndarray
    probe_in2: np.ndarray
    slab_mask_e: np.ndarray


def run_drude_fdtd(config: DrudeConfig) -> DrudeResult:
    """Run 1D FDTD with Auxiliary Differential Equation (ADE) Drude metamaterial slab.

    Discretization (time-centered leapfrog):
        J sits at half time steps (n-1/2 -> n+1/2) on Ex nodes:
            dJ/dt + gamma*J = eps0*wp_e^2*E
            => J^{n+1/2} = k1*J^{n-1/2} + k2_e*E^n
            => E^{n+1} = E^n - (dt/(eps0*dz))*(H^{n+1/2}[k] - H^{n+1/2}[k-1]) - (dt/eps0)*J^{n+1/2}
        K sits at integer time steps (n-1 -> n) on Hy half-nodes:
            dK/dt + gamma*K = mu0*wp_m^2*H
            => K^n = k1*K^{n-1} + k2_h*H^{n-1/2}
            => H^{n+1/2} = H^{n-1/2} - (dt/(mu0*dz))*(E^n[k+1] - E^n[k]) - (dt/mu0)*K^n
        with k1 = (1 - gamma*dt/2)/(1 + gamma*dt/2), k2 = (param*wp^2*dt)/(1 + gamma*dt/2).
    """
    if not (0.0 < config.courant <= 1.0):
        raise ValueError(f"Courant number must be in (0, 1], got {config.courant}")

    nz, nt, dz = config.nz, config.nt, config.dz
    dt = config.courant * dz / C0

    wp_e = 2.0 * np.pi * config.fp_e_hz
    fp_m = config.fp_e_hz if config.fp_m_hz is None else config.fp_m_hz
    wp_m = 2.0 * np.pi * fp_m
    gamma = 2.0 * np.pi * config.gamma_hz

    slab_end = min(nz - 2, config.slab_start + config.slab_cells)
    mask_e = np.zeros(nz, dtype=np.float64)
    mask_h = np.zeros(nz, dtype=np.float64)
    if config.enable_slab:
        mask_e[config.slab_start : slab_end] = 1.0
        mask_h[config.slab_start : slab_end - 1] = 1.0

    k1 = (1.0 - 0.5 * gamma * dt) / (1.0 + 0.5 * gamma * dt)
    alpha_e = (0.5 * EPS0 * (wp_e ** 2) * dt / (1.0 + 0.5 * gamma * dt)) * mask_e
    alpha_h = (0.5 * MU0 * (wp_m ** 2) * dt / (1.0 + 0.5 * gamma * dt)) * mask_h

    c_e1 = (1.0 - 0.5 * alpha_e * dt / EPS0) / (1.0 + 0.5 * alpha_e * dt / EPS0)
    c_e2 = (dt / (EPS0 * dz)) / (1.0 + 0.5 * alpha_e * dt / EPS0)
    c_ej = (0.5 * dt * (1.0 + k1) / EPS0) / (1.0 + 0.5 * alpha_e * dt / EPS0)

    c_h1 = (1.0 - 0.5 * alpha_h * dt / MU0) / (1.0 + 0.5 * alpha_h * dt / MU0)
    c_h2 = (dt / (MU0 * dz)) / (1.0 + 0.5 * alpha_h * dt / MU0)
    c_hk = (0.5 * dt * (1.0 + k1) / MU0) / (1.0 + 0.5 * alpha_h * dt / MU0)

    Ex = np.zeros(nz, dtype=np.float64)
    Hy = np.zeros(nz, dtype=np.float64)
    J = np.zeros(nz, dtype=np.float64)
    K = np.zeros(nz, dtype=np.float64)

    mur = (config.courant - 1.0) / (config.courant + 1.0)

    n_arr = np.arange(nt, dtype=np.float64)
    if config.source_type == "modulated_gaussian":
        src = np.exp(-(((n_arr - config.t0_steps) / config.spread_steps) ** 2)) * np.sin(
            2.0 * np.pi * config.f0_hz * (n_arr - config.t0_steps) * dt
        )
    elif config.source_type == "sinusoid":
        ramp = 1.0 - np.exp(-((n_arr / max(config.spread_steps, 1.0)) ** 2))
        src = ramp * np.sin(2.0 * np.pi * config.f0_hz * n_arr * dt)
    else:
        src = np.exp(-(((n_arr - config.t0_steps) / config.spread_steps) ** 2))

    stride = max(1, config.snapshot_stride)
    n_frames = (nt + stride - 1) // stride
    frames_E = np.empty((n_frames, nz), dtype=np.float64)
    frames_H = np.empty((n_frames, nz), dtype=np.float64)
    frames_t = np.empty(n_frames, dtype=np.float64)

    probe_refl = np.empty(nt, dtype=np.float64)
    probe_trans = np.empty(nt, dtype=np.float64)
    probe_in1 = np.empty(nt, dtype=np.float64)
    probe_in2 = np.empty(nt, dtype=np.float64)

    p_refl = int(np.clip(config.probe_refl_pos, 0, nz - 1))
    p_trans = int(np.clip(config.probe_trans_pos, 0, nz - 1))
    p_in1 = int(np.clip(config.probe_in1_pos, 0, nz - 1))
    p_in2 = int(np.clip(config.probe_in2_pos, 0, nz - 1))
    p_src = int(np.clip(config.src_pos, 1, nz - 2))

    frame_idx = 0

    for n in range(nt):
        # 1. Time-centered coupled update for (Hy, K)
        h_old = Hy[:-1].copy()
        Hy[:-1] = c_h1[:-1] * h_old - c_h2[:-1] * (Ex[1:] - Ex[:-1]) - c_hk[:-1] * K[:-1]
        K[:-1] = k1 * K[:-1] + alpha_h[:-1] * (Hy[:-1] + h_old)

        # 2. Time-centered coupled update for (Ex, J)
        e_old0, e_old1 = Ex[0], Ex[1]
        e_old_r1, e_old_r2 = Ex[-1], Ex[-2]
        e_int_old = Ex[1:-1].copy()
        Ex[1:-1] = (
            c_e1[1:-1] * e_int_old
            - c_e2[1:-1] * (Hy[1:-1] - Hy[:-2])
            - c_ej[1:-1] * J[1:-1]
        )
        J[1:-1] = k1 * J[1:-1] + alpha_e[1:-1] * (Ex[1:-1] + e_int_old)

        # 3. Soft additive source
        Ex[p_src] += src[n]

        # 4. 1st-order Mur ABC at outer free-space ends
        Ex[0] = e_old1 + mur * (Ex[1] - e_old0)
        Ex[-1] = e_old_r2 + mur * (Ex[-2] - e_old_r1)

        probe_refl[n] = Ex[p_refl]
        probe_trans[n] = Ex[p_trans]
        probe_in1[n] = Ex[p_in1]
        probe_in2[n] = Ex[p_in2]

        if n % stride == 0:
            frames_E[frame_idx] = Ex
            frames_H[frame_idx] = Hy
            frames_t[frame_idx] = n * dt
            frame_idx += 1

    return DrudeResult(
        z=np.arange(nz, dtype=np.float64) * dz,
        t=n_arr * dt,
        dt=dt,
        dz=dz,
        frames_t=frames_t,
        frames_E=frames_E,
        frames_H=frames_H,
        probe_refl=probe_refl,
        probe_trans=probe_trans,
        probe_in1=probe_in1,
        probe_in2=probe_in2,
        slab_mask_e=mask_e,
    )
