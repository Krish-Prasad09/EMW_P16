"""Core 1D Yee-grid FDTD Maxwell solver with lossy media and Mur absorbing boundaries.

Solves 1D transverse electromagnetic (TEM) wave propagation along the z-axis:
    dEx/dt = -(1/eps) * dHy/dz - (sigma/eps) * Ex
    dHy/dt = -(1/mu)  * dEx/dz
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional
import warnings

import numpy as np

EPS0 = 8.854187817e-12
MU0 = 4.0e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)
ETA0 = np.sqrt(MU0 / EPS0)

SourceType = Literal["gaussian", "modulated_gaussian", "sinusoid"]
BoundaryType = Literal["mur", "pec", "pmc"]


def points_per_wavelength(dz: float, freq_hz: float, max_epsr: float = 1.0) -> float:
    """Compute spatial points per minimum wavelength and warn if under-resolved (< 10)."""
    if freq_hz <= 0.0:
        return float("inf")
    lam_min = (C0 / np.sqrt(max_epsr)) / freq_hz
    ppw = lam_min / dz
    if ppw < 10.0:
        warnings.warn(
            f"Low spatial resolution: {ppw:.1f} points/wavelength (< 10). Reduce dz or freq_hz.",
            UserWarning,
            stacklevel=2,
        )
    return float(ppw)


@dataclass
class FDTDConfig:
    """Configuration for a 1D FDTD simulation."""

    nz: int = 400
    nt: int = 1200
    dz: float = 1e-3
    courant: float = 0.5
    source_type: SourceType = "gaussian"
    src_pos: int = 50
    probe_pos: Optional[int] = None
    t0: float = 60.0
    spread: float = 12.0
    freq_hz: float = 5.0e9
    snapshot_stride: int = 10
    epsr: Optional[np.ndarray] = None
    mur: Optional[np.ndarray] = None
    sigma: Optional[np.ndarray] = None
    abc: bool = True
    left_bc: Optional[BoundaryType] = None
    right_bc: Optional[BoundaryType] = None


@dataclass
class FDTDResult:
    """Outputs from a 1D FDTD simulation."""

    z: np.ndarray
    t: np.ndarray
    dt: float
    dz: float
    frames_t: np.ndarray
    frames_E: np.ndarray
    frames_H: np.ndarray
    probe_E: np.ndarray
    probe_H: np.ndarray
    Ex_final: np.ndarray
    Hy_final: np.ndarray
    epsr: np.ndarray
    sigma: np.ndarray


def theoretical_gamma(eta1: float, eta2: float) -> float:
    """Compute Fresnel / TL reflection coefficient Gamma = (eta2 - eta1) / (eta2 + eta1)."""
    if np.isinf(eta2):
        return 1.0
    if eta2 == 0.0:
        return -1.0
    return float((eta2 - eta1) / (eta2 + eta1))


def theoretical_vswr(gamma: float | complex) -> float:
    """Compute Voltage Standing Wave Ratio VSWR = (1 + |Gamma|) / (1 - |Gamma|)."""
    mag = abs(gamma)
    if mag >= 1.0 - 1e-12:
        return float("inf")
    return float((1.0 + mag) / (1.0 - mag))


def _build_source_waveform(config: FDTDConfig, dt: float) -> np.ndarray:
    """Generate the time-domain excitation sequence for nt steps."""
    n = np.arange(config.nt, dtype=np.float64)
    if config.source_type == "gaussian":
        return np.exp(-0.5 * ((n - config.t0) / config.spread) ** 2)
    if config.source_type == "modulated_gaussian":
        env = np.exp(-0.5 * ((n - config.t0) / config.spread) ** 2)
        carrier = np.sin(2.0 * np.pi * config.freq_hz * (n - config.t0) * dt)
        return env * carrier
    if config.source_type == "sinusoid":
        # Smooth ramp-up over ~20 steps avoids high-frequency turn-on transients
        ramp = 1.0 - np.exp(-((n / max(config.spread, 1.0)) ** 2))
        return ramp * np.sin(2.0 * np.pi * config.freq_hz * n * dt)
    raise ValueError(f"Unsupported source_type: {config.source_type!r}")


def fdtd_1d(config: Optional[FDTDConfig] = None, **kwargs) -> FDTDResult:
    """Run a 1D Yee-grid FDTD simulation.

    Parameters can be passed as an FDTDConfig instance or as keyword arguments
    matching FDTDConfig fields.
    """
    if config is None:
        config = FDTDConfig(**kwargs)
    elif kwargs:
        raise ValueError("Provide either config or keyword arguments, not both.")

    if not (0.0 < config.courant <= 1.0):
        raise ValueError(f"Courant number must be in (0, 1], got {config.courant}")
    if not (0 < config.src_pos < config.nz - 1):
        raise ValueError(f"src_pos {config.src_pos} must lie inside (0, {config.nz - 1})")

    nz, nt, dz = config.nz, config.nt, config.dz
    epsr = np.ones(nz, dtype=np.float64) if config.epsr is None else np.asarray(config.epsr, dtype=np.float64)
    mur = np.ones(nz, dtype=np.float64) if config.mur is None else np.asarray(config.mur, dtype=np.float64)
    sigma = np.zeros(nz, dtype=np.float64) if config.sigma is None else np.asarray(config.sigma, dtype=np.float64)

    if epsr.shape != (nz,) or mur.shape != (nz,) or sigma.shape != (nz,):
        raise ValueError("epsr, mur, and sigma must all have shape (nz,)")

    dt = config.courant * dz / C0
    probe_pos = config.src_pos - 10 if config.probe_pos is None else config.probe_pos
    if not (0 <= probe_pos < nz):
        raise ValueError(f"probe_pos {probe_pos} out of bounds for nz={nz}")

    Ex = np.zeros(nz, dtype=np.float64)
    Hy = np.zeros(nz, dtype=np.float64)

    loss_factor = sigma * dt / (2.0 * EPS0 * epsr)
    ca = (1.0 - loss_factor) / (1.0 + loss_factor)
    cb = (dt / (EPS0 * epsr * dz)) / (1.0 + loss_factor)
    ch = dt / (MU0 * mur * dz)

    # Local Courant numbers for 1st-order Mur absorbing boundary conditions
    S_left = (C0 / np.sqrt(epsr[0] * mur[0])) * dt / dz
    S_right = (C0 / np.sqrt(epsr[-1] * mur[-1])) * dt / dz
    mur_l = (S_left - 1.0) / (S_left + 1.0)
    mur_r = (S_right - 1.0) / (S_right + 1.0)

    src_wave = _build_source_waveform(config, dt)

    stride = max(1, config.snapshot_stride)
    n_frames = (nt + stride - 1) // stride
    frames_E = np.empty((n_frames, nz), dtype=np.float64)
    frames_H = np.empty((n_frames, nz), dtype=np.float64)
    frames_t = np.empty(n_frames, dtype=np.float64)
    probe_E = np.empty(nt, dtype=np.float64)
    probe_H = np.empty(nt, dtype=np.float64)

    left_bc: BoundaryType = config.left_bc if config.left_bc is not None else ("mur" if config.abc else "pec")
    right_bc: BoundaryType = config.right_bc if config.right_bc is not None else ("mur" if config.abc else "pec")

    frame_idx = 0
    for n in range(nt):
        # 1. Magnetic field update (half-step staggered)
        Hy[:-1] -= ch[:-1] * (Ex[1:] - Ex[:-1])

        # 2. Electric field interior update
        e_old_left0, e_old_left1 = Ex[0], Ex[1]
        e_old_right1, e_old_right2 = Ex[-1], Ex[-2]
        Ex[1:-1] = ca[1:-1] * Ex[1:-1] - cb[1:-1] * (Hy[1:-1] - Hy[:-2])

        # 3. Soft additive source
        Ex[config.src_pos] += src_wave[n]

        # 4. Left & right boundary conditions (Mur ABC, PEC, or PMC)
        if left_bc == "mur":
            Ex[0] = e_old_left1 + mur_l * (Ex[1] - e_old_left0)
        elif left_bc == "pec":
            Ex[0] = 0.0
        elif left_bc == "pmc":
            # Magnetic wall H_tan=0 -> dEx/dz=0 on half-cell
            Ex[0] = ca[0] * Ex[0] - 2.0 * cb[0] * Hy[0]
        else:
            raise ValueError(f"Unsupported left_bc: {left_bc!r}")

        if right_bc == "mur":
            Ex[-1] = e_old_right2 + mur_r * (Ex[-2] - e_old_right1)
        elif right_bc == "pec":
            Ex[-1] = 0.0
        elif right_bc == "pmc":
            Ex[-1] = ca[-1] * Ex[-1] + 2.0 * cb[-1] * Hy[-2]
        else:
            raise ValueError(f"Unsupported right_bc: {right_bc!r}")

        probe_E[n] = Ex[probe_pos]
        probe_H[n] = Hy[probe_pos]

        if n % stride == 0:
            frames_E[frame_idx] = Ex
            frames_H[frame_idx] = Hy
            frames_t[frame_idx] = n * dt
            frame_idx += 1

    z = np.arange(nz, dtype=np.float64) * dz
    t = np.arange(nt, dtype=np.float64) * dt
    return FDTDResult(
        z=z,
        t=t,
        dt=dt,
        dz=dz,
        frames_t=frames_t,
        frames_E=frames_E,
        frames_H=frames_H,
        probe_E=probe_E,
        probe_H=probe_H,
        Ex_final=Ex,
        Hy_final=Hy,
        epsr=epsr,
        sigma=sigma,
    )


def measure_standing_wave_vswr(
    frames_E: np.ndarray, z_slice: slice = slice(80, 190), tail_frames: int = 30
) -> tuple[np.ndarray, float]:
    """Compute standing-wave envelope |Ex|_max(z) over the final steady-state frames.

    Returns (envelope_slice, measured_vswr).
    """
    steady = np.abs(frames_E[-tail_frames:, z_slice])
    envelope = np.max(steady, axis=0)
    vmax = float(np.max(envelope))
    vmin = float(np.min(envelope))
    if vmin <= 1e-15:
        return envelope, float("inf")
    return envelope, vmax / vmin
