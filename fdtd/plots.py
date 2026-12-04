"""Visualization utilities for 1D FDTD Maxwell and Transmission Line simulations."""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from fdtd.solver import ETA0


def plot_snapshots(
    z: np.ndarray,
    frames_t: np.ndarray,
    frames_E: np.ndarray,
    frames_H: np.ndarray,
    frame_indices: Optional[Sequence[int]] = None,
    labels: tuple[str, str] = ("Ex (V/m)", "Hy * eta0 (V/m)"),
    scale_H: float = ETA0,
    title: str = "1D FDTD Wave Snapshots",
    interface_z: Optional[float] = None,
) -> plt.Figure:
    """Plot E & H (or V & I*Z0) snapshots vs position at several time instants."""
    n_frames = len(frames_t)
    if frame_indices is None:
        frame_indices = np.linspace(0, n_frames - 1, min(4, n_frames), dtype=int)

    fig, axes = plt.subplots(len(frame_indices), 1, figsize=(9, 2.2 * len(frame_indices)), sharex=True)
    if len(frame_indices) == 1:
        axes = [axes]

    z_h = z[: frames_H.shape[1]]
    for ax, idx in zip(axes, frame_indices):
        ax.plot(z, frames_E[idx], label=labels[0], color="#1f77b4", lw=1.6)
        ax.plot(z_h, frames_H[idx] * scale_H, "--", label=labels[1], color="#d62728", lw=1.2)
        if interface_z is not None:
            ax.axvline(interface_z, color="gray", ls=":", lw=1.2, label="Discontinuity")
        ax.set_ylabel(f"t = {frames_t[idx]*1e9:.2f} ns")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Position z (m)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_spacetime(
    z: np.ndarray,
    frames_t: np.ndarray,
    frames_field: np.ndarray,
    title: str = "Space-Time (z-t) Wave Propagation Diagram",
    ylabel: str = "Time (ns)",
    cbar_label: str = "Amplitude",
    marker_z: Optional[float] = None,
) -> plt.Figure:
    """Plot space-time (z-t) heatmap showing incident and reflected waves."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    vmax = float(np.max(np.abs(frames_field))) or 1.0
    extent = [z[0], z[-1], frames_t[0] * 1e9, frames_t[-1] * 1e9]
    im = ax.imshow(
        frames_field,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    if marker_z is not None:
        ax.axvline(marker_z, color="black", ls="--", lw=1.2, label="Fault / Interface")
        ax.legend(loc="upper right")
    ax.set_xlabel("Position z (m)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    return fig


def plot_standing_wave(
    z: np.ndarray,
    envelope: np.ndarray,
    z_slice: slice,
    measured_vswr: float,
    theoretical_vswr_val: Optional[float] = None,
    title: str = "Sinusoidal Standing-Wave Envelope",
) -> plt.Figure:
    """Plot the steady-state standing-wave envelope and display measured VSWR."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    z_sub = z[z_slice]
    ax.plot(z_sub, envelope, color="#2ca02c", lw=2.0, label="Measured |Field| Envelope")
    ax.axhline(np.max(envelope), color="#1f77b4", ls="--", lw=1.0, label=f"Vmax = {np.max(envelope):.4f}")
    ax.axhline(np.min(envelope), color="#d62728", ls="--", lw=1.0, label=f"Vmin = {np.min(envelope):.4f}")

    subtitle = f"Measured VSWR = {measured_vswr:.3f}"
    if theoretical_vswr_val is not None:
        subtitle += f"  |  Analytical VSWR = {theoretical_vswr_val:.3f}"
    ax.set_title(f"{title}\n{subtitle}", fontweight="bold")
    ax.set_xlabel("Position z (m)")
    ax.set_ylabel("|Field| Envelope")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def plot_tdr_waveform(
    t: np.ndarray,
    sensor_v: np.ndarray,
    reflected_v: Optional[np.ndarray] = None,
    title: str = "Sending-End TDR Sensor Waveform",
) -> plt.Figure:
    """Plot sending-end sensor voltage and isolated reflected echoes vs time."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    t_ns = t * 1e9
    ax.plot(t_ns, sensor_v, label="Total Sensor V(t)", color="#1f77b4", lw=1.5)
    if reflected_v is not None:
        ax.plot(t_ns, reflected_v, label="Reflected Echo V_refl(t)", color="#d62728", lw=1.3, alpha=0.85)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def animate_waves(
    z: np.ndarray,
    frames_t: np.ndarray,
    frames_E: np.ndarray,
    frames_H: np.ndarray,
    scale_H: float = ETA0,
    labels: tuple[str, str] = ("E_x (V/m)", "H_y * eta0 (V/m)"),
    interval_ms: int = 40,
    save_path: Optional[str] = None,
) -> animation.FuncAnimation:
    """Create a matplotlib FuncAnimation of E and H (or V and I*Z0) travelling together."""
    fig, ax = plt.subplots(figsize=(9, 4))
    z_h = z[: frames_H.shape[1]]
    ymax = max(float(np.max(np.abs(frames_E))), float(np.max(np.abs(frames_H) * scale_H)), 1e-6) * 1.15

    (line_e,) = ax.plot(z, frames_E[0], color="#1f77b4", lw=1.8, label=labels[0])
    (line_h,) = ax.plot(z_h, frames_H[0] * scale_H, "--", color="#d62728", lw=1.3, label=labels[1])
    time_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, fontsize=10)

    ax.set_xlim(z[0], z[-1])
    ax.set_ylim(-ymax, ymax)
    ax.set_xlabel("Position z (m)")
    ax.set_ylabel("Field / Scaled Voltage")
    ax.set_title("1D FDTD Travelling Wave Animation", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    def _update(frame_idx: int):
        line_e.set_ydata(frames_E[frame_idx])
        line_h.set_ydata(frames_H[frame_idx] * scale_H)
        time_text.set_text(f"t = {frames_t[frame_idx] * 1e9:.2f} ns")
        return line_e, line_h, time_text

    anim = animation.FuncAnimation(fig, _update, frames=len(frames_t), interval=interval_ms, blit=True)
    if save_path is not None:
        anim.save(save_path, writer="pillow", fps=max(1, int(1000 / interval_ms)))
    return anim
