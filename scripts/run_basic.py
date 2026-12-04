"""CLI driver for 1D FDTD Electromagnetic Wave simulations and plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdtd.analysis import compute_reflection_transmission_spectrum
from fdtd.media import dielectric_half_space
from fdtd.plots import animate_waves, plot_snapshots, plot_spacetime, plot_standing_wave
from fdtd.solver import (
    ETA0,
    FDTDConfig,
    fdtd_1d,
    measure_standing_wave_vswr,
    points_per_wavelength,
    theoretical_gamma,
    theoretical_vswr,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1D FDTD wave propagation and generate plots.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file.")
    parser.add_argument("--nz", type=int, default=400)
    parser.add_argument("--dz", type=float, default=1e-3)
    parser.add_argument("--nt", type=int, default=1400)
    parser.add_argument("--courant", type=float, default=0.5)
    parser.add_argument("--epsr-left", type=float, default=1.0)
    parser.add_argument("--epsr-right", type=float, default=4.0)
    parser.add_argument("--interface-pos", type=int, default=200)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--source", choices=["gaussian", "modgauss", "sine"], default="gaussian")
    parser.add_argument("--f0", type=float, default=4.0e9)
    parser.add_argument("--tau", type=float, default=14.0, help="Pulse spread in time steps.")
    parser.add_argument("--src-pos", type=int, default=60)
    parser.add_argument("--snapshot-every", type=int, default=8)
    parser.add_argument("--left-bc", choices=["mur", "pec", "pmc"], default="mur")
    parser.add_argument("--right-bc", choices=["mur", "pec", "pmc"], default="mur")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs",
    )

    # First pass to load --config defaults, then allow CLI overrides
    prelim, _ = parser.parse_known_args()
    if prelim.config is not None:
        with open(prelim.config, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        parser.set_defaults(**cfg_dict)
    args = parser.parse_args()

    src_map = {"gaussian": "gaussian", "modgauss": "modulated_gaussian", "sine": "sinusoid"}
    src_type = src_map[args.source]

    max_eps = max(args.epsr_left, args.epsr_right)
    ppw = points_per_wavelength(args.dz, args.f0, max_eps)
    print(f"Grid resolution at f0={args.f0/1e9:.2f} GHz, max(eps_r)={max_eps:.2f}: {ppw:.1f} points/wavelength")

    epsr, sigma = dielectric_half_space(
        args.nz, args.interface_pos, args.epsr_left, args.epsr_right, args.sigma
    )
    probe_refl = min(args.interface_pos - 25, args.src_pos + 30)
    probe_trans = min(args.nz - 25, args.interface_pos + 60)

    cfg = FDTDConfig(
        nz=args.nz,
        nt=args.nt,
        dz=args.dz,
        courant=args.courant,
        source_type=src_type,
        src_pos=args.src_pos,
        probe_pos=probe_refl,
        t0=max(3.5 * args.tau, 45.0),
        spread=args.tau,
        freq_hz=args.f0,
        snapshot_stride=args.snapshot_every,
        epsr=epsr,
        sigma=sigma,
        left_bc=args.left_bc,
        right_bc=args.right_bc,
    )
    res = fdtd_1d(cfg)

    # Reference homogeneous run for spectrum subtraction
    epsr_ref = np.full(args.nz, args.epsr_left, dtype=np.float64)
    res_ref = fdtd_1d(
        FDTDConfig(
            nz=args.nz,
            nt=args.nt,
            dz=args.dz,
            courant=args.courant,
            source_type=src_type,
            src_pos=args.src_pos,
            probe_pos=probe_refl,
            t0=max(3.5 * args.tau, 45.0),
            spread=args.tau,
            freq_hz=args.f0,
            snapshot_stride=args.nt + 1,
            epsr=epsr_ref,
            left_bc=args.left_bc,
            right_bc=args.right_bc,
        )
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshots
    fig1 = plot_snapshots(
        res.z,
        res.frames_t,
        res.frames_E,
        res.frames_H,
        interface_z=args.interface_pos * args.dz,
        title=f"1D FDTD Snapshots (eps_r: {args.epsr_left} -> {args.epsr_right})",
    )
    fig1.savefig(out_dir / "snapshots.png", dpi=200)
    plt.close(fig1)

    # 2. Space-time map
    fig2 = plot_spacetime(
        res.z,
        res.frames_t,
        res.frames_E,
        marker_z=args.interface_pos * args.dz,
        cbar_label="Ex (V/m)",
    )
    fig2.savefig(out_dir / "xt_map.png", dpi=200)
    plt.close(fig2)

    # 3. Spectrum plot
    spec = compute_reflection_transmission_spectrum(res.probe_E, res_ref.probe_E, res.dt)
    v = spec["valid"]
    fig3, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    f_ghz = spec["freqs"] / 1e9
    ax_s1.plot(f_ghz[v], spec["inc_spectrum"][v], label="Incident |E_i(f)|")
    ax_s1.plot(f_ghz[v], spec["refl_spectrum"][v], label="Reflected |E_r(f)|")
    ax_s1.set_xlabel("Frequency (GHz)")
    ax_s1.set_ylabel("Spectral Magnitude")
    ax_s1.set_title("Incident & Reflected Spectra")
    ax_s1.grid(True, alpha=0.3)
    ax_s1.legend()

    gamma_th = abs(theoretical_gamma(ETA0 / np.sqrt(args.epsr_left), ETA0 / np.sqrt(args.epsr_right)))
    ax_s2.plot(f_ghz[v], np.abs(spec["gamma"][v]), label="FDTD |Gamma(f)|", lw=2)
    ax_s2.axhline(gamma_th, color="r", ls="--", label=f"Analytic |Gamma| = {gamma_th:.3f}")
    ax_s2.set_xlabel("Frequency (GHz)")
    ax_s2.set_ylabel("|Gamma(f)|")
    ax_s2.set_title("Reflection Spectrum")
    ax_s2.set_ylim(0, 1.05)
    ax_s2.grid(True, alpha=0.3)
    ax_s2.legend()
    fig3.tight_layout()
    fig3.savefig(out_dir / "spectrum.png", dpi=200)
    plt.close(fig3)

    # 4. Standing wave (run sine at f0 for steady-state VSWR)
    res_sw = fdtd_1d(
        FDTDConfig(
            nz=args.nz,
            nt=max(args.nt, 2400),
            dz=args.dz,
            courant=args.courant,
            source_type="sinusoid",
            src_pos=args.src_pos,
            spread=25.0,
            freq_hz=args.f0,
            snapshot_stride=4,
            epsr=epsr,
            sigma=sigma,
            left_bc=args.left_bc,
            right_bc=args.right_bc,
        )
    )
    z_sl = slice(args.src_pos + 20, args.interface_pos - 10)
    env, vswr_sim = measure_standing_wave_vswr(res_sw.frames_E, z_slice=z_sl, tail_frames=40)
    vswr_th = theoretical_vswr(gamma_th)
    fig4 = plot_standing_wave(res_sw.z, env, z_sl, vswr_sim, vswr_th)
    fig4.savefig(out_dir / "standing_wave.png", dpi=200)
    plt.close(fig4)

    # 5. GIF animation
    anim = animate_waves(
        res.z,
        res.frames_t,
        res.frames_E,
        res.frames_H,
        interval_ms=40,
        save_path=str(out_dir / "fields_animation.gif"),
    )
    plt.close(anim._fig)
    print(f"Saved snapshots.png, xt_map.png, spectrum.png, standing_wave.png, fields_animation.gif to {out_dir}")


if __name__ == "__main__":
    main()
