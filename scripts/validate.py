"""Stage 3 & Stage 6 Validation Suite.

Generates outputs/:
  - validation_table.csv (Gamma & VSWR sweep for epsr in {1.5, 2, 4, 9, 16})
  - slab_spectrum.png    (|Gamma(f)| and |T(f)| for a dielectric slab vs Airy formula)
  - lossy_decay.png      (lossy medium envelope decay vs analytical attenuation alpha)
  - omega_beta.png       (Stage 6 Drude negative-index dispersion + FDTD extracted beta)
  - drude_spectrum.png   (Stage 6 Drude slab |Gamma(f)| and |T(f)| vs Fresnel/Airy)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fdtd.analysis import (
    analytic_lossy_alpha,
    analytic_slab_spectrum,
    compute_reflection_transmission_spectrum,
    extract_beta_from_probes,
)
from fdtd.media import (
    DrudeConfig,
    dielectric_half_space,
    dielectric_slab,
    drude_permittivity_permeability,
    run_drude_fdtd,
)
from fdtd.solver import (
    C0,
    ETA0,
    FDTDConfig,
    fdtd_1d,
    measure_standing_wave_vswr,
    theoretical_gamma,
    theoretical_vswr,
)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Sweep epsr in {1.5, 2, 4, 9, 16}: Gamma and VSWR validation table
    # -------------------------------------------------------------------------
    rows = []
    for eps_r in [1.5, 2.0, 4.0, 9.0, 16.0]:
        epsr_arr, _ = dielectric_half_space(450, 225, 1.0, eps_r, subcell_avg=True)
        # Pulse reflection (spread=18 ensures >= 10 PPW even inside eps_r=16)
        res_p = fdtd_1d(
            FDTDConfig(nz=450, nt=1200, dz=1e-3, src_pos=60, probe_pos=140, t0=75, spread=18, epsr=epsr_arr)
        )
        res_ref = fdtd_1d(
            FDTDConfig(nz=450, nt=1200, dz=1e-3, src_pos=60, probe_pos=140, t0=75, spread=18)
        )
        e_r = res_p.probe_E - res_ref.probe_E
        gamma_sim = float(e_r[np.argmax(np.abs(e_r))]) / float(np.max(res_ref.probe_E))
        gamma_th = theoretical_gamma(ETA0, ETA0 / np.sqrt(eps_r))
        gamma_err = abs(gamma_sim - gamma_th) / abs(gamma_th) * 100.0

        # Sinusoidal steady-state VSWR measured over >= 1.5 full wave cycles
        freq_sw = 3.0e9
        stride_sw = 2
        res_s = fdtd_1d(
            FDTDConfig(
                nz=450, nt=3000, dz=1e-3, source_type="sinusoid", src_pos=50,
                freq_hz=freq_sw, spread=30.0, snapshot_stride=stride_sw, epsr=epsr_arr,
            )
        )
        cycle_frames = int(np.ceil(1.5 / (freq_sw * res_s.dt * stride_sw)))
        _, vswr_sim = measure_standing_wave_vswr(res_s.frames_E, z_slice=slice(80, 210), tail_frames=cycle_frames)
        vswr_th = theoretical_vswr(gamma_th)
        vswr_err = abs(vswr_sim - vswr_th) / vswr_th * 100.0

        rows.append(
            {
                "epsr": eps_r,
                "Gamma_theory": gamma_th,
                "Gamma_sim": gamma_sim,
                "Gamma_err_pct": gamma_err,
                "VSWR_theory": vswr_th,
                "VSWR_sim": vswr_sim,
                "VSWR_err_pct": vswr_err,
            }
        )

    df_val = pd.DataFrame(rows)
    df_val.to_csv(out_dir / "validation_table.csv", index=False)
    print("\n=== Stage 3 Validation Table (Dielectric Half-Space Sweep) ===")
    print(df_val.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # -------------------------------------------------------------------------
    # 2. Dielectric Slab Spectrum |Gamma(f)| and |T(f)| vs Analytic Airy Formula
    # -------------------------------------------------------------------------
    nz_s, dz_s = 500, 0.5e-3
    slab_start, slab_cells = 220, 40  # thickness = 20 mm, eps_r = 4.0 -> Fabry-Perot nulls every 3.75 GHz
    epsr_slab, _ = dielectric_slab(nz_s, slab_start, slab_cells, epsr_slab=4.0)
    res_slab = fdtd_1d(
        FDTDConfig(
            nz=nz_s, nt=2600, dz=dz_s, source_type="modulated_gaussian",
            src_pos=60, probe_pos=150, t0=80.0, spread=20.0, freq_hz=7.5e9,
            snapshot_stride=20, epsr=epsr_slab,
        )
    )
    # Also capture transmitted wave at far side z=320
    res_slab_t = fdtd_1d(
        FDTDConfig(
            nz=nz_s, nt=2600, dz=dz_s, source_type="modulated_gaussian",
            src_pos=60, probe_pos=320, t0=80.0, spread=20.0, freq_hz=7.5e9,
            snapshot_stride=2601, epsr=epsr_slab,
        )
    )
    res_bg_r = fdtd_1d(
        FDTDConfig(
            nz=nz_s, nt=2600, dz=dz_s, source_type="modulated_gaussian",
            src_pos=60, probe_pos=150, t0=80.0, spread=20.0, freq_hz=7.5e9,
            snapshot_stride=2601,
        )
    )
    res_bg_t = fdtd_1d(
        FDTDConfig(
            nz=nz_s, nt=2600, dz=dz_s, source_type="modulated_gaussian",
            src_pos=60, probe_pos=320, t0=80.0, spread=20.0, freq_hz=7.5e9,
            snapshot_stride=2601,
        )
    )
    spec = compute_reflection_transmission_spectrum(
        res_slab.probe_E, res_bg_r.probe_E, res_slab.dt,
        probe_trans_struct=res_slab_t.probe_E, probe_trans_ref=res_bg_t.probe_E,
        energy_thresh_rel=0.05,
    )
    v = spec["valid"]
    freqs_v = spec["freqs"][v]
    g_airy, t_airy = analytic_slab_spectrum(freqs_v, slab_cells * dz_s, n1=1.0, n2=2.0, n3=1.0)
    slab_g_mae = float(np.mean(np.abs(np.abs(spec["gamma"][v]) - np.abs(g_airy))))
    slab_t_mae = float(np.mean(np.abs(np.abs(spec["T"][v]) - np.abs(t_airy))))
    slab_g_max = float(np.max(np.abs(np.abs(spec["gamma"][v]) - np.abs(g_airy))))
    print(f"\n=== Dielectric Slab Spectrum Errors (valid band {freqs_v[0]/1e9:.2f}-{freqs_v[-1]/1e9:.2f} GHz) ===")
    print(f"|Gamma(f)| MAE = {slab_g_mae:.4f} (max = {slab_g_max:.4f}), |T(f)| MAE = {slab_t_mae:.4f}")

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(freqs_v / 1e9, np.abs(g_airy), "-", lw=2.2, color="#1f77b4", label="Analytic Airy |Gamma(f)|")
    ax.plot(freqs_v[::6] / 1e9, np.abs(spec["gamma"][v])[::6], "o", ms=5, color="#d62728", label="FDTD |Gamma(f)|")
    ax.plot(freqs_v / 1e9, np.abs(t_airy), "-", lw=2.0, color="#2ca02c", label="Analytic Airy |T(f)|")
    ax.plot(freqs_v[::6] / 1e9, np.abs(spec["T"][v])[::6], "s", ms=4.5, color="#ff7f0e", label="FDTD |T(f)|")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Dielectric Slab (d = 20 mm, eps_r = 4): FDTD vs. Analytic Airy Spectrum", fontweight="bold")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "slab_spectrum.png", dpi=200)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. Lossy Medium Decay vs Analytical Attenuation Constant alpha
    # -------------------------------------------------------------------------
    sigma_val = 0.08
    eps_loss = 2.0
    epsr_l, sig_l = dielectric_half_space(500, 180, epsr_left=eps_loss, epsr_right=eps_loss, sigma_right=sigma_val)
    freq_l = 4.0e9
    res_loss = fdtd_1d(
        FDTDConfig(
            nz=500, nt=2400, dz=0.5e-3, source_type="sinusoid",
            src_pos=50, spread=30.0, freq_hz=freq_l, snapshot_stride=2,
            epsr=epsr_l, sigma=sig_l,
        )
    )
    z_loss_slice = slice(185, 420)
    env_loss = np.max(np.abs(res_loss.frames_E[-60:, z_loss_slice]), axis=0)
    z_rel = res_loss.z[z_loss_slice] - res_loss.z[180]
    alpha_th = float(analytic_lossy_alpha(freq_l, eps_loss, sigma_val))
    env_th = env_loss[0] * np.exp(-alpha_th * (z_rel - z_rel[0]))

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(z_rel * 100.0, env_loss, lw=2.0, color="#1f77b4", label="FDTD Steady-State |Ex| Envelope")
    ax.plot(z_rel * 100.0, env_th, "--", lw=2.0, color="#d62728", label=f"Analytic exp(-alpha z), alpha={alpha_th:.2f} Np/m")
    ax.set_xlabel("Penetration Depth into Lossy Medium (cm)")
    ax.set_ylabel("|Ex| Amplitude (V/m)")
    ax.set_title(f"Lossy Dielectric Decay (eps_r={eps_loss}, sigma={sigma_val} S/m, f={freq_l/1e9:.1f} GHz)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "lossy_decay.png", dpi=200)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 4. Stage 6: Negative-Index Drude Metamaterial (omega-beta & FDTD Spectrum)
    # -------------------------------------------------------------------------
    fp_e = 12.0e9
    fp_m = 10.5e9  # Slightly detuned wp_m gives non-zero Fresnel |Gamma(f)| to compare cleanly
    gamma_d = 0.25e9
    f_band = np.linspace(2.0e9, 18.0e9, 600)
    w_band = 2.0 * np.pi * f_band
    eps_d, mu_d, n_d = drude_permittivity_permeability(w_band, 2 * np.pi * fp_e, 2 * np.pi * fp_m, gamma_d, gamma_d)
    beta_ana = np.real(w_band * n_d / C0)

    # Matched DNG case (fp_e = fp_m = 12 GHz) for clear beta(w) extraction
    d_cfg = DrudeConfig(
        nz=600, nt=2800, dz=0.5e-3, fp_e_hz=12.0e9, fp_m_hz=12.0e9,
        gamma_hz=0.2e9, f0_hz=8.5e9, t0_steps=180.0, spread_steps=50.0,
        slab_start=240, slab_cells=120, probe_in1_pos=255, probe_in2_pos=257,
    )
    res_drude = run_drude_fdtd(d_cfg)
    freqs_b, beta_fdtd, valid_b = extract_beta_from_probes(
        res_drude.probe_in1, res_drude.probe_in2, res_drude.dt,
        dist_m=(d_cfg.probe_in2_pos - d_cfg.probe_in1_pos) * d_cfg.dz,
        energy_thresh_rel=0.08,
    )

    # Analytic curve for matched Drude (fp=12 GHz)
    _, _, n_match = drude_permittivity_permeability(
        2 * np.pi * f_band, 2 * np.pi * 12e9, 2 * np.pi * 12e9, 2 * np.pi * 0.2e9, 2 * np.pi * 0.2e9
    )
    beta_match = np.real(2 * np.pi * f_band * n_match / C0)

    # Quantify beta(f) error over strong incident spectrum band
    _, _, n_b_th = drude_permittivity_permeability(
        2 * np.pi * freqs_b[valid_b], 2 * np.pi * 12e9, 2 * np.pi * 12e9, 2 * np.pi * 0.2e9, 2 * np.pi * 0.2e9
    )
    beta_b_th = np.real(2 * np.pi * freqs_b[valid_b] * n_b_th / C0)
    beta_rel_err = float(np.mean(np.abs(beta_fdtd[valid_b] - beta_b_th) / np.maximum(np.abs(beta_b_th), 10.0)) * 100.0)
    print(f"\n=== Stage 6 Drude Dispersion Error ===")
    print(f"Mean relative |beta_fdtd - beta_analytic| over active band: {beta_rel_err:.2f}%")

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(beta_match, f_band / 1e9, lw=2.2, color="#1f77b4", label="Analytic Drude omega-beta (n < 0 for f < f_p)")
    ax.plot(beta_fdtd[valid_b][::4], freqs_b[valid_b][::4] / 1e9, "o", ms=5, color="#d62728", label="FDTD Extracted beta(f)")
    ax.axvline(0.0, color="gray", ls=":", lw=1.0)
    ax.axhline(12.0 / np.sqrt(2.0), color="#2ca02c", ls="--", lw=1.2, label=f"n = -1 point ({12.0/np.sqrt(2.0):.2f} GHz)")
    ax.axhline(12.0, color="black", ls="--", lw=1.0, label="Plasma freq f_p = 12.0 GHz")
    ax.set_xlabel("Propagation Constant Re(beta) [rad/m]")
    ax.set_ylabel("Frequency (GHz)")
    ax.set_title("Stage 6: Negative-Index Drude Metamaterial Dispersion (omega vs beta)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "omega_beta.png", dpi=200)
    plt.close(fig)

    # Check Fresnel |Gamma(f)| and |T(f)| for mismatched Drude slab (fp_e=12 GHz, fp_m=10.5 GHz)
    d_cfg_spec = DrudeConfig(
        nz=600, nt=5000, dz=0.5e-3, fp_e_hz=fp_e, fp_m_hz=fp_m, gamma_hz=gamma_d,
        f0_hz=9.5e9, t0_steps=180.0, spread_steps=35.0,
        slab_start=240, slab_cells=80, probe_refl_pos=150, probe_trans_pos=400, enable_slab=True,
    )
    res_ds = run_drude_fdtd(d_cfg_spec)
    d_cfg_bg = DrudeConfig(
        nz=600, nt=5000, dz=0.5e-3, f0_hz=9.5e9, t0_steps=180.0, spread_steps=35.0,
        probe_refl_pos=150, probe_trans_pos=400, enable_slab=False,
    )
    res_db = run_drude_fdtd(d_cfg_bg)
    d_spec = compute_reflection_transmission_spectrum(
        res_ds.probe_refl, res_db.probe_refl, res_ds.dt,
        probe_trans_struct=res_ds.probe_trans, probe_trans_ref=res_db.probe_trans,
        energy_thresh_rel=0.05,
    )
    vd = d_spec["valid"]
    f_d = d_spec["freqs"][vd]
    eps_f, mu_f, n_f = drude_permittivity_permeability(
        2 * np.pi * f_d, 2 * np.pi * fp_e, 2 * np.pi * fp_m, 2 * np.pi * gamma_d, 2 * np.pi * gamma_d
    )
    eta_f = ETA0 * np.sqrt(mu_f / eps_f + 0j)
    # Match sign of eta_f to passive Re(eta) >= 0
    eta_f = np.where(np.real(eta_f) < 0, -eta_f, eta_f)
    g_d_th, t_d_th = analytic_slab_spectrum(f_d, d_cfg_spec.slab_cells * d_cfg_spec.dz, n1=1.0, n2=n_f, n3=1.0, eta1=ETA0, eta2=eta_f, eta3=ETA0)
    # Quantify Drude Fresnel spectrum agreement inside strong passband/stopband (>= 4 GHz)
    strong = f_d >= 4.0e9
    drude_g_mae = float(np.mean(np.abs(np.abs(d_spec["gamma"][vd][strong]) - np.abs(g_d_th[strong]))))
    drude_t_mae = float(np.mean(np.abs(np.abs(d_spec["T"][vd][strong]) - np.abs(t_d_th[strong]))))
    print(f"=== Stage 6 Drude Slab Spectrum Errors (f >= 4 GHz) ===")
    print(f"|Gamma(f)| MAE = {drude_g_mae:.4f}, |T(f)| MAE = {drude_t_mae:.4f}")

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(f_d / 1e9, np.abs(g_d_th), "-", lw=2.2, color="#1f77b4", label="Analytic Drude |Gamma(f)|")
    ax.plot(f_d[::6] / 1e9, np.abs(d_spec["gamma"][vd])[::6], "o", ms=5, color="#d62728", label="FDTD |Gamma(f)|")
    ax.plot(f_d / 1e9, np.abs(t_d_th), "-", lw=2.0, color="#2ca02c", label="Analytic Drude |T(f)|")
    ax.plot(f_d[::6] / 1e9, np.abs(d_spec["T"][vd])[::6], "s", ms=4.5, color="#ff7f0e", label="FDTD |T(f)|")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Stage 6: Drude Negative-Index Slab |Gamma(f)| & |T(f)| vs Analytic Fresnel", fontweight="bold")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "drude_spectrum.png", dpi=200)
    plt.close(fig)
    print(f"Saved validation_table.csv, slab_spectrum.png, lossy_decay.png, omega_beta.png, drude_spectrum.png to {out_dir}")


if __name__ == "__main__":
    main()
