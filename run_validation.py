"""Phase 2 & 3 Physics Validation Script.

Verifies the 1D FDTD Maxwell solver and Transmission Line simulator against
analytical electromagnetics and transmission-line formulas, and saves key plots
to report/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdtd.plots import plot_snapshots, plot_spacetime, plot_standing_wave, plot_tdr_waveform
from fdtd.solver import (
    C0,
    EPS0,
    ETA0,
    FDTDConfig,
    fdtd_1d,
    measure_standing_wave_vswr,
    theoretical_gamma,
    theoretical_vswr,
)
from fdtd.tline import TLineConfig, simulate_tline, single_stub_match


def main() -> None:
    fig_dir = Path(__file__).resolve().parent / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Free-Space Mur ABC Validation ===")
    res_free = fdtd_1d(FDTDConfig(nz=400, nt=1200, src_pos=50, probe_pos=40, t0=60, spread=12))
    residual = float(np.max(np.abs(res_free.Ex_final)))
    print(f"Max residual E-field after pulse exits grid: {residual:.3e} V/m")

    print("\n=== 2. Dielectric Interface Validation (epsr=1 -> epsr=4) ===")
    epsr = np.ones(400)
    epsr[200:] = 4.0
    res_diel = fdtd_1d(
        FDTDConfig(nz=400, nt=1200, src_pos=60, probe_pos=120, t0=60, spread=10, epsr=epsr)
    )
    # Incident passes probe=120 first (first ~300 steps), reflected returns later
    probe = res_diel.probe_E
    inc_peak = float(np.max(probe[:260]))
    refl_min = float(np.min(probe[300:]))
    gamma_num = refl_min / inc_peak
    gamma_ana = theoretical_gamma(ETA0, ETA0 / 2.0)  # -1/3
    err_pct = abs(gamma_num - gamma_ana) / abs(gamma_ana) * 100.0
    print(f"Analytical Gamma = {gamma_ana:.5f}, FDTD Gamma = {gamma_num:.5f} (rel error = {err_pct:.3f}%)")

    fig1 = plot_snapshots(
        res_diel.z,
        res_diel.frames_t,
        res_diel.frames_E,
        res_diel.frames_H,
        frame_indices=[15, 32, 48, 65],
        title="Dielectric Interface (eps_r = 1 -> 4): Incident, Reflected & Transmitted",
        interface_z=200 * res_diel.dz,
    )
    fig1.savefig(fig_dir / "01_dielectric_snapshots.png", dpi=150)
    plt.close(fig1)

    fig2 = plot_spacetime(
        res_diel.z,
        res_diel.frames_t,
        res_diel.frames_E,
        title="Space-Time (z-t) Diagram: Dielectric Interface at z = 0.20 m",
        cbar_label="Ex (V/m)",
        marker_z=200 * res_diel.dz,
    )
    fig2.savefig(fig_dir / "02_spacetime_dielectric.png", dpi=150)
    plt.close(fig2)

    print("\n=== 3. Lossy Medium Attenuation Check ===")
    sigma = np.zeros(400)
    sigma[180:] = 0.05  # S/m
    res_loss = fdtd_1d(
        FDTDConfig(nz=400, nt=900, src_pos=50, probe_pos=40, t0=50, spread=10, sigma=sigma)
    )
    peak_before = float(np.max(np.abs(res_loss.frames_E[:, 150])))
    peak_after = float(np.max(np.abs(res_loss.frames_E[:, 260])))
    print(f"Peak |Ex| at z=150: {peak_before:.4f}, at z=260 (lossy): {peak_after:.4f}")

    print("\n=== 4. Sinusoidal Standing Wave & VSWR (PEC at right end) ===")
    epsr_sw = np.ones(400)
    epsr_sw[250:] = 9.0  # Gamma = (1-3)/(1+3) = -0.5 -> VSWR = 3.0
    res_sw = fdtd_1d(
        FDTDConfig(
            nz=400,
            nt=2400,
            dz=1e-3,
            source_type="sinusoid",
            src_pos=40,
            freq_hz=3.0e9,
            spread=30.0,
            snapshot_stride=4,
            epsr=epsr_sw,
        )
    )
    z_slice = slice(80, 230)
    env, vswr_meas = measure_standing_wave_vswr(res_sw.frames_E, z_slice=z_slice, tail_frames=40)
    vswr_ana = theoretical_vswr(theoretical_gamma(ETA0, ETA0 / 3.0))  # 3.0
    vswr_err = abs(vswr_meas - vswr_ana) / vswr_ana * 100.0
    print(f"Analytical VSWR = {vswr_ana:.4f}, Measured VSWR = {vswr_meas:.4f} (error = {vswr_err:.2f}%)")

    fig3 = plot_standing_wave(
        res_sw.z,
        env,
        z_slice=z_slice,
        measured_vswr=vswr_meas,
        theoretical_vswr_val=vswr_ana,
    )
    fig3.savefig(fig_dir / "03_standing_wave_vswr.png", dpi=150)
    plt.close(fig3)

    print("\n=== 5. Transmission Line Load & Fault Validation ===")
    for r_l in [0.0, 15.0, 25.0, 50.0, 100.0, 250.0, np.inf]:
        tl_res = simulate_tline(
            TLineConfig(
                length_m=20.0,
                nz=400,
                nt=2000,
                z0=50.0,
                eps_eff=2.25,
                load_r=r_l,
                fault_type="none",
                pulse_width_steps=14.0,
                t0_steps=55.0,
            )
        )
        refl = tl_res.reflected_v
        inc = tl_res.incident_v
        idx_peak = int(np.argmax(np.abs(refl)))
        gamma_peak = float(refl[idx_peak]) / float(np.max(inc))
        gamma_area = float(np.sum(refl)) / float(np.sum(inc))
        gamma_th = tl_res.expected_gamma_load
        print(
            f"R_L = {r_l:6.1f} Ohm | Gamma_ana = {gamma_th:+.4f} | "
            f"FDTD peak = {gamma_peak:+.4f}, flux-area = {gamma_area:+.4f} (|err|={abs(gamma_area - gamma_th):.4f})"
        )

    # Fault distance ToF validation (bump fault at 35% of 20m = 7.0m)
    tl_fault = simulate_tline(
        TLineConfig(
            length_m=20.0,
            nz=400,
            nt=2000,
            z0=50.0,
            eps_eff=2.25,
            load_r=150.0,
            fault_type="bump",
            fault_pos_frac=0.35,
            bump_z=20.0,
        )
    )
    t_inc_peak = float(tl_fault.t[np.argmax(tl_fault.incident_v)])
    # First echo peak (from bump fault)
    refl_abs = np.abs(tl_fault.reflected_v)
    t_fault_peak = float(tl_fault.t[np.argmax(refl_abs)])
    d_est = tl_fault.v_p * (t_fault_peak - t_inc_peak) / 2.0 + tl_fault.z[2]
    print(f"Fault ToF test: True = 7.000 m, FDTD ToF estimate = {d_est:.3f} m")

    fig4 = plot_tdr_waveform(
        tl_fault.t,
        tl_fault.sensor_v,
        tl_fault.reflected_v,
        title="TDR Waveform: Impedance Bump Fault at 7.0 m + Load R_L = 150 Ohm",
    )
    fig4.savefig(fig_dir / "04_tline_tdr_bump_fault.png", dpi=150)
    plt.close(fig4)

    print("\n=== 6. Theme 6 Single-Stub Matching Verification in FDTD ===")
    freq = 60.0e6  # 60 MHz -> lambda ~ 3.33 m on eps_eff=2.25 line
    r_load = 150.0
    d_stub, l_stub = single_stub_match(z0=50.0, load_r=r_load, freq_hz=freq, eps_eff=2.25)
    unmatched = simulate_tline(
        TLineConfig(
            length_m=20.0,
            nz=400,
            nt=3500,
            z0=50.0,
            eps_eff=2.25,
            load_r=r_load,
            source_type="sinusoid",
            freq_hz=freq,
            pulse_width_steps=40.0,
            snapshot_stride=5,
            stub_enabled=False,
        )
    )
    matched = simulate_tline(
        TLineConfig(
            length_m=20.0,
            nz=400,
            nt=3500,
            z0=50.0,
            eps_eff=2.25,
            load_r=r_load,
            source_type="sinusoid",
            freq_hz=freq,
            pulse_width_steps=40.0,
            snapshot_stride=5,
            stub_enabled=True,
            stub_dist_from_load_m=d_stub,
            stub_length_m=l_stub,
            stub_termination="short",
        )
    )
    # Measure VSWR upstream of the stub (cells 50..250)
    _, vswr_before = measure_standing_wave_vswr(unmatched.frames_V, z_slice=slice(50, 250), tail_frames=40)
    _, vswr_after = measure_standing_wave_vswr(matched.frames_V, z_slice=slice(50, 250), tail_frames=40)
    print(
        f"Stub design (d={d_stub:.3f} m, l={l_stub:.3f} m): "
        f"VSWR before = {vswr_before:.3f} -> VSWR after = {vswr_after:.3f}"
    )
    print(f"\nSaved validation figures to: {fig_dir}")


if __name__ == "__main__":
    main()
