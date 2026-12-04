"""Stage 3 Grid Convergence Study across 6 spatial grid resolutions (8 mm down to 0.25 mm).

Prints each consecutive grid pair's log-log slope and the overall fitted slope
to verify second-order O(dz^2) accuracy of the 1D Yee FDTD scheme.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdtd.media import dielectric_half_space
from fdtd.solver import C0, ETA0, FDTDConfig, fdtd_1d, theoretical_gamma


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    domain_m = 0.64
    sigma_t = 3.2e-11  # 32 ps pulse width: resolved even at dz = 8 mm
    t0_s = 1.6e-10
    total_time_s = 3.0e-9
    eps_right = 4.0
    gamma_th = theoretical_gamma(ETA0, ETA0 / np.sqrt(eps_right))  # -1/3

    dz_list = [8.0e-3, 4.0e-3, 2.0e-3, 1.0e-3, 0.5e-3, 0.25e-3]
    errors = []

    print("\n=== 6-Grid Spatial Convergence Study ===")
    for dz in dz_list:
        courant = 0.5
        dt = courant * dz / C0
        nz = int(round(domain_m / dz))
        nt = int(round(total_time_s / dt))
        iface_idx = int(round(0.32 / dz))
        src_idx = int(round(0.08 / dz))
        probe_idx = int(round(0.18 / dz))

        epsr, _ = dielectric_half_space(nz, iface_idx, 1.0, eps_right, subcell_avg=True)
        res_s = fdtd_1d(
            FDTDConfig(
                nz=nz, nt=nt, dz=dz, courant=courant,
                src_pos=src_idx, probe_pos=probe_idx,
                t0=t0_s / dt, spread=sigma_t / dt, snapshot_stride=nt + 1, epsr=epsr,
            )
        )
        res_bg = fdtd_1d(
            FDTDConfig(
                nz=nz, nt=nt, dz=dz, courant=courant,
                src_pos=src_idx, probe_pos=probe_idx,
                t0=t0_s / dt, spread=sigma_t / dt, snapshot_stride=nt + 1,
            )
        )
        refl = res_s.probe_E - res_bg.probe_E
        gamma_sim = float(refl[np.argmax(np.abs(refl))]) / float(np.max(res_bg.probe_E))
        err = abs(gamma_sim - gamma_th)
        errors.append(err)
        print(f"dz = {dz*1e3:5.2f} mm | nz = {nz:4d} | Gamma_sim = {gamma_sim:.6f} | abs error = {err:.6e}")

    print("\n--- Pairwise Convergence Slopes ---")
    for i in range(len(dz_list) - 1):
        pair_slope = np.log10(errors[i] / errors[i + 1]) / np.log10(dz_list[i] / dz_list[i + 1])
        print(f"  {dz_list[i]*1e3:4.2f} mm -> {dz_list[i+1]*1e3:4.2f} mm : slope = {pair_slope:.3f}")

    dz_arr = np.array(dz_list)
    err_arr = np.array(errors)
    slope, intercept = np.polyfit(np.log10(dz_arr), np.log10(err_arr), 1)
    print(f"Overall log-log convergence slope (6 grids) = {slope:.3f} (expected ~ 2.0)")

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.loglog(dz_arr * 1e3, err_arr, "o-", lw=2, ms=7, color="#1f77b4", label="FDTD |Gamma_sim - Gamma_th|")
    fit_y = 10 ** (intercept + slope * np.log10(dz_arr))
    ax.loglog(dz_arr * 1e3, fit_y, "--", lw=1.8, color="#d62728", label=f"6-Grid Linear Fit (slope = {slope:.2f})")
    ax.set_xlabel("Spatial Grid Step dz (mm)")
    ax.set_ylabel("Absolute Reflection Error |Gamma_sim - Gamma_th|")
    ax.set_title("1D Yee FDTD 6-Grid Spatial Convergence Study (Second-Order Accuracy)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
