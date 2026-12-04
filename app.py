"""Interactive Streamlit App for 1D FDTD Physics, ML Fault/Load Identification, and Stub Matching.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data.generate_dataset import FAULT_CLASSES
from fdtd.analysis import (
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
from fdtd.plots import (
    animate_waves,
    plot_snapshots,
    plot_spacetime,
    plot_standing_wave,
    plot_tdr_waveform,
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
from fdtd.tline import TLineConfig, simulate_tline, single_stub_match
from ml.analytical import predict_analytical
from ml.features import extract_features_batch
from ml.train_cnn import load_cnn_model, prepare_cnn_inputs, predict_cnn
from ml.train_rf import predict_rf

ROOT = Path(__file__).resolve().parent
RF_PATH = ROOT / "ml" / "artifacts" / "rf_bundle.joblib"
CNN_PATH = ROOT / "ml" / "artifacts" / "cnn_model.joblib"
CSV_PATH = ROOT / "report" / "model_comparison.csv"
FIG_DIR = ROOT / "report" / "figures"
OUT_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="Physics-Informed ML Transmission Line FDTD Lab",
    layout="wide",
)


@st.cache_resource
def load_ml_models():
    rf_bundle = joblib.load(RF_PATH) if RF_PATH.exists() else None
    cnn_model = load_cnn_model(CNN_PATH) if CNN_PATH.exists() else None
    return rf_bundle, cnn_model


def _resample_to_model(wave: np.ndarray, target_len: int = 270) -> np.ndarray:
    """Resample a simulation waveform cleanly to match the trained 1D-CNN input length."""
    if len(wave) == target_len:
        return wave.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, len(wave))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.interp(x_new, x_old, wave).astype(np.float32)


def main() -> None:
    st.title("Physics-Informed ML Transmission Line Fault & Load Diagnostics")
    st.caption(
        "1D Yee-Grid FDTD Maxwell & Telegrapher Solver + Analytical Physics + Random Forest + 1D-CNN + Stub Matching"
    )

    rf_bundle, cnn_model = load_ml_models()

    tab_tl, tab_fdtd, tab_meta, tab_match, tab_bench = st.tabs(
        [
            "Transmission Line + ML Diagnostics",
            "1D Maxwell FDTD Explorer",
            "Negative-Index Drude Metamaterial",
            "Theme 6: ML-Assisted Stub Matching",
            "Benchmarks & Validation Plots",
        ]
    )

    # =========================================================================
    # TAB 1: Transmission Line Simulator + ML Fault & Load Prediction
    # =========================================================================
    with tab_tl:
        ctrl_col, view_col = st.columns([1, 2.4], gap="large")
        with ctrl_col:
            st.subheader("Transmission Line Parameters")
            length_m = st.slider("Line Length (m)", 10.0, 40.0, 20.0, 2.0)
            z0 = st.slider("Characteristic Impedance Z0 (Ohm)", 25.0, 100.0, 50.0, 5.0)
            eps_eff = st.slider("Effective Permittivity eps_eff", 1.0, 4.5, 2.25, 0.25)

            load_mode = st.selectbox("Load Termination", ["Resistive R_L", "Short (0 Ohm)", "Open (inf)"])
            if load_mode == "Short (0 Ohm)":
                load_r = 0.0
            elif load_mode == "Open (inf)":
                load_r = float("inf")
            else:
                load_r = st.slider("Load Resistance R_L (Ohm)", 10.0, 500.0, 120.0, 5.0)

            fault_type = st.selectbox("Fault Type", ["none", "open", "short", "bump", "two_faults"], index=3)
            fault_pos_frac = st.slider("Fault Position (% of line)", 12, 86, 40, 1) / 100.0
            fault_pos2_frac = 0.72
            bump_z = z0
            bump2_z = z0
            if fault_type in ("bump", "two_faults"):
                bump_z = st.slider("Bump 1 Impedance Z_bump (Ohm)", 12.0, 150.0, 25.0, 1.0)
            if fault_type == "two_faults":
                fault_pos2_frac = st.slider("Fault 2 Position (% of line)", 54, 86, 70, 1) / 100.0
                bump2_z = st.slider("Bump 2 Impedance Z_bump2 (Ohm)", 12.0, 150.0, 80.0, 1.0)

            pw_steps = st.select_slider("Pulse Width (time steps)", options=[4.0, 6.0, 8.0, 10.0, 12.0, 14.0], value=8.0)
            snr_db = st.slider("Sensor Noise SNR (dB)", 0, 45, 28, 1)
            run_anim = st.checkbox("Generate E/H (V/I) Travelling GIF", value=False)

        with view_col:
            tl_cfg = TLineConfig(
                length_m=length_m,
                nz=250,
                nt=1350,
                z0=z0,
                eps_eff=eps_eff,
                load_r=load_r,
                fault_type=fault_type,
                fault_pos_frac=fault_pos_frac,
                fault_pos2_frac=fault_pos2_frac,
                bump_z=bump_z,
                bump2_z=bump2_z,
                bump_cells=10,
                pulse_width_steps=float(pw_steps),
                t0_steps=max(4.0 * float(pw_steps), 22.0),
                sensor_pos=2,
                snapshot_stride=10,
                noise_snr_db=float(snr_db),
                seed=7,
            )
            tl_res = simulate_tline(tl_cfg)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Phase Velocity v_p", f"{tl_res.v_p / 1e8:.3f} x 10^8 m/s")
            c2.metric("True Load Gamma", f"{tl_res.expected_gamma_load:+.3f}")
            vswr_str = "inf" if np.isinf(tl_res.expected_vswr_load) else f"{tl_res.expected_vswr_load:.2f}"
            c3.metric("True Load VSWR", vswr_str)
            c4.metric("True Fault Pos", "N/A (Healthy)" if fault_type == "none" else f"{fault_pos_frac*length_m:.2f} m ({fault_pos_frac*100:.0f}%)")

            # Run Analytical, RF, and 1D-CNN predictions
            sw_rs = _resample_to_model(tl_res.sensor_v, 270)[None, :]
            iw_rs = _resample_to_model(tl_res.incident_v, 270)[None, :]
            t_rs = np.linspace(tl_res.t[0], tl_res.t[-1], 270)

            ana_pr = predict_analytical(sw_rs, iw_rs, t_rs, length_m, tl_res.v_p, z0)
            pred_rows = [
                {
                    "Method": "Analytical (ToF + Gamma)",
                    "Fault Type": FAULT_CLASSES[int(ana_pr["fault_label"][0])],
                    "Fault Loc (m)": "-" if ana_pr["fault_label"][0] == 0 else f"{ana_pr['fault_pos_frac'][0]*length_m:.2f} m ({ana_pr['fault_pos_frac'][0]*100:.1f}%)",
                    "Pred Gamma_L": f"{ana_pr['gamma_load'][0]:+.3f}",
                    "Pred R_L (Ohm)": "inf" if ana_pr["gamma_load"][0] > 0.96 else f"{ana_pr['load_r'][0]:.1f}",
                }
            ]

            if rf_bundle is not None:
                feats = extract_features_batch(sw_rs, iw_rs, t_rs, length_m, tl_res.v_p)
                rf_pr = predict_rf(rf_bundle, feats, z0)
                rf_cls = FAULT_CLASSES[int(rf_pr["fault_label"][0])]
                conf = float(rf_pr["confidence"][0]) * 100.0
                if bool(rf_pr["is_uncertain"][0]):
                    rf_cls = f"UNCERTAIN ({rf_cls}, {conf:.0f}%)"
                else:
                    rf_cls = f"{rf_cls} ({conf:.0f}% conf)"
                pred_rows.append(
                    {
                        "Method": "Random Forest (Physics-Informed + Uncertainty)",
                        "Fault Type": rf_cls,
                        "Fault Loc (m)": "-" if rf_pr["fault_label"][0] == 0 else f"{rf_pr['fault_pos_frac'][0]*length_m:.2f} m ({rf_pr['fault_pos_frac'][0]*100:.1f}%)",
                        "Pred Gamma_L": f"{rf_pr['gamma_load'][0]:+.3f}",
                        "Pred R_L (Ohm)": "inf" if rf_pr["gamma_load"][0] > 0.96 else f"{rf_pr['load_r'][0]:.1f}",
                    }
                )

            sal_map = None
            if cnn_model is not None:
                x_cnn = prepare_cnn_inputs(sw_rs, iw_rs)
                cnn_pr = predict_cnn(cnn_model, x_cnn, z0)
                pred_cls_i = int(cnn_pr["fault_label"][0])
                sal_map = cnn_model.saliency(x_cnn[0], target_class=pred_cls_i)
                pred_rows.append(
                    {
                        "Method": "1D-CNN (Raw Waveform)",
                        "Fault Type": FAULT_CLASSES[pred_cls_i],
                        "Fault Loc (m)": "-" if pred_cls_i == 0 else f"{cnn_pr['fault_pos_frac'][0]*length_m:.2f} m ({cnn_pr['fault_pos_frac'][0]*100:.1f}%)",
                        "Pred Gamma_L": f"{cnn_pr['gamma_load'][0]:+.3f}",
                        "Pred R_L (Ohm)": "inf" if cnn_pr["gamma_load"][0] > 0.96 else f"{cnn_pr['load_r'][0]:.1f}",
                    }
                )

            st.subheader("Model Predictions vs. Ground Truth")
            st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)

            col_a, col_b = st.columns(2)
            with col_a:
                fig_tdr = plot_tdr_waveform(tl_res.t, tl_res.sensor_v, tl_res.reflected_v)
                if sal_map is not None:
                    sal_norm = sal_map / (np.max(sal_map) + 1e-9)
                    ax_tdr = fig_tdr.axes[0]
                    scale = max(float(np.max(np.abs(tl_res.reflected_v))), 0.2)
                    ax_tdr.fill_between(
                        t_rs * 1e9, 0, sal_norm * scale * 0.8, color="#ff7f0e", alpha=0.30, label="1D-CNN Saliency"
                    )
                    ax_tdr.legend(loc="best", fontsize=8)
                st.pyplot(fig_tdr)
                plt.close(fig_tdr)

            with col_b:
                marker = fault_pos_frac * length_m if fault_type != "none" else None
                fig_zt = plot_spacetime(
                    tl_res.z,
                    tl_res.frames_t,
                    tl_res.frames_V,
                    title="Transmission Line Space-Time V(z, t)",
                    cbar_label="Voltage V (V)",
                    marker_z=marker,
                )
                st.pyplot(fig_zt)
                plt.close(fig_zt)

            fig_snap = plot_snapshots(
                tl_res.z,
                tl_res.frames_t,
                tl_res.frames_V,
                tl_res.frames_I,
                labels=("V(z) [V]", "I(z)*Z0 [V]"),
                scale_H=z0,
                title="Voltage & Scaled Current Snapshots",
                interface_z=marker,
            )
            st.pyplot(fig_snap)
            plt.close(fig_snap)

            if run_anim:
                with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
                    gif_path = tmp.name
                anim = animate_waves(
                    tl_res.z,
                    tl_res.frames_t,
                    tl_res.frames_V,
                    tl_res.frames_I,
                    scale_H=z0,
                    labels=("V(z) [V]", "I(z)*Z0 [V]"),
                    interval_ms=45,
                    save_path=gif_path,
                )
                plt.close(anim._fig)
                st.image(gif_path, caption="Travelling V(z) & I(z)*Z0 Wave Animation")

    # =========================================================================
    # TAB 2: 1D Maxwell FDTD Explorer (Phase 2)
    # =========================================================================
    with tab_fdtd:
        st.subheader("Core 1D Maxwell FDTD Solver (Free-Space, Dielectric, Lossy, Standing Waves)")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            nz_m = st.slider("Grid Cells (nz)", 200, 600, 400, 50)
            nt_m = st.slider("Time Steps (nt)", 400, 2600, 1200, 100)
            dz_mm = st.slider("Spatial Step dz (mm)", 0.5, 2.0, 1.0, 0.25)
            courant_m = st.slider("Courant Number S", 0.2, 1.0, 0.5, 0.05)
        with col2:
            src_m = st.selectbox("Source Type", ["gaussian", "modulated_gaussian", "sinusoid"])
            spread_m = st.slider("Pulse Spread / Ramp (steps)", 6.0, 35.0, 12.0, 1.0)
            freq_ghz = st.slider("Frequency (GHz, for sinusoid/mod)", 1.0, 8.0, 3.0, 0.5)
            right_bc_m = st.selectbox(
                "Right Boundary Condition",
                ["mur", "pec", "pmc"],
                format_func=lambda x: {
                    "mur": "1st-Order Mur ABC (Absorbing)",
                    "pec": "PEC Wall (Gamma = -1)",
                    "pmc": "PMC Wall (Gamma = +1)",
                }[x],
            )
        with col3:
            eps1 = st.slider("Left-Half Permittivity eps_r1", 1.0, 6.0, 1.0, 0.5)
            eps2 = st.slider("Right-Half Permittivity eps_r2", 1.0, 16.0, 4.0, 0.5)
            mu1 = st.slider("Left-Half Permeability mu_r1", 1.0, 4.0, 1.0, 0.5)
        with col4:
            mu2 = st.slider("Right-Half Permeability mu_r2", 1.0, 4.0, 1.0, 0.5)
            sigma2 = st.slider("Right-Half Conductivity sigma2 (S/m)", 0.0, 0.1, 0.0, 0.005)
            iface_frac = st.slider("Interface Position (% grid)", 30, 80, 50, 5) / 100.0

        iface_idx = int(nz_m * iface_frac)
        epsr_arr, sigma_arr = dielectric_half_space(
            nz_m, iface_idx, epsr_left=eps1, epsr_right=eps2, sigma_right=sigma2, subcell_avg=True
        )
        mur_arr = np.full(nz_m, mu1, dtype=np.float64)
        if 0 <= iface_idx < nz_m:
            mur_arr[iface_idx] = 0.5 * (mu1 + mu2)
            mur_arr[iface_idx + 1 :] = mu2

        src_pos_m = 45
        probe_pos_m = max(1, min(iface_idx - 15, 110))
        res_m = fdtd_1d(
            FDTDConfig(
                nz=nz_m,
                nt=nt_m,
                dz=dz_mm * 1e-3,
                courant=courant_m,
                source_type=src_m,
                src_pos=src_pos_m,
                probe_pos=probe_pos_m,
                t0=55.0,
                spread=spread_m,
                freq_hz=freq_ghz * 1e9,
                snapshot_stride=6,
                epsr=epsr_arr,
                mur=mur_arr,
                sigma=sigma_arr,
                left_bc="mur",
                right_bc=right_bc_m,
            )
        )

        eta1 = ETA0 * np.sqrt(mu1 / eps1)
        eta2 = ETA0 * np.sqrt(mu2 / eps2)
        if right_bc_m == "pec" and np.isclose(eps1, eps2) and np.isclose(mu1, mu2) and sigma2 == 0.0:
            gamma_th = -1.0
        elif right_bc_m == "pmc" and np.isclose(eps1, eps2) and np.isclose(mu1, mu2) and sigma2 == 0.0:
            gamma_th = 1.0
        else:
            gamma_th = theoretical_gamma(eta1, eta2)
        vswr_th = theoretical_vswr(gamma_th)
        vswr_th_str = "inf" if np.isinf(vswr_th) else f"{vswr_th:.3f}"

        if src_m == "sinusoid":
            sw_start = src_pos_m + 15
            sw_end = iface_idx - 10
            if sw_end - sw_start >= 8:
                z_sl = slice(sw_start, sw_end)
                env, vswr_m = measure_standing_wave_vswr(res_m.frames_E, z_slice=z_sl, tail_frames=35)
                m1, m2, m3 = st.columns(3)
                m1.metric("Analytical Gamma", f"{gamma_th:+.4f}")
                m2.metric("Analytical VSWR", vswr_th_str)
                m3.metric("FDTD Measured VSWR", "inf" if np.isinf(vswr_m) else f"{vswr_m:.3f}")
                fig_sw = plot_standing_wave(
                    res_m.z, env, z_sl, vswr_m, None if np.isinf(vswr_th) else vswr_th
                )
                st.pyplot(fig_sw)
                plt.close(fig_sw)
            else:
                m1, m2 = st.columns(2)
                m1.metric("Analytical Interface Gamma", f"{gamma_th:+.4f}")
                m2.metric("Analytical VSWR", vswr_th_str)
                st.info("Increase Grid Cells (nz) or Interface Position (%) for a wide enough standing-wave measurement window.")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Analytical Interface Gamma", f"{gamma_th:+.4f}")
            m2.metric("Analytical VSWR", vswr_th_str)

        ca, cb = st.columns(2)
        with ca:
            fig_s = plot_snapshots(
                res_m.z,
                res_m.frames_t,
                res_m.frames_E,
                res_m.frames_H,
                interface_z=iface_idx * res_m.dz,
                title="1D Maxwell FDTD: Ex & Hy*eta0 Snapshots",
            )
            st.pyplot(fig_s)
            plt.close(fig_s)
        with cb:
            fig_xt = plot_spacetime(
                res_m.z,
                res_m.frames_t,
                res_m.frames_E,
                title="Maxwell Space-Time (z-t) Propagation",
                cbar_label="Ex (V/m)",
                marker_z=iface_idx * res_m.dz,
            )
            st.pyplot(fig_xt)
            plt.close(fig_xt)

    # =========================================================================
    # TAB 3: Stage 6 Negative-Index Drude Metamaterial (ADE-FDTD)
    # =========================================================================
    with tab_meta:
        st.subheader("Stage 6: Double-Negative Drude Metamaterial (Backward Phase / Forward Envelope)")
        dm1, dm2, dm3 = st.columns(3)
        fp_ghz = dm1.slider("Electric Plasma Freq f_pe (GHz)", 8.0, 16.0, 12.0, 0.5)
        fpm_ghz = dm2.slider("Magnetic Plasma Freq f_pm (GHz)", 8.0, 16.0, 12.0, 0.5)
        f0_meta = dm3.slider("Carrier Frequency f0 (GHz)", 4.0, 18.0, 8.5, 0.25)
        gamma_meta = st.slider("Damping Rate gamma (GHz)", 0.0, 1.0, 0.2, 0.05)

        d_cfg = DrudeConfig(
            nz=500,
            nt=2200,
            dz=0.5e-3,
            fp_e_hz=fp_ghz * 1e9,
            fp_m_hz=fpm_ghz * 1e9,
            gamma_hz=gamma_meta * 1e9,
            f0_hz=f0_meta * 1e9,
            t0_steps=160.0,
            spread_steps=45.0,
            slab_start=200,
            slab_cells=100,
            probe_in1_pos=215,
            probe_in2_pos=217,
        )
        res_d = run_drude_fdtd(d_cfg)
        eps_0, mu_0, n_0 = drude_permittivity_permeability(
            2.0 * np.pi * f0_meta * 1e9,
            2.0 * np.pi * fp_ghz * 1e9,
            2.0 * np.pi * fpm_ghz * 1e9,
            2.0 * np.pi * gamma_meta * 1e9,
            2.0 * np.pi * gamma_meta * 1e9,
        )
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Re(eps) at f0", f"{float(np.real(eps_0)):+.3f}")
        mc2.metric("Re(mu) at f0", f"{float(np.real(mu_0)):+.3f}")
        mc3.metric("Refractive Index Re(n)", f"{float(np.real(n_0)):+.3f}")

        ca_m, cb_m = st.columns(2)
        with ca_m:
            fig_mxt = plot_spacetime(
                res_d.z,
                res_d.frames_t,
                res_d.frames_E,
                title="Drude Slab Space-Time Ex(z, t) — Watch Backward Phase Slopes Inside Slab",
                cbar_label="Ex (V/m)",
                marker_z=200 * d_cfg.dz,
            )
            st.pyplot(fig_mxt)
            plt.close(fig_mxt)
        with cb_m:
            f_band = np.linspace(2.0e9, 18.0e9, 400)
            _, _, n_band = drude_permittivity_permeability(
                2.0 * np.pi * f_band,
                2.0 * np.pi * fp_ghz * 1e9,
                2.0 * np.pi * fpm_ghz * 1e9,
                2.0 * np.pi * gamma_meta * 1e9,
                2.0 * np.pi * gamma_meta * 1e9,
            )
            beta_ana = np.real(2.0 * np.pi * f_band * n_band / C0)
            freqs_b, beta_fdtd, valid_b = extract_beta_from_probes(
                res_d.probe_in1, res_d.probe_in2, res_d.dt,
                dist_m=(d_cfg.probe_in2_pos - d_cfg.probe_in1_pos) * d_cfg.dz,
                energy_thresh_rel=0.08,
            )
            fig_ob, ax_ob = plt.subplots(figsize=(7.5, 4.2))
            ax_ob.plot(beta_ana, f_band / 1e9, lw=2, label="Analytic Drude omega-beta")
            if np.any(valid_b):
                ax_ob.plot(beta_fdtd[valid_b][::4], freqs_b[valid_b][::4] / 1e9, "o", ms=4, color="#d62728", label="FDTD Extracted beta(f)")
            ax_ob.axvline(0.0, color="gray", ls=":")
            ax_ob.axhline(f0_meta, color="#2ca02c", ls="--", label=f"f0 = {f0_meta:.2f} GHz")
            ax_ob.set_xlabel("Re(beta) [rad/m]")
            ax_ob.set_ylabel("Frequency (GHz)")
            ax_ob.set_title("Dispersion Relation (n < 0 Left of Zero)")
            ax_ob.grid(True, alpha=0.3)
            ax_ob.legend(fontsize=8)
            st.pyplot(fig_ob)
            plt.close(fig_ob)

    # =========================================================================
    # TAB 4: Theme 6 ML-Assisted Single-Stub Impedance Matching
    # =========================================================================
    with tab_match:
        st.subheader("Theme 6: ML-Predicted Load -> Single-Stub Tuner -> FDTD Verification")
        st.write(
            "Simulate a healthy line with an unknown load R_L, predict R_L with ML from the TDR echo, "
            "design a shunt short-circuited stub, and verify in sinusoidal FDTD that VSWR drops near 1.0."
        )
        mc1, mc2, mc3 = st.columns(3)
        true_rl_m = mc1.slider("True Unknown Load R_L (Ohm)", 15.0, 350.0, 150.0, 5.0)
        z0_match = mc2.slider("Line Z0 (Ohm)", 35.0, 75.0, 50.0, 5.0)
        freq_match_mhz = mc3.slider("Operating Frequency (MHz)", 30.0, 120.0, 60.0, 5.0)

        # 1. Measure via TDR + ML prediction
        tdr_m = simulate_tline(
            TLineConfig(length_m=20.0, nz=250, nt=1350, z0=z0_match, eps_eff=2.25, load_r=true_rl_m, noise_snr_db=30.0, seed=11)
        )
        sw_m = _resample_to_model(tdr_m.sensor_v, 270)[None, :]
        iw_m = _resample_to_model(tdr_m.incident_v, 270)[None, :]
        t_m = np.linspace(tdr_m.t[0], tdr_m.t[-1], 270)
        if rf_bundle is not None:
            pred_rl_m = float(predict_rf(rf_bundle, extract_features_batch(sw_m, iw_m, t_m, 20.0, tdr_m.v_p), z0_match)["load_r"][0])
        else:
            pred_rl_m = float(predict_analytical(sw_m, iw_m, t_m, 20.0, tdr_m.v_p, z0_match)["load_r"][0])

        d_stub, l_stub = single_stub_match(z0=z0_match, load_r=pred_rl_m, freq_hz=freq_match_mhz * 1e6, eps_eff=2.25)

        unmatched = simulate_tline(
            TLineConfig(length_m=20.0, nz=400, nt=3200, z0=z0_match, eps_eff=2.25, load_r=true_rl_m, source_type="sinusoid", freq_hz=freq_match_mhz * 1e6, pulse_width_steps=40.0, snapshot_stride=5)
        )
        matched = simulate_tline(
            TLineConfig(length_m=20.0, nz=400, nt=3200, z0=z0_match, eps_eff=2.25, load_r=true_rl_m, source_type="sinusoid", freq_hz=freq_match_mhz * 1e6, pulse_width_steps=40.0, snapshot_stride=5, stub_enabled=True, stub_dist_from_load_m=d_stub, stub_length_m=l_stub)
        )
        z_sl_m = slice(50, 250)
        env_b, vswr_b = measure_standing_wave_vswr(unmatched.frames_V, z_slice=z_sl_m, tail_frames=40)
        env_a, vswr_a = measure_standing_wave_vswr(matched.frames_V, z_slice=z_sl_m, tail_frames=40)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("True R_L", f"{true_rl_m:.1f} Ohm")
        k2.metric("ML Predicted R_L", f"{pred_rl_m:.1f} Ohm")
        k3.metric("Stub (d, l)", f"{d_stub:.3f} m, {l_stub:.3f} m")
        k4.metric("VSWR Before -> After", f"{vswr_b:.2f} -> {vswr_a:.2f}")

        fig_cmp, ax_cmp = plt.subplots(figsize=(9, 3.8))
        ax_cmp.plot(unmatched.z[z_sl_m], env_b, label=f"Unmatched (VSWR = {vswr_b:.2f})", lw=2, color="#d62728")
        ax_cmp.plot(matched.z[z_sl_m], env_a, label=f"ML-Stub Matched (VSWR = {vswr_a:.2f})", lw=2, color="#2ca02c")
        ax_cmp.set_xlabel("Position z (m)")
        ax_cmp.set_ylabel("|V(z)| Steady-State Envelope")
        ax_cmp.set_title("FDTD Verification of ML-Designed Shunt Stub Matching")
        ax_cmp.grid(True, alpha=0.3)
        ax_cmp.legend()
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)

    # =========================================================================
    # TAB 5: Model Comparison & Validation Figures
    # =========================================================================
    with tab_bench:
        st.subheader("EM Physics Validation Sweep (outputs/validation_table.csv)")
        val_csv = OUT_DIR / "validation_table.csv"
        if val_csv.exists():
            st.dataframe(pd.read_csv(val_csv), use_container_width=True, hide_index=True)

        st.subheader("ML Benchmark Comparison: Analytical vs. Random Forest vs. 1D-CNN")
        if CSV_PATH.exists():
            st.dataframe(pd.read_csv(CSV_PATH), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python -m ml.evaluate` to generate model_comparison.csv.")

        all_imgs = []
        if OUT_DIR.exists():
            all_imgs.extend(sorted(OUT_DIR.glob("*.png")))
        if FIG_DIR.exists():
            all_imgs.extend(sorted(FIG_DIR.glob("*.png")))
        for i in range(0, len(all_imgs), 2):
            cols = st.columns(2)
            for col, img_p in zip(cols, all_imgs[i : i + 2]):
                col.image(str(img_p), caption=f"{img_p.parent.name}/{img_p.name}")


if __name__ == "__main__":
    main()
