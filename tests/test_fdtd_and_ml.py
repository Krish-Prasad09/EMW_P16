"""Unit and physics-validation tests for 1D FDTD, Transmission Line, and ML pipeline."""

from __future__ import annotations

from pathlib import Path
import unittest

import joblib
import numpy as np

from fdtd.media import (
    DrudeConfig,
    drude_permittivity_permeability,
    run_drude_fdtd,
)
from fdtd.solver import (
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


class TestFDTDPhysics(unittest.TestCase):
    def test_mur_abc_absorbs_free_space_pulse(self) -> None:
        res = fdtd_1d(FDTDConfig(nz=300, nt=900, src_pos=50, t0=50, spread=10))
        self.assertLess(float(np.max(np.abs(res.Ex_final))), 5e-3)

    def test_courant_guard(self) -> None:
        with self.assertRaises(ValueError):
            fdtd_1d(FDTDConfig(courant=1.2))

    def test_dielectric_interface_gamma(self) -> None:
        epsr = np.ones(400)
        epsr[200:] = 4.0
        res = fdtd_1d(FDTDConfig(nz=400, nt=1100, src_pos=60, probe_pos=120, t0=60, spread=10, epsr=epsr))
        inc_peak = float(np.max(res.probe_E[:260]))
        refl_min = float(np.min(res.probe_E[300:]))
        gamma_fdtd = refl_min / inc_peak
        gamma_ana = theoretical_gamma(ETA0, ETA0 / 2.0)
        rel_err = abs(gamma_fdtd - gamma_ana) / abs(gamma_ana)
        self.assertLess(rel_err, 0.02)

    def test_sinusoidal_standing_wave_vswr(self) -> None:
        epsr = np.ones(400)
        epsr[250:] = 9.0
        res = fdtd_1d(
            FDTDConfig(
                nz=400, nt=2200, dz=1e-3, source_type="sinusoid", src_pos=40,
                freq_hz=3.0e9, spread=30.0, snapshot_stride=2, epsr=epsr,
            )
        )
        cycle_frames = int(np.ceil(1.5 / (3.0e9 * res.dt * 2)))
        _, vswr_meas = measure_standing_wave_vswr(res.frames_E, z_slice=slice(80, 230), tail_frames=cycle_frames)
        vswr_ana = theoretical_vswr(theoretical_gamma(ETA0, ETA0 / 3.0))
        self.assertLess(abs(vswr_meas - vswr_ana) / vswr_ana, 0.02)

    def test_pec_and_pmc_reflection_signs(self) -> None:
        res_pec = fdtd_1d(FDTDConfig(nz=240, nt=700, src_pos=80, probe_pos=140, t0=55, spread=12, right_bc="pec"))
        res_pmc = fdtd_1d(FDTDConfig(nz=240, nt=700, src_pos=80, probe_pos=140, t0=55, spread=12, right_bc="pmc"))
        res_ref = fdtd_1d(FDTDConfig(nz=240, nt=700, src_pos=80, probe_pos=140, t0=55, spread=12, right_bc="mur"))
        inc_sum = float(np.sum(res_ref.probe_E))
        gamma_pec = float(np.sum(res_pec.probe_E - res_ref.probe_E)) / inc_sum
        gamma_pmc = float(np.sum(res_pmc.probe_E - res_ref.probe_E)) / inc_sum
        self.assertAlmostEqual(gamma_pec, -1.0, places=2)
        self.assertAlmostEqual(gamma_pmc, +1.0, places=2)

    def test_drude_negative_index_criterion(self) -> None:
        fp = 12.0e9
        f_n_minus_1 = fp / np.sqrt(2.0)
        eps, mu, n = drude_permittivity_permeability(2 * np.pi * f_n_minus_1, 2 * np.pi * fp)
        self.assertLess(float(np.real(eps)), 0.0)
        self.assertLess(float(np.real(mu)), 0.0)
        self.assertAlmostEqual(float(np.real(n)), -1.0, places=4)
        res_d = run_drude_fdtd(DrudeConfig(nz=300, nt=800, dz=0.5e-3, fp_e_hz=fp, f0_hz=f_n_minus_1))
        self.assertTrue(np.all(np.isfinite(res_d.frames_E)))
        self.assertLess(float(np.max(np.abs(res_d.frames_E))), 5.0)


class TestTLineAndStubMatching(unittest.TestCase):
    def test_load_reflection_flux_conservation(self) -> None:
        for r_l in [0.0, 25.0, 50.0, 150.0, np.inf]:
            res = simulate_tline(
                TLineConfig(length_m=20.0, nz=300, nt=1500, z0=50.0, load_r=r_l, pulse_width_steps=10.0, t0_steps=40.0)
            )
            gamma_area = float(np.sum(res.reflected_v) / np.sum(res.incident_v))
            self.assertAlmostEqual(gamma_area, res.expected_gamma_load, places=2)

    def test_two_faults_produces_two_echoes(self) -> None:
        res = simulate_tline(
            TLineConfig(
                length_m=20.0, nz=250, nt=1350, z0=50.0, load_r=50.0,
                fault_type="two_faults", fault_pos_frac=0.28, fault_pos2_frac=0.65,
                bump_z=25.0, bump2_z=85.0, bump_cells=10, pulse_width_steps=7.0, t0_steps=28.0,
            )
        )
        sw = res.sensor_v[::5][None, :].astype(np.float32)
        iw = res.incident_v[::5][None, :].astype(np.float32)
        dt_sub = np.array([res.dt * 5.0])
        ana = predict_analytical(sw, iw, dt_sub, 20.0, res.v_p, 50.0)
        self.assertEqual(int(ana["fault_label"][0]), 4)  # two_faults

    def test_single_stub_matching_reduces_vswr(self) -> None:
        freq = 60.0e6
        r_load = 150.0
        d_stub, l_stub = single_stub_match(z0=50.0, load_r=r_load, freq_hz=freq, eps_eff=2.25)
        unmatched = simulate_tline(
            TLineConfig(length_m=20.0, nz=400, nt=3200, z0=50.0, eps_eff=2.25, load_r=r_load, source_type="sinusoid", freq_hz=freq, pulse_width_steps=40.0, snapshot_stride=5)
        )
        matched = simulate_tline(
            TLineConfig(length_m=20.0, nz=400, nt=3200, z0=50.0, eps_eff=2.25, load_r=r_load, source_type="sinusoid", freq_hz=freq, pulse_width_steps=40.0, snapshot_stride=5, stub_enabled=True, stub_dist_from_load_m=d_stub, stub_length_m=l_stub)
        )
        _, vswr_before = measure_standing_wave_vswr(unmatched.frames_V, z_slice=slice(50, 250), tail_frames=40)
        _, vswr_after = measure_standing_wave_vswr(matched.frames_V, z_slice=slice(50, 250), tail_frames=40)
        self.assertGreater(vswr_before, 2.5)
        self.assertLess(vswr_after, 1.25)


class TestMLArtifactsInference(unittest.TestCase):
    def test_trained_models_end_to_end(self) -> None:
        root = Path(__file__).resolve().parents[1]
        rf_path = root / "ml" / "artifacts" / "rf_bundle.joblib"
        cnn_path = root / "ml" / "artifacts" / "cnn_model.joblib"
        browser_rf = root / "web" / "data" / "rf_browser_model.json"
        if not (rf_path.exists() and cnn_path.exists()):
            self.skipTest("ML model artifacts not trained yet.")
        self.assertTrue(browser_rf.exists())

        res = simulate_tline(
            TLineConfig(
                length_m=20.0, nz=250, nt=1350, z0=50.0, eps_eff=2.25,
                load_r=120.0, fault_type="short", fault_pos_frac=0.45,
                pulse_width_steps=8.0, t0_steps=32.0, noise_snr_db=30.0, seed=123,
            )
        )
        sw = res.sensor_v[::5][None, :].astype(np.float32)
        iw = res.incident_v[::5][None, :].astype(np.float32)
        dt_sub = np.array([res.dt * 5.0])

        ana = predict_analytical(sw, iw, dt_sub, 20.0, res.v_p, 50.0)
        self.assertEqual(int(ana["fault_label"][0]), 2)

        rf_bundle = joblib.load(rf_path)
        feats = extract_features_batch(sw, iw, dt_sub, 20.0, res.v_p)
        rf_p = predict_rf(rf_bundle, feats, 50.0)
        self.assertEqual(int(rf_p["fault_label"][0]), 2)
        self.assertIn("is_uncertain", rf_p)
        self.assertAlmostEqual(float(rf_p["fault_pos_frac"][0]), 0.45, delta=0.06)

        cnn = load_cnn_model(cnn_path)
        x_cnn = prepare_cnn_inputs(sw, iw)
        cnn_p = predict_cnn(cnn, x_cnn, 50.0)
        self.assertEqual(int(cnn_p["fault_label"][0]), 2)
        self.assertAlmostEqual(float(cnn_p["fault_pos_frac"][0]), 0.45, delta=0.08)


if __name__ == "__main__":
    unittest.main()
