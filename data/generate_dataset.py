"""Generate a wide, multi-condition 8,000-sample 1D FDTD transmission line dataset.

Covers:
  - 5 classes: none, open, short, bump, two_faults
  - Bump reflection strength |Gamma_bump| in [0.03, 0.70] (including subtle 0.03-0.13)
  - SNR from 0 dB to 40 dB
  - Varying pulse widths, line lengths, permittivities, Z0, and optional line loss
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from fdtd.solver import theoretical_gamma
from fdtd.tline import FaultType, TLineConfig, _run_tline_core, add_awgn

FAULT_CLASSES: tuple[FaultType, ...] = ("none", "open", "short", "bump", "two_faults")
FAULT_TO_IDX = {name: i for i, name in enumerate(FAULT_CLASSES)}


def _sample_load_r(rng: np.random.Generator) -> float:
    u = rng.random()
    if u < 0.10:
        return 0.0
    if u < 0.20:
        return float("inf")
    return float(np.exp(rng.uniform(np.log(10.0), np.log(500.0))))


def _sample_bump_from_gamma(rng: np.random.Generator, z0: float) -> tuple[float, float]:
    """Sample bump impedance by target reflection strength |Gamma| in [0.03, 0.70]."""
    if rng.random() < 0.50:
        mag = float(rng.uniform(0.03, 0.18))
    else:
        mag = float(rng.uniform(0.18, 0.70))
    sign = -1.0 if rng.random() < 0.5 else 1.0
    gamma_b = sign * mag
    z_bump = z0 * (1.0 + gamma_b) / (1.0 - gamma_b)
    return float(z_bump), float(gamma_b)


def generate_dataset(
    n_samples: int = 8000,
    nz: int = 250,
    nt: int = 1350,
    waveform_len: int = 270,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate n_samples multi-condition FDTD transmission line simulations."""
    rng = np.random.default_rng(seed)

    pulse_choices = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    length_choices = np.array([15.0, 20.0, 25.0, 30.0])
    eps_choices = np.array([1.8, 2.25, 3.0, 3.6])
    z0_choices = np.array([40.0, 50.0, 65.0, 75.0])

    stride_out = nt // waveform_len
    actual_len = len(range(0, nt, stride_out))

    sensor_waveforms = np.empty((n_samples, actual_len), dtype=np.float32)
    incident_waveforms = np.empty((n_samples, actual_len), dtype=np.float32)
    dt_out = np.empty(n_samples, dtype=np.float64)
    fault_label = np.empty(n_samples, dtype=np.int64)
    fault_pos_frac = np.empty(n_samples, dtype=np.float32)
    fault_pos2_frac = np.empty(n_samples, dtype=np.float32)
    load_r = np.empty(n_samples, dtype=np.float32)
    gamma_load = np.empty(n_samples, dtype=np.float32)
    gamma_bump = np.empty(n_samples, dtype=np.float32)
    bump_z_arr = np.empty(n_samples, dtype=np.float32)
    pulse_width_arr = np.empty(n_samples, dtype=np.float32)
    snr_db_arr = np.empty(n_samples, dtype=np.float32)
    length_arr = np.empty(n_samples, dtype=np.float32)
    eps_arr = np.empty(n_samples, dtype=np.float32)
    z0_arr = np.empty(n_samples, dtype=np.float32)
    vp_arr = np.empty(n_samples, dtype=np.float64)
    loss_flag = np.empty(n_samples, dtype=np.int8)

    inc_cache: dict[tuple[float, float, float, float], tuple[np.ndarray, float, float]] = {}

    for i in range(n_samples):
        f_idx = i % len(FAULT_CLASSES)
        f_type: FaultType = FAULT_CLASSES[f_idx]

        length_m = float(rng.choice(length_choices))
        eps_eff = float(rng.choice(eps_choices))
        z0 = float(rng.choice(z0_choices))
        pw = float(rng.choice(pulse_choices))
        t0 = max(4.0 * pw, 22.0)
        snr_db = float(rng.uniform(0.0, 40.0))
        r_l = _sample_load_r(rng)

        is_lossy = int(rng.random() < 0.30)
        if is_lossy:
            alpha = float(rng.uniform(0.002, 0.008))
            g_per_m = alpha / z0
            r_per_m = alpha * z0
        else:
            g_per_m = 0.0
            r_per_m = 0.0

        f_pos = 1.0
        f_pos2 = 1.0
        b_z = z0
        b2_z = z0
        g_b = 0.0
        b_cells = int(rng.integers(8, 16))

        if f_type in ("open", "short"):
            f_pos = float(rng.uniform(0.12, 0.88))
        elif f_type == "bump":
            f_pos = float(rng.uniform(0.12, 0.86))
            b_z, g_b = _sample_bump_from_gamma(rng, z0)
        elif f_type == "two_faults":
            f_pos = float(rng.uniform(0.12, 0.44))
            f_pos2 = float(rng.uniform(0.54, 0.86))
            b_z, g_b = _sample_bump_from_gamma(rng, z0)
            b2_z, _ = _sample_bump_from_gamma(rng, z0)

        cfg = TLineConfig(
            length_m=length_m,
            nz=nz,
            nt=nt,
            z0=z0,
            eps_eff=eps_eff,
            r_per_m=r_per_m,
            g_per_m=g_per_m,
            load_r=r_l,
            fault_type=f_type,
            fault_pos_frac=f_pos,
            fault_pos2_frac=f_pos2,
            bump_z=b_z,
            bump2_z=b2_z,
            bump_cells=b_cells,
            pulse_width_steps=pw,
            t0_steps=t0,
            sensor_pos=2,
            snapshot_stride=nt + 1,
            noise_snr_db=None,
        )
        res = _run_tline_core(cfg, compute_incident_ref=False)

        cache_key = (length_m, eps_eff, z0, pw)
        if cache_key not in inc_cache:
            ref_cfg = TLineConfig(
                length_m=length_m,
                nz=nz,
                nt=nt,
                z0=z0,
                eps_eff=eps_eff,
                r_per_m=0.0,
                g_per_m=0.0,
                load_r=z0,
                fault_type="none",
                pulse_width_steps=pw,
                t0_steps=t0,
                sensor_pos=2,
                snapshot_stride=nt + 1,
            )
            ref_res = _run_tline_core(ref_cfg, compute_incident_ref=False)
            inc_cache[cache_key] = (ref_res.sensor_v_clean, ref_res.dt, ref_res.v_p)

        inc_clean, dt_val, vp_val = inc_cache[cache_key]
        noisy_sensor = add_awgn(res.sensor_v_clean, snr_db, rng)

        sensor_waveforms[i] = noisy_sensor[::stride_out].astype(np.float32)
        incident_waveforms[i] = inc_clean[::stride_out].astype(np.float32)
        dt_out[i] = dt_val * stride_out
        fault_label[i] = f_idx
        fault_pos_frac[i] = f_pos
        fault_pos2_frac[i] = f_pos2
        load_r[i] = np.float32(1e9 if np.isinf(r_l) else r_l)
        gamma_load[i] = np.float32(theoretical_gamma(z0, r_l))
        gamma_bump[i] = np.float32(g_b)
        bump_z_arr[i] = np.float32(b_z)
        pulse_width_arr[i] = np.float32(pw)
        snr_db_arr[i] = np.float32(snr_db)
        length_arr[i] = np.float32(length_m)
        eps_arr[i] = np.float32(eps_eff)
        z0_arr[i] = np.float32(z0)
        vp_arr[i] = vp_val
        loss_flag[i] = is_lossy

    perm = rng.permutation(n_samples)
    return {
        "sensor_waveforms": sensor_waveforms[perm],
        "incident_waveforms": incident_waveforms[perm],
        "dt_out": dt_out[perm],
        "fault_label": fault_label[perm],
        "fault_pos_frac": fault_pos_frac[perm],
        "fault_pos2_frac": fault_pos2_frac[perm],
        "load_r": load_r[perm],
        "gamma_load": gamma_load[perm],
        "gamma_bump": gamma_bump[perm],
        "bump_z": bump_z_arr[perm],
        "pulse_width": pulse_width_arr[perm],
        "snr_db": snr_db_arr[perm],
        "length_m": length_arr[perm],
        "eps_eff": eps_arr[perm],
        "z0": z0_arr[perm],
        "v_p": vp_arr[perm],
        "is_lossy": loss_flag[perm],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate wide multi-condition 1D FDTD dataset.")
    parser.add_argument("--n-samples", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset_wide.npz",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Generating {args.n_samples} multi-condition FDTD simulations...")
    ds = generate_dataset(n_samples=args.n_samples, seed=args.seed)
    np.savez_compressed(args.out, **ds)
    print(f"Saved {args.out} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
