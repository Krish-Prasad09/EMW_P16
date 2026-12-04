"""1D FDTD Transmission Line Simulator with faults, loads, TDR sensing, and stub matching.

Implements Telegrapher's equations via the FDTD Yee leapfrog scheme:
    dV/dz = -L' * dI/dt - R' * I
    dI/dz = -C' * dV/dt - G' * V

Supports resistive loads (short, R_L, open), middle-of-line faults
(none, open, short, localized impedance bump), matched Thevenin sending-end
excitation, and an optional shunt stub for Theme 6 impedance-matching verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from fdtd.solver import C0, SourceType, theoretical_gamma, theoretical_vswr

FaultType = Literal["none", "open", "short", "bump", "two_faults"]


@dataclass
class TLineConfig:
    """Configuration for a 1D transmission line FDTD simulation."""

    length_m: float = 20.0
    nz: int = 400
    nt: int = 2000
    courant: float = 0.5
    z0: float = 50.0
    eps_eff: float = 2.25
    r_per_m: float = 0.0
    g_per_m: float = 0.0
    load_r: float = 100.0  # Use np.inf for open, 0.0 for short
    fault_type: FaultType = "none"
    fault_pos_frac: float = 0.5  # Position in [0.1, 0.9] of line length
    fault_pos2_frac: float = 0.72  # Second fault position for 'two_faults'
    bump_z: float = 25.0  # Impedance of bump fault (Ohms)
    bump2_z: float = 75.0  # Second bump impedance for 'two_faults'
    bump_cells: int = 10
    source_type: SourceType = "gaussian"
    pulse_width_steps: float = 8.0
    t0_steps: float = 35.0
    freq_hz: float = 1.0e8
    sensor_pos: int = 2
    snapshot_stride: int = 10
    noise_snr_db: Optional[float] = None
    seed: Optional[int] = None
    # Optional Theme 6 single-stub matching verification (short-circuited shunt stub)
    stub_enabled: bool = False
    stub_dist_from_load_m: float = 0.0
    stub_length_m: float = 0.0
    stub_termination: Literal["short", "open"] = "short"


@dataclass
class TLineResult:
    """Outputs of a transmission line FDTD simulation."""

    z: np.ndarray
    t: np.ndarray
    dz: float
    dt: float
    v_p: float
    z0: float
    sensor_v: np.ndarray
    sensor_v_clean: np.ndarray
    incident_v: np.ndarray
    reflected_v: np.ndarray
    frames_t: np.ndarray
    frames_V: np.ndarray
    frames_I: np.ndarray
    v_final: np.ndarray
    i_final: np.ndarray
    expected_gamma_load: float
    expected_vswr_load: float


def _source_pulse(config: TLineConfig, dt: float) -> np.ndarray:
    """Build sending-end Thevenin voltage waveform (2x incident amplitude for Rs=Z0)."""
    n = np.arange(config.nt, dtype=np.float64)
    if config.source_type == "gaussian":
        pulse = np.exp(-0.5 * ((n - config.t0_steps) / config.pulse_width_steps) ** 2)
    elif config.source_type == "modulated_gaussian":
        env = np.exp(-0.5 * ((n - config.t0_steps) / config.pulse_width_steps) ** 2)
        pulse = env * np.sin(2.0 * np.pi * config.freq_hz * (n - config.t0_steps) * dt)
    elif config.source_type == "sinusoid":
        ramp = 1.0 - np.exp(-((n / max(config.pulse_width_steps, 1.0)) ** 2))
        pulse = ramp * np.sin(2.0 * np.pi * config.freq_hz * n * dt)
    else:
        raise ValueError(f"Unsupported source_type: {config.source_type!r}")
    # Factor of 2 ensures a unit-peak (1.0 V) incident wave when Rs == Z0
    return 2.0 * pulse


def add_awgn(signal: np.ndarray, snr_db: Optional[float], rng: np.random.Generator) -> np.ndarray:
    """Add additive white Gaussian noise at a target SNR (dB) relative to signal RMS."""
    if snr_db is None or np.isinf(snr_db):
        return signal.copy()
    sig_power = float(np.mean(signal ** 2))
    if sig_power <= 1e-30:
        return signal.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def _run_tline_core(config: TLineConfig, compute_incident_ref: bool = True) -> TLineResult:
    """Internal FDTD loop for transmission line (also used to compute matched incident baseline)."""
    nz, nt = config.nz, config.nt
    dz = config.length_m / (nz - 1)
    v_p = C0 / np.sqrt(config.eps_eff)

    c_line = 1.0 / (v_p * config.z0)
    l_line = config.z0 / v_p

    C_arr = np.full(nz, c_line, dtype=np.float64)
    L_arr = np.full(nz - 1, l_line, dtype=np.float64)
    G_arr = np.full(nz, config.g_per_m, dtype=np.float64)
    R_arr = np.full(nz - 1, config.r_per_m, dtype=np.float64)

    fault_idx = int(np.clip(round(config.fault_pos_frac * (nz - 1)), 5, nz - 6))

    open_link_idx: Optional[int] = None
    short_node_idx: Optional[int] = None

    if config.fault_type == "open":
        open_link_idx = fault_idx
    elif config.fault_type == "short":
        short_node_idx = fault_idx
    elif config.fault_type == "bump":
        half_w = max(1, config.bump_cells // 2)
        lo = max(3, fault_idx - half_w)
        hi = min(nz - 3, fault_idx + half_w)
        # Modify both C and L proportionally to preserve local phase velocity while changing Z_bump
        C_arr[lo:hi] = 1.0 / (v_p * config.bump_z)
        L_arr[lo : min(hi, nz - 1)] = config.bump_z / v_p
    elif config.fault_type == "two_faults":
        half_w = max(1, config.bump_cells // 2)
        lo1 = max(3, fault_idx - half_w)
        hi1 = min(nz - 3, fault_idx + half_w)
        C_arr[lo1:hi1] = 1.0 / (v_p * config.bump_z)
        L_arr[lo1 : min(hi1, nz - 1)] = config.bump_z / v_p

        fault_idx2 = int(np.clip(round(config.fault_pos2_frac * (nz - 1)), 5, nz - 6))
        lo2 = max(3, fault_idx2 - half_w)
        hi2 = min(nz - 3, fault_idx2 + half_w)
        C_arr[lo2:hi2] = 1.0 / (v_p * config.bump2_z)
        L_arr[lo2 : min(hi2, nz - 1)] = config.bump2_z / v_p
    elif config.fault_type != "none":
        raise ValueError(f"Unknown fault_type: {config.fault_type!r}")

    # Courant stability based on fastest local wave speed across the line
    vp_local = 1.0 / np.sqrt(L_arr * C_arr[:-1])
    dt = config.courant * dz / float(np.max(vp_local))

    V = np.zeros(nz, dtype=np.float64)
    I = np.zeros(nz - 1, dtype=np.float64)

    # Interior update coefficients
    rl_fac = R_arr * dt / (2.0 * L_arr)
    ca_i = (1.0 - rl_fac) / (1.0 + rl_fac)
    cb_i = (dt / (L_arr * dz)) / (1.0 + rl_fac)

    gv_fac = G_arr * dt / (2.0 * C_arr)
    ca_v = (1.0 - gv_fac) / (1.0 + gv_fac)
    cb_v = (dt / (C_arr * dz)) / (1.0 + gv_fac)

    # Sending end (node 0): matched Thevenin source Rs = Z0 on half-cell
    rs = config.z0
    alpha_0 = C_arr[0] * dz / (2.0 * dt) + G_arr[0] * dz / 4.0
    beta_0 = 1.0 / (2.0 * rs)

    # Receiving end (node nz-1): resistive load R_L on half-cell
    alpha_L = C_arr[-1] * dz / (2.0 * dt) + G_arr[-1] * dz / 4.0
    if np.isinf(config.load_r) or config.load_r > 1e9:
        beta_L = 0.0
        is_short_load = False
    elif config.load_r <= 1e-9:
        beta_L = 0.0
        is_short_load = True
    else:
        beta_L = 1.0 / (2.0 * config.load_r)
        is_short_load = False

    # Optional shunt stub setup (T-junction at node stub_node)
    stub_active = config.stub_enabled and config.stub_length_m > 0.0
    if stub_active:
        stub_cells = max(2, int(round(config.stub_length_m / dz)) + 1)
        stub_node = int(np.clip((nz - 1) - round(config.stub_dist_from_load_m / dz), 4, nz - 3))
        V_stub = np.zeros(stub_cells, dtype=np.float64)
        I_stub = np.zeros(stub_cells - 1, dtype=np.float64)
        ca_is = (1.0 - config.r_per_m * dt / (2.0 * l_line)) / (1.0 + config.r_per_m * dt / (2.0 * l_line))
        cb_is = (dt / (l_line * dz)) / (1.0 + config.r_per_m * dt / (2.0 * l_line))
        ca_vs = (1.0 - config.g_per_m * dt / (2.0 * c_line)) / (1.0 + config.g_per_m * dt / (2.0 * c_line))
        cb_vs = (dt / (c_line * dz)) / (1.0 + config.g_per_m * dt / (2.0 * c_line))
        # Junction has 1.5x capacitance (main cell + stub first half-cell)
        cb_junction = (dt / (1.5 * c_line * dz)) / (1.0 + config.g_per_m * dt / (2.0 * c_line))

    vs_wave = _source_pulse(config, dt)

    stride = max(1, config.snapshot_stride)
    n_frames = (nt + stride - 1) // stride
    frames_V = np.empty((n_frames, nz), dtype=np.float64)
    frames_I = np.empty((n_frames, nz - 1), dtype=np.float64)
    frames_t = np.empty(n_frames, dtype=np.float64)
    sensor_v_clean = np.empty(nt, dtype=np.float64)

    sensor_idx = int(np.clip(config.sensor_pos, 0, nz - 1))
    frame_idx = 0

    for n in range(nt):
        # 1. Update line current I
        I = ca_i * I - cb_i * (V[1:] - V[:-1])
        if open_link_idx is not None:
            I[open_link_idx] = 0.0

        if stub_active:
            I_stub = ca_is * I_stub - cb_is * (V_stub[1:] - V_stub[:-1])

        # 2. Update interior voltage V[1:-1]
        V[1:-1] = ca_v[1:-1] * V[1:-1] - cb_v[1:-1] * (I[1:] - I[:-1])

        if stub_active:
            # Coupled T-junction node: V[stub_node] == V_stub[0]
            # Wait: undo plain interior update at stub_node using saved delta or recompute cleanly:
            pass

        # Recompute T-junction cleanly using current entering from main line and stub
        if stub_active:
            # Revert main-line update on stub_node by storing old value before interior step?
            # Simpler: do T-junction after restoring V_stub[0] (which holds previous V[stub_node])
            v_j_prev = V_stub[0]
            v_j_new = ca_vs * v_j_prev - cb_junction * (I[stub_node] - I[stub_node - 1] + I_stub[0])
            V[stub_node] = v_j_new
            V_stub[0] = v_j_new
            if stub_cells > 2:
                V_stub[1:-1] = ca_vs * V_stub[1:-1] - cb_vs * (I_stub[1:] - I_stub[:-1])
            if config.stub_termination == "short":
                V_stub[-1] = 0.0
            else:
                V_stub[-1] = ca_vs * V_stub[-1] + (2.0 * dt / (c_line * dz)) * I_stub[-1]

        if short_node_idx is not None:
            V[short_node_idx] = 0.0

        # 3. Sending-end Thevenin source boundary (node 0)
        V[0] = ((alpha_0 - beta_0) * V[0] + vs_wave[n] / rs - I[0]) / (alpha_0 + beta_0)

        # 4. Load boundary (node nz-1)
        if is_short_load:
            V[-1] = 0.0
        else:
            V[-1] = ((alpha_L - beta_L) * V[-1] + I[-1]) / (alpha_L + beta_L)

        sensor_v_clean[n] = V[sensor_idx]
        if n % stride == 0:
            frames_V[frame_idx] = V
            frames_I[frame_idx] = I
            frames_t[frame_idx] = n * dt
            frame_idx += 1

    # Reference matched-line incident waveform (no fault, R_L = Z0)
    if compute_incident_ref:
        ref_cfg = TLineConfig(
            length_m=config.length_m,
            nz=config.nz,
            nt=config.nt,
            courant=config.courant,
            z0=config.z0,
            eps_eff=config.eps_eff,
            r_per_m=config.r_per_m,
            g_per_m=config.g_per_m,
            load_r=config.z0,
            fault_type="none",
            source_type=config.source_type,
            pulse_width_steps=config.pulse_width_steps,
            t0_steps=config.t0_steps,
            freq_hz=config.freq_hz,
            sensor_pos=config.sensor_pos,
            snapshot_stride=config.nt + 1,
            noise_snr_db=None,
            stub_enabled=False,
        )
        incident_v = _run_tline_core(ref_cfg, compute_incident_ref=False).sensor_v_clean
    else:
        incident_v = sensor_v_clean.copy()

    rng = np.random.default_rng(config.seed)
    sensor_v = add_awgn(sensor_v_clean, config.noise_snr_db, rng)
    reflected_v = sensor_v - incident_v

    z = np.arange(nz, dtype=np.float64) * dz
    t = np.arange(nt, dtype=np.float64) * dt
    gamma_l = theoretical_gamma(config.z0, config.load_r)
    vswr_l = theoretical_vswr(gamma_l)

    return TLineResult(
        z=z,
        t=t,
        dz=dz,
        dt=dt,
        v_p=v_p,
        z0=config.z0,
        sensor_v=sensor_v,
        sensor_v_clean=sensor_v_clean,
        incident_v=incident_v,
        reflected_v=reflected_v,
        frames_t=frames_t,
        frames_V=frames_V,
        frames_I=frames_I,
        v_final=V,
        i_final=I,
        expected_gamma_load=gamma_l,
        expected_vswr_load=vswr_l,
    )


def simulate_tline(config: Optional[TLineConfig] = None, **kwargs) -> TLineResult:
    """Run a 1D FDTD transmission line simulation."""
    if config is None:
        config = TLineConfig(**kwargs)
    elif kwargs:
        raise ValueError("Provide either config or keyword arguments, not both.")
    return _run_tline_core(config, compute_incident_ref=True)


def single_stub_match(
    z0: float,
    load_r: float,
    freq_hz: float,
    eps_eff: float = 2.25,
    stub_termination: Literal["short", "open"] = "short",
) -> tuple[float, float]:
    """Analytical single-stub shunt tuner for a real load R_L on a lossless line Z0.

    Returns (dist_from_load_m, stub_length_m) for the shortest positive solution.
    """
    v_p = C0 / np.sqrt(eps_eff)
    lam = v_p / freq_hz
    if np.isclose(load_r, z0, rtol=1e-4):
        return 0.0, 0.0
    if np.isinf(load_r) or load_r > 1e9:
        # Open load: Y_L = 0 -> stub at lambda/4 sees short? Better: d = lambda/8 gives Y = j Y0
        d_norm = 0.125
        b_norm = 1.0  # normalized susceptance +j Y0 -> cancel with -j Y0
    elif load_r <= 1e-9:
        # Short load: d = lambda/8 gives Y = -j Y0
        d_norm = 0.125
        b_norm = -1.0
    else:
        # For real Z_L = R_L, normalized admittance y_L = Z0 / R_L = g_L
        g_l = z0 / load_r
        # Solve Re(y_in(d)) = g_L*(1 + t^2)/(1 + g_L^2*t^2) = 1 => t = tan(beta*d) = sqrt(R_L / Z0)
        t_pos = np.sqrt(load_r / z0)
        d_norm = np.arctan(t_pos) / (2.0 * np.pi)
        y_in = (g_l + 1j * t_pos) / (1.0 + 1j * g_l * t_pos)
        b_norm = float(np.imag(y_in))

    # Stub must contribute -b_norm
    b_stub_req = -b_norm
    if stub_termination == "short":
        # y_stub = -j cot(beta * l_s) = j * b_stub_req => theta = pi/2 + arctan(b_stub_req)
        angle = np.pi / 2.0 + np.arctan(b_stub_req)
    else:
        # Open stub: y_stub = j tan(beta * l_s)
        angle = np.arctan(b_stub_req)
        if angle < 0:
            angle += np.pi

    l_norm = (angle % np.pi) / (2.0 * np.pi)
    return float(d_norm * lam), float(l_norm * lam)
