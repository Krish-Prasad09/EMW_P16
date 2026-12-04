# Project Report Structure & Technical Reference

Title: **1D FDTD Electromagnetic Wave Propagation, Transmission Line Fault Diagnostics & Negative-Index Metamaterials**

Course: **EE 305: Electromagnetic Waves — Group 16 (Project 16 + Themes 1, 4, 6)**

See the compiled PDFs in this directory:
- [Professor_Theory_Report.pdf](Professor_Theory_Report.pdf) — 5-page theory, physics validation, ML evaluation, and metamaterial report.
- [Developer_Notes.pdf](Developer_Notes.pdf) — technical architecture, numerical audit, and scope boundaries.

## Report Chapters

1. **Project Scope & Real-World Motivation**
   - Unifying 1D Maxwell FDTD wave simulation (Project 16), dispersive double-negative Drude metamaterials (Theme 1), ML-based transmission line fault/load diagnostics (Theme 4), and FDTD-verified single-stub impedance matching (Theme 6).

2. **Electromagnetic Theory: 1D Maxwell Equations, Impedance & Reflection**
   - 1D TEM curl equations:
     - $\partial E_x / \partial t = -(1/\varepsilon)\,\partial H_y / \partial z - (\sigma/\varepsilon) E_x$
     - $\partial H_y / \partial t = -(1/\mu)\,\partial E_x / \partial z$
   - Wave impedance $\eta = \sqrt{\mu/\varepsilon}$, Fresnel normal-incidence reflection $\Gamma = (\eta_2 - \eta_1)/(\eta_2 + \eta_1)$, transmission $T = 1 + \Gamma$, and $\text{VSWR} = (1 + |\Gamma|)/(1 - |\Gamma|)$.
   - Snapshot & space-time ($z$–$t$) verification (`report/figures/01_dielectric_snapshots.png`, `report/figures/02_spacetime_dielectric.png`).

3. **Yee Staggered Discretization, CFL Stability & Boundary Physics** (`fdtd/solver.py`, `fdtd/media.py`)
   - Staggered $E_x[k]$ and $H_y[k+1/2]$ leapfrog scheme with semi-implicit lossy update and Courant stability ($S = c_0 \Delta t / \Delta z \le 1$, using $S = 0.5$, checked at $\text{PPW} = \lambda_{\min}/\Delta z \ge 20$).
   - 1st-order Mur Absorbing Boundary Conditions (matched to local boundary speed), PEC ($\Gamma = -1$), and PMC ($\Gamma = +1$) walls.
   - Subcell interface averaging $(\varepsilon_1 + \varepsilon_2)/2$ and 6-grid spatial convergence ($\Delta z = 8 \to 0.25\text{ mm}$, `outputs/convergence.png`) confirming second-order $O(\Delta z^2)$ accuracy.

4. **Quantitative Validation Against Closed-Form EM Theory** (`scripts/validate.py`, `outputs/validation_table.csv`)
   - Dielectric half-space sweep ($\varepsilon_r \in \{1.5, 2.0, 4.0, 9.0, 16.0\}$): $|\Gamma|$ relative error $\le 1.41\%$, full-cycle VSWR error $\le 0.73\%$.
   - 20 mm dielectric slab ($\varepsilon_r = 4$) Fabry–Pérot spectrum vs. analytical Airy formula (`outputs/slab_spectrum.png`).
   - Lossy medium envelope decay vs. analytical $\exp(-\alpha z)$ (`outputs/lossy_decay.png`).

5. **Transmission Line Analogy, TDR & Single-Stub Matching** (`fdtd/tline.py`, `run_validation.py`)
   - Telegrapher isomorphism ($V \leftrightarrow E_x$, $I \leftrightarrow H_y$, $C' \leftrightarrow \varepsilon$, $L' \leftrightarrow \mu$, $G' \leftrightarrow \sigma$), matched Thevenin source ($R_S = Z_0$), and half-cell KCL load boundary.
   - Single & double fault signatures (`none`, `open`, `short`, `bump`, `two_faults`), flux-conserving integral ($\Sigma V_{\text{refl}} / \Sigma V_{\text{inc}}$), and TDR/VSWR validation (`report/figures/03_standing_wave_vswr.png`, `report/figures/04_tline_tdr_bump_fault.png`).
   - Theme 6 single-stub shunt impedance matching coupled via a physical T-junction into a secondary 1D stub FDTD grid at 60 MHz.

6. **Condition-Split ML Dataset, Uncertainty & Honest Stress Tests** (`data/generate_dataset.py`, `ml/`)
   - 8,000 multi-condition FDTD simulations across 5 classes, $|\Gamma_b| \in [0.03, 0.70]$, 0–40 dB SNR, 6 pulse widths, 4 line lengths (15–30 m), 4 permittivities/$Z_0$, and 30% lossy lines.
   - Strict condition-held-out splits (`SNR < 8 dB`, `pulse_width = 10`, `length = 30 m`, and far `two_faults` with second fault $> 0.72\,L$).
   - Fair 3-way comparison: Matched-Filter CFAR baseline, 200-tree Random Forest on 24 dimensionless physics-informed features (with `< 60%` tree-consensus uncertainty abstention + 25-tree JSON browser export), and vectorized NumPy Multi-Task 1D-CNN with input-gradient saliency (`report/model_comparison.csv`, `report/figures/05_confusion_matrices.png`, `06_noise_robustness.png`, `07_explainability_importance_saliency.png`).

7. **Dispersive Double-Negative Drude Metamaterials** (`fdtd/media.py`, `fdtd/analysis.py`)
   - Causal lossy Drude $\varepsilon(\omega), \mu(\omega)$, DNG criterion ($\text{Re}(\varepsilon) < 0, \text{Re}(\mu) < 0$), backward phase velocity ($v_p < 0$) with forward group/Poynting propagation ($v_g > 0$), and exact $n = -1$ at $f = f_p/\sqrt{2}$.
   - Trapezoidal time-centered ADE-FDTD for $(E_x, J)$ and $(H_y, K)$, two-probe $\omega$–$\beta$ dispersion extraction (`outputs/omega_beta.png`), and detuned Drude slab Fresnel/Airy verification (`outputs/drude_spectrum.png`).

8. **Interactive Dashboards & Future Extensions** (`app.py`, `web/`)
   - 5-tab local Streamlit dashboard (`streamlit run app.py`) and 4-tab static Web Lab (`web/`, deployed on Netlify).
   - Scope boundaries & future work: FPGA/HDL hardware implementation (planned addendum), complex reactive loads ($R_L + jX_L$), 2D/PML grids, and hardware VNA/TDR validation.
