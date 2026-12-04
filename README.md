# 1D FDTD Electromagnetic Wave Propagation, TDR Fault Diagnostics & Negative-Index Metamaterials

**EE 305: Electromagnetic Waves — Group 16 Project**  
*Core Project 16 (1D FDTD Wave Propagation & Reflection) extended with Theme 1 (Dispersive Negative-Index Metamaterials), Theme 4 (ML Transmission-Line Fault & Load Identification), and Theme 6 (ML-Assisted Single-Stub Impedance Matching).*

- **Live Interactive Web Lab (Netlify, no install required):** https://fdtd-tline-lab.netlify.app
- **Theory & Validation Report:** [report/Professor_Theory_Report.pdf](report/Professor_Theory_Report.pdf)
- **Developer & Numerical Notes:** [report/Developer_Notes.pdf](report/Developer_Notes.pdf)

---

## Team Members (Group 16)

| # | Name | Roll Number |
|---|---|---|
| 1 | Kavya Jigarkumar Shah | `240002029` |
| 2 | Parekh Om Nirav | `240002049` |
| 3 | Harshitkumar Singh | `240002027` |
| 4 | Manthan Gupta | `240002036` |
| 5 | Krish Prasad | `240002031` |

---

## Visual Overview

| 1D FDTD Travelling Wave ($E_x$ & $H_y\eta_0$) | 6-Grid Spatial Convergence ($O(\Delta z^2)$) |
| :---: | :---: |
| ![1D FDTD Travelling Wave Animation](outputs/fields_animation.gif) | ![6-Grid Spatial Convergence](outputs/convergence.png) |

| Drude Metamaterial $\omega$–$\beta$ Dispersion | Noise Robustness & Selective Confidence (0–40 dB) |
| :---: | :---: |
| ![Drude Negative-Index Dispersion](outputs/omega_beta.png) | ![ML Noise Robustness](report/figures/06_noise_robustness.png) |

---

## Course Requirement Mapping

| Requirement | Description | Implementation in Repository |
|---|---|---|
| **Project 16** | 1D FDTD scheme for EM wave propagation & reflection, user-end parameters, $E$ & $H$ plots along propagation | [fdtd/solver.py](fdtd/solver.py), [fdtd/media.py](fdtd/media.py), [scripts/run_basic.py](scripts/run_basic.py), [app.py](app.py) (Tab 2), [web/](web/) (Tab 1) |
| **Theme 1** | Dispersive medium $\omega$–$\beta$ characteristics & negative-refractive metamaterial criteria | [fdtd/media.py](fdtd/media.py) (`run_drude_fdtd`), [fdtd/analysis.py](fdtd/analysis.py), [app.py](app.py) (Tab 3), [web/](web/) (Tab 3) |
| **Theme 4** | ML-based transmission line fault and load identification | [fdtd/tline.py](fdtd/tline.py), [data/generate_dataset.py](data/generate_dataset.py), [ml/](ml/), [app.py](app.py) (Tab 1), [web/](web/) (Tab 2) |
| **Theme 6** | ML-assisted impedance matching verified in FDTD | [fdtd/tline.py](fdtd/tline.py) (`single_stub_match` + coupled T-junction stub FDTD), [app.py](app.py) (Tab 4), [run_validation.py](run_validation.py) |
| **FPGA Note** | Hardware/HDL realization of 1D FDTD | Planned report/repo addendum (currently software Python/NumPy + client-side JS FDTD) |

---

## Key Verified Results

- **Dielectric Half-Space Sweep ($\varepsilon_r \in \{1.5, 2, 4, 9, 16\}$):** Fresnel $|\Gamma|$ relative error **$\le 1.41\%$** and full-cycle standing-wave VSWR error **$\le 0.73\%$** ([outputs/validation_table.csv](outputs/validation_table.csv)).
- **6-Grid Spatial Convergence ($\Delta z = 8 \to 0.25\text{ mm}$):** Asymptotic pairwise slopes **$1.94\text{–}2.36$**, confirming second-order $O(\Delta z^2)$ Yee accuracy with subcell averaging.
- **20 mm Dielectric Slab ($\varepsilon_r = 4$):** Reproduces analytical Airy Fabry–Pérot spectrum with $|\Gamma(f)|$ MAE $= 0.0409$ and $|T(f)|$ MAE $= 0.0146$.
- **Stage 6 Drude Negative-Index Slab:** Extracted $\beta(f)$ within **$2.05\%$** mean relative error; detuned slab matches Fresnel/Airy theory ($f \ge 4\text{ GHz}$) with $|T(f)|$ MAE $= 0.0021$.
- **Condition-Split ML Benchmark (8,000 FDTD Runs, 5 Classes):** Random Forest achieves **$94.75\%$** in-range accuracy (**$97.98\%$** selective accuracy when gating on $\ge 60\%$ tree consensus), outperforming the Matched-Filter CFAR baseline ($78.42\%$). On unseen low SNR ($< 8\text{ dB}$), selective gating lifts RF accuracy from $69.00\%$ to **$84.59\%$**. On held-out far `two_faults` ($> 0.72\,L$), Matched-Filter ($74.92\%$) outperforms ML ($53.14\%$ RF / $41.91\%$ 1D-CNN), demonstrating why physics safeguards remain essential ([report/model_comparison.csv](report/model_comparison.csv)).
- **Theme 6 FDTD Stub Verification (60 MHz):** Coupled T-junction + shunt stub FDTD drops steady-state VSWR from **$2.995 \to 1.093$** (for $R_L = 150\,\Omega$).

---

## Repository Layout

```text
EMW_P16/
├── app.py                   # 5-tab interactive Streamlit dashboard
├── run_validation.py        # Core EM + T-line + stub matching validation & report figures
├── requirements.txt         # Python dependencies (Python >= 3.11, scikit-learn==1.8.0)
├── configs/demo.json        # Sample configuration for CLI FDTD runner
├── fdtd/
│   ├── solver.py            # 1D Yee-grid FDTD Maxwell solver (Mur ABC, PEC, PMC, dielectric, lossy)
│   ├── media.py             # Subcell-averaged dielectric profiles + Drude ADE-FDTD solver
│   ├── analysis.py          # Reference-subtraction FFT, Airy slab spectrum, lossy alpha, beta(w)
│   ├── tline.py             # Telegrapher FDTD (loads, open/short/bump/two_faults, T-junction stub)
│   └── plots.py             # Snapshots, FuncAnimation GIFs, z-t space-time maps, VSWR, TDR
├── data/
│   └── generate_dataset.py  # 8,000 multi-condition TDR FDTD runs (0-40 dB SNR, |Gamma_b| 0.03-0.70)
├── ml/
│   ├── features.py          # 24 dimensionless physics-informed + matched-filter features
│   ├── analytical.py        # Matched-filter CFAR echo detector baseline
│   ├── train_rf.py          # Condition-split Random Forest + tree-spread uncertainty + JSON export
│   ├── train_cnn.py         # Vectorized NumPy multi-task 1D-CNN + input-gradient saliency
│   ├── evaluate.py          # Per-condition accuracy (95% CI), recall, selective acc, plots
│   └── artifacts/           # Pre-trained rf_bundle.joblib and cnn_model.joblib (ready to run)
├── scripts/
│   ├── run_basic.py         # CLI 1D FDTD runner (--config configs/demo.json)
│   ├── validate.py          # Dielectric sweep, Airy slab, lossy decay, Drude verification
│   ├── convergence.py       # 6-grid spatial convergence study
│   ├── build_web_bundle.py  # Exports CSV benchmarks & figures into web/
│   └── generate_pdfs.py     # Builds report/Professor_Theory_Report.pdf & Developer_Notes.pdf
├── tests/
│   └── test_fdtd_and_ml.py  # 10 unit & physics-validation tests
├── web/                     # Self-contained client-side JS/Canvas FDTD + live exported RF for Netlify/Vercel
├── outputs/                 # Validation tables, plots, and field animation GIF
└── report/                  # Report PDFs, model_comparison.csv, figures/, and report_outline.md
```

---

## How to Run

### Prerequisites
- **Python $\ge 3.11$** (tested on **Python 3.14** with `scikit-learn==1.8.0`).
  > **Note:** Pre-trained model artifacts (`ml/artifacts/rf_bundle.joblib` and `ml/artifacts/cnn_model.joblib`) are already included in the repository, so you can launch the Streamlit dashboard or run tests immediately without regenerating the 8,000-sample dataset.

### 1. Install Dependencies
```bash
git clone https://github.com/Krish-Prasad09/EMW_P16.git
cd EMW_P16
pip install -r requirements.txt
```

### 2. Run the Interactive Streamlit Lab (Recommended for Demo)
```bash
streamlit run app.py
```
This opens a 5-tab GUI where all physical parameters can be changed from the user-end:
1. **Transmission Line + ML Diagnostics** (faults, loads, noise SNR, live Analytical / RF / 1D-CNN + saliency)
2. **1D Maxwell FDTD Explorer** ($\varepsilon_{r1}, \varepsilon_{r2}, \mu_{r1}, \mu_{r2}, \sigma_2$, Courant $S$, $\Delta z$, Mur/PEC/PMC walls, standing-wave VSWR)
3. **Negative-Index Drude Metamaterial** ($f_{pe}, f_{pm}, f_0, \gamma$, backward phase vs. forward envelope, $\omega$–$\beta$ plot)
4. **Theme 6: ML-Assisted Stub Matching** (end-to-end ML load prediction $\to$ stub design $\to$ FDTD VSWR verification)
5. **Benchmarks & Validation Plots**

### 3. Run Unit & Physics Tests
```bash
python -m unittest discover -s tests -v
```

### 4. Run CLI Simulations & Validation Scripts
```bash
# Single CLI 1D FDTD run with config file (or pass custom flags like --epsr-right 9 --right-bc pec)
python -m scripts.run_basic --config configs/demo.json

# Core FDTD + T-line + stub matching validation plots (saves to report/figures/)
python run_validation.py

# Full dielectric sweep, Airy slab, lossy decay, and Drude verification (saves to outputs/)
python -m scripts.validate

# 6-grid spatial convergence study
python -m scripts.convergence
```

### 5. Re-generate the Full 8,000-Sample Dataset & Re-train ML Models (Optional)
```bash
python -m data.generate_dataset --n-samples 8000
python -m ml.train_rf
python -m ml.train_cnn --epochs 30
python -m ml.evaluate
python -m scripts.build_web_bundle
```

### 6. Run the Static Web App Locally (No Python Backend Needed)
```bash
python -m http.server 8000 --directory web
```
Then open `http://localhost:8000` in your browser (or visit https://fdtd-tline-lab.netlify.app). Deployment configs are included in [netlify.toml](netlify.toml) and [vercel.json](vercel.json).
