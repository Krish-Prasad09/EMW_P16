"""Generate updated publication-grade PDF reports:
1. report/Professor_Theory_Report.pdf  (5-page theory & physics validation report, no code)
2. report/Developer_Notes.pdf          (technical architecture, numerical audit, & scope notes)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "report" / "figures"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _img_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _load_benchmarks() -> dict:
    with open(ROOT / "web" / "data" / "benchmarks.json", "r", encoding="utf-8") as f:
        return json.load(f)


def build_professor_html(bench: dict) -> str:
    val_rows = "\n".join(
        f"<tr><td>{r['epsr']:.1f}</td><td>{r['Gamma_theory']:+.4f}</td><td>{r['Gamma_sim']:+.4f}</td>"
        f"<td>{r['Gamma_err_pct']:.2f}%</td><td>{r['VSWR_theory']:.4f}</td><td>{r['VSWR_sim']:.4f}</td>"
        f"<td>{r['VSWR_err_pct']:.2f}%</td></tr>"
        for r in bench["validation_table"]
    )
    def _fmt_bump(val) -> str:
        return "&mdash;" if val is None else f"{val:.1f}%"

    ml_rows = "\n".join(
        f"<tr><td style='text-align:left'>{r['Condition']}</td><td><strong>{r['Model']}</strong></td>"
        f"<td>{r['Acc (%)']:.2f}%</td><td>{r['95% CI']}</td>"
        f"<td>{_fmt_bump(r['Bump Recall (%)'])}</td>"
        f"<td>{r['Loc MAE (% L)']:.2f}%</td>"
        f"<td>{r['Load R_L MAE (Ohm)']:.1f} &Omega;</td>"
        f"<td>{r['Uncertain (%)']:.1f}%</td>"
        f"<td>{r['Selective Acc (%)']:.2f}%</td></tr>"
        for r in bench["model_comparison"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  @page {{ size: A4 portrait; margin: 11.5mm 12.5mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; color: #1e293b; font-size: 9pt; line-height: 1.36; margin: 0; }}
  .page {{ page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .header-banner {{
    background: linear-gradient(135deg, #0f172a, #1e3a8a);
    color: #fff; padding: 11px 15px; border-radius: 8px; margin-bottom: 9px;
  }}
  .header-banner h1 {{ margin: 0 0 3px 0; font-size: 14pt; line-height: 1.2; }}
  .header-banner .meta {{ font-size: 8.2pt; color: #cbd5e1; }}
  .page-tag {{
    font-size: 7.6pt; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em;
    border-bottom: 1.5px solid #cbd5e1; padding-bottom: 2px; margin-bottom: 7px;
    display: flex; justify-content: space-between;
  }}
  h2 {{ font-size: 10.8pt; color: #0f172a; border-left: 3.5px solid #1d4ed8; padding-left: 7px; margin: 7px 0 4px 0; }}
  h3 {{ font-size: 9.4pt; color: #1e3a8a; margin: 5px 0 3px 0; }}
  p {{ margin: 0 0 4.5px 0; text-align: justify; }}
  ul {{ margin: 2px 0 5px 16px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  .eq-box {{
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 3px solid #2563eb;
    border-radius: 5px; padding: 5px 8px; margin: 4px 0 6px 0;
    font-family: "Cambria Math", "Times New Roman", serif; font-size: 9.3pt; text-align: center;
  }}
  .callout {{
    background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 6px;
    padding: 5.5px 9px; margin: 5px 0 6px 0; font-size: 8.5pt;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px; align-items: start; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 7px; }}
  .fig-card {{
    border: 1px solid #e2e8f0; border-radius: 6px; padding: 4px; background: #fff; text-align: center;
  }}
  .fig-card img {{ width: 100%; max-height: 158px; object-fit: contain; display: block; margin: 0 auto; }}
  .fig-card.tall img {{ max-height: 180px; }}
  .fig-cap {{ font-size: 7.5pt; color: #475569; margin-top: 2.5px; line-height: 1.22; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.4pt; margin: 4px 0 6px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 2.8px 4px; text-align: center; }}
  th {{ background: #1e3a8a; color: #fff; font-weight: 600; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin: 5px 0 7px 0; }}
  .kpi {{ background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; padding: 5px 6px; text-align: center; }}
  .kpi strong {{ display: block; font-size: 10.6pt; color: #1d4ed8; }}
  .kpi span {{ font-size: 7.3pt; color: #475569; }}
</style>
</head>
<body>

<!-- PAGE 1 -->
<div class="page">
  <div class="header-banner">
    <h1>1D FDTD Electromagnetic Wave Propagation, Transmission Line Fault Diagnostics &amp; Negative-Index Metamaterials</h1>
    <div class="meta">
      Theoretical Foundations, Physics Validation &amp; Uncertainty-Aware ML Diagnostics &nbsp;|&nbsp; Live Interactive Lab: <strong>https://fdtd-tline-lab.netlify.app</strong>
    </div>
  </div>

  <div class="kpi-strip">
    <div class="kpi"><strong>&le; 1.41%</strong><span>Dielectric &Gamma; Error (1.5&ndash;16)</span></div>
    <div class="kpi"><strong>1.94&ndash;2.36</strong><span>6-Grid Asymptotic Slope</span></div>
    <div class="kpi"><strong>94.75% / 97.98%</strong><span>5-Class RF / Selective Acc</span></div>
    <div class="kpi"><strong>7.57 &rarr; 1.09</strong><span>FDTD-Verified Stub VSWR</span></div>
  </div>

  <h2>1. Project Scope &amp; Real-World Motivation</h2>
  <p>
    Electromagnetic wave propagation, partial reflections across impedance boundaries, and frequency-dispersive media underpin modern RF engineering, high-speed interconnects, and non-destructive cable diagnostics. This project establishes a unified computational electromagnetics platform anchored strictly in Maxwell&rsquo;s equations: (1) a 1D Finite-Difference Time-Domain (FDTD) wave solver supporting absorbing, PEC, PMC, dielectric, and conductive media; (2) systematic validation against closed-form reflection, full-cycle Standing Wave Ratio (VSWR), Airy slab spectra, and 6-grid spatial convergence theory; (3) transformation via the Telegrapher isomorphism into a Time-Domain Reflectometry (TDR) simulator paired with a Matched-Filter baseline, Random Forest (with tree-spread uncertainty), 1D-CNN, and FDTD-verified single-stub impedance matching; and (4) an Auxiliary Differential Equation (ADE) solver for double-negative Drude metamaterials.
  </p>

  <h2>2. Electromagnetic Theory: 1D Maxwell Equations, Impedance &amp; Reflection</h2>
  <p>
    For a transverse electromagnetic (TEM) plane wave with electric field <em>E<sub>x</sub>(z,t)</em> and magnetic field <em>H<sub>y</sub>(z,t)</em> propagating along +<em>z</em> in a linear, isotropic medium characterized by permittivity <em>&epsilon; = &epsilon;<sub>0</sub>&epsilon;<sub>r</sub></em>, permeability <em>&mu; = &mu;<sub>0</sub>&mu;<sub>r</sub></em>, and ohmic conductivity <em>&sigma;</em>, Maxwell&rsquo;s curl equations simplify to:
  </p>
  <div class="eq-box">
    &part;E<sub>x</sub>/&part;t = &minus;(1/&epsilon;) &part;H<sub>y</sub>/&part;z &minus; (&sigma;/&epsilon;) E<sub>x</sub>
    &nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;
    &part;H<sub>y</sub>/&part;t = &minus;(1/&mu;) &part;E<sub>x</sub>/&part;z
  </div>
  <p>
    In lossless regions (<em>&sigma; = 0</em>), energy propagates at phase speed <em>v<sub>p</sub> = c<sub>0</sub>/&radic;(&epsilon;<sub>r</sub>&mu;<sub>r</sub>)</em> while the electric-to-magnetic field amplitude ratio is fixed by the intrinsic wave impedance <em>&eta; = &radic;(&mu;/&epsilon;) = &eta;<sub>0</sub>/&radic;&epsilon;<sub>r</sub></em> (for non-magnetic media, <em>&eta;<sub>0</sub> &approx; 376.73 &Omega;</em>). At an abrupt interface between Medium 1 (<em>&eta;<sub>1</sub></em>) and Medium 2 (<em>&eta;<sub>2</sub></em>), tangential continuity of <em>E<sub>x</sub></em> and <em>H<sub>y</sub></em> dictates the Fresnel normal-incidence reflection coefficient <em>&Gamma;</em>, transmission coefficient <em>T</em>, and Voltage Standing Wave Ratio (VSWR):
  </p>
  <div class="eq-box">
    &Gamma; = (&eta;<sub>2</sub> &minus; &eta;<sub>1</sub>)/(&eta;<sub>2</sub> + &eta;<sub>1</sub>) = (n<sub>1</sub> &minus; n<sub>2</sub>)/(n<sub>1</sub> + n<sub>2</sub>),
    &nbsp;&nbsp;&nbsp; T = 1 + &Gamma; = 2&eta;<sub>2</sub>/(&eta;<sub>1</sub> + &eta;<sub>2</sub>),
    &nbsp;&nbsp;&nbsp; VSWR = (1 + |&Gamma;|)/(1 &minus; |&Gamma;|)
  </div>
  <p>
    For air into a dielectric with <em>&epsilon;<sub>r</sub> = 4</em> (<em>n<sub>2</sub> = 2</em>), theory yields <em>&Gamma; = &minus;1/3</em> (inverted echo), <em>T = +2/3</em>, and <em>VSWR = 2.0</em>. Under continuous sinusoidal excitation, counter-propagating incident and reflected waves form a stationary standing-wave envelope whose spatial peak-to-trough ratio equals VSWR.
  </p>

  <div class="grid-2" style="margin-top:4px;">
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '01_dielectric_snapshots.png')}" alt="Dielectric snapshots" />
      <div class="fig-cap"><strong>Fig 1a:</strong> E<sub>x</sub> and scaled H<sub>y</sub>&eta;<sub>0</sub> snapshots across an &epsilon;<sub>r</sub>=1&rarr;4 interface, showing inverted reflection (&Gamma;=&minus;1/3) and spatial compression inside Medium 2.</div>
    </div>
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '02_spacetime_dielectric.png')}" alt="Space-time diagram" />
      <div class="fig-cap"><strong>Fig 1b:</strong> Space-time (z&ndash;t) characteristic trajectories. Slope &Delta;z/&Delta;t halves upon entering &epsilon;<sub>r</sub>=4 at z=0.20 m.</div>
    </div>
  </div>
</div>

<!-- PAGE 2 -->
<div class="page">
  <div class="page-tag"><span>1D FDTD Electromagnetic Wave &amp; ML Lab</span><span>Page 2 &mdash; Numerical Scheme, 6-Grid Convergence &amp; Spectral Validation</span></div>

  <h2>3. Yee Staggered Discretization, CFL Stability &amp; Boundary Physics</h2>
  <p>
    In the Yee leapfrog formulation, <em>E<sub>x</sub>[k]</em> resides at integer grid positions <em>k&Delta;z</em> and integer time steps <em>n&Delta;t</em>, while <em>H<sub>y</sub>[k]</em> is staggered by half a spatial cell <em>(k+1/2)&Delta;z</em> and half a time step <em>(n+1/2)&Delta;t</em>. Central finite differences replace continuous derivatives, with semi-implicit time averaging on <em>&sigma;E<sub>x</sub></em> ensuring stability even at high conductivity:
  </p>
  <div class="eq-box">
    H<sub>y</sub><sup>n+1/2</sup>[k] = H<sub>y</sub><sup>n&minus;1/2</sup>[k] &minus; (&Delta;t/&mu;<sub>0</sub>&Delta;z)(E<sub>x</sub><sup>n</sup>[k+1] &minus; E<sub>x</sub><sup>n</sup>[k]), &nbsp;&nbsp;
    E<sub>x</sub><sup>n+1</sup>[k] = c<sub>a</sub>E<sub>x</sub><sup>n</sup>[k] &minus; c<sub>b</sub>(H<sub>y</sub><sup>n+1/2</sup>[k] &minus; H<sub>y</sub><sup>n+1/2</sup>[k&minus;1])
  </div>
  <ul>
    <li><strong>CFL &amp; Resolution Rules:</strong> Causality requires Courant number <em>S = c<sub>0</sub>&Delta;t/&Delta;z &le; 1</em> (<em>S = 0.5</em> used; values &gt; 1 rejected). Spatial sampling is checked against <em>PPW = &lambda;<sub>min</sub>/&Delta;z &ge; 20</em> to minimize numerical dispersion.</li>
    <li><strong>Boundaries:</strong> Open ends use 1st-order Mur Absorbing Boundaries matched to local speed <em>v = c<sub>0</sub>/&radic;&epsilon;<sub>r,end</sub></em> (&lt;0.15% residual). PEC (<em>E<sub>x</sub>=0, &Gamma;=&minus;1</em>) and PMC (<em>H<sub>y</sub>=0, &Gamma;=+1</em>) walls are verified to &plusmn;0.01.</li>
    <li><strong>Subcell Interface Averaging &amp; 6-Grid Convergence:</strong> Assigning <em>(&epsilon;<sub>1</sub>+&epsilon;<sub>2</sub>)/2</em> to the interface <em>E<sub>x</sub></em> node eliminates the <em>O(&Delta;z)</em> staircase offset. Across 6 grid refinements (<em>&Delta;z = 8, 4, 2, 1, 0.5, 0.25 mm</em>), consecutive pairwise slopes are <code>3.693</code> (entering resolved regime), <strong>2.133, 2.358, 2.145, 1.939</strong> (overall 6-grid slope <code>2.39</code>), confirming true second-order <em>O(&Delta;z<sup>2</sup>)</em> accuracy.</li>
  </ul>

  <h2>4. Quantitative Validation Against Closed-Form EM Theory</h2>
  <table>
    <thead>
      <tr><th>&epsilon;<sub>r</sub></th><th>&Gamma; Theory</th><th>&Gamma; FDTD</th><th>|&Gamma;| Rel. Error</th><th>VSWR Theory</th><th>VSWR FDTD (Full Cycle)</th><th>VSWR Rel. Error</th></tr>
    </thead>
    <tbody>{val_rows}</tbody>
  </table>
  <p>
    Standing-wave VSWR is measured over 1.5 full steady-state wave cycles spanning multiple half-wavelengths, holding error &le; 0.73% across all permittivities. Note that simulated pulse |&Gamma;| sits slightly below theory (0.40&ndash;1.41%) because Yee dispersion mildly broadens sharp pulses as &epsilon;<sub>r</sub> grows. Using reference-run subtraction (<em>E<sub>refl</sub> = E<sub>struct</sub> &minus; E<sub>homog</sub></em>) and zero-padded FFT, a 20 mm dielectric slab (&epsilon;<sub>r</sub>=4) reproduces the analytical Airy Fabry&ndash;P&eacute;rot spectrum across 0.37&ndash;31.8 GHz with <strong>|&Gamma;(f)| MAE = 0.0409</strong> and <strong>|T(f)| MAE = 0.0146</strong>. Lossy attenuation follows exact analytical <em>exp(&minus;&alpha;z)</em>.
  </p>

  <div class="grid-3">
    <div class="fig-card">
      <img src="{_img_uri(OUT_DIR / 'convergence.png')}" alt="6-grid convergence" />
      <div class="fig-cap"><strong>Fig 2a:</strong> 6-grid log-log convergence (8 mm &rarr; 0.25 mm); asymptotic pairwise slopes 1.94&ndash;2.36.</div>
    </div>
    <div class="fig-card">
      <img src="{_img_uri(OUT_DIR / 'slab_spectrum.png')}" alt="Slab spectrum" />
      <div class="fig-cap"><strong>Fig 2b:</strong> 20 mm slab (&epsilon;<sub>r</sub>=4): |&Gamma;(f)| MAE = 0.0409, |T(f)| MAE = 0.0146 vs exact Airy curves.</div>
    </div>
    <div class="fig-card">
      <img src="{_img_uri(OUT_DIR / 'lossy_decay.png')}" alt="Lossy decay" />
      <div class="fig-cap"><strong>Fig 2c:</strong> Steady-state |E<sub>x</sub>| decay in lossy medium (&sigma;=0.08 S/m) vs exp(&minus;&alpha;z).</div>
    </div>
  </div>
</div>

<!-- PAGE 3 -->
<div class="page">
  <div class="page-tag"><span>1D FDTD Electromagnetic Wave &amp; ML Lab</span><span>Page 3 &mdash; Transmission Line TDR, Stub Matching &amp; Flux Conservation</span></div>

  <h2>5. Transmission Line Analogy &amp; Time-Domain Reflectometry (TDR)</h2>
  <p>
    Mapping electromagnetic field variables to distributed circuit parameters&mdash;<em>V &harr; E<sub>x</sub></em>, <em>I &harr; H<sub>y</sub></em>, <em>C&prime; &harr; &epsilon;</em>, <em>L&prime; &harr; &mu;</em>, <em>G&prime; &harr; &sigma;</em>&mdash;yields Telegrapher&rsquo;s equations solved by the exact same Yee leapfrog core:
  </p>
  <div class="eq-box">
    &part;V/&part;z = &minus;L&prime;&part;I/&part;t &minus; R&prime;I, &nbsp;&nbsp;&nbsp; &part;I/&part;z = &minus;C&prime;&part;V/&part;t &minus; G&prime;V, &nbsp;&nbsp;&nbsp;
    Z<sub>0</sub> = &radic;(L&prime;/C&prime;), &nbsp;&nbsp;&nbsp; v<sub>p</sub> = 1/&radic;(L&prime;C&prime;)
  </div>
  <p>
    A matched Thevenin source (<em>R<sub>S</sub> = Z<sub>0</sub></em>) launches a unit forward pulse and absorbs all returning echoes without re-reflection, while a half-cell KCL load boundary terminates the line in <em>R<sub>L</sub></em> (from short <em>0 &Omega;</em> through <em>10&ndash;500 &Omega;</em> to open <em>&infin;</em>).
  </p>
  <ul>
    <li><strong>Single &amp; Double Fault Physics:</strong> Open breaks (<em>I=0, &Gamma;=+1</em>) and shorts (<em>V=0, &Gamma;=&minus;1</em>) reflect 100% of incident energy at <em>d = v<sub>p</sub>&Delta;t/2</em> and shadow the load. Localized impedance bumps produce a <strong>bipolar doublet</strong> (<em>+&Gamma;<sub>b</sub></em> then <em>&minus;&Gamma;<sub>b</sub></em>) while transmitting <em>(1&minus;&Gamma;<sub>b</sub><sup>2</sup>)</em> to probe the load. Multi-fault lines (<code>two_faults</code>) generate sequential echoes plus multiple internal bounces.</li>
    <li><strong>Flux-Conserving Integral:</strong> Because grid dispersion lowers narrow-pulse peaks slightly over long lines, integrating the signed echo (<em>&Sigma;V<sub>refl</sub> / &Sigma;V<sub>inc</sub></em>) recovers analytical <em>&Gamma;<sub>L</sub></em> to <strong>&lt; 0.01%</strong> error across all resistive, short, and open terminations.</li>
  </ul>

  <h2>6. Single-Stub Shunt Impedance Matching Verified in FDTD</h2>
  <p>
    Using the estimated load <em>R<sub>L</sub></em>, an analytical tuner places a short-circuited shunt stub of length <em>l<sub>s</sub></em> at distance <em>d<sub>s</sub></em> from the load where normalized admittance satisfies <em>Re(y<sub>in</sub>(d<sub>s</sub>)) = 1</em>:
  </p>
  <div class="eq-box">
    tan(&beta;d<sub>s</sub>) = &radic;(R<sub>L</sub>/Z<sub>0</sub>), &nbsp;&nbsp;&nbsp;&nbsp;
    y<sub>stub</sub> = &minus;j cot(&beta;l<sub>s</sub>) = &minus;j Im(y<sub>in</sub>(d<sub>s</sub>)) &nbsp;&rArr;&nbsp; Z<sub>in</sub> = Z<sub>0</sub> (Matched)
  </div>
  <div class="callout">
    <strong>Full Time-Domain FDTD Verification:</strong> Coupling the physical T-junction (1.5&times; junction cell capacitance) to a secondary 1D stub FDTD grid at 60 MHz confirms steady-state VSWR drops from <strong>2.995 &rarr; 1.093</strong> (analytical <em>R<sub>L</sub> = 150 &Omega;</em>) and from <strong>7.572 &rarr; 1.094</strong> using ML-predicted <em>R<sub>L</sub> = 382.2 &Omega;</em> (true <em>379.9 &Omega;</em>).
  </div>

  <div class="grid-2">
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '04_tline_tdr_bump_fault.png')}" alt="TDR bump fault" />
      <div class="fig-cap"><strong>Fig 3a:</strong> Sending-end TDR waveform showing incident pulse, bipolar bump echo at 7.0 m (d<sub>est</sub>=6.88 m), and transmitted load echo (R<sub>L</sub>=150 &Omega;).</div>
    </div>
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '03_standing_wave_vswr.png')}" alt="Standing wave VSWR" />
      <div class="fig-cap"><strong>Fig 3b:</strong> Steady-state sinusoidal standing-wave envelope giving measured VSWR = 3.0055 vs theoretical 3.0000 (0.18% error).</div>
    </div>
  </div>
</div>

<!-- PAGE 4 -->
<div class="page">
  <div class="page-tag"><span>1D FDTD Electromagnetic Wave &amp; ML Lab</span><span>Page 4 &mdash; Condition-Split ML, Uncertainty &amp; Honest Stress Tests</span></div>

  <h2>7. Multi-Condition Dataset, Matched-Filter Baseline &amp; Tree-Spread Uncertainty</h2>
  <p>
    To evaluate generalization rigorously rather than testing on random splits of identical cables, we generated <strong>8,000 FDTD simulations</strong> spanning 5 classes (<code>none</code>, <code>open</code>, <code>short</code>, <code>bump</code>, <code>two_faults</code>), subtle-to-strong bump reflections (<em>|&Gamma;<sub>b</sub>| &isin; [0.03, 0.70]</em>), <strong>0&ndash;40 dB SNR</strong>, 6 pulse widths, 4 line lengths (15&ndash;30 m), 4 permittivities/<em>Z<sub>0</sub></em>, and 30% lossy lines. Whole conditions were <strong>completely held out</strong> from training: all <code>SNR &lt; 8 dB</code>, all <code>pulse_width = 10</code>, all <code>length = 30 m</code>, and far <code>two_faults</code> (second fault &gt; 0.72 L).
  </p>
  <p>
    We compare three methods fairly: (1) a <strong>Matched-Filter CFAR Baseline</strong> cross-correlating with the incident pulse template using MAD noise scaling; (2) a <strong>Physics-Informed Random Forest</strong> on 24 dimensionless features that flags predictions as <strong>&ldquo;Uncertain&rdquo;</strong> whenever tree consensus drops below 60%; and (3) a <strong>Multi-Task 1D-CNN</strong> on normalized raw waveforms with input-gradient saliency.
  </p>

  <table>
    <thead>
      <tr><th>Evaluation Condition</th><th>Model</th><th>Acc</th><th>95% CI</th><th>Bump Rec.</th><th>Loc MAE</th><th>Load MAE</th><th>Uncert.</th><th>Sel. Acc</th></tr>
    </thead>
    <tbody>{ml_rows}</tbody>
  </table>

  <p>
    <strong>Honest Scientific Findings:</strong> (1) In-range (8&ndash;40 dB), RF &amp; 1D-CNN achieve ~94.6&ndash;94.8% (vs 78.4% Matched-Filter); abstaining on 7.3% uncertain RF cases lifts selective accuracy to <strong>97.98%</strong>. (2) Under severe <strong>&lt;8 dB SNR</strong>, RF flags 42.6% as uncertain, boosting confident accuracy from 69.0% to <strong>84.59%</strong>. (3) On <strong>subtle bumps (0.03&ndash;0.13)</strong>, 1D-CNN achieves <strong>93.75%</strong> recall (vs 83.75% RF, 82.50% Matched-Filter). (4) <strong>Weakness exposed by condition splitting:</strong> on held-out far <code>two_faults</code> (&gt;0.72 L), ML accuracy falls (53.1% RF / 41.9% CNN) because training never saw a second fault near the load, whereas the physics Matched-Filter maintains 74.9%&mdash;proving why ML must be paired with analytical safeguards.
  </p>

  <div class="grid-3">
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '05_confusion_matrices.png')}" alt="Condition confusion matrices" />
      <div class="fig-cap"><strong>Fig 4a:</strong> RF confusion matrices across in-range and all held-out conditions.</div>
    </div>
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '06_noise_robustness.png')}" alt="Noise robustness 0-40 dB" />
      <div class="fig-cap"><strong>Fig 4b:</strong> Accuracy vs SNR (0&ndash;40 dB): selective confidence curve stays high below 8 dB.</div>
    </div>
    <div class="fig-card">
      <img src="{_img_uri(FIG_DIR / '07_explainability_importance_saliency.png')}" alt="Explainability" />
      <div class="fig-cap"><strong>Fig 4c:</strong> RF feature importances &amp; 1D-CNN gradient saliency attending to fault echo.</div>
    </div>
  </div>
</div>

<!-- PAGE 5 -->
<div class="page">
  <div class="page-tag"><span>1D FDTD Electromagnetic Wave &amp; ML Lab</span><span>Page 5 &mdash; Negative-Index Metamaterials, Applications &amp; Conclusion</span></div>

  <h2>8. Dispersive Double-Negative Drude Metamaterials (Left-Handed Media)</h2>
  <p>
    Artificial metamaterials engineered from split-ring resonators and thin wire arrays exhibit simultaneously negative permittivity and permeability over a target microwave band. Under a causal lossy Drude dispersion model:
  </p>
  <div class="eq-box">
    &epsilon;(&omega;) = 1 &minus; &omega;<sub>pe</sub><sup>2</sup> / [&omega;(&omega; + j&gamma;)],
    &nbsp;&nbsp;&nbsp;&nbsp;
    &mu;(&omega;) = 1 &minus; &omega;<sub>pm</sub><sup>2</sup> / [&omega;(&omega; + j&gamma;)],
    &nbsp;&nbsp;&nbsp;&nbsp;
    n(&omega;) = &radic;[&epsilon;(&omega;)&mu;(&omega;)]
  </div>
  <p>
    <strong>Negative-Index Criteria:</strong> Whenever the double-negative (DNG) criterion <em>Re(&epsilon;) &lt; 0</em> and <em>Re(&mu;) &lt; 0</em> holds (or more generally for passive media, <em>Re(&epsilon;)|&mu;| + Re(&mu;)|&epsilon;| &lt; 0</em>), causality (<em>Im(n) &ge; 0</em>) forces <em>Re(n) &lt; 0</em>. Here, <em>(E, H, k)</em> forms a left-handed triplet: phase velocity <em>v<sub>p</sub> = &omega;/&beta; &lt; 0</em> moves backward toward the source while group velocity <em>v<sub>g</sub> = &part;&omega;/&part;&beta; &gt; 0</em> and Poynting energy propagate forward. At <em>f = f<sub>p</sub>/&radic;2</em> (8.49 GHz for <em>f<sub>p</sub> = 12 GHz</em>), lossless Drude media achieve exact <strong>n = &minus;1</strong> impedance-matched to free space.
  </p>
  <p>
    Time-domain simulation couples trapezoidal time-centered Auxiliary Differential Equations (ADE) for polarization current <em>J</em> and magnetization current <em>K</em> directly into the Yee update. Two-probe phase extraction matches the negative-<em>&beta;</em> dispersion curve within <strong>2.05%</strong> mean relative error, and a detuned Drude slab (<em>f<sub>pe</sub>=12 GHz, f<sub>pm</sub>=10.5 GHz</em>) matches analytical Fresnel/Airy spectra for <em>f &ge; 4 GHz</em> with <strong>|&Gamma;(f)| MAE = 0.0168</strong> and <strong>|T(f)| MAE = 0.0021</strong>.
  </p>

  <div class="grid-2" style="margin-bottom:7px;">
    <div class="fig-card tall">
      <img src="{_img_uri(OUT_DIR / 'omega_beta.png')}" alt="Drude dispersion" />
      <div class="fig-cap"><strong>Fig 5a:</strong> Analytic &omega;&ndash;&beta; dispersion overlaid with FDTD-extracted &beta;(f) (2.05% mean error), crossing zero at f<sub>p</sub>=12 GHz and n=&minus;1 at 8.49 GHz.</div>
    </div>
    <div class="fig-card tall">
      <img src="{_img_uri(OUT_DIR / 'drude_spectrum.png')}" alt="Drude Fresnel spectrum" />
      <div class="fig-cap"><strong>Fig 5b:</strong> Detuned Drude slab |&Gamma;(f)| (MAE=0.0168) and |T(f)| (MAE=0.0021) vs analytic Fresnel/Airy theory across DNG passband and stopband.</div>
    </div>
  </div>

  <h2>9. Real-World Applications &amp; Conclusion</h2>
  <div class="grid-2">
    <div>
      <ul>
        <li><strong>Power &amp; Telecom Cable Maintenance:</strong> Non-destructive TDR locating underground cable breaks, water-ingress impedance bumps, and ground shorts with confidence-gated uncertainty alerts.</li>
        <li><strong>High-Speed PCB Signal Integrity:</strong> Analyzing trace/via impedance discontinuities, reflection ringing, and dielectric loss in multi-GHz interconnects.</li>
      </ul>
    </div>
    <div>
      <ul>
        <li><strong>RF Antenna &amp; Front-End Matching:</strong> Closed-loop reflection estimation driving single-stub shunt matching to suppress VSWR and protect power amplifiers.</li>
        <li><strong>Metamaterial &amp; Radome Design:</strong> Time-domain modeling of negative-refraction flat lenses, dispersive absorbers, and stopband filters via ADE-FDTD.</li>
      </ul>
    </div>
  </div>
  <div class="callout" style="margin-top:4px;">
    <strong>Live Demonstrator &amp; Scope Boundaries:</strong> Interactive 60 FPS FDTD wave, live exported Random Forest + Matched-Filter TDR, and negative-index Drude simulations run at <strong>https://fdtd-tline-lab.netlify.app</strong> (alongside a transparent Limitations panel). Future extensions include reactive loads (<em>R<sub>L</sub> + jX<sub>L</sub></em>), 2D/PML grids, and validation on hardware VNA/TDR measurements.
  </div>
</div>

</body>
</html>
"""


def build_dev_notes_html(bench: dict) -> str:
    val_rows = "\n".join(
        f"<tr><td>{r['epsr']:.1f}</td><td>{r['Gamma_theory']:+.4f}</td><td>{r['Gamma_sim']:+.4f}</td>"
        f"<td>{r['Gamma_err_pct']:.3f}%</td><td>{r['VSWR_sim']:.4f}</td><td>{r['VSWR_err_pct']:.3f}%</td></tr>"
        for r in bench["validation_table"]
    )
    ml_rows = "\n".join(
        f"<tr><td>{r['Condition']}</td><td>{r['Model']}</td><td>{r['Acc (%)']:.2f}%</td>"
        f"<td>{r['95% CI']}</td><td>{r['Loc MAE (% L)']:.2f}%</td>"
        f"<td>{r['Uncertain (%)']:.1f}%</td><td>{r['Selective Acc (%)']:.2f}%</td></tr>"
        for r in bench["model_comparison"]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  @page {{ size: A4 portrait; margin: 13mm 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; color: #0f172a; font-size: 8.9pt; line-height: 1.38; margin: 0; }}
  .hero {{ background: #0f172a; color: #f8fafc; padding: 12px 16px; border-radius: 8px; margin-bottom: 9px; }}
  .hero h1 {{ margin: 0 0 3px 0; font-size: 13.5pt; }}
  .hero p {{ margin: 0; color: #94a3b8; font-size: 8.2pt; }}
  h2 {{ font-size: 10.6pt; color: #1e3a8a; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 2px; margin: 10px 0 5px 0; page-break-after: avoid; }}
  h3 {{ font-size: 9.4pt; color: #0f172a; margin: 6px 0 3px 0; }}
  p {{ margin: 0 0 4.5px 0; }}
  ul {{ margin: 2px 0 6px 16px; padding: 0; }}
  li {{ margin-bottom: 2.5px; }}
  code {{ font-family: Consolas, monospace; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 8.1pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.5pt; margin: 4px 0 7px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3px 5px; text-align: left; }}
  th {{ background: #1e293b; color: #fff; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .note {{ background: #f0fdf4; border-left: 3.5px solid #16a34a; padding: 6px 9px; border-radius: 4px; margin: 6px 0; font-size: 8.3pt; }}
  .warn {{ background: #fff7ed; border-left: 3.5px solid #ea580c; padding: 6px 9px; border-radius: 4px; margin: 6px 0; font-size: 8.3pt; }}
</style>
</head>
<body>
  <div class="hero">
    <h1>Developer Notes &amp; Technical Implementation Reference</h1>
    <p>Repository: <code>fdtd-tline-ml</code> &nbsp;|&nbsp; Python 3.14 + scikit-learn 1.8.0 + joblib + Vectorized NumPy + Netlify JS SPA</p>
  </div>

  <h2>1. Architecture &amp; Key Numerical Decisions</h2>
  <ul>
    <li><strong>Core FDTD (<code>fdtd/solver.py</code>, <code>fdtd/media.py</code>):</strong> Vectorized Yee leapfrog with <code>subcell_avg=True</code> (arithmetic average on <code>Ex</code> interface nodes). 6-grid convergence (<code>8, 4, 2, 1, 0.5, 0.25 mm</code>) yields pairwise slopes <code>3.693, 2.133, 2.358, 2.145, 1.939</code>. VSWR measured over &ge;1.5 steady-state cycles.</li>
    <li><strong>Stage 6 Drude ADE-FDTD (<code>fdtd/media.py</code>, <code>fdtd/analysis.py</code>):</strong> Trapezoidal time-centered coupled <code>(Ex, J)</code> and <code>(Hy, K)</code> eliminates explicit damping; <code>analytic_slab_spectrum</code> aligns <code>exp(+1j*k2*d)</code> with <code>Im(n) &gt;= 0</code> (<code>e^(-jwt)</code> optics convention); 2-cell probe spacing avoids <code>2*pi/d</code> unwrap ambiguity (<code>beta(f)</code> error <code>2.05%</code>, Drude <code>|T(f)|</code> MAE <code>0.0021</code>).</li>
    <li><strong>Multi-Condition Dataset &amp; Splitting (<code>data/generate_dataset.py</code>, <code>ml/train_rf.py</code>):</strong> 8,000 simulations spanning 5 classes (<code>none, open, short, bump, two_faults</code>), <code>|Gamma_bump| in [0.03, 0.70]</code>, <code>0&ndash;40 dB SNR</code>, 6 pulse widths, 4 lengths/eps/Z0, and 30% lossy lines. Strict condition-held-out splits (<code>&lt;8 dB SNR</code>, <code>pw=10</code>, <code>length=30 m</code>, <code>two_faults p2&gt;0.72</code>).</li>
    <li><strong>Matched-Filter Baseline &amp; Uncertainty-Aware ML (<code>ml/analytical.py</code>, <code>ml/train_rf.py</code>, <code>ml/train_cnn.py</code>):</strong> Cross-correlation CFAR detector with MAD noise floor &amp; multi-peak detection; Random Forest saved via <code>joblib</code> + compact 25-tree forest exported to <code>web/data/rf_browser_model.json</code> (451.3 KB) with tree-consensus <code>is_uncertain</code> (&lt;60%) running live in JS; Python 3.14 vectorized <code>NumpyTDR1DCNN</code> saved via <code>joblib</code>.</li>
  </ul>

  <h2>2. Validated Physics &amp; Condition-Held-Out Benchmarks</h2>
  <table>
    <thead><tr><th>&epsilon;<sub>r</sub></th><th>&Gamma;<sub>th</sub></th><th>&Gamma;<sub>sim</sub></th><th>Err%</th><th>VSWR</th><th>Err%</th></tr></thead>
    <tbody>{val_rows}</tbody>
  </table>
  <table>
    <thead><tr><th>Condition</th><th>Model</th><th>Acc</th><th>95% CI</th><th>Loc MAE</th><th>Uncert.%</th><th>Sel. Acc</th></tr></thead>
    <tbody>{ml_rows}</tbody>
  </table>

  <div class="note">
    <strong>Verification:</strong> <code>python -m unittest discover -s tests -v</code> &rarr; <strong>10/10 OK</strong>; <code>node --check web/app.js</code> &amp; strict JSON validation on <code>benchmarks.json</code> passed; Netlify live deployment at <code>https://fdtd-tline-lab.netlify.app</code> includes full labeled animations, pulse envelope tracker on Drude slab, live 25-tree RF + Matched-Filter, and transparent Limitations panel.
  </div>
  <div class="warn">
    <strong>Known Boundaries:</strong> Held-out far <code>two_faults</code> (<code>p2 &gt; 0.72 L</code>) degrades ML accuracy (53.1% RF / 41.9% CNN) because training omitted second faults near the load, whereas Matched-Filter stays at 74.9%. Real measured hardware traces and complex reactive loads (<code>R_L + jX_L</code>) remain future work.
  </div>
</body>
</html>
"""


def _render_pdf(html_content: str, html_path: Path, pdf_path: Path) -> int:
    html_path.write_text(html_content, encoding="utf-8")
    cmd = [
        str(CHROME_PATH),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    reader = PdfReader(str(pdf_path))
    return len(reader.pages)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    old_audit = REPORT_DIR / "Claude_Technical_Audit_Report.pdf"
    if old_audit.exists():
        old_audit.unlink()

    bench = _load_benchmarks()

    prof_html = REPORT_DIR / "_prof_report.html"
    prof_pdf = REPORT_DIR / "Professor_Theory_Report.pdf"
    p_pages = _render_pdf(build_professor_html(bench), prof_html, prof_pdf)
    prof_html.unlink(missing_ok=True)
    print(f"Generated {prof_pdf} ({p_pages} pages)")

    dev_html = REPORT_DIR / "_dev_notes.html"
    dev_pdf = REPORT_DIR / "Developer_Notes.pdf"
    d_pages = _render_pdf(build_dev_notes_html(bench), dev_html, dev_pdf)
    dev_html.unlink(missing_ok=True)
    print(f"Generated {dev_pdf} ({d_pages} pages)")


if __name__ == "__main__":
    main()
