(() => {
  const EPS0 = 8.854187817e-12;
  const MU0 = 4.0e-7 * Math.PI;
  const C0 = 1.0 / Math.sqrt(EPS0 * MU0);
  const ETA0 = Math.sqrt(MU0 / EPS0);

  // ---------- Tab Navigation ----------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  function colorDiverging(val, vmax) {
    if (Math.abs(val) < 0.012 * vmax) return "#080f1d";
    const u = Math.max(-1, Math.min(1, val / (vmax || 1)));
    if (u >= 0) {
      const r = Math.round(16 + 239 * u);
      const g = Math.round(24 + 95 * u * (1 - 0.5 * u));
      const b = Math.round(40 + 18 * (1 - u));
      return `rgb(${r},${g},${b})`;
    } else {
      const a = -u;
      const r = Math.round(16 + 15 * (1 - a));
      const g = Math.round(24 + 175 * a);
      const b = Math.round(40 + 215 * a);
      return `rgb(${r},${g},${b})`;
    }
  }

  function drawColorBar(ctx, x, y, w, h, vminLabel, vmaxLabel) {
    const grad = ctx.createLinearGradient(0, y, 0, y + h);
    grad.addColorStop(0, "rgb(255,72,40)");
    grad.addColorStop(0.5, "#080f1d");
    grad.addColorStop(1, "rgb(16,199,255)");
    ctx.fillStyle = grad;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = "#475569";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText(vmaxLabel, x + w + 5, y + 10);
    ctx.fillText("0", x + w + 5, y + h / 2 + 4);
    ctx.fillText(vminLabel, x + w + 5, y + h);
  }

  // =====================================================================
  // TAB 1: 1D MAXWELL FDTD WAVE LAB
  // =====================================================================
  const wFieldCanvas = document.getElementById("w-field-canvas");
  const wFieldCtx = wFieldCanvas.getContext("2d");
  const wXtCanvas = document.getElementById("w-xt-canvas");
  const wXtCtx = wXtCanvas.getContext("2d");

  const wState = {
    nz: 360,
    dz: 1e-3,
    n: 0,
    maxPulseSteps: 660,
    running: true,
    Ex: new Float64Array(360),
    Hy: new Float64Array(360),
    epsr: new Float64Array(360),
    sigma: new Float64Array(360),
    ca: new Float64Array(360),
    cb: new Float64Array(360),
    envMax: new Float64Array(360),
    xtRows: [],
  };

  function getWParams() {
    return {
      source: document.getElementById("w-source").value,
      eps2: parseFloat(document.getElementById("w-eps2").value),
      sigma2: parseFloat(document.getElementById("w-sigma").value),
      ifacePct: parseInt(document.getElementById("w-iface").value, 10),
      bc: document.getElementById("w-bc").value,
      f0: parseFloat(document.getElementById("w-freq").value) * 1e9,
      courant: parseFloat(document.getElementById("w-courant").value),
    };
  }

  function resetWaveLab() {
    const p = getWParams();
    document.getElementById("w-eps2-val").textContent = p.eps2.toFixed(1);
    document.getElementById("w-sigma-val").textContent = p.sigma2.toFixed(3);
    document.getElementById("w-iface-val").textContent = p.ifacePct;
    document.getElementById("w-freq-val").textContent = (p.f0 / 1e9).toFixed(1);
    document.getElementById("w-courant-val").textContent = p.courant.toFixed(2);

    const nz = wState.nz;
    const dt = p.courant * wState.dz / C0;
    const ifaceIdx = Math.round((p.ifacePct / 100) * nz);

    wState.n = 0;
    wState.Ex.fill(0);
    wState.Hy.fill(0);
    wState.envMax.fill(0);
    wState.xtRows = [];
    // Ensure pulse simulation replays cleanly shortly after crossing grid
    wState.maxPulseSteps = Math.round(420 / p.courant);

    for (let k = 0; k < nz; k++) {
      if (k < ifaceIdx) {
        wState.epsr[k] = 1.0;
        wState.sigma[k] = 0.0;
      } else if (k === ifaceIdx) {
        wState.epsr[k] = 0.5 * (1.0 + p.eps2);
        wState.sigma[k] = 0.5 * p.sigma2;
      } else {
        wState.epsr[k] = p.eps2;
        wState.sigma[k] = p.sigma2;
      }
      const s = wState.sigma[k] * dt / (2.0 * EPS0 * wState.epsr[k]);
      wState.ca[k] = (1.0 - s) / (1.0 + s);
      wState.cb[k] = (dt / (EPS0 * wState.epsr[k] * wState.dz)) / (1.0 + s);
    }

    let gammaTh = (1.0 - Math.sqrt(p.eps2)) / (1.0 + Math.sqrt(p.eps2));
    if (p.bc === "pec" && p.eps2 === 1.0) gammaTh = -1.0;
    if (p.bc === "pmc" && p.eps2 === 1.0) gammaTh = +1.0;
    const vswrTh = Math.abs(gammaTh) >= 0.999 ? Infinity : (1 + Math.abs(gammaTh)) / (1 - Math.abs(gammaTh));
    const ppw = (C0 / Math.sqrt(p.eps2) / p.f0) / wState.dz;

    document.getElementById("w-gamma-th").textContent = gammaTh.toFixed(3);
    document.getElementById("w-vswr-th").textContent = isFinite(vswrTh) ? vswrTh.toFixed(3) : "inf";
    document.getElementById("w-vswr-sim").textContent = p.source === "sine" ? "settling..." : "sine only";
    document.getElementById("w-ppw").textContent = ppw.toFixed(1) + (ppw < 10 ? " (low!)" : "");
  }

  function stepWaveLab(steps) {
    const p = getWParams();
    const nz = wState.nz;
    const dt = p.courant * wState.dz / C0;
    const ch = dt / (MU0 * wState.dz);
    const srcPos = 55;
    const ifaceIdx = Math.round((p.ifacePct / 100) * nz);

    const sL = C0 * dt / wState.dz;
    const sR = (C0 / Math.sqrt(wState.epsr[nz - 1])) * dt / wState.dz;
    const murL = (sL - 1) / (sL + 1);
    const murR = (sR - 1) / (sR + 1);

    for (let s = 0; s < steps; s++) {
      const n = wState.n;
      for (let k = 0; k < nz - 1; k++) {
        wState.Hy[k] -= ch * (wState.Ex[k + 1] - wState.Ex[k]);
      }

      const eOld0 = wState.Ex[0];
      const eOld1 = wState.Ex[1];
      const eOldR1 = wState.Ex[nz - 1];
      const eOldR2 = wState.Ex[nz - 2];

      for (let k = 1; k < nz - 1; k++) {
        wState.Ex[k] = wState.ca[k] * wState.Ex[k] - wState.cb[k] * (wState.Hy[k] - wState.Hy[k - 1]);
      }

      let srcVal = 0;
      if (p.source === "gaussian") {
        srcVal = Math.exp(-0.5 * Math.pow((n - 55) / 14, 2));
      } else if (p.source === "modgauss") {
        srcVal = Math.exp(-0.5 * Math.pow((n - 70) / 22, 2)) * Math.sin(2 * Math.PI * p.f0 * (n - 70) * dt);
      } else {
        const ramp = 1 - Math.exp(-Math.pow(n / 30, 2));
        srcVal = ramp * Math.sin(2 * Math.PI * p.f0 * n * dt);
      }
      wState.Ex[srcPos] += srcVal;

      if (p.bc === "mur") {
        wState.Ex[0] = eOld1 + murL * (wState.Ex[1] - eOld0);
        wState.Ex[nz - 1] = eOldR2 + murR * (wState.Ex[nz - 2] - eOldR1);
      } else if (p.bc === "pec") {
        wState.Ex[0] = eOld1 + murL * (wState.Ex[1] - eOld0);
        wState.Ex[nz - 1] = 0;
      } else {
        wState.Ex[0] = eOld1 + murL * (wState.Ex[1] - eOld0);
        wState.Ex[nz - 1] = wState.ca[nz - 1] * wState.Ex[nz - 1] + 2 * wState.cb[nz - 1] * wState.Hy[nz - 2];
      }

      if (p.source === "sine" && n > Math.round(450 / p.courant)) {
        for (let k = 0; k < nz; k++) {
          const a = Math.abs(wState.Ex[k]);
          if (a > wState.envMax[k]) wState.envMax[k] = a;
        }
        if (n % 25 === 0 && ifaceIdx > srcPos + 45) {
          let vmax = 0, vmin = 1e9;
          for (let k = srcPos + 22; k < ifaceIdx - 12; k++) {
            if (wState.envMax[k] > vmax) vmax = wState.envMax[k];
            if (wState.envMax[k] < vmin) vmin = wState.envMax[k];
          }
          if (vmin > 1e-4) {
            document.getElementById("w-vswr-sim").textContent = (vmax / vmin).toFixed(3);
          }
        }
      }

      if (n % 4 === 0) {
        wState.xtRows.push(Float32Array.from(wState.Ex));
        if (p.source === "sine" && wState.xtRows.length > 200) {
          wState.xtRows.shift();
        }
      }
      wState.n++;

      if (p.source !== "sine" && wState.n >= wState.maxPulseSteps) {
        wState.n = 0;
        wState.Ex.fill(0);
        wState.Hy.fill(0);
        wState.xtRows = [];
      }
    }
  }

  function drawWaveLab() {
    const p = getWParams();
    const W = wFieldCanvas.width;
    const H = wFieldCanvas.height;
    const nz = wState.nz;
    const dt = p.courant * wState.dz / C0;

    const padL = 56, padR = 20, padT = 26, padB = 34;
    const pW = W - padL - padR, pH = H - padT - padB;
    const midY = padT + pH / 2;
    const ifaceX = padL + (p.ifacePct / 100) * pW;

    wFieldCtx.clearRect(0, 0, W, H);
    wFieldCtx.fillStyle = "rgba(56, 189, 248, 0.10)";
    wFieldCtx.fillRect(ifaceX, padT, padL + pW - ifaceX, pH);

    // Axes & grid
    wFieldCtx.strokeStyle = "#1e293b";
    wFieldCtx.lineWidth = 1;
    wFieldCtx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (i / 4) * pW;
      wFieldCtx.moveTo(gx, padT); wFieldCtx.lineTo(gx, padT + pH);
    }
    wFieldCtx.stroke();

    wFieldCtx.strokeStyle = "#475569";
    wFieldCtx.beginPath();
    wFieldCtx.rect(padL, padT, pW, pH);
    wFieldCtx.moveTo(padL, midY); wFieldCtx.lineTo(padL + pW, midY);
    wFieldCtx.stroke();

    wFieldCtx.strokeStyle = "#94a3b8";
    wFieldCtx.setLineDash([4, 4]);
    wFieldCtx.beginPath();
    wFieldCtx.moveTo(ifaceX, padT); wFieldCtx.lineTo(ifaceX, padT + pH);
    wFieldCtx.stroke();
    wFieldCtx.setLineDash([]);

    const yScale = pH * 0.40;
    // Ex
    wFieldCtx.strokeStyle = "#38bdf8";
    wFieldCtx.lineWidth = 2.2;
    wFieldCtx.beginPath();
    for (let k = 0; k < nz; k++) {
      const x = padL + (k / (nz - 1)) * pW;
      const y = midY - wState.Ex[k] * yScale;
      if (k === 0) wFieldCtx.moveTo(x, y); else wFieldCtx.lineTo(x, y);
    }
    wFieldCtx.stroke();

    // Hy * eta0
    wFieldCtx.strokeStyle = "#f97316";
    wFieldCtx.lineWidth = 1.5;
    wFieldCtx.setLineDash([5, 4]);
    wFieldCtx.beginPath();
    for (let k = 0; k < nz - 1; k++) {
      const x = padL + ((k + 0.5) / (nz - 1)) * pW;
      const y = midY - (wState.Hy[k] * ETA0) * yScale;
      if (k === 0) wFieldCtx.moveTo(x, y); else wFieldCtx.lineTo(x, y);
    }
    wFieldCtx.stroke();
    wFieldCtx.setLineDash([]);

    // Labels & ticks
    wFieldCtx.fillStyle = "#cbd5e1";
    wFieldCtx.font = "11px Inter, sans-serif";
    wFieldCtx.fillText("+1.0", 12, midY - yScale + 4);
    wFieldCtx.fillText(" 0.0", 12, midY + 4);
    wFieldCtx.fillText("-1.0", 12, midY + yScale + 4);
    wFieldCtx.fillText("V/m", 14, padT + 10);
    for (let i = 0; i <= 4; i++) {
      const zM = (i / 4) * (nz - 1) * wState.dz;
      wFieldCtx.fillText(zM.toFixed(2) + " m", padL + (i / 4) * pW - 14, padT + pH + 16);
    }
    wFieldCtx.fillText("Position z (m)", padL + pW / 2 - 36, H - 4);
    wFieldCtx.fillStyle = "#94a3b8";
    wFieldCtx.fillText("Air (eps_r = 1.0)", padL + 10, padT + 16);
    wFieldCtx.fillStyle = "#38bdf8";
    wFieldCtx.fillText(`Medium 2 (eps_r = ${p.eps2.toFixed(1)})`, ifaceX + 10, padT + 16);
    wFieldCtx.fillStyle = "#e2e8f0";
    wFieldCtx.fillText(`t = ${(wState.n * dt * 1e9).toFixed(2)} ns  |  Blue: Ex  |  Orange dashed: Hy*eta0`, padL, 16);

    // Space-time diagram
    const xW = wXtCanvas.width, xH = wXtCanvas.height;
    const xpL = 56, xpR = 82, xpT = 22, xpB = 34;
    const xpW = xW - xpL - xpR, xpH = xH - xpT - xpB;
    const xIface = xpL + (p.ifacePct / 100) * xpW;

    wXtCtx.clearRect(0, 0, xW, xH);
    wXtCtx.fillStyle = "#080f1d";
    wXtCtx.fillRect(xpL, xpT, xpW, xpH);

    const rows = wState.xtRows;
    const totalRows = p.source === "sine" ? Math.max(rows.length, 200) : Math.max(Math.ceil(wState.maxPulseSteps / 4), 1);
    const rowH = xpH / totalRows;
    const colW = xpW / nz;

    for (let r = 0; r < rows.length; r++) {
      const y = xpT + xpH - (r + 1) * rowH;
      const arr = rows[r];
      for (let k = 0; k < nz; k += 2) {
        const col = colorDiverging(arr[k], 0.85);
        if (col !== "#080f1d") {
          wXtCtx.fillStyle = col;
          wXtCtx.fillRect(xpL + k * colW, y, colW * 2.2, rowH + 0.8);
        }
      }
    }

    wXtCtx.strokeStyle = "#475569";
    wXtCtx.strokeRect(xpL, xpT, xpW, xpH);
    wXtCtx.strokeStyle = "rgba(255,255,255,0.65)";
    wXtCtx.setLineDash([4, 4]);
    wXtCtx.beginPath();
    wXtCtx.moveTo(xIface, xpT); wXtCtx.lineTo(xIface, xpT + xpH);
    wXtCtx.stroke();
    wXtCtx.setLineDash([]);

    wXtCtx.fillStyle = "#cbd5e1";
    wXtCtx.font = "11px Inter, sans-serif";
    const tMaxNs = totalRows * 4 * dt * 1e9;
    wXtCtx.fillText(`${tMaxNs.toFixed(1)} ns`, 8, xpT + 10);
    wXtCtx.fillText("Time", 14, xpT + xpH / 2);
    wXtCtx.fillText("0.0 ns", 12, xpT + xpH);
    for (let i = 0; i <= 4; i++) {
      const zM = (i / 4) * (nz - 1) * wState.dz;
      wXtCtx.fillText(zM.toFixed(2) + " m", xpL + (i / 4) * xpW - 14, xpT + xpH + 16);
    }
    wXtCtx.fillText("Position z (m)", xpL + xpW / 2 - 36, xH - 4);
    wXtCtx.fillText("Time advances upward (bottom -> top)", xpL + 8, 15);
    drawColorBar(wXtCtx, xpL + xpW + 12, xpT, 14, xpH, "-0.85 V/m", "+0.85 V/m");
  }

  ["w-source", "w-eps2", "w-sigma", "w-iface", "w-bc", "w-freq", "w-courant"].forEach((id) => {
    document.getElementById(id).addEventListener("input", resetWaveLab);
  });
  document.getElementById("w-play").addEventListener("click", (e) => {
    wState.running = !wState.running;
    e.target.textContent = wState.running ? "Pause" : "Play";
  });
  document.getElementById("w-reset").addEventListener("click", resetWaveLab);

  // =====================================================================
  // TAB 2: TRANSMISSION LINE TDR + LIVE EXPORTED RANDOM FOREST
  // =====================================================================
  let browserRF = null;
  fetch("data/rf_browser_model.json")
    .then((r) => r.json())
    .then((model) => {
      browserRF = model;
      document.getElementById("t-model-status").textContent =
        `Live ML Ready: ${model.clf_trees.length}-tree Random Forest loaded (${model.classes.join(", ")}).`;
      runTDRAndDiagnose();
    })
    .catch(() => {
      document.getElementById("t-model-status").textContent =
        "Matched-Filter Baseline active (rf_browser_model.json unavailable).";
    });

  function evalTree(tree, x, isClf) {
    let node = 0;
    while (tree.l[node] !== -1 && tree.r[node] !== -1) {
      const f = tree.f[node];
      node = x[f] <= tree.t[node] ? tree.l[node] : tree.r[node];
    }
    return tree.v[node];
  }

  function predictBrowserRF(featVec, z0) {
    if (!browserRF) return null;
    const nCls = browserRF.classes.length;
    const probs = new Array(nCls).fill(0);
    for (const tr of browserRF.clf_trees) {
      const p = evalTree(tr, featVec, true);
      for (let c = 0; c < nCls; c++) probs[c] += p[c];
    }
    for (let c = 0; c < nCls; c++) probs[c] /= browserRF.clf_trees.length;

    let bestC = 0, bestP = probs[0];
    for (let c = 1; c < nCls; c++) {
      if (probs[c] > bestP) { bestP = probs[c]; bestC = c; }
    }
    const isUncertain = bestP < browserRF.uncertain_threshold;

    let posMean = 0;
    for (const tr of browserRF.pos_trees) posMean += evalTree(tr, featVec, false);
    posMean /= browserRF.pos_trees.length;

    let gamMean = 0;
    for (const tr of browserRF.gam_trees) gamMean += evalTree(tr, featVec, false);
    gamMean = Math.max(-0.999, Math.min(0.999, gamMean / browserRF.gam_trees.length));

    const rEst = z0 * (1 + gamMean) / (1 - gamMean);
    return {
      faultClass: browserRF.classes[bestC],
      confidence: bestP,
      isUncertain,
      posFrac: bestC === 0 ? 1.0 : Math.max(0.05, Math.min(0.95, posMean)),
      gammaLoad: gamMean,
      loadR: rEst,
    };
  }

  function median(arr) {
    const s = Float64Array.from(arr).sort();
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
  }

  function extractJSFeatures24(sensorSub, incSub, dtSub, lengthM, vp) {
    const N = sensorSub.length;
    const refl = new Float64Array(N);
    let incIdx = 0, incPeak = 1e-9, incEnergy = 1e-12, incArea = 1e-9;
    for (let i = 0; i < N; i++) {
      refl[i] = sensorSub[i] - incSub[i];
      if (incSub[i] > incPeak) { incPeak = incSub[i]; incIdx = i; }
      incEnergy += incSub[i] * incSub[i];
      if (incSub[i] > 0) incArea += incSub[i];
    }

    const tRt = 2.0 * lengthM / vp;
    const tau = new Float64Array(N);
    let fwhmCount = 0;
    for (let i = 0; i < N; i++) {
      tau[i] = ((i - incIdx) * dtSub) / tRt;
      if (incSub[i] >= 0.5 * incPeak) fwhmCount++;
    }
    const incFwhmNorm = (fwhmCount * dtSub) / tRt;

    // Template for Matched Filter
    let loT = 0, hiT = N - 1;
    for (let i = 0; i < N; i++) { if (incSub[i] >= 0.05 * incPeak) { loT = Math.max(0, i - 2); break; } }
    for (let i = N - 1; i >= 0; i--) { if (incSub[i] >= 0.05 * incPeak) { hiT = Math.min(N - 1, i + 2); break; } }
    const tLen = hiT - loT + 1;
    let tNorm = 0;
    for (let j = 0; j < tLen; j++) tNorm += incSub[loT + j] * incSub[loT + j];
    tNorm = Math.max(Math.sqrt(tNorm), 1e-9);
    const tpl = new Float64Array(tLen);
    for (let j = 0; j < tLen; j++) tpl[j] = incSub[loT + j] / tNorm;

    const halfT = Math.floor(tLen / 2);
    const mf = new Float64Array(N);
    let mfIncPeak = 1e-9;
    for (let i = 0; i < N; i++) {
      let sR = 0, sI = 0;
      for (let j = 0; j < tLen; j++) {
        const idx = i - halfT + j;
        if (idx >= 0 && idx < N) {
          sR += refl[idx] * tpl[j];
          sI += incSub[idx] * tpl[j];
        }
      }
      mf[i] = sR;
      if (sI > mfIncPeak) mfIncPeak = sI;
    }

    const qRaw = [], qMf = [];
    for (let i = 0; i < N; i++) {
      if (tau[i] < -0.04 || tau[i] > 1.14) { qRaw.push(refl[i]); qMf.push(mf[i]); }
    }
    let noiseStd = 1e-6, sigmaMf = 1e-6;
    if (qRaw.length >= 6) {
      const mR = median(qRaw), mM = median(qMf);
      noiseStd = Math.max(1.4826 * median(qRaw.map((v) => Math.abs(v - mR))), 1e-6);
      sigmaMf = Math.max(1.4826 * median(qMf.map((v) => Math.abs(v - mM))), 1e-6);
    }
    const snrEstDb = Math.max(-10, Math.min(60, 10 * Math.log10((incEnergy / N) / (noiseStd * noiseStd))));

    const minDist = Math.max(4, Math.round((0.08 * tRt) / dtSub));
    const minH = Math.max(3.4, 0.022 * (mfIncPeak / sigmaMf));
    const peaks = [];
    for (let i = 1; i < N - 1; i++) {
      if (tau[i] < 0.08 || tau[i] > 0.91) continue;
      const zi = Math.abs(mf[i]) / sigmaMf;
      if (zi >= minH && zi >= Math.abs(mf[i - 1]) / sigmaMf && zi >= Math.abs(mf[i + 1]) / sigmaMf) {
        if (peaks.length === 0 || i - peaks[peaks.length - 1] >= minDist) {
          peaks.push(i);
        } else if (zi > Math.abs(mf[peaks[peaks.length - 1]]) / sigmaMf) {
          peaks[peaks.length - 1] = i;
        }
      }
    }

    let mfMaxZ = 0, mfFirstTau = 1.0, mfSecZ = 0, mfSecTau = 1.0, nPeaks = peaks.length;
    if (peaks.length === 0) {
      let bestI = 0;
      for (let i = 0; i < N; i++) {
        if (tau[i] >= 0.08 && tau[i] <= 0.91 && Math.abs(mf[i]) / sigmaMf > mfMaxZ) {
          mfMaxZ = Math.abs(mf[i]) / sigmaMf; bestI = i;
        }
      }
      if (mfMaxZ > 0) mfFirstTau = tau[bestI];
    } else {
      mfFirstTau = tau[peaks[0]];
      const pSorted = [...peaks].sort((a, b) => Math.abs(mf[b]) - Math.abs(mf[a]));
      mfMaxZ = Math.abs(mf[pSorted[0]]) / sigmaMf;
      if (pSorted.length >= 2) {
        mfSecZ = Math.abs(mf[pSorted[1]]) / sigmaMf;
        mfSecTau = tau[pSorted[1]];
      }
    }

    const winHalf = Math.max(4, Math.round((1.6 * incFwhmNorm * tRt) / dtSub));
    let firstAbove = -1;
    for (let i = 0; i < N; i++) {
      if (tau[i] >= 0.08 && tau[i] <= 1.13 && Math.abs(mf[i]) / sigmaMf > minH) { firstAbove = i; break; }
    }
    let tauFirst = 1.0, echo1Signed = 0, echo1Abs = 0, echo1Area = 0, bipolarRatio = 0;
    if (firstAbove >= 0) {
      let idx1 = firstAbove;
      for (let i = firstAbove; i < Math.min(N, firstAbove + 2 * winHalf); i++) {
        if (Math.abs(mf[i]) > Math.abs(mf[idx1])) idx1 = i;
      }
      tauFirst = tau[idx1];
      echo1Signed = mf[idx1] / mfIncPeak;
      echo1Abs = Math.abs(echo1Signed);
      let posP = 0, negP = 0, sumW = 0;
      for (let i = Math.max(0, idx1 - winHalf); i <= Math.min(N - 1, idx1 + winHalf); i++) {
        sumW += refl[i];
        if (refl[i] > posP) posP = refl[i];
        if (-refl[i] > negP) negP = -refl[i];
      }
      echo1Area = sumW / incArea;
      bipolarRatio = Math.min(posP, negP) / Math.max(posP, negP, 1e-9);
    }

    let fzPos = 0, fzNeg = 0, fzEnergy = 0, fzArea = 0, fzZc = 0, prevSign = 0;
    let lzSigned = 0, lzAbs = 0, lzArea = 0, lzEnergy = 0, lzBestMf = 0, totEnergy = 0;
    for (let i = 0; i < N; i++) {
      if (tau[i] >= 0.08 && tau[i] <= 1.13) totEnergy += refl[i] * refl[i];
      if (tau[i] >= 0.08 && tau[i] <= 0.91) {
        if (refl[i] / incPeak > fzPos) fzPos = refl[i] / incPeak;
        if (refl[i] / incPeak < fzNeg) fzNeg = refl[i] / incPeak;
        fzEnergy += refl[i] * refl[i];
        fzArea += refl[i];
        if (Math.abs(refl[i]) > 2.5 * noiseStd) {
          const sg = refl[i] > 0 ? 1 : -1;
          if (prevSign !== 0 && sg !== prevSign) fzZc++;
          prevSign = sg;
        }
      } else if (tau[i] > 0.91 && tau[i] <= 1.13) {
        if (Math.abs(mf[i]) > lzBestMf) { lzBestMf = Math.abs(mf[i]); lzSigned = mf[i] / mfIncPeak; }
        lzArea += refl[i];
        lzEnergy += refl[i] * refl[i];
      }
    }
    const fzMaxAbs = Math.max(Math.abs(fzPos), Math.abs(fzNeg));
    fzEnergy /= incEnergy; fzArea /= incArea;
    lzAbs = Math.abs(lzSigned); lzArea /= incArea; lzEnergy /= incEnergy;
    totEnergy /= incEnergy;

    let gammaLoadPhys = lzArea;
    if (echo1Abs > 0.03 && echo1Abs < 0.72) {
      const transSq = Math.max(1.0 - Math.pow(Math.min(echo1Abs, 0.75), 2), 0.25);
      gammaLoadPhys = lzArea / transSq;
    }
    gammaLoadPhys = Math.max(-1, Math.min(1, gammaLoadPhys));

    return [
      tauFirst, echo1Signed, echo1Abs, echo1Area, bipolarRatio,
      mfMaxZ, mfFirstTau, mfSecZ, mfSecTau, nPeaks,
      fzPos, fzNeg, fzMaxAbs, fzEnergy, fzArea, fzZc,
      lzSigned, lzAbs, lzArea, lzEnergy, totEnergy,
      snrEstDb, incFwhmNorm, gammaLoadPhys,
    ];
  }

  function runTLineCore(cfg, withRef) {
    const nz = 250, nt = 1350;
    const dz = cfg.lengthM / (nz - 1);
    const vp = C0 / Math.sqrt(2.25);
    const cLine = 1.0 / (vp * cfg.z0), lLine = cfg.z0 / vp;
    const C = new Float64Array(nz).fill(cLine);
    const L = new Float64Array(nz - 1).fill(lLine);

    const faultIdx = Math.max(5, Math.min(nz - 6, Math.round((cfg.fposPct / 100) * (nz - 1))));
    let openLink = -1, shortNode = -1;
    if (cfg.fault === "open") openLink = faultIdx;
    else if (cfg.fault === "short") shortNode = faultIdx;
    else if (cfg.fault === "bump" || cfg.fault === "two_faults") {
      const lo = Math.max(3, faultIdx - 5), hi = Math.min(nz - 3, faultIdx + 5);
      for (let k = lo; k < hi; k++) C[k] = 1.0 / (vp * cfg.bumpZ);
      for (let k = lo; k < Math.min(hi, nz - 1); k++) L[k] = cfg.bumpZ / vp;
      if (cfg.fault === "two_faults") {
        const f2Idx = Math.max(5, Math.min(nz - 6, Math.round((cfg.fpos2Pct / 100) * (nz - 1))));
        const lo2 = Math.max(3, f2Idx - 5), hi2 = Math.min(nz - 3, f2Idx + 5);
        for (let k = lo2; k < hi2; k++) C[k] = 1.0 / (vp * 80.0);
        for (let k = lo2; k < Math.min(hi2, nz - 1); k++) L[k] = 80.0 / vp;
      }
    }

    let vpMax = vp;
    for (let k = 0; k < nz - 1; k++) {
      const vloc = 1.0 / Math.sqrt(L[k] * C[k]);
      if (vloc > vpMax) vpMax = vloc;
    }
    const dt = 0.5 * dz / vpMax;
    const V = new Float64Array(nz), I = new Float64Array(nz - 1);
    const sensor = new Float64Array(nt), frames = [];

    const alpha0 = C[0] * dz / (2 * dt), beta0 = 1 / (2 * cfg.z0);
    const alphaL = C[nz - 1] * dz / (2 * dt);
    const betaL = !isFinite(cfg.loadR) || cfg.loadR > 1e8 ? 0 : cfg.loadR <= 1e-6 ? 0 : 1 / (2 * cfg.loadR);
    const isShortLoad = cfg.loadR <= 1e-6;

    for (let n = 0; n < nt; n++) {
      for (let k = 0; k < nz - 1; k++) I[k] -= (dt / (L[k] * dz)) * (V[k + 1] - V[k]);
      if (openLink >= 0) I[openLink] = 0;
      for (let k = 1; k < nz - 1; k++) V[k] -= (dt / (C[k] * dz)) * (I[k] - I[k - 1]);
      if (shortNode >= 0) V[shortNode] = 0;
      const vs = 2.0 * Math.exp(-0.5 * Math.pow((n - 32) / 8, 2));
      V[0] = ((alpha0 - beta0) * V[0] + vs / cfg.z0 - I[0]) / (alpha0 + beta0);
      if (isShortLoad) V[nz - 1] = 0;
      else V[nz - 1] = ((alphaL - betaL) * V[nz - 1] + I[nz - 2]) / (alphaL + betaL);
      sensor[n] = V[2];
      if (n % 7 === 0) frames.push(Float32Array.from(V));
    }

    let incident = null;
    if (withRef) incident = runTLineCore({ ...cfg, fault: "none", loadR: cfg.z0 }, false).sensor;
    return { sensor, incident, frames, dt, vp, nz };
  }

  function runTDRAndDiagnose() {
    const lengthM = parseFloat(document.getElementById("t-len").value);
    const z0 = parseFloat(document.getElementById("t-z0").value);
    const loadType = document.getElementById("t-load-type").value;
    const rlVal = parseFloat(document.getElementById("t-rl").value);
    const loadR = loadType === "short" ? 0 : loadType === "open" ? Infinity : rlVal;
    const fault = document.getElementById("t-fault").value;
    const fposPct = parseInt(document.getElementById("t-fpos").value, 10);
    const fpos2Pct = parseInt(document.getElementById("t-fpos2").value, 10);
    const bumpZ = parseFloat(document.getElementById("t-bz").value);
    const snrDb = parseFloat(document.getElementById("t-snr").value);

    document.getElementById("t-len-val").textContent = lengthM;
    document.getElementById("t-z0-val").textContent = z0;
    document.getElementById("t-rl-val").textContent = rlVal;
    document.getElementById("t-fpos-val").textContent = fposPct;
    document.getElementById("t-fpos2-val").textContent = fpos2Pct;
    document.getElementById("t-bz-val").textContent = bumpZ;
    document.getElementById("t-snr-val").textContent = snrDb;
    document.getElementById("t-rl-group").style.display = loadType === "res" ? "block" : "none";
    document.getElementById("t-bz-group").style.display = (fault === "bump" || fault === "two_faults") ? "block" : "none";
    document.getElementById("t-fpos2-group").style.display = fault === "two_faults" ? "block" : "none";

    const res = runTLineCore({ lengthM, z0, loadR, fault, fposPct, fpos2Pct, bumpZ }, true);
    const nt = res.sensor.length;
    const noisy = new Float64Array(nt), refl = new Float64Array(nt);
    let sigPow = 0;
    for (let n = 0; n < nt; n++) sigPow += res.sensor[n] * res.sensor[n];
    sigPow /= nt;
    const noiseStd = Math.sqrt(sigPow / Math.pow(10, snrDb / 10));
    let seed = 1337;
    const randn = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u1 = Math.max(1e-7, seed / 4294967296);
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u2 = seed / 4294967296;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    for (let n = 0; n < nt; n++) {
      noisy[n] = res.sensor[n] + noiseStd * randn();
      refl[n] = noisy[n] - res.incident[n];
    }

    // Subsample 5:1 -> 270 points to match trained RF feature scale
    const sSub = new Float64Array(270), iSub = new Float64Array(270);
    for (let i = 0; i < 270; i++) { sSub[i] = noisy[i * 5]; iSub[i] = res.incident[i * 5]; }
    const feats = extractJSFeatures24(sSub, iSub, res.dt * 5, lengthM, res.vp);

    // Matched-Filter Baseline prediction
    const [tauFirst, echo1S, echo1A, , bip, mfMaxZ, mfFirstTau, mfSecZ, , nPeaks, , , , , fzArea, , , , , , , , , gammaLoadPhys] = feats;
    let mfFault = "none", mfPos = 1.0;
    if (mfMaxZ >= 3.6 && nPeaks >= 1 && mfFirstTau <= 0.91) {
      if (nPeaks >= 2 && mfSecZ >= 3.8 && Math.abs(fzArea) < 0.72) {
        mfFault = "two_faults"; mfPos = Math.max(0.05, Math.min(0.92, mfFirstTau));
      } else {
        mfPos = Math.max(0.05, Math.min(0.92, tauFirst));
        mfFault = (Math.abs(fzArea) > 0.72 && bip < 0.35 && echo1A > 0.65) ? (echo1S >= 0 ? "open" : "short") : "bump";
      }
    }
    const mfRl = (mfFault === "open" || mfFault === "short") ? "Shadowed"
      : (gammaLoadPhys > 0.94 ? "Open" : gammaLoadPhys < -0.94 ? "Short" : `${(z0 * (1 + gammaLoadPhys) / (1 - gammaLoadPhys)).toFixed(0)} Ω`);
    document.getElementById("t-mf-fault").textContent =
      mfFault === "none" ? `NONE | ${mfRl}` : `${mfFault.toUpperCase()} @ ${(mfPos * lengthM).toFixed(1)}m`;

    // Live Random Forest prediction (with Tree-Spread Uncertainty)
    const rfPred = predictBrowserRF(feats, z0);
    const rfFaultEl = document.getElementById("t-rf-fault");
    if (rfPred) {
      rfFaultEl.classList.toggle("uncertain-text", rfPred.isUncertain);
      rfFaultEl.textContent = rfPred.isUncertain
        ? `UNCERTAIN (${rfPred.faultClass}, ${(rfPred.confidence * 100).toFixed(0)}%)`
        : `${rfPred.faultClass.toUpperCase()} (${(rfPred.confidence * 100).toFixed(0)}% conf)`;
      const rfRlStr = (rfPred.faultClass === "open" || rfPred.faultClass === "short")
        ? "Shadowed"
        : (rfPred.gammaLoad > 0.93 ? "Open" : rfPred.gammaLoad < -0.93 ? "Short" : `${rfPred.loadR.toFixed(0)} Ω`);
      document.getElementById("t-rf-loc").textContent =
        rfPred.faultClass === "none" ? `No fault | Load ${rfRlStr}` : `${(rfPred.posFrac * lengthM).toFixed(2)} m | ${rfRlStr}`;
    } else {
      rfFaultEl.textContent = "Loading RF...";
      document.getElementById("t-rf-loc").textContent = "--";
    }

    let stubStr = "Matched / N/A";
    if (isFinite(loadR) && loadR > 1 && Math.abs(loadR - z0) > 1) {
      const lam = res.vp / 60e6, gL = z0 / loadR, tPos = Math.sqrt(loadR / z0);
      const dM = (Math.atan(tPos) / (2 * Math.PI)) * lam;
      const bNorm = (tPos - gL * gL * tPos) / (1 + gL * gL * tPos * tPos);
      const lM = (((Math.PI / 2 + Math.atan(-bNorm)) % Math.PI) / (2 * Math.PI)) * lam;
      stubStr = `d=${dM.toFixed(2)}m, l=${lM.toFixed(2)}m`;
    }
    document.getElementById("t-stub").textContent = stubStr;

    // Draw TDR waveform with axes & detected marker
    const c = document.getElementById("t-tdr-canvas"), ctx = c.getContext("2d");
    const W = c.width, H = c.height;
    const pL = 56, pR = 20, pT = 26, pB = 34;
    const pW = W - pL - pR, pH = H - pT - pB, midY = pT + pH / 2;
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "#475569";
    ctx.strokeRect(pL, pT, pW, pH);
    ctx.beginPath(); ctx.moveTo(pL, midY); ctx.lineTo(pL + pW, midY); ctx.stroke();

    const yScale = pH * 0.40;
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let n = 0; n < nt; n++) {
      const x = pL + (n / (nt - 1)) * pW, y = midY - noisy[n] * yScale;
      if (n === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let n = 0; n < nt; n++) {
      const x = pL + (n / (nt - 1)) * pW, y = midY - refl[n] * yScale;
      if (n === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = "#cbd5e1"; ctx.font = "11px Inter, sans-serif";
    ctx.fillText("+1.0 V", 10, midY - yScale + 4);
    ctx.fillText(" 0.0 V", 10, midY + 4);
    ctx.fillText("-1.0 V", 10, midY + yScale + 4);
    const tEndNs = nt * res.dt * 1e9;
    for (let i = 0; i <= 4; i++) {
      ctx.fillText(`${((i / 4) * tEndNs).toFixed(0)} ns`, pL + (i / 4) * pW - 14, pT + pH + 16);
    }
    ctx.fillText("Time (ns)", pL + pW / 2 - 24, H - 4);
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText("Blue: Total Sensor V(t)  |  Red: Isolated Reflected Echo V_refl(t)", pL, 16);

    // Space-time V(z, t)
    const xc = document.getElementById("t-xt-canvas"), xctx = xc.getContext("2d");
    const xW = xc.width, xH = xc.height;
    const xpL = 56, xpR = 82, xpT = 22, xpB = 34;
    const xpW = xW - xpL - xpR, xpH = xH - xpT - xpB;
    xctx.clearRect(0, 0, xW, xH);
    xctx.fillStyle = "#080f1d";
    xctx.fillRect(xpL, xpT, xpW, xpH);
    const rows = res.frames, rowH = xpH / rows.length, colW = xpW / res.nz;
    for (let r = 0; r < rows.length; r++) {
      const y = xpT + xpH - (r + 1) * rowH, arr = rows[r];
      for (let k = 0; k < res.nz; k += 2) {
        const col = colorDiverging(arr[k], 1.0);
        if (col !== "#080f1d") {
          xctx.fillStyle = col;
          xctx.fillRect(xpL + k * colW, y, colW * 2.2, rowH + 0.8);
        }
      }
    }
    xctx.strokeStyle = "#475569"; xctx.strokeRect(xpL, xpT, xpW, xpH);
    xctx.fillStyle = "#cbd5e1"; xctx.font = "11px Inter, sans-serif";
    xctx.fillText(`${tEndNs.toFixed(0)} ns`, 8, xpT + 10);
    xctx.fillText("0 ns", 16, xpT + xpH);
    for (let i = 0; i <= 4; i++) {
      xctx.fillText(`${((i / 4) * lengthM).toFixed(1)} m`, xpL + (i / 4) * xpW - 14, xpT + xpH + 16);
    }
    xctx.fillText("Position z (m)", xpL + xpW / 2 - 34, xH - 4);
    xctx.fillText("Time advances upward (bottom -> top)", xpL + 8, 15);
    drawColorBar(xctx, xpL + xpW + 12, xpT, 14, xpH, "-1.0 V", "+1.0 V");
  }

  ["t-len", "t-z0", "t-load-type", "t-rl", "t-fault", "t-fpos", "t-fpos2", "t-bz", "t-snr"].forEach((id) => {
    document.getElementById(id).addEventListener("input", runTDRAndDiagnose);
  });
  document.getElementById("t-run").addEventListener("click", runTDRAndDiagnose);

  // =====================================================================
  // TAB 3: STAGE 6 NEGATIVE-INDEX DRUDE METAMATERIAL
  // =====================================================================
  const dFieldCanvas = document.getElementById("d-field-canvas");
  const dFieldCtx = dFieldCanvas.getContext("2d");
  const dDispCanvas = document.getElementById("d-disp-canvas");
  const dDispCtx = dDispCanvas.getContext("2d");

  const dState = {
    nz: 420, dz: 0.5e-3, n: 0, running: true,
    Ex: new Float64Array(420), Hy: new Float64Array(420),
    J: new Float64Array(420), K: new Float64Array(420),
  };

  function getDParams() {
    return {
      fp: parseFloat(document.getElementById("d-fp").value) * 1e9,
      f0: parseFloat(document.getElementById("d-f0").value) * 1e9,
      gam: parseFloat(document.getElementById("d-gam").value) * 1e9,
    };
  }

  function resetDrude() {
    const p = getDParams();
    document.getElementById("d-fp-val").textContent = (p.fp / 1e9).toFixed(1);
    document.getElementById("d-f0-val").textContent = (p.f0 / 1e9).toFixed(2);
    document.getElementById("d-gam-val").textContent = (p.gam / 1e9).toFixed(2);

    dState.n = 0; dState.Ex.fill(0); dState.Hy.fill(0); dState.J.fill(0); dState.K.fill(0);

    const w = 2 * Math.PI * p.f0, wp = 2 * Math.PI * p.fp, g = 2 * Math.PI * p.gam;
    const epsRe = 1 - (wp * wp) / (w * w + g * g);
    const nRe = epsRe < 0 ? -Math.abs(epsRe) : Math.abs(epsRe);
    document.getElementById("d-eps").textContent = epsRe.toFixed(3);
    document.getElementById("d-mu").textContent = epsRe.toFixed(3);
    document.getElementById("d-n").textContent = nRe.toFixed(3);
    document.getElementById("d-n1").textContent = (p.fp / Math.SQRT2 / 1e9).toFixed(2) + " GHz";
    drawDrudeDispersion();
  }

  function stepDrude(steps) {
    const p = getDParams();
    const nz = dState.nz, dz = dState.dz, dt = 0.5 * dz / C0;
    const wp = 2 * Math.PI * p.fp, g = 2 * Math.PI * p.gam;
    const k1 = (1 - 0.5 * g * dt) / (1 + 0.5 * g * dt);
    const ae = 0.5 * EPS0 * wp * wp * dt / (1 + 0.5 * g * dt);
    const ah = 0.5 * MU0 * wp * wp * dt / (1 + 0.5 * g * dt);

    const slabA = 165, slabB = 275;
    const ce1 = (1 - 0.5 * ae * dt / EPS0) / (1 + 0.5 * ae * dt / EPS0);
    const ce2 = (dt / (EPS0 * dz)) / (1 + 0.5 * ae * dt / EPS0);
    const cej = (0.5 * dt * (1 + k1) / EPS0) / (1 + 0.5 * ae * dt / EPS0);
    const ch1 = (1 - 0.5 * ah * dt / MU0) / (1 + 0.5 * ah * dt / MU0);
    const ch2 = (dt / (MU0 * dz)) / (1 + 0.5 * ah * dt / MU0);
    const chk = (0.5 * dt * (1 + k1) / MU0) / (1 + 0.5 * ah * dt / MU0);
    const mur = (0.5 - 1) / (0.5 + 1), ceFree = dt / (EPS0 * dz), chFree = dt / (MU0 * dz);

    for (let s = 0; s < steps; s++) {
      const n = dState.n;
      for (let k = 0; k < nz - 1; k++) {
        const hOld = dState.Hy[k];
        if (k >= slabA && k < slabB - 1) {
          dState.Hy[k] = ch1 * hOld - ch2 * (dState.Ex[k + 1] - dState.Ex[k]) - chk * dState.K[k];
          dState.K[k] = k1 * dState.K[k] + ah * (dState.Hy[k] + hOld);
        } else {
          dState.Hy[k] = hOld - chFree * (dState.Ex[k + 1] - dState.Ex[k]);
        }
      }
      const eOld0 = dState.Ex[0], eOld1 = dState.Ex[1], eOldR1 = dState.Ex[nz - 1], eOldR2 = dState.Ex[nz - 2];
      for (let k = 1; k < nz - 1; k++) {
        const eOld = dState.Ex[k];
        if (k >= slabA && k < slabB) {
          dState.Ex[k] = ce1 * eOld - ce2 * (dState.Hy[k] - dState.Hy[k - 1]) - cej * dState.J[k];
          dState.J[k] = k1 * dState.J[k] + ae * (dState.Ex[k] + eOld);
        } else {
          dState.Ex[k] = eOld - ceFree * (dState.Hy[k] - dState.Hy[k - 1]);
        }
      }
      const src = Math.exp(-Math.pow((n - 150) / 48, 2)) * Math.sin(2 * Math.PI * p.f0 * (n - 150) * dt);
      dState.Ex[50] += src;
      dState.Ex[0] = eOld1 + mur * (dState.Ex[1] - eOld0);
      dState.Ex[nz - 1] = eOldR2 + mur * (dState.Ex[nz - 2] - eOldR1);

      dState.n++;
      if (dState.n > 1550) {
        dState.n = 0; dState.Ex.fill(0); dState.Hy.fill(0); dState.J.fill(0); dState.K.fill(0);
      }
    }
  }

  function drawDrudeField() {
    const W = dFieldCanvas.width, H = dFieldCanvas.height, nz = dState.nz;
    const pL = 56, pR = 20, pT = 26, pB = 34;
    const pW = W - pL - pR, pH = H - pT - pB, midY = pT + pH / 2;
    const xA = pL + (165 / (nz - 1)) * pW, xB = pL + (275 / (nz - 1)) * pW;

    dFieldCtx.clearRect(0, 0, W, H);
    dFieldCtx.fillStyle = "rgba(34, 197, 94, 0.12)";
    dFieldCtx.fillRect(xA, pT, xB - xA, pH);
    dFieldCtx.strokeStyle = "#475569"; dFieldCtx.strokeRect(pL, pT, pW, pH);
    dFieldCtx.beginPath(); dFieldCtx.moveTo(pL, midY); dFieldCtx.lineTo(pL + pW, midY); dFieldCtx.stroke();

    const yScale = pH * 0.40;
    // Instantaneous carrier Ex
    dFieldCtx.strokeStyle = "#38bdf8"; dFieldCtx.lineWidth = 2.0;
    dFieldCtx.beginPath();
    for (let k = 0; k < nz; k++) {
      const x = pL + (k / (nz - 1)) * pW, y = midY - dState.Ex[k] * yScale;
      if (k === 0) dFieldCtx.moveTo(x, y); else dFieldCtx.lineTo(x, y);
    }
    dFieldCtx.stroke();

    // Local pulse envelope (helps visualize forward group motion vs backward phase inside slab)
    dFieldCtx.strokeStyle = "#f97316"; dFieldCtx.lineWidth = 1.6;
    dFieldCtx.setLineDash([5, 4]);
    dFieldCtx.beginPath();
    for (let k = 0; k < nz; k++) {
      let env = 0;
      for (let j = Math.max(0, k - 8); j <= Math.min(nz - 1, k + 8); j++) {
        if (Math.abs(dState.Ex[j]) > env) env = Math.abs(dState.Ex[j]);
      }
      const x = pL + (k / (nz - 1)) * pW, y = midY - env * yScale;
      if (k === 0) dFieldCtx.moveTo(x, y); else dFieldCtx.lineTo(x, y);
    }
    dFieldCtx.stroke();
    dFieldCtx.setLineDash([]);

    dFieldCtx.fillStyle = "#cbd5e1"; dFieldCtx.font = "11px Inter, sans-serif";
    dFieldCtx.fillText("+1.0", 16, midY - yScale + 4);
    dFieldCtx.fillText(" 0.0", 16, midY + 4);
    dFieldCtx.fillText("-1.0", 16, midY + yScale + 4);
    for (let i = 0; i <= 4; i++) {
      const mm = ((i / 4) * (nz - 1) * dState.dz * 1e3).toFixed(0);
      dFieldCtx.fillText(`${mm} mm`, pL + (i / 4) * pW - 14, pT + pH + 16);
    }
    dFieldCtx.fillText("Position z (mm)", pL + pW / 2 - 40, H - 4);
    dFieldCtx.fillStyle = "#22c55e";
    dFieldCtx.fillText("Double-Negative Drude Slab (n < 0)", xA + 6, pT + 16);
    dFieldCtx.fillStyle = "#e2e8f0";
    dFieldCtx.fillText(`Step n=${dState.n}  |  Blue: Carrier Ex (phase moves LEFT in slab)  |  Orange dashed: Pulse Envelope (moves RIGHT)`, pL, 16);
  }

  function drawDrudeDispersion() {
    const p = getDParams(), W = dDispCanvas.width, H = dDispCanvas.height;
    dDispCtx.clearRect(0, 0, W, H);
    const padL = 62, padR = 20, padT = 26, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const bMin = -1200, bMax = 400, fMin = 2e9, fMax = 18e9;
    const xMap = (b) => padL + ((b - bMin) / (bMax - bMin)) * plotW;
    const yMap = (f) => padT + (1 - (f - fMin) / (fMax - fMin)) * plotH;

    // Shaded negative-index region
    dDispCtx.fillStyle = "rgba(34, 197, 94, 0.08)";
    dDispCtx.fillRect(padL, padT, xMap(0) - padL, plotH);
    dDispCtx.strokeStyle = "#475569";
    dDispCtx.strokeRect(padL, padT, plotW, plotH);

    dDispCtx.strokeStyle = "#64748b"; dDispCtx.setLineDash([4, 4]);
    dDispCtx.beginPath();
    dDispCtx.moveTo(xMap(0), padT); dDispCtx.lineTo(xMap(0), padT + plotH);
    dDispCtx.moveTo(padL, yMap(p.f0)); dDispCtx.lineTo(padL + plotW, yMap(p.f0));
    dDispCtx.stroke(); dDispCtx.setLineDash([]);

    const wp = 2 * Math.PI * p.fp;
    dDispCtx.strokeStyle = "#38bdf8"; dDispCtx.lineWidth = 2.4;
    dDispCtx.beginPath();
    let started = false;
    for (let i = 0; i <= 200; i++) {
      const f = fMin + (i / 200) * (fMax - fMin), w = 2 * Math.PI * f;
      const n = 1 - (wp * wp) / (w * w), beta = (w * n) / C0;
      if (beta >= bMin && beta <= bMax) {
        const x = xMap(beta), y = yMap(f);
        if (!started) { dDispCtx.moveTo(x, y); started = true; } else dDispCtx.lineTo(x, y);
      }
    }
    dDispCtx.stroke();

    const fn1 = p.fp / Math.SQRT2, bn1 = -(2 * Math.PI * fn1) / C0;
    dDispCtx.fillStyle = "#22c55e";
    dDispCtx.beginPath(); dDispCtx.arc(xMap(bn1), yMap(fn1), 5.5, 0, Math.PI * 2); dDispCtx.fill();

    dDispCtx.fillStyle = "#cbd5e1"; dDispCtx.font = "11px Inter, sans-serif";
    dDispCtx.fillText("18 GHz", 8, padT + 10);
    dDispCtx.fillText("10 GHz", 8, yMap(10e9) + 4);
    dDispCtx.fillText("2 GHz", 14, padT + plotH);
    dDispCtx.fillText("-1200", padL, padT + plotH + 16);
    dDispCtx.fillText("-400", xMap(-400) - 12, padT + plotH + 16);
    dDispCtx.fillText("0", xMap(0) - 4, padT + plotH + 16);
    dDispCtx.fillText("+400", padL + plotW - 28, padT + plotH + 16);
    dDispCtx.fillText("Propagation Constant Re(beta) [rad/m]", padL + plotW / 2 - 110, H - 4);
    dDispCtx.fillStyle = "#e2e8f0";
    dDispCtx.fillText(`Analytic omega-beta  |  Green dot: n = -1 at ${(fn1 / 1e9).toFixed(2)} GHz  |  Dashed: f0 = ${(p.f0 / 1e9).toFixed(2)} GHz`, padL, 16);
  }

  ["d-fp", "d-f0", "d-gam"].forEach((id) => document.getElementById(id).addEventListener("input", resetDrude));
  document.getElementById("d-play").addEventListener("click", (e) => {
    dState.running = !dState.running;
    e.target.textContent = dState.running ? "Pause" : "Play";
  });
  document.getElementById("d-reset").addEventListener("click", resetDrude);

  // =====================================================================
  // TAB 4: LOAD VALIDATED BENCHMARKS & FIGURES
  // =====================================================================
  function renderTable(tableId, rows) {
    const tbl = document.getElementById(tableId);
    if (!rows || rows.length === 0) {
      tbl.innerHTML = "<tr><td>No benchmark rows found.</td></tr>";
      return;
    }
    const cols = Object.keys(rows[0]);
    const head = "<thead><tr>" + cols.map((c) => `<th>${c}</th>`).join("") + "</tr></thead>";
    const body =
      "<tbody>" +
      rows
        .map(
          (r) =>
            "<tr>" +
            cols
              .map((c) => {
                const v = r[c];
                if (v === null || Number.isNaN(v)) return "<td>&mdash;</td>";
                return `<td>${typeof v === "number" ? v.toFixed(3).replace(/\.?0+$/, "") : v}</td>`;
              })
              .join("") +
            "</tr>"
        )
        .join("") +
      "</tbody>";
    tbl.innerHTML = head + body;
  }

  fetch("data/benchmarks.json")
    .then((r) => r.json())
    .then((data) => {
      renderTable("bench-val-table", data.validation_table);
      renderTable("bench-ml-table", data.model_comparison);
      const figGrid = document.getElementById("bench-figures");
      figGrid.innerHTML = (data.figures || [])
        .map(
          (f) => `
          <div class="fig-item">
            <img src="${f.path}" alt="${f.name}" loading="lazy" />
            <p>${f.name}</p>
          </div>`
        )
        .join("");
    })
    .catch(() => {
      document.getElementById("bench-figures").innerHTML = "<p>Open via local web server or Netlify/Vercel to load benchmarks.json.</p>";
    });

  // =====================================================================
  // ANIMATION LOOP
  // =====================================================================
  resetWaveLab();
  runTDRAndDiagnose();
  resetDrude();

  function tick() {
    if (wState.running && document.getElementById("tab-wave").classList.contains("active")) {
      stepWaveLab(4);
      drawWaveLab();
    }
    if (dState.running && document.getElementById("tab-drude").classList.contains("active")) {
      stepDrude(4);
      drawDrudeField();
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
