"""Honest condition-based evaluation: Matched-Filter Baseline vs Random Forest (with Uncertainty) vs 1D-CNN.

Outputs:
  - report/model_comparison.csv        (per-condition accuracy + 95% CI, per-class/bump recall, loc MAE % L, Gamma/R_L MAE, selective acc)
  - report/figures/05_confusion_matrices_conditions.png (confusion matrices across held-out conditions)
  - report/figures/06_noise_robustness.png                (accuracy vs SNR 0-40 dB + selective accuracy)
  - report/figures/07_explainability_importance_saliency.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

from data.generate_dataset import FAULT_CLASSES, FAULT_TO_IDX
from ml.analytical import gamma_to_load_r, predict_analytical
from ml.features import FEATURE_NAMES, extract_features_batch
from ml.train_cnn import load_cnn_model, prepare_cnn_inputs, predict_cnn
from ml.train_rf import predict_rf, split_by_condition


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (in %) for binomial accuracy."""
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def _eval_slice(
    y_cls: np.ndarray,
    y_pos: np.ndarray,
    y_gam: np.ndarray,
    y_load_r: np.ndarray,
    z0_arr: np.ndarray,
    preds: dict[str, np.ndarray],
    condition_name: str,
    model_name: str,
) -> dict:
    n = len(y_cls)
    correct = int(np.sum(preds["fault_label"] == y_cls))
    acc = correct / max(n, 1) * 100.0
    ci_lo, ci_hi = wilson_ci_95(correct, n)

    bump_idx = FAULT_TO_IDX["bump"]
    if np.any(y_cls == bump_idx):
        bump_recall = float(np.mean(preds["fault_label"][y_cls == bump_idx] == bump_idx) * 100.0)
    else:
        bump_recall = float("nan")

    fault_mask = y_cls != FAULT_TO_IDX["none"]
    if np.any(fault_mask):
        pos_err_pct = np.abs(preds["fault_pos_frac"][fault_mask] - y_pos[fault_mask]) * 100.0
        loc_mae_pct = float(np.mean(pos_err_pct))
        loc_rmse_pct = float(np.sqrt(np.mean(pos_err_pct ** 2)))
    else:
        loc_mae_pct = loc_rmse_pct = float("nan")

    obs_mask = (y_cls == FAULT_TO_IDX["none"]) | (y_cls == bump_idx) | (y_cls == FAULT_TO_IDX["two_faults"])
    if np.any(obs_mask):
        gam_mae = float(np.mean(np.abs(preds["gamma_load"][obs_mask] - y_gam[obs_mask])))
        finite_mask = obs_mask & (y_load_r > 1.0) & (y_load_r < 1e4)
        if np.any(finite_mask):
            r_pred = np.clip(gamma_to_load_r(preds["gamma_load"][finite_mask], z0_arr[finite_mask]), 0.0, 2000.0)
            rl_mae = float(np.mean(np.abs(r_pred - y_load_r[finite_mask])))
        else:
            rl_mae = float("nan")
    else:
        gam_mae = rl_mae = float("nan")

    uncertain_pct = 0.0
    sel_acc = acc
    if "is_uncertain" in preds:
        unc = preds["is_uncertain"]
        uncertain_pct = float(np.mean(unc) * 100.0)
        sure = ~unc
        if np.any(sure):
            sel_acc = float(np.mean(preds["fault_label"][sure] == y_cls[sure]) * 100.0)

    return {
        "Condition": condition_name,
        "Model": model_name,
        "N": n,
        "Acc (%)": acc,
        "95% CI": f"[{ci_lo:.1f}, {ci_hi:.1f}]",
        "Bump Recall (%)": bump_recall,
        "Loc MAE (% L)": loc_mae_pct,
        "Loc RMSE (% L)": loc_rmse_pct,
        "Gamma MAE": gam_mae,
        "Load R_L MAE (Ohm)": rl_mae,
        "Uncertain (%)": uncertain_pct,
        "Selective Acc (%)": sel_acc,
    }


def evaluate_all(
    dataset_path: Path,
    rf_path: Path,
    cnn_path: Path,
    fig_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    fig_dir.mkdir(parents=True, exist_ok=True)
    ds = np.load(dataset_path)
    splits = split_by_condition(ds, seed=seed)

    rf_bundle = joblib.load(rf_path)
    cnn_model = load_cnn_model(cnn_path)

    eval_conditions = [
        ("In-Range Test (8-40 dB)", splits["test_in_range"]),
        ("Held-Out: Low SNR (<8 dB)", splits["heldout_low_snr"]),
        ("Held-Out: Unseen Pulse (pw=10)", splits["heldout_pw10"]),
        ("Held-Out: Unseen Length (30 m)", splits["heldout_len30"]),
        ("Held-Out: Two-Faults Far", splits["heldout_two_faults"]),
        ("Stress: Subtle Bumps (0.03-0.13)", splits["stress_subtle_bumps"]),
    ]

    rows = []
    cm_store: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    for cond_label, idx in eval_conditions:
        if len(idx) == 0:
            continue
        sw = ds["sensor_waveforms"][idx]
        iw = ds["incident_waveforms"][idx]
        dt_arr = ds["dt_out"][idx]
        len_arr = ds["length_m"][idx]
        vp_arr = ds["v_p"][idx]
        z0_arr = ds["z0"][idx]

        y_cls = ds["fault_label"][idx]
        y_pos = ds["fault_pos_frac"][idx]
        y_gam = ds["gamma_load"][idx]
        y_rl = ds["load_r"][idx]

        X_feat = extract_features_batch(sw, iw, dt_arr, len_arr, vp_arr)
        X_cnn = prepare_cnn_inputs(sw, iw)

        pr_ana = predict_analytical(sw, iw, dt_arr, len_arr, vp_arr, z0_arr)
        pr_rf = predict_rf(rf_bundle, X_feat, z0_arr)
        pr_cnn = predict_cnn(cnn_model, X_cnn, z0_arr)

        for m_name, pr in [("Matched-Filter", pr_ana), ("Random Forest", pr_rf), ("1D-CNN", pr_cnn)]:
            rows.append(_eval_slice(y_cls, y_pos, y_gam, y_rl, z0_arr, pr, cond_label, m_name))

        cm_store.append((cond_label, y_cls, pr_ana["fault_label"], pr_rf["fault_label"]))

    df = pd.DataFrame(rows)
    print("\n=== Honest Condition-Based Evaluation Table ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    df.to_csv(fig_dir.parent / "model_comparison.csv", index=False)

    # 1. Confusion matrices across held-out conditions (RF)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    axes_flat = axes.ravel()
    for ax, (cond_label, yt, _, yp_rf) in zip(axes_flat, cm_store):
        cm = confusion_matrix(yt, yp_rf, labels=range(len(FAULT_CLASSES)))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(FAULT_CLASSES)))
        ax.set_xticklabels(["none", "open", "short", "bump", "2-fault"], rotation=25, fontsize=8)
        ax.set_yticks(range(len(FAULT_CLASSES)))
        ax.set_yticklabels(["none", "open", "short", "bump", "2-fault"], fontsize=8)
        acc_c = accuracy_score(yt, yp_rf) * 100.0
        ax.set_title(f"{cond_label}\nRF Acc = {acc_c:.1f}%", fontsize=9.5, fontweight="bold")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=8,
                        color="white" if cm[r, c] > cm.max() / 2 else "black")
    fig.suptitle("Random Forest Confusion Matrices Across In-Range & Held-Out Conditions", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # 2. Noise Robustness Curve across full 0-40 dB SNR (using combined test_in_range + heldout_low_snr)
    noise_idx = np.concatenate([splits["test_in_range"], splits["heldout_low_snr"]])
    sw_n = ds["sensor_waveforms"][noise_idx]
    iw_n = ds["incident_waveforms"][noise_idx]
    dt_n = ds["dt_out"][noise_idx]
    len_n = ds["length_m"][noise_idx]
    vp_n = ds["v_p"][noise_idx]
    z0_n = ds["z0"][noise_idx]
    y_n = ds["fault_label"][noise_idx]
    snr_n = ds["snr_db"][noise_idx]

    Xf_n = extract_features_batch(sw_n, iw_n, dt_n, len_n, vp_n)
    Xc_n = prepare_cnn_inputs(sw_n, iw_n)
    p_ana_n = predict_analytical(sw_n, iw_n, dt_n, len_n, vp_n, z0_n)
    p_rf_n = predict_rf(rf_bundle, Xf_n, z0_n)
    p_cnn_n = predict_cnn(cnn_model, Xc_n, z0_n)

    bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 40)]
    centers = [2.5, 7.5, 12.5, 17.5, 25.0, 35.0]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for label, preds in [("Matched-Filter Baseline", p_ana_n), ("Random Forest (All)", p_rf_n), ("1D-CNN", p_cnn_n)]:
        accs = [accuracy_score(y_n[(snr_n >= lo) & (snr_n < hi)], preds["fault_label"][(snr_n >= lo) & (snr_n < hi)]) * 100.0 for lo, hi in bins]
        ax.plot(centers, accs, marker="o", lw=2, label=label)
    # Selective RF (excluding uncertain predictions)
    sel_accs = []
    for lo, hi in bins:
        m = (snr_n >= lo) & (snr_n < hi) & (~p_rf_n["is_uncertain"])
        sel_accs.append(accuracy_score(y_n[m], p_rf_n["fault_label"][m]) * 100.0 if np.any(m) else float("nan"))
    ax.plot(centers, sel_accs, marker="s", ls="--", lw=2, color="#2ca02c", label="Random Forest (Confident Only)")
    ax.axvline(8.0, color="red", ls=":", lw=1.2, label="Held-out Low-SNR boundary (8 dB)")
    ax.set_xlabel("SNR Band Center (dB)")
    ax.set_ylabel("5-Class Fault Accuracy (%)")
    ax.set_title("Noise Robustness (0–40 dB SNR) & Selective Confidence Accuracy", fontweight="bold")
    ax.set_ylim(35, 103)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "06_noise_robustness.png", dpi=180)
    plt.close(fig)

    # 3. Explainability: RF Feature Importances + 1D-CNN Saliency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    imp = rf_bundle["feature_importances_clf"]
    order = np.argsort(imp)[-10:]
    ax1.barh(np.array(FEATURE_NAMES)[order], imp[order], color="#2b7bba")
    ax1.set_xlabel("Gini Importance")
    ax1.set_title("Random Forest Top-10 Features", fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.3)

    te_idx = splits["test_in_range"]
    bump_i = np.where(ds["fault_label"][te_idx] == FAULT_TO_IDX["bump"])[0]
    s_idx = int(te_idx[bump_i[0]]) if len(bump_i) else int(te_idx[0])
    x_s = prepare_cnn_inputs(ds["sensor_waveforms"][s_idx : s_idx + 1], ds["incident_waveforms"][s_idx : s_idx + 1])
    sal = cnn_model.saliency(x_s[0], target_class=int(ds["fault_label"][s_idx]))
    sal_norm = sal / (np.max(sal) + 1e-9)
    t_ns = np.arange(x_s.shape[2]) * float(ds["dt_out"][s_idx]) * 1e9
    refl_wave = x_s[0, 0]
    ax2.plot(t_ns, refl_wave, color="#1f77b4", label="Reflected Waveform (norm)")
    ax2.fill_between(t_ns, 0, sal_norm * np.max(np.abs(refl_wave)), color="#ff7f0e", alpha=0.45, label="1D-CNN Saliency")
    ax2.set_xlabel("Time (ns)")
    ax2.set_ylabel("Normalized Amplitude")
    ax2.set_title("1D-CNN Gradient Saliency on TDR Fault Echo", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "07_explainability_importance_saliency.png", dpi=180)
    plt.close(fig)

    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate condition-split models.")
    parser.add_argument("--dataset", type=Path, default=root / "data" / "dataset_wide.npz")
    parser.add_argument("--rf-model", type=Path, default=root / "ml" / "artifacts" / "rf_bundle.joblib")
    parser.add_argument("--cnn-model", type=Path, default=root / "ml" / "artifacts" / "cnn_model.joblib")
    parser.add_argument("--fig-dir", type=Path, default=root / "report" / "figures")
    args = parser.parse_args()
    evaluate_all(args.dataset, args.rf_model, args.cnn_model, args.fig_dir)


if __name__ == "__main__":
    main()
