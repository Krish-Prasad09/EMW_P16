"""Random Forest training with condition-based splitting, tree-spread uncertainty, and JSON export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from data.generate_dataset import FAULT_CLASSES, FAULT_TO_IDX
from ml.analytical import gamma_to_load_r
from ml.features import FEATURE_NAMES, extract_features_batch


def split_by_condition(ds: dict, seed: int = 42) -> dict[str, np.ndarray]:
    """Split dataset by held-out physical conditions rather than purely at random.

    Held-out conditions (never seen in train or val):
      - heldout_low_snr:        snr_db < 8.0
      - heldout_pw10:           pulse_width == 10.0
      - heldout_len30:          length_m == 30.0
      - heldout_two_faults_far: two_faults with second fault > 0.72 * length
    """
    n = len(ds["fault_label"])
    low_snr = ds["snr_db"] < 8.0
    pw10 = np.isclose(ds["pulse_width"], 10.0)
    len30 = np.isclose(ds["length_m"], 30.0)
    two_far = (ds["fault_label"] == FAULT_TO_IDX["two_faults"]) & (ds["fault_pos2_frac"] > 0.72)

    heldout_any = low_snr | pw10 | len30 | two_far
    in_range_idx = np.where(~heldout_any)[0]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(in_range_idx)
    n_tr = int(0.70 * len(perm))
    n_val = int(0.15 * len(perm))

    subtle_bump = (
        (~heldout_any)
        & (ds["fault_label"] == FAULT_TO_IDX["bump"])
        & (np.abs(ds["gamma_bump"]) >= 0.03)
        & (np.abs(ds["gamma_bump"]) <= 0.13)
    )
    # Include all subtle bumps in the test slice of subtle bumps (or from test_in_range + non-train)
    train_idx = perm[:n_tr]
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train_idx] = True

    return {
        "train": train_idx,
        "val": perm[n_tr : n_tr + n_val],
        "test_in_range": perm[n_tr + n_val :],
        "heldout_low_snr": np.where(low_snr)[0],
        "heldout_pw10": np.where(pw10 & (~low_snr))[0],
        "heldout_len30": np.where(len30 & (~low_snr))[0],
        "heldout_two_faults": np.where(two_far & (~low_snr))[0],
        "stress_subtle_bumps": np.where(subtle_bump & (~train_mask))[0],
    }


def _export_tree(tree_est, is_clf: bool) -> dict:
    """Serialize a scikit-learn DecisionTree into compact plain-JSON lists."""
    t = tree_est.tree_
    values = t.value.squeeze(axis=1)
    if is_clf:
        # Store winning class index and probability vector
        probs = values / np.maximum(np.sum(values, axis=1, keepdims=True), 1e-12)
        val_out = np.round(probs, 4).tolist()
    else:
        val_out = np.round(values.ravel(), 5).tolist()

    return {
        "f": t.feature.tolist(),
        "t": [round(float(x), 6) for x in t.threshold.tolist()],
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "v": val_out,
    }


def export_browser_rf_json(
    X_tr: np.ndarray,
    y_cls_tr: np.ndarray,
    y_pos_tr: np.ndarray,
    y_gam_tr: np.ndarray,
    out_json: Path,
    seed: int = 42,
) -> None:
    """Train a compact RF (25 trees, depth 9) and export to JSON for live browser inference."""
    clf_s = RandomForestClassifier(
        n_estimators=25, max_depth=9, min_samples_leaf=3, random_state=seed, n_jobs=-1
    )
    clf_s.fit(X_tr, y_cls_tr)

    f_mask = y_cls_tr != FAULT_TO_IDX["none"]
    reg_p_s = RandomForestRegressor(
        n_estimators=20, max_depth=9, min_samples_leaf=3, random_state=seed, n_jobs=-1
    )
    reg_p_s.fit(X_tr[f_mask], y_pos_tr[f_mask])

    o_mask = (y_cls_tr == FAULT_TO_IDX["none"]) | (y_cls_tr == FAULT_TO_IDX["bump"]) | (y_cls_tr == FAULT_TO_IDX["two_faults"])
    reg_g_s = RandomForestRegressor(
        n_estimators=20, max_depth=9, min_samples_leaf=3, random_state=seed, n_jobs=-1
    )
    reg_g_s.fit(X_tr[o_mask], y_gam_tr[o_mask])

    payload = {
        "sklearn_version": sklearn.__version__,
        "classes": list(FAULT_CLASSES),
        "feature_names": FEATURE_NAMES,
        "uncertain_threshold": 0.60,
        "clf_trees": [_export_tree(est, is_clf=True) for est in clf_s.estimators_],
        "pos_trees": [_export_tree(est, is_clf=False) for est in reg_p_s.estimators_],
        "gam_trees": [_export_tree(est, is_clf=False) for est in reg_g_s.estimators_],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = out_json.stat().st_size / 1024.0
    print(f"Exported browser Random Forest JSON ({size_kb:.1f} KB) to {out_json}")


def train_rf_models(
    dataset_path: Path,
    model_out: Path,
    browser_json_out: Path,
    seed: int = 42,
) -> dict:
    """Train Random Forest classifier & regressors using condition-based splitting."""
    ds = np.load(dataset_path)
    splits = split_by_condition(ds, seed=seed)
    tr_idx, val_idx = splits["train"], splits["val"]

    X_all = extract_features_batch(
        ds["sensor_waveforms"],
        ds["incident_waveforms"],
        ds["dt_out"],
        ds["length_m"],
        ds["v_p"],
    )
    y_cls = ds["fault_label"]
    y_pos = ds["fault_pos_frac"]
    y_gam = ds["gamma_load"]

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )
    clf.fit(X_all[tr_idx], y_cls[tr_idx])

    f_mask_tr = y_cls[tr_idx] != FAULT_TO_IDX["none"]
    reg_pos = RandomForestRegressor(
        n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )
    reg_pos.fit(X_all[tr_idx][f_mask_tr], y_pos[tr_idx][f_mask_tr])

    o_mask_tr = (
        (y_cls[tr_idx] == FAULT_TO_IDX["none"])
        | (y_cls[tr_idx] == FAULT_TO_IDX["bump"])
        | (y_cls[tr_idx] == FAULT_TO_IDX["two_faults"])
    )
    reg_gam = RandomForestRegressor(
        n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )
    reg_gam.fit(X_all[tr_idx][o_mask_tr], y_gam[tr_idx][o_mask_tr])

    val_acc = float(np.mean(clf.predict(X_all[val_idx]) == y_cls[val_idx]))
    print(f"[Random Forest] In-range val accuracy (5 classes, 8-40 dB): {val_acc * 100:.2f}%")

    bundle = {
        "sklearn_version": sklearn.__version__,
        "clf": clf,
        "reg_pos": reg_pos,
        "reg_gam": reg_gam,
        "feature_names": FEATURE_NAMES,
        "feature_importances_clf": clf.feature_importances_,
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out, compress=3)
    print(f"Saved Random Forest bundle via joblib to {model_out}")

    export_browser_rf_json(
        X_all[tr_idx], y_cls[tr_idx], y_pos[tr_idx], y_gam[tr_idx], browser_json_out, seed=seed
    )
    return bundle


def predict_rf(
    bundle: dict,
    X_feat: np.ndarray,
    z0: np.ndarray | float,
    uncertain_thresh: float = 0.60,
) -> dict[str, np.ndarray]:
    """Run inference with tree-spread uncertainty estimation."""
    clf = bundle["clf"]
    # Gather per-tree class probabilities across the forest to measure tree consensus
    tree_probs = np.mean([est.predict_proba(X_feat) for est in clf.estimators_], axis=0)
    pred_cls = np.argmax(tree_probs, axis=1)
    confidence = np.max(tree_probs, axis=1).astype(np.float32)
    is_uncertain = confidence < uncertain_thresh

    pos_preds_trees = np.array([est.predict(X_feat) for est in bundle["reg_pos"].estimators_])
    pos_mean = np.mean(pos_preds_trees, axis=0)
    pos_std = np.std(pos_preds_trees, axis=0).astype(np.float32)
    pred_pos = np.where(
        pred_cls == FAULT_TO_IDX["none"], 1.0, np.clip(pos_mean, 0.05, 0.95)
    ).astype(np.float32)

    pred_gam = np.clip(bundle["reg_gam"].predict(X_feat), -1.0, 1.0).astype(np.float32)
    return {
        "fault_label": pred_cls,
        "fault_pos_frac": pred_pos,
        "pos_std": pos_std,
        "gamma_load": pred_gam,
        "load_r": gamma_to_load_r(pred_gam, z0),
        "confidence": confidence,
        "is_uncertain": is_uncertain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest on multi-condition dataset.")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--dataset", type=Path, default=root / "data" / "dataset_wide.npz")
    parser.add_argument("--out", type=Path, default=root / "ml" / "artifacts" / "rf_bundle.joblib")
    parser.add_argument("--browser-json", type=Path, default=root / "web" / "data" / "rf_browser_model.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_rf_models(args.dataset, args.out, args.browser_json, seed=args.seed)


if __name__ == "__main__":
    main()
