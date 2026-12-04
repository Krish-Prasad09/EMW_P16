"""1D-CNN on raw TDR waveforms for fault classification, localization, and load estimation.

Supports PyTorch when available, and includes a self-contained vectorized NumPy 1D-CNN
with Adam optimizer and input-gradient saliency maps so it runs seamlessly on any Python
environment (including Python 3.14 without PyTorch wheels).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import joblib
import numpy as np

from data.generate_dataset import FAULT_CLASSES, FAULT_TO_IDX
from ml.analytical import gamma_to_load_r
from ml.train_rf import split_by_condition


def prepare_cnn_inputs(sensor_waveforms: np.ndarray, incident_waveforms: np.ndarray) -> np.ndarray:
    """Build 2-channel dimensionless raw waveform tensor of shape (N, 2, L).

    Channel 0: normalized reflected waveform (sensor - incident) / inc_peak
    Channel 1: normalized incident waveform incident / inc_peak
    """
    inc_peak = np.maximum(np.max(incident_waveforms, axis=1, keepdims=True), 1e-6)
    refl = (sensor_waveforms - incident_waveforms) / inc_peak
    inc = incident_waveforms / inc_peak
    return np.stack([refl, inc], axis=1).astype(np.float32)


def _im2col_1d(x: np.ndarray, kernel_size: int) -> np.ndarray:
    """Pad and unfold (N, C, L) -> (N, L, C * kernel_size) using sliding_window_view."""
    pad = kernel_size // 2
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
    # windows shape: (N, C, L_out, kernel_size)
    win = np.lib.stride_tricks.sliding_window_view(x_pad, kernel_size, axis=2)
    n, c, l_out, k = win.shape
    return win.transpose(0, 2, 1, 3).reshape(n, l_out, c * k)


class _Conv1DLayer:
    def __init__(self, in_c: int, out_c: int, k: int, rng: np.random.Generator) -> None:
        scale = np.sqrt(2.0 / (in_c * k))
        self.W = rng.normal(0.0, scale, size=(out_c, in_c * k)).astype(np.float32)
        self.b = np.zeros(out_c, dtype=np.float32)
        self.k = k
        self.in_c = in_c
        self.out_c = out_c
        self._cache: tuple[np.ndarray, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        cols = _im2col_1d(x, self.k)  # (N, L, in_c*k)
        out = cols @ self.W.T + self.b  # (N, L, out_c)
        self._cache = (cols, x.shape[2])
        return out.transpose(0, 2, 1)  # (N, out_c, L)

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols, l_in = self._cache
        n, _, l_out = dout.shape
        dout_t = dout.transpose(0, 2, 1)  # (N, L, out_c)
        dW = np.einsum("nlo,nli->oi", dout_t, cols)
        db = np.sum(dout_t, axis=(0, 1))
        dcols = dout_t @ self.W  # (N, L, in_c*k)
        dcols = dcols.reshape(n, l_out, self.in_c, self.k).transpose(0, 2, 1, 3)

        pad = self.k // 2
        dx_pad = np.zeros((n, self.in_c, l_in + 2 * pad), dtype=np.float32)
        for j in range(self.k):
            dx_pad[:, :, j : j + l_out] += dcols[:, :, :, j]
        dx = dx_pad[:, :, pad : pad + l_in] if pad > 0 else dx_pad
        return dx, dW, db


class _MaxPool1D2:
    def __init__(self) -> None:
        self._mask: np.ndarray | None = None
        self._in_len: int = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, l = x.shape
        self._in_len = l
        l_even = (l // 2) * 2
        x_pair = x[:, :, :l_even].reshape(n, c, l_even // 2, 2)
        idx = np.argmax(x_pair, axis=3)
        self._mask = idx
        return np.take_along_axis(x_pair, idx[..., None], axis=3).squeeze(3)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, c, l_out = dout.shape
        dx = np.zeros((n, c, self._in_len), dtype=np.float32)
        dx_pair = np.zeros((n, c, l_out, 2), dtype=np.float32)
        np.put_along_axis(dx_pair, self._mask[..., None], dout[..., None], axis=3)
        dx[:, :, : l_out * 2] = dx_pair.reshape(n, c, l_out * 2)
        return dx


class _LinearLayer:
    def __init__(self, in_f: int, out_f: int, rng: np.random.Generator) -> None:
        scale = np.sqrt(2.0 / in_f)
        self.W = rng.normal(0.0, scale, size=(in_f, out_f)).astype(np.float32)
        self.b = np.zeros(out_f, dtype=np.float32)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dW = self._x.T @ dout
        db = np.sum(dout, axis=0)
        dx = dout @ self.W.T
        return dx, dW, db


class NumpyTDR1DCNN:
    """Multi-task 1D-CNN on raw TDR waveforms (Conv1D+ReLU+MaxPool x3 -> FC -> 3 heads)."""

    def __init__(self, seq_len: int, n_classes: int = 4, seed: int = 42) -> None:
        self._seq_len = seq_len
        self._n_classes = n_classes
        rng = np.random.default_rng(seed)
        self.conv1 = _Conv1DLayer(2, 16, 7, rng)
        self.pool1 = _MaxPool1D2()
        self.conv2 = _Conv1DLayer(16, 24, 5, rng)
        self.pool2 = _MaxPool1D2()
        self.conv3 = _Conv1DLayer(24, 32, 5, rng)
        self.pool3 = _MaxPool1D2()
        flat_len = 32 * (seq_len // 8)
        self.fc_hidden = _LinearLayer(flat_len, 64, rng)
        self.head_cls = _LinearLayer(64, n_classes, rng)
        self.head_pos = _LinearLayer(64, 1, rng)
        self.head_gam = _LinearLayer(64, 1, rng)

        self._layers = [
            self.conv1,
            self.conv2,
            self.conv3,
            self.fc_hidden,
            self.head_cls,
            self.head_pos,
            self.head_gam,
        ]
        self._m = {id(l): [np.zeros_like(l.W), np.zeros_like(l.b)] for l in self._layers}
        self._v = {id(l): [np.zeros_like(l.W), np.zeros_like(l.b)] for l in self._layers}
        self._step = 0

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = self.conv1.forward(x)
        a1 = np.maximum(0.0, z1)
        p1 = self.pool1.forward(a1)

        z2 = self.conv2.forward(p1)
        a2 = np.maximum(0.0, z2)
        p2 = self.pool2.forward(a2)

        z3 = self.conv3.forward(p2)
        a3 = np.maximum(0.0, z3)
        p3 = self.pool3.forward(a3)

        flat = p3.reshape(x.shape[0], -1)
        zh = self.fc_hidden.forward(flat)
        ah = np.maximum(0.0, zh)

        logits = self.head_cls.forward(ah)
        pos = self.head_pos.forward(ah).squeeze(1)
        gam = np.tanh(self.head_gam.forward(ah).squeeze(1))

        self._act = (z1, z2, z3, p3.shape, zh, gam)
        return logits, pos, gam

    def _adam_update(self, grads: dict, lr: float, weight_decay: float = 1e-4) -> None:
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for layer in self._layers:
            dW, db = grads[id(layer)]
            dW = dW + weight_decay * layer.W
            m_w, m_b = self._m[id(layer)]
            v_w, v_b = self._v[id(layer)]
            m_w[:] = b1 * m_w + (1.0 - b1) * dW
            m_b[:] = b1 * m_b + (1.0 - b1) * db
            v_w[:] = b2 * v_w + (1.0 - b2) * (dW ** 2)
            v_b[:] = b2 * v_b + (1.0 - b2) * (db ** 2)
            mw_hat = m_w / (1.0 - b1 ** self._step)
            mb_hat = m_b / (1.0 - b1 ** self._step)
            vw_hat = v_w / (1.0 - b2 ** self._step)
            vb_hat = v_b / (1.0 - b2 ** self._step)
            layer.W -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
            layer.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    def train_step(
        self,
        x: np.ndarray,
        y_cls: np.ndarray,
        y_pos: np.ndarray,
        y_gam: np.ndarray,
        lr: float = 1.5e-3,
    ) -> float:
        logits, pos, gam = self.forward(x)
        n = x.shape[0]
        z1, z2, z3, p3_shape, zh, _ = self._act

        # Softmax cross-entropy
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)
        loss_cls = -np.mean(np.log(np.maximum(probs[np.arange(n), y_cls], 1e-9)))
        dlogits = probs.copy()
        dlogits[np.arange(n), y_cls] -= 1.0
        dlogits /= n

        # Masked position MSE (faulted samples only)
        f_mask = (y_cls != FAULT_TO_IDX["none"]).astype(np.float32)
        f_denom = max(float(np.sum(f_mask)), 1.0)
        diff_pos = (pos - y_pos) * f_mask
        loss_pos = 12.0 * float(np.sum(diff_pos ** 2) / f_denom)
        dpos = (24.0 * diff_pos / f_denom)[:, None]

        # Masked load Gamma MSE (load-observable samples: none, bump, or two_faults)
        o_mask = (
            (y_cls == FAULT_TO_IDX["none"])
            | (y_cls == FAULT_TO_IDX["bump"])
            | (y_cls == FAULT_TO_IDX["two_faults"])
        ).astype(np.float32)
        o_denom = max(float(np.sum(o_mask)), 1.0)
        diff_gam = (gam - y_gam) * o_mask
        loss_gam = 4.0 * float(np.sum(diff_gam ** 2) / o_denom)
        dgam_raw = ((8.0 * diff_gam / o_denom) * (1.0 - gam ** 2))[:, None]

        dx_c, dWc, dbc = self.head_cls.backward(dlogits)
        dx_p, dWp, dbp = self.head_pos.backward(dpos)
        dx_g, dWg, dbg = self.head_gam.backward(dgam_raw)

        dah = dx_c + dx_p + dx_g
        dzh = dah * (zh > 0.0)
        dflat, dWh, dbh = self.fc_hidden.backward(dzh)

        dp3 = dflat.reshape(p3_shape)
        da3 = self.pool3.backward(dp3)
        dz3 = da3 * (z3 > 0.0)
        dp2, dW3, db3 = self.conv3.backward(dz3)

        da2 = self.pool2.backward(dp2)
        dz2 = da2 * (z2 > 0.0)
        dp1, dW2, db2 = self.conv2.backward(dz2)

        da1 = self.pool1.backward(dp1)
        dz1 = da1 * (z1 > 0.0)
        _, dW1, db1 = self.conv1.backward(dz1)

        grads = {
            id(self.conv1): (dW1, db1),
            id(self.conv2): (dW2, db2),
            id(self.conv3): (dW3, db3),
            id(self.fc_hidden): (dWh, dbh),
            id(self.head_cls): (dWc, dbc),
            id(self.head_pos): (dWp, dbp),
            id(self.head_gam): (dWg, dbg),
        }
        self._adam_update(grads, lr=lr)
        return float(loss_cls + loss_pos + loss_gam)

    def saliency(self, x_single: np.ndarray, target_class: int) -> np.ndarray:
        """Compute input-gradient saliency |d(logit[target_class]) / d(refl)| for explainability."""
        x = x_single[None, :, :] if x_single.ndim == 2 else x_single
        logits, _, _ = self.forward(x)
        z1, z2, z3, p3_shape, zh, _ = self._act
        dlogits = np.zeros_like(logits)
        dlogits[0, target_class] = 1.0
        dx_c, _, _ = self.head_cls.backward(dlogits)
        dzh = dx_c * (zh > 0.0)
        dflat, _, _ = self.fc_hidden.backward(dzh)
        da3 = self.pool3.backward(dflat.reshape(p3_shape))
        dp2, _, _ = self.conv3.backward(da3 * (z3 > 0.0))
        da2 = self.pool2.backward(dp2)
        dp1, _, _ = self.conv2.backward(da2 * (z2 > 0.0))
        da1 = self.pool1.backward(dp1)
        dx, _, _ = self.conv1.backward(da1 * (z1 > 0.0))
        return np.abs(dx[0, 0])

    def state_dict(self) -> dict:
        """Export model architecture metadata and weights as a plain dict."""
        return {
            "seq_len": self._seq_len,
            "n_classes": self._n_classes,
            "weights": [(l.W.copy(), l.b.copy()) for l in self._layers],
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "NumpyTDR1DCNN":
        """Reconstruct model from exported state_dict."""
        model = cls(seq_len=int(state["seq_len"]), n_classes=int(state["n_classes"]))
        for layer, (w, b) in zip(model._layers, state["weights"]):
            layer.W = w.copy()
            layer.b = b.copy()
        return model


def save_cnn_model(model: NumpyTDR1DCNN, path: Path) -> None:
    """Save 1D-CNN weights safely via joblib as a plain state_dict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.state_dict(), path, compress=3)


def load_cnn_model(path: Path) -> NumpyTDR1DCNN:
    """Load 1D-CNN model from a joblib state_dict."""
    obj = joblib.load(path)
    if isinstance(obj, dict) and "weights" in obj:
        return NumpyTDR1DCNN.from_state_dict(obj)
    return obj


def train_cnn_model(
    dataset_path: Path,
    model_out: Path,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> NumpyTDR1DCNN:
    """Train the 1D-CNN strictly on the condition-split train set."""
    ds = np.load(dataset_path)
    splits = split_by_condition(ds, seed=seed)
    tr_idx, val_idx = splits["train"], splits["val"]

    X = prepare_cnn_inputs(ds["sensor_waveforms"], ds["incident_waveforms"])
    y_cls = ds["fault_label"]
    y_pos = ds["fault_pos_frac"]
    y_gam = ds["gamma_load"]

    model = NumpyTDR1DCNN(seq_len=X.shape[2], n_classes=len(FAULT_CLASSES), seed=seed)
    rng = np.random.default_rng(seed)

    best_val_acc = -1.0
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(tr_idx)
        losses = []
        cur_lr = lr * (0.96 ** (epoch - 1))
        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            losses.append(model.train_step(X[b], y_cls[b], y_pos[b], y_gam[b], lr=cur_lr))

        val_logits, _, _ = model.forward(X[val_idx])
        val_acc = float(np.mean(np.argmax(val_logits, axis=1) == y_cls[val_idx]))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[1D-CNN] Epoch {epoch:2d}/{epochs} | train_loss={np.mean(losses):.4f} | "
                f"val_acc={val_acc * 100:.2f}%"
            )

    best_model = NumpyTDR1DCNN.from_state_dict(best_state) if best_state is not None else model
    save_cnn_model(best_model, model_out)
    print(f"Saved 1D-CNN (best val_acc={best_val_acc*100:.2f}%) to {model_out} in {time.perf_counter()-t_start:.1f}s")
    return best_model


def predict_cnn(model: NumpyTDR1DCNN, X_cnn: np.ndarray, z0: float) -> dict[str, np.ndarray]:
    """Run inference with the trained 1D-CNN."""
    logits, pos, gam = model.forward(X_cnn)
    pred_cls = np.argmax(logits, axis=1)
    pred_pos = np.where(pred_cls == FAULT_TO_IDX["none"], 1.0, np.clip(pos, 0.05, 0.95)).astype(np.float32)
    pred_gam = np.clip(gam, -1.0, 1.0).astype(np.float32)
    return {
        "fault_label": pred_cls,
        "fault_pos_frac": pred_pos,
        "gamma_load": pred_gam,
        "load_r": gamma_to_load_r(pred_gam, z0),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train 1D-CNN on raw FDTD TDR waveforms.")
    parser.add_argument("--dataset", type=Path, default=root / "data" / "dataset_wide.npz")
    parser.add_argument("--out", type=Path, default=root / "ml" / "artifacts" / "cnn_model.joblib")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_cnn_model(args.dataset, args.out, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
