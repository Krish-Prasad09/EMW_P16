"""Export validated CSV benchmarks and figures into web/ for static Netlify/Vercel deployment."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    web_dir = root / "web"
    data_dir = web_dir / "data"
    fig_out = web_dir / "assets" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_out.mkdir(parents=True, exist_ok=True)

    val_csv = root / "outputs" / "validation_table.csv"
    ml_csv = root / "report" / "model_comparison.csv"

    def _clean_records(csv_path: Path) -> list[dict]:
        if not csv_path.exists():
            return []
        df = pd.read_csv(csv_path)
        return json.loads(df.to_json(orient="records"))

    payload = {
        "validation_table": _clean_records(val_csv),
        "model_comparison": _clean_records(ml_csv),
        "figures": [],
    }

    candidate_figs = [
        root / "outputs" / "slab_spectrum.png",
        root / "outputs" / "convergence.png",
        root / "outputs" / "lossy_decay.png",
        root / "outputs" / "omega_beta.png",
        root / "outputs" / "drude_spectrum.png",
        root / "report" / "figures" / "05_confusion_matrices.png",
        root / "report" / "figures" / "06_noise_robustness.png",
        root / "report" / "figures" / "07_explainability_importance_saliency.png",
    ]
    for src in candidate_figs:
        if src.exists():
            dst = fig_out / src.name
            shutil.copy2(src, dst)
            payload["figures"].append({"name": src.name, "path": f"assets/figures/{src.name}"})

    with open(data_dir / "benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Exported benchmarks.json and {len(payload['figures'])} figures to {web_dir}")


if __name__ == "__main__":
    main()
