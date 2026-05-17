from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.raman_dataset import load_raman_data

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
MODELS_DIR = REPO_ROOT / "models"

BATCH_SIZE = 256
NUM_WORKERS = 0


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    _train_ds, test_ds, _scaler, _feature_cols = load_raman_data(feature_set="all")
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    device = _pick_device()
    report: dict = {"device": str(device), "models_found": [], "metrics": {}}

    pg_path = MODELS_DIR / "pg_raman_mlp.pt"
    if pg_path.exists():
        from experiments.train_pg_raman import PGRamanMLP, evaluate as pg_evaluate

        model = PGRamanMLP(input_dim=test_ds.shape[1]).to(device)
        model.load_state_dict(torch.load(pg_path, map_location="cpu"))
        report["models_found"].append("pg_raman_mlp.pt")
        report["metrics"]["pg_test"] = pg_evaluate(model, test_loader, device)

    out_path = RESULTS_DIR / "evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
