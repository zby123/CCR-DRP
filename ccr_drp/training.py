"""Fit one CCR-DRP fold, select a checkpoint by validation RMSE and score it."""
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch

from .ccr import TrainingObjective
from .data import FoldData, load_fold
from .model import CCRDRP
from .sampling import PanelSampler


@dataclass(frozen=True)
class Recipe:
    batch_size: int
    learning_rate: float
    dropout: float
    weight_decay: float
    epochs: int
    patience: int


RECIPES = {
    "mixed": Recipe(512, 5e-5, 0.20, 0.0, 400, 30),
    "cell-blind": Recipe(512, 3.5e-5, 0.20, 0.0, 400, 30),
    "drug-blind": Recipe(1024, 1e-3, 0.10, 1e-4, 600, 180),
}


def _metrics(prediction, truth):
    pred = prediction.astype(np.float64)
    error = pred - truth
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite prediction or label.")
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "pearson": float(np.corrcoef(pred, truth)[0, 1]) if pred.std() and truth.std() else None,
    }


@torch.no_grad()
def evaluate(model: CCRDRP, data: FoldData, rows, batch_size):
    model.eval()
    chunks = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        output = model(*data.pair_ids(batch, model.label_mean.device))
        chunks.append(model.to_log_ic50(output.prediction).cpu().numpy())
    prediction = np.concatenate(chunks)
    return prediction, _metrics(prediction, data.log_ic50[rows])


def _step(objective, optimizer, rows, panel_rng, calibration):
    model = objective.model
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = objective.mse(rows)
    loss.backward()
    if calibration is not None:
        panel = objective.sampler.sample(panel_rng)
        penalty = objective.penalty(panel, calibration)
        (calibration.strength * penalty).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_predictions(path, data, prediction):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["drug", "cell_line", "log_ic50", "predicted_log_ic50"])
        for i, pred in zip(data.test, prediction):
            writer.writerow([
                data.drugs[data.drug_index[i]], data.cells[data.cell_index[i]],
                data.log_ic50[i], float(pred),
            ])


def train_fold(split: str, fold: int, recipe: Recipe, device: torch.device,
               output: Path, smoke_test: bool = False):
    data = load_fold(split, fold)
    model = CCRDRP(data, recipe.dropout).to(device)
    sampler = PanelSampler(data)
    objective = TrainingObjective(model, data, sampler)
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe.learning_rate,
                                 weight_decay=recipe.weight_decay)
    torch.manual_seed(1011)
    order_rng = np.random.default_rng(11)
    panel_rng = np.random.default_rng(4011)
    print(f"{split} fold {fold} on {device} | {len(data.train)} training pairs | "
          f"{len(sampler.anchors)} eligible anchors", flush=True)

    # Exercise warm-up, calibration, a regularized update and validation on real data.
    if smoke_test:
        for _ in range(2):
            _step(objective, optimizer, order_rng.permutation(data.train)[:32], panel_rng, None)
        calibration = objective.calibrate(32, draws=1)
        _step(objective, optimizer, order_rng.permutation(data.train)[:32], panel_rng, calibration)
        evaluate(model, data, data.validation[:32], 32)
        print("Smoke test passed. No test predictions or checkpoints were written.", flush=True)
        return None

    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "best.pt"
    best_rmse, best_epoch = float("inf"), 0
    calibration = None
    batch_size = recipe.batch_size
    config = {"split": split, "fold": fold, "recipe": asdict(recipe)}
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        history = csv.writer(stream)
        history.writerow(["epoch", "train_mse_standardized", "validation_rmse"])
        for epoch in range(1, recipe.epochs + 1):
            order = order_rng.permutation(data.train)
            total = 0.0
            for i, start in enumerate(range(0, len(order), batch_size)):
                rows = order[start:start + batch_size]
                ccr = calibration if i % 4 == 0 else None
                total += len(rows) * _step(objective, optimizer, rows, panel_rng, ccr)
            _, validation = evaluate(model, data, data.validation, batch_size)
            rmse = validation["rmse"]
            history.writerow([epoch, total / len(order), rmse])
            stream.flush()
            if rmse < best_rmse:
                best_rmse, best_epoch = rmse, epoch
                torch.save({**config, "epoch": epoch, "model": model.state_dict()}, checkpoint)
            print(f"epoch {epoch:3d} | validation RMSE {rmse:.5f} | best epoch {best_epoch}", flush=True)
            if epoch == 2:
                calibration = objective.calibrate(batch_size)
            if epoch - best_epoch >= recipe.patience:
                break

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    prediction, test = evaluate(model, data, data.test, batch_size)
    report = {
        **config, "epochs_completed": epoch, "best_epoch": best_epoch,
        "validation_rmse": best_rmse, "test": test, "calibration": asdict(calibration),
    }
    _save_predictions(output / "predictions.csv", data, prediction)
    _write_json(output / "metrics.json", report)
    print(f"Test results | {test}", flush=True)
    return test


def summarize(results, output):
    summary = {}
    for name in ("rmse", "mae", "pearson"):
        values = [r[name] for r in results]
        summary[name] = None if None in values else {
            "mean": float(np.mean(values)), "sample_sd": float(np.std(values, ddof=1)),
        }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
