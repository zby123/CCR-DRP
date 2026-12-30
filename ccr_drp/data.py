"""Benchmark inputs, fixed folds and training-only feature scaling."""
from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import torch

SPLITS = ("mixed", "cell-blind", "drug-blind")
MODALITIES = ("GEP", "CNV", "MUT")
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass
class GeneBlock:
    values: np.ndarray
    observed: np.ndarray
    edges: np.ndarray


@dataclass
class FoldData:
    drugs: np.ndarray
    cells: np.ndarray
    drug_index: np.ndarray
    cell_index: np.ndarray
    log_ic50: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    label_mean: float
    label_sd: float
    drug_features: np.ndarray
    genes: tuple[GeneBlock, ...]
    pathway_scores: np.ndarray
    tissues: np.ndarray
    reference_drugs: np.ndarray
    reference_cells: np.ndarray

    def pair_ids(self, rows, device):
        drug_ids = torch.as_tensor(self.drug_index[rows], device=device)
        cell_ids = torch.as_tensor(self.cell_index[rows], device=device)
        return drug_ids, cell_ids


def _indices(root, split, fold, drug_index, cell_index):
    if split not in SPLITS or fold not in range(10):
        raise ValueError("Expected a supported split and a fold from 0 to 9.")
    prefix = split.replace("-", "_")
    with np.load(root / "folds.npz", allow_pickle=False) as z:
        parts = [z[f"{prefix}_{k}"].astype(np.int64) for k in range(10)]
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(drug_index))):
        raise ValueError("The ten folds must partition all observations exactly once.")
    if split != "mixed":
        ids = cell_index if split == "cell-blind" else drug_index
        if sum(len(np.unique(ids[p])) for p in parts) != len(np.unique(ids)):
            raise ValueError(f"Overlapping held-out entities in {split} folds.")
    valid = (fold + 1) % 10
    train = np.concatenate([p for k, p in enumerate(parts) if k not in (fold, valid)])
    return train, parts[valid], parts[fold]


def _standardize(values, training_ids):
    train = values[training_ids]
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1
    return ((values - mean) / sd).astype(np.float32)


def _genes(archive, name, training_cells):
    raw = archive[f"{name}_raw"]
    edges = archive[f"{name}_edges"].astype(np.int64)
    observed = np.isfinite(raw)
    if name == "MUT":
        values = np.where(observed, raw, 0)
    else:
        train = raw[training_cells]
        counts = observed[training_cells].sum(axis=0)
        if (counts == 0).any():
            raise ValueError(f"Missing all training observations for a {name} gene.")
        mean = np.nanmean(train, axis=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
            sd = np.nanstd(train, axis=0, ddof=1)
        sd[(counts == 1) | (sd == 0)] = 1
        values = (np.where(observed, raw, mean) - mean) / sd
    return GeneBlock(values.astype(np.float32), observed, edges)


def load_fold(split: str, fold: int, root: Path = DATA_DIR) -> FoldData:
    with np.load(root / "responses.npz", allow_pickle=False) as z:
        drugs, cells = z["drugs"], z["cells"]
        di, ci = z["drug_index"].astype(np.int64), z["cell_index"].astype(np.int64)
        labels = z["log_ic50"]
    train, valid, test = _indices(root, split, fold, di, ci)
    train_drugs, train_cells = np.unique(di[train]), np.unique(ci[train])
    with np.load(root / "drugs.npz", allow_pickle=False) as z:
        descriptors = _standardize(z["descriptors"], train_drugs)
        features = np.concatenate([z["fingerprints"].astype(np.float32), descriptors], axis=1)
    with np.load(root / "genes.npz", allow_pickle=False) as z:
        genes = tuple(_genes(z, name, train_cells) for name in MODALITIES)
    with np.load(root / "neighborhoods.npz", allow_pickle=False) as z:
        scores = _standardize(z["pathway_scores"], train_cells)
        tissues = z["tissue_index"].astype(np.int64)

    # Draw the centering panel once per fold, without using any responses.
    rng = np.random.default_rng(20261106 + fold)
    ref_drugs = np.sort(rng.choice(train_drugs, size=8, replace=False))
    ref_cells = np.sort(rng.choice(train_cells, size=12, replace=False))
    y = labels[train]
    return FoldData(
        drugs, cells, di, ci, labels, train, valid, test, float(y.mean()), float(y.std()),
        features, genes, scores, tissues, ref_drugs, ref_cells,
    )
