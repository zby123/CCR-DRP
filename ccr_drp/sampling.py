"""Build local cross-tissue comparisons using training features and pair availability."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .data import FoldData


@dataclass
class Neighborhood:
    tissues: np.ndarray
    groups: list[np.ndarray]
    eligible: np.ndarray
    triples: np.ndarray


@dataclass
class Panel:
    # Row order is anchor x drug x tissue x independent draw x record.
    indices: np.ndarray
    anchors: np.ndarray
    drugs: np.ndarray
    tissues: np.ndarray


def _neighbors(cells, features):
    """Training cells within the lower quartile of pairwise distances, capped at 128."""
    x = features[cells].astype(np.float64)
    squared = np.sum(x * x, axis=1)
    distance = squared[:, None] + squared[None, :] - 2 * (x @ x.T)
    # Squared distances and RMS distances give identical ranks.
    cutoff = np.quantile(distance[np.triu_indices(len(cells), k=1)], 0.25)
    np.fill_diagonal(distance, np.inf)
    for anchor, row in zip(cells, distance):
        nearest = np.argsort(row, kind="stable")[:128]
        neighbors = cells[nearest[row[nearest] <= cutoff]]
        yield int(anchor), np.sort(np.append(neighbors, anchor))


class PanelSampler:
    """Match tissues locally and sample shared drugs with two independent draws."""

    def __init__(self, data: FoldData):
        train = data.train
        cells, drugs = data.cell_index[train], data.drug_index[train]
        self.records = np.full((len(data.cells), len(data.drugs)), -1, dtype=np.int64)
        self.records[cells, drugs] = train
        if np.count_nonzero(self.records >= 0) != len(train):
            raise ValueError("The benchmark expects one row per observed drug-cell pair.")

        self.local = {}
        for anchor, neighbors in _neighbors(np.unique(cells), data.pathway_scores):
            labels = data.tissues[neighbors]
            ids, counts = np.unique(labels, return_counts=True)
            ids = ids[(counts >= 3) & (ids >= 0)]
            if len(ids) < 3:
                continue
            groups = [neighbors[labels == t] for t in ids]
            # A drug must have measurements in at least three local cells per tissue.
            eligible = np.stack([(self.records[group] >= 0).sum(0) >= 3 for group in groups])
            triples = np.array(list(combinations(range(len(ids)), 3)))
            shared = eligible[triples].all(axis=1)
            triples = triples[shared.sum(axis=1) >= 16]
            if len(triples):
                self.local[anchor] = Neighborhood(ids, groups, eligible, triples)
        self.anchors = np.array(sorted(self.local), dtype=np.int64)
        if not len(self.anchors):
            raise ValueError("No eligible cross-tissue comparisons.")

    def sample(self, rng: np.random.Generator) -> Panel:
        indices = np.empty((4, 4, 3, 2, 8), dtype=np.int64)
        anchors = np.empty(4, dtype=np.int64)
        drugs = np.empty((4, 4), dtype=np.int64)
        tissues = np.empty((4, 3), dtype=np.int64)
        for a in range(4):
            anchors[a] = rng.choice(self.anchors)
            local = self.local[anchors[a]]
            triple = local.triples[rng.integers(len(local.triples))]
            tissues[a] = local.tissues[triple]
            common = np.flatnonzero(local.eligible[triple].all(axis=0))
            drugs[a] = rng.choice(common, size=4, replace=True)
            for j, drug in enumerate(drugs[a]):
                for k, group in enumerate(triple):
                    rows = self.records[local.groups[group], drug]
                    indices[a, j, k] = rng.choice(rows[rows >= 0], size=(2, 8), replace=True)
        return Panel(indices, anchors, drugs, tissues)
