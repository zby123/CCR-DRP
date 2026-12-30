"""CCR-DRP with drug, cell, pathway and joint contributions."""
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import FoldData, GeneBlock
from .initialization import initialize


def _encoder(widths, dropout):
    layers = []
    for n_in, n_out in zip(widths, widths[1:]):
        layers.extend([
            nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.ReLU(), nn.Dropout(dropout)
        ])
    return nn.Sequential(*layers)


class MemberProjection(nn.Module):
    """Pool each gene into its annotated pathways with one weight per edge."""

    def __init__(self, block: GeneBlock, generator: torch.Generator):
        super().__init__()
        edges = torch.from_numpy(block.edges)
        genes = block.values.shape[1]
        counts = torch.bincount(edges[0], minlength=619)
        if len(counts) != 619 or not (counts > 0).all():
            raise ValueError("Each pathway needs at least one measured gene.")
        self.weight = nn.Parameter(torch.randn(edges.shape[1], 32, generator=generator))
        self.register_buffer("edges", edges)
        self.register_buffer("counts", counts.float())
        self.register_buffer("values", torch.from_numpy(block.values), persistent=False)
        self.register_buffer("observed", torch.from_numpy(block.observed), persistent=False)

        # Group pathways of similar size and map padding to one extra zero entry.
        buckets = {}
        for pathway, count in enumerate(counts.tolist()):
            width = 1 << (count - 1).bit_length()
            buckets.setdefault(width, []).append(pathway)
        self.widths = sorted(buckets)
        order = []
        for width in self.widths:
            pathways = torch.tensor(buckets[width])
            edge_ids = torch.full((len(pathways), width), edges.shape[1], dtype=torch.long)
            gene_ids = torch.full_like(edge_ids, genes)
            for i, pathway in enumerate(pathways):
                indices = torch.nonzero(edges[0] == pathway, as_tuple=True)[0]
                edge_ids[i, :len(indices)] = indices
                gene_ids[i, :len(indices)] = edges[1, indices]
            self.register_buffer(f"edge_ids_{width}", edge_ids, persistent=False)
            self.register_buffer(f"gene_ids_{width}", gene_ids, persistent=False)
            self.register_buffer(f"pathways_{width}", pathways, persistent=False)
            order.append(pathways)
        self.register_buffer("restore", torch.cat(order).argsort(), persistent=False)

    def forward(self, values, observed):
        inputs = F.pad(values * observed, (0, 1))
        masks = F.pad(observed.float(), (0, 1))
        weights = F.pad(self.weight, (0, 0, 0, 1))
        encoded, coverage = [], []
        for width in self.widths:
            edge_ids = getattr(self, f"edge_ids_{width}")
            gene_ids = getattr(self, f"gene_ids_{width}")
            counts = self.counts[getattr(self, f"pathways_{width}")]
            normalized = weights[edge_ids] / counts.sqrt()[:, None, None]
            pooled = torch.bmm(inputs[:, gene_ids].transpose(0, 1), normalized)
            encoded.append(pooled.transpose(0, 1))
            coverage.append(masks[:, gene_ids].sum(-1) / counts)
        return (torch.cat(encoded, 1).index_select(1, self.restore),
                torch.cat(coverage, 1).index_select(1, self.restore))


class PathwayAttention(nn.Module):
    """Four drug queries attend to the 3 x 619 modality-specific pathway tokens."""

    def __init__(self, genes):
        super().__init__()
        generator = torch.Generator().manual_seed(1111)
        self.members = nn.ModuleList(MemberProjection(g, generator) for g in genes)
        self.bias = nn.Parameter(torch.zeros(3, 32))
        self.coverage_weight = nn.Parameter(torch.zeros(3, 32))
        self.pathway_identity = nn.Parameter(torch.empty(619, 32))
        self.modality_identity = nn.Parameter(torch.zeros(3, 32))
        self.drug_queries = nn.Linear(256, 128)
        self.to_prediction = nn.Linear(128, 1, bias=False)

    def tokens(self, blocks):
        parts = [module(x, mask) for module, (x, mask) in zip(self.members, blocks)]
        projected = torch.stack([p for p, _ in parts], dim=1)
        coverage = torch.stack([c for _, c in parts], dim=1)
        offset = self.bias[None, :, None] + coverage[..., None] * self.coverage_weight[None, :, None]
        state = F.gelu(projected + offset)
        values = (state - F.gelu(offset)).flatten(1, 2)
        keys = F.layer_norm(
            state + self.pathway_identity[None, None] + self.modality_identity[None, :, None],
            (32,),
        ).flatten(1, 2)
        return keys, values, coverage.flatten(1) > 0

    def forward(self, query, key, value, valid, *, grid):
        # In a reference grid each cell shares its keys and values across drugs.
        q = query.reshape(1, -1, 32) if grid else query
        logits = (q @ key.transpose(-1, -2)) / math.sqrt(32)
        logits = logits.masked_fill(~valid[:, None], -torch.inf)
        logits = logits.masked_fill(~valid.any(-1)[:, None, None], 0.0)
        pooled = (logits.softmax(-1) * valid[:, None]) @ value
        if grid:
            pooled = pooled.reshape(len(key), len(query), 4, 32).transpose(0, 1)
            query = query[:, None]
        weights = self.to_prediction.weight.reshape(4, 32)
        return (pooled * query * weights).sum(-1).tanh() / 2


class Contributions(NamedTuple):
    prediction: Tensor
    pathway: Tensor
    joint: Tensor


class CCRDRP(nn.Module):
    """Compute centered B, C, P and J using a fixed panel from the training fold."""

    def __init__(self, data: FoldData, dropout: float):
        super().__init__()
        self.cell_modalities = nn.ModuleList(
            _encoder([2 * block.values.shape[1], 128, 256], dropout) for block in data.genes
        )
        self.cell_fusion = _encoder([768, 256], dropout)
        self.drug_encoder = _encoder([524, 1024, 256], dropout)
        self.readout = nn.Linear(256, 1)
        self.local = PathwayAttention(data.genes)
        self.joint = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 1, bias=False))
        self.cell_readout = nn.Linear(256, 1, bias=False)
        self.register_buffer("label_mean", torch.tensor(data.label_mean))
        self.register_buffer("label_sd", torch.tensor(data.label_sd))
        self.register_buffer("features", torch.from_numpy(data.drug_features), persistent=False)
        self.register_buffer("reference_drugs", torch.from_numpy(data.reference_drugs), persistent=False)
        self.register_buffer("reference_cells", torch.from_numpy(data.reference_cells), persistent=False)
        initialize(self)

    def _interactions(self, drug, cell, query, key, value, valid, *, grid=False):
        pathway = self.local(query, key, value, valid, grid=grid)
        if grid:
            n_drugs, n_cells = len(drug), len(cell)
            drug = drug[:, None].expand(-1, n_cells, -1)
            cell = cell[None].expand(n_drugs, -1, -1)
        joint = self.joint(torch.cat([drug, cell, drug * cell], dim=-1))
        return torch.cat([pathway, joint], dim=-1)

    def forward(self, drug_ids: Tensor, cell_ids: Tensor) -> Contributions:
        # Encode each unique entity only once, including the reference entities.
        n = len(drug_ids)
        drugs, di = torch.cat([drug_ids, self.reference_drugs]).unique(sorted=True, return_inverse=True)
        cells, ci = torch.cat([cell_ids, self.reference_cells]).unique(sorted=True, return_inverse=True)
        d, dr, c, cr = di[:n], di[n:], ci[:n], ci[n:]
        drug = self.drug_encoder(self.features[drugs])
        blocks = [(m.values[cells], m.observed[cells]) for m in self.local.members]
        embeddings = [
            encoder(torch.cat([x * observed, observed.float() - 1], -1))
            for encoder, (x, observed) in zip(self.cell_modalities, blocks)
        ]
        cell = self.cell_fusion(torch.cat(embeddings, -1))
        query = F.layer_norm(self.local.drug_queries(drug).reshape(-1, 4, 32), (32,))
        key, value, valid = self.local.tokens(blocks)

        # Double centering removes the drug and cell marginal effects from P and J.
        across_cells = self._interactions(
            drug, cell[cr], query, key[cr], value[cr], valid[cr], grid=True
        )
        across_drugs = self._interactions(
            drug[dr], cell, query[dr], key, value, valid, grid=True
        )
        reference = across_cells[dr]
        drug_mean = across_cells.mean(1)
        cell_mean = across_drugs.mean(0).index_copy(0, cr, reference.mean(0))
        paired = self._interactions(drug[d], cell[c], query[d], key[c], value[c], valid[c])
        centered = paired - drug_mean[d] - cell_mean[c] + reference.mean((0, 1))
        pathway, joint = centered[:, :4].sum(-1), centered[:, 4]

        drug_main = F.linear(drug, self.readout.weight).squeeze(-1)
        cell_main = self.cell_readout(cell).squeeze(-1)
        b = drug_main[d] - drug_main[dr].mean()
        c_effect = cell_main[c] - cell_main[cr].mean()
        prediction = self.readout.bias[0] + b + c_effect + pathway + joint
        return Contributions(prediction, pathway, joint)

    def to_log_ic50(self, prediction: Tensor) -> Tensor:
        return self.label_mean - self.label_sd * prediction
