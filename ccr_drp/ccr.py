"""Conditional contribution regularization and its training-only calibration."""
from contextlib import contextmanager
from dataclasses import dataclass
import math

import numpy as np
import torch

from .data import FoldData
from .model import CCRDRP
from .sampling import Panel, PanelSampler


@dataclass(frozen=True)
class Calibration:
    joint_scale: float
    pathway_scale: float
    strength: float


@contextmanager
def _without_dropout(model):
    # Keep autograd enabled for the auxiliary loss.
    was_training = model.training
    try:
        model.eval()
        yield
    finally:
        model.train(was_training)


def _crossfit(gradients):
    """Compare tissues within the same anchor and drug, then average comparisons."""
    centered = gradients - gradients.mean(dim=2, keepdim=True)
    # Two independent samples of cells give a signed estimate of the variance.
    return (centered[..., 0] * centered[..., 1]).mean(dim=2).mean()


def _norm(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters)
    return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gradients))


class TrainingObjective:
    def __init__(self, model: CCRDRP, data: FoldData, sampler: PanelSampler):
        self.model, self.data, self.sampler = model, data, sampler
        self.device = model.label_mean.device
        targets = np.full(len(data.log_ic50), np.nan, dtype=np.float32)
        targets[data.train] = -(data.log_ic50[data.train] - data.label_mean) / data.label_sd
        self.targets = torch.as_tensor(targets, device=self.device)

    def _batch(self, rows):
        output = self.model(*self.data.pair_ids(rows, self.device))
        target = self.targets[torch.as_tensor(rows, device=self.device)]
        return output, target

    def mse(self, rows):
        output, target = self._batch(rows)
        return (output.prediction - target).square().mean()

    def _gradients(self, panel: Panel):
        # At scale a=1, d MSE / da for a contribution H is mean(2 * residual * H).
        with _without_dropout(self.model):
            output, target = self._batch(panel.indices.ravel())
            residual = output.prediction - target
            return tuple(
                (2 * residual * component).reshape(panel.indices.shape).mean(-1)
                for component in (output.joint, output.pathway)
            )

    def penalty(self, panel: Panel, calibration: Calibration):
        joint, pathway = self._gradients(panel)
        return (0.5 * _crossfit(joint) / calibration.joint_scale
                + 0.5 * _crossfit(pathway) / calibration.pathway_scale)

    def calibrate(self, batch_size: int, draws: int = 32) -> Calibration:
        """Set the CCR weight once, immediately after the two warm-up epochs."""
        panel_rng = np.random.default_rng(6011)
        task_rng = np.random.default_rng(7011)
        panels = [self.sampler.sample(panel_rng) for _ in range(draws)]
        energies = []
        with torch.no_grad():
            for panel in panels:
                energies.append([float(g.double().square().mean()) for g in self._gradients(panel)])
        joint, pathway = map(float, np.mean(energies, axis=0))
        if not math.isfinite(joint + pathway) or min(joint, pathway) <= 1e-12 * max(1, joint + pathway):
            raise FloatingPointError("CCR calibration requires two nonzero, finite contributions.")

        scales = Calibration(joint, pathway, 1.0)
        parameters = tuple(self.model.parameters())
        task_norms, ccr_norms = [], []
        with _without_dropout(self.model):
            for panel in panels:
                rows = task_rng.permutation(self.data.train)[:batch_size]
                task_norms.append(_norm(self.mse(rows), parameters))
                ccr_norms.append(_norm(self.penalty(panel, scales), parameters))
        task, ccr = float(np.median(task_norms)), float(np.median(ccr_norms))
        if not np.isfinite(task_norms + ccr_norms).all() or min(task, ccr) <= 0:
            raise FloatingPointError("Invalid gradient norms during CCR calibration.")
        return Calibration(joint, pathway, 0.06 * task / ccr)
