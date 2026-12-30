"""Reconstruct the fixed, untrained parameters without loading a checkpoint."""
import math

import torch
from torch import nn


def _stream(seed, offset=0):
    # Offsets count float32 draws in the original initialization stream.
    rng = torch.Generator().manual_seed(seed)
    if offset:
        torch.rand(offset, generator=rng)
    return rng


def _uniform(shape, fan_in, rng):
    return (torch.rand(shape, generator=rng) * 2 - 1) * (1 / math.sqrt(fan_in))


def _linear(layer, rng):
    layer.weight.copy_(_uniform(layer.weight.shape, layer.in_features, rng))
    if layer.bias is not None:
        layer.bias.copy_(_uniform(layer.bias.shape, layer.in_features, rng))


@torch.no_grad()
def initialize(model):
    """Keep the same independent random streams across all folds and splits."""
    for m, encoder in enumerate(model.cell_modalities):
        _linear(encoder[0], _stream(2111 + 100 * m))
        _linear(encoder[4], _stream(2112 + 100 * m))

    # Shared fusion and fingerprint weights were drawn consecutively.
    shared = _stream(11, offset=1_346_304)
    _linear(model.cell_fusion[0], shared)
    first = model.drug_encoder[0]
    first.weight[:, :512].copy_(_uniform((1024, 512), 512, shared))
    first.bias.copy_(_uniform((1024,), 512, shared))
    _linear(model.drug_encoder[4], shared)
    extra = _uniform(first.weight.shape, 524, _stream(3411))
    first.weight[:, 512:].copy_(extra[:, 512:])

    # The drug effect uses the first 256 coordinates of a 512-wide draw.
    readout = _stream(11, offset=2_429_892)
    model.readout.weight.copy_(_uniform((1, 512), 512, readout)[:, :256])
    model.readout.bias.copy_(_uniform((1,), 512, readout))
    nn.init.zeros_(model.cell_readout.weight)

    local = _stream(1111, offset=1184)
    nn.init.normal_(model.local.pathway_identity, std=0.1, generator=local)
    _linear(model.local.drug_queries, local)
    nn.init.zeros_(model.local.to_prediction.weight)
    _linear(model.joint[0], _stream(3211))
    nn.init.zeros_(model.joint[2].weight)
