"""Strict seven-stage encoder transfer and supervised resume handling."""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch
from torch import nn

STAGES = ('inc', 'down1', 'down2', 'down3', 'down4', 'down5', 'down6')
FORMAT = 'a7-cnn-masked-reconstruction-v1'


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def unwrap(network):
    while hasattr(network, 'module') or hasattr(network, '_orig_mod'):
        network = network.module if hasattr(network, 'module') else network._orig_mod
    return network


def encoder_signature(network):
    network = unwrap(network)
    result = {}
    for stage in STAGES:
        block = getattr(network, stage)
        for name, layer in block.named_modules():
            config = {'type': type(layer).__name__}
            if isinstance(layer, nn.GroupNorm):
                config.update(groups=layer.num_groups, eps=layer.eps, affine=layer.affine)
            elif isinstance(layer, nn.Conv2d):
                config.update(kernel=list(layer.kernel_size), stride=list(layer.stride),
                              padding=list(layer.padding), dilation=list(layer.dilation),
                              groups=layer.groups, bias=layer.bias is not None)
            elif isinstance(layer, nn.LeakyReLU):
                config.update(slope=layer.negative_slope, inplace=layer.inplace)
            elif isinstance(layer, nn.MaxPool2d):
                config.update(kernel=layer.kernel_size, stride=layer.stride,
                              padding=layer.padding, ceil_mode=layer.ceil_mode)
            result[f'{stage}.{name}'] = config
    return result


def encoder_export(encoder, metadata):
    return {'format': FORMAT, 'encoder': encoder.state_dict(),
            'signature': encoder_signature(encoder), 'metadata': metadata}


def load_encoder(network, checkpoint_path):
    network = unwrap(network)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError('Expected this package\'s encoder export, not a full training checkpoint')
    if checkpoint.get('signature') != encoder_signature(network):
        raise ValueError('Encoder modules/normalization differ from the pretraining encoder')
    current = network.state_dict()
    expected = {k for k in current if k.split('.')[0] in STAGES}
    supplied = checkpoint['encoder']
    if set(supplied) != expected:
        raise ValueError(f'Encoder keys mismatch: missing={sorted(expected - set(supplied))}, '
                         f'extra={sorted(set(supplied) - expected)}')
    for key, value in supplied.items():
        if value.shape != current[key].shape or value.dtype != current[key].dtype:
            raise ValueError(f'Encoder shape/dtype mismatch: {key}')
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite encoder weights: {key}')
    # Validate everything before changing any tensor; strictly load each stage.
    for name in STAGES:
        prefix = name + '.'
        getattr(network, name).load_state_dict(
            {k[len(prefix):]: v for k, v in supplied.items() if k.startswith(prefix)}, strict=True)
    return {'checkpoint': str(Path(checkpoint_path).resolve()),
            'sha256': sha256_file(checkpoint_path), 'tensors_loaded': len(expected),
            'elements_loaded': sum(v.numel() for v in supplied.values()),
            'stages': list(STAGES), 'metadata': checkpoint.get('metadata', {})}


DECODER = tuple(f"up{s}" for s in range(6, 0, -1))


def load_spatial_checkpoint(network, path):
    """Transfer one complete image-model epoch. The two-class head is excluded."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    epoch = state.get("next_epoch", 0)
    if not state.get("stage1", {}).get("sha256") or "model" not in state:
        raise ValueError("Expected full stage2_latest.pt with image pretraining provenance")
    if epoch <= 0 or epoch != state.get("recipe", {}).get("epochs"):
        raise ValueError("Use a completed supervised image run")
    source = state["model"]
    expected_head = {"segmentation_head.weight": (2, 32, 1, 1), "segmentation_head.bias": (2,)}
    for k, shape in expected_head.items():
        if k not in source or tuple(source[k].shape) != shape:
            raise ValueError(f"Invalid binary segmentation head: {k}")
    target = unwrap(network)
    current = target.state_dict()
    blocks = STAGES + DECODER
    keys = {k for k in current if k.split(".", 1)[0] in blocks}
    if set(source) != keys.union(expected_head):
        raise ValueError("Spatial checkpoint keys do not match the target encoder and decoder")
    for k in keys:
        v = source[k]
        if v.shape != current[k].shape or v.dtype != current[k].dtype or not torch.isfinite(v).all():
            raise ValueError(f"Incompatible or nonfinite spatial tensor: {k}")
    # Validate every key before changing the model. Retain optimizer parameter objects.
    for block in blocks:
        prefix = block + "."
        weights = {k[len(prefix):]: source[k] for k in keys if k.startswith(prefix)}
        getattr(target, block).load_state_dict(weights, strict=True)
    if any(not torch.equal(current[k].cpu(), source[k]) for k in keys):
        raise RuntimeError("Spatial transfer verification failed")
    return dict(epoch=epoch, tensors=len(keys), parameters=sum(source[k].numel() for k in keys),
                stage1_sha256=state["stage1"]["sha256"], sha256=sha256_file(path))
