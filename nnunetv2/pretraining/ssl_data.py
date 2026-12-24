"""Image-only loading with aspect-ratio preservation; no fabricated labels."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset


def safe_path(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe relative path: {relative}')
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError(f'Missing image or path outside data root: {relative}')
    return path


def read_gray(path, expected_sha=None):
    data = path.read_bytes()
    if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f'Image changed after QC/manifest: {path}')
    with Image.open(io.BytesIO(data)) as opened:
        if getattr(opened, 'n_frames', 1) != 1 or opened.mode not in {'L', 'LA', 'RGB', 'RGBA', 'P'}:
            raise ValueError(f'Unsupported mode or multiple frames: {path}')
        if opened.convert('RGBA').getchannel('A').getextrema() != (255, 255):
            raise ValueError(f'Non-opaque alpha needs manual handling: {path}')
        return ImageOps.exif_transpose(opened).convert('L')


def image_tensor(gray, size):
    scale = size / max(gray.size)
    width, height = (max(1, round(v * scale)) for v in gray.size)
    array = np.asarray(gray.resize((width, height), Image.Resampling.BILINEAR),
                       dtype=np.float32).copy()
    # Per-image z-score on real pixels, before adding zero padding.
    array = (array - array.mean()) / max(float(array.std()), 1e-6)
    top, left = (size - height) // 2, (size - width) // 2
    image = torch.zeros(1, size, size)
    valid = torch.zeros_like(image)
    image[:, top:top + height, left:left + width] = torch.from_numpy(array)
    valid[:, top:top + height, left:left + width] = 1
    return image, valid


class UltrasoundImages(Dataset):
    def __init__(self, root, manifest, size=256):
        if size < 64 or size % 64:
            raise ValueError('Image size must be a positive multiple of 64')
        self.root, self.size = Path(root).resolve(), size
        with open(manifest, encoding='utf-8-sig') as stream:
            self.records = [json.loads(line) for line in stream if line.strip()]
        if not self.records:
            raise ValueError('Empty training manifest')
        paths, digests = set(), set()
        for record in self.records:
            if record.get('selection') != 'ssl-image-only-v1':
                raise ValueError('Run prepare_manifest.py first; raw QC candidates are not a training manifest')
            for field in ('path', 'source', 'file_sha256', 'gray_sha256'):
                if not record.get(field):
                    raise ValueError(f'Missing field {field}')
            if record['path'] in paths or record['gray_sha256'] in digests:
                raise ValueError('Duplicate path/grayscale content in manifest')
            paths.add(record['path'])
            digests.add(record['gray_sha256'])
        self.paths = [safe_path(self.root, record['path']) for record in self.records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        # Detect replacement/corruption instead of silently skipping training data.
        gray = read_gray(self.paths[index], record['file_sha256'])
        return image_tensor(gray, self.size)
