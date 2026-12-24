"""Single-device CNN masked reconstruction, with batch-boundary checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader, Subset
from .ssl_data import UltrasoundImages
from .ssl_model import FEATURES, MaskedReconstruction, block_mask, masked_l1
from .transfer import encoder_export, sha256_file


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def make_scaler(enabled):
    # torch 2.0 container and newer local installations use different public APIs.
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def epoch_indices(records, seed, epoch, sampling):
    generator = torch.Generator().manual_seed(seed + epoch)
    if sampling == 'shuffle':
        return torch.randperm(len(records), generator=generator).tolist()
    counts = Counter(r['source'] for r in records)
    weights = torch.tensor([1 / math.sqrt(counts[r['source']]) for r in records], dtype=torch.double)
    return torch.multinomial(weights, len(records), replacement=True, generator=generator).tolist()


def train(args):
    if min(args.batch_size, args.epochs, args.save_every, args.log_every, args.cpu_threads) < 1 or args.workers < 0:
        raise ValueError('Invalid batch size, workers, epochs or checkpoint interval')
    if args.lr <= 0 or args.weight_decay < 0 or args.warmup_epochs < 0 or args.max_steps < 0:
        raise ValueError('Invalid optimizer/schedule settings')
    if not 0 < args.mask_ratio < 1 or args.mask_block < 1 or args.size % args.mask_block:
        raise ValueError('Invalid mask ratio/block size')
    device = torch.device(args.device)
    if device.type not in {'cpu', 'cuda'}:
        raise ValueError('This implementation supports CPU or one CUDA device')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; check the container/GPU configuration')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Use python on one selected GPU, not torchrun/DDP')
    if not (args.manifest.parent / 'COMPLETE.txt').is_file() or (args.manifest.parent / 'INCOMPLETE.txt').exists():
        raise ValueError('Manifest preparation did not complete')
    selection = json.loads((args.manifest.parent / 'selection.json').read_text(encoding='utf-8'))
    digest = sha256_file(args.manifest)
    if selection['manifest_sha256'] != digest:
        raise ValueError('Manifest changed after preparation')
    dataset = UltrasoundImages(args.root, args.manifest, args.size)
    if len(dataset) != selection['selected']:
        raise ValueError('Manifest count differs from selection report')
    out = args.out.resolve()
    if out.is_relative_to(args.root.resolve()) or args.root.resolve().is_relative_to(out):
        raise ValueError('Output must be separate from raw images')
    if args.resume:
        if not out.is_dir() or args.resume.resolve().parent != out:
            raise ValueError('Resume in the same output directory that contains the checkpoint')
    else:
        out.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    # Faster kernels are allowed; CUDA exact bitwise reproducibility is not promised.
    model = MaskedReconstruction(tuple(args.features), args.decoder_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp = device.type == 'cuda' and not args.no_amp
    scaler = make_scaler(amp)
    mask_generator = torch.Generator(device=device).manual_seed(args.seed + 719)
    batches = math.ceil(len(dataset) / args.batch_size)
    total_steps = args.epochs * batches
    warmup_steps = min(args.warmup_epochs * batches, max(0, total_steps - 1))
    config = {key: getattr(args, key) for key in (
        'size', 'batch_size', 'epochs', 'lr', 'weight_decay', 'warmup_epochs', 'mask_ratio',
        'mask_block', 'seed', 'sampling', 'features', 'decoder_width')}
    config.update(manifest_sha256=digest, image_count=len(dataset), amp=amp,
                  device_type=device.type, normalization='grayscale-per-image-zscore-letterbox-v1',
                  code_sha256={p.name: sha256_file(p) for p in
                               [*Path(__file__).parent.glob("*.py"),
                                Path(__file__).parents[1] / "nets" / "blocks.py"]})
    epoch, next_batch, step = 0, 0, 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        if checkpoint.get('format') != 'a7-ssl-training-v1' or checkpoint['config'] != config:
            raise ValueError('Resume requires the same manifest, model, device type and training settings')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        mask_generator.set_state(checkpoint['mask_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(checkpoint['cuda_rng'], device)
        epoch, next_batch, step = checkpoint['epoch'], checkpoint['next_batch'], checkpoint['step']
    else:
        (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        (out / 'selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')

    def save():
        metadata = dict(config, epoch=epoch, next_batch=next_batch, step=step,
                        complete=epoch >= args.epochs, torch_version=str(torch.__version__))
        atomic_save({'format': 'a7-ssl-training-v1', 'config': config,
                     'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scaler': scaler.state_dict(), 'epoch': epoch,
                     'next_batch': next_batch, 'step': step,
                     'mask_rng': mask_generator.get_state(), 'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None},
                    out / 'checkpoint_latest.pt')
        atomic_save(encoder_export(model.encoder, metadata), out / 'encoder_latest.pt')

    print(f'Images={len(dataset):,}; device={device}; AMP={amp}; batches/epoch={batches}; '
          f'resume epoch={epoch}, batch={next_batch}, step={step}', flush=True)
    print('No segmentation labels used. No patient-independent SSL validation split is claimed.', flush=True)
    if not args.resume:
        save()  # A restart is possible even if the first batch fails.
    model.train()
    interval_start, last_log = time.monotonic(), time.monotonic()
    interval_images = 0
    while epoch < args.epochs:
        if args.max_steps and step >= args.max_steps:
            save()
            return
        indices = epoch_indices(dataset.records, args.seed, epoch, args.sampling)
        start_batch = next_batch
        loader = DataLoader(Subset(dataset, indices[start_batch * args.batch_size:]),
                            batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=device.type == 'cuda', drop_last=False,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        for offset, (target, valid) in enumerate(loader):
            batch_index = start_batch + offset
            target, valid = target.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            mask = block_mask(valid, args.mask_block, args.mask_ratio, mask_generator)
            if warmup_steps and step < warmup_steps:
                factor = (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
                factor = 0.05 + 0.95 * (1 + math.cos(math.pi * min(1, progress))) / 2
            for group in optimizer.param_groups:
                group['lr'] = args.lr * factor
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext():
                prediction = model(target, mask)
                loss = masked_l1(prediction, target, mask, valid)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}; latest checkpoint remains usable')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            if not amp and not torch.isfinite(grad_norm):
                raise FloatingPointError('Nonfinite gradients')
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < old_scale
            step += 1
            next_batch = batch_index + 1
            interval_images += len(target)
            now = time.monotonic()
            if step == 1 or step % args.log_every == 0 or now - last_log >= 30:
                event = {'step': step, 'epoch': epoch + 1, 'batch': next_batch,
                         'loss_masked_l1': float(loss.detach()), 'lr': args.lr * factor,
                         'amp_update_skipped': skipped,
                         'images_per_second': interval_images / max(now - interval_start, 1e-9)}
                print(json.dumps(event), flush=True)
                with (out / 'train.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(event) + '\n')
                last_log = now
            if next_batch == batches:
                epoch += 1
                next_batch = 0
                save()
            elif step % args.save_every == 0:
                save()
            if args.max_steps and step >= args.max_steps:
                save()
                return
    save()
    (out / 'COMPLETE.txt').write_text('All configured SSL epochs completed.\n', encoding='utf-8')
    print(f'Completed. Encoder: {out / "encoder_latest.pt"}', flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--mask-ratio', type=float, default=0.6)
    p.add_argument('--mask-block', type=int, default=32)
    p.add_argument('--seed', type=int, default=20261029)
    p.add_argument('--sampling', choices=['shuffle', 'source_sqrt'], default='shuffle')
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--max-steps', type=int, default=0, help='Stop cleanly at this total step; 0 means full run')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--features', type=int, nargs=7, default=list(FEATURES), help='Keep default for encoder transfer')
    p.add_argument('--decoder-width', type=int, default=64)
    return p


if __name__ == '__main__':
    try:
        train(parser().parse_args())
    except KeyboardInterrupt:
        print('Interrupted. Resume from checkpoint_latest.pt; incomplete updates were not saved.', flush=True)
        raise SystemExit(130)
