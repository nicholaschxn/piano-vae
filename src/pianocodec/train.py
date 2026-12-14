"""Training loop."""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .evaluate import evaluate
from .losses import build_mel_loss, si_snr
from .model import PianoCodec, save_checkpoint


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(config: Config, train_dataset, valid_dataset, save_dir, device=None) -> PianoCodec:
    """Train with loss = -SI-SNR + multi-resolution mel loss + commitment loss.

    Saves `last.pt`, `best_sisnr.pt` and `best_mel.pt` to `save_dir`. The LR is
    halved when validation SI-SNR plateaus, and training stops after
    `early_stopping_patience` epochs without a new best SI-SNR.
    """
    set_seed(config.seed)
    os.makedirs(save_dir, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader_kwargs = dict(batch_size=config.batch_size, num_workers=config.num_workers,
                         pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **loader_kwargs)

    model = PianoCodec(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, betas=config.betas)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=config.lr_patience)
    mel_loss_fn = build_mel_loss(config, device)

    print(f"Training on {device} | {config.num_quantizers} x {config.codebook_size}-entry codebooks "
          f"| {config.frame_rate:.0f} frames/s | {config.bitrate_kbps:.0f} kbps")

    best_sisnr, best_mel, epochs_without_improvement = float("-inf"), float("inf"), 0

    try:
        for epoch in range(1, config.num_epochs + 1):
            model.train()
            totals = {"loss": 0.0, "sisnr": 0.0, "mel": 0.0, "commit": 0.0, "l1": 0.0}

            for batch in tqdm(train_loader, desc=f"Epoch {epoch} [train]", leave=False):
                batch = batch.to(device, non_blocking=True)
                x_recon, commit_loss, _ = model(batch)

                sisnr = si_snr(x_recon, batch)
                mel = mel_loss_fn(x_recon, batch)
                loss = -sisnr + mel + commit_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

                totals["loss"] += loss.item()
                totals["sisnr"] += sisnr.item()
                totals["mel"] += mel.item()
                totals["commit"] += commit_loss.item()
                totals["l1"] += F.l1_loss(x_recon, batch).item()

            train_metrics = {k: v / len(train_loader) for k, v in totals.items()}
            valid_metrics = evaluate(model, valid_loader, mel_loss_fn, device)
            scheduler.step(valid_metrics["sisnr"])

            print(f"Epoch {epoch:3d} | train loss {train_metrics['loss']:.3f} "
                  f"SI-SNR {train_metrics['sisnr']:.2f} dB mel {train_metrics['mel']:.3f} "
                  f"commit {train_metrics['commit']:.3f} | valid SI-SNR {valid_metrics['sisnr']:.2f} dB "
                  f"mel {valid_metrics['mel']:.3f} L1 {valid_metrics['l1']:.4f} "
                  f"| lr {optimizer.param_groups[0]['lr']:.2e}")

            meta = dict(epoch=epoch, valid=valid_metrics, train=train_metrics)
            save_checkpoint(os.path.join(save_dir, "last.pt"), model, optimizer, **meta)

            if valid_metrics["mel"] < best_mel:
                best_mel = valid_metrics["mel"]
                save_checkpoint(os.path.join(save_dir, "best_mel.pt"), model, optimizer, **meta)

            if valid_metrics["sisnr"] > best_sisnr:
                best_sisnr = valid_metrics["sisnr"]
                epochs_without_improvement = 0
                save_checkpoint(os.path.join(save_dir, "best_sisnr.pt"), model, optimizer, **meta)
                print(f"  new best SI-SNR: {best_sisnr:.2f} dB")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config.early_stopping_patience:
                    print(f"Early stopping: no SI-SNR improvement for {epochs_without_improvement} epochs.")
                    break

    except KeyboardInterrupt:
        # last.pt is written at the end of every completed epoch.
        print("Interrupted; the last completed epoch is saved in last.pt.")

    return model
