"""Evaluation metrics, full-file reconstruction, and an Opus baseline."""

import os
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import load_audio, read_manifest, split_into_clips
from .losses import si_snr


@torch.no_grad()
def evaluate(model, loader, mel_loss_fn, device) -> dict:
    """Mean SI-SNR (dB), mel loss and L1 over a DataLoader of clips."""
    model.eval()
    totals = {"sisnr": 0.0, "mel": 0.0, "l1": 0.0}
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        x_recon, _, _ = model(batch)
        totals["sisnr"] += si_snr(x_recon, batch).item()
        totals["mel"] += mel_loss_fn(x_recon, batch).item()
        totals["l1"] += F.l1_loss(x_recon, batch).item()
    return {k: v / len(loader) for k, v in totals.items()}


@torch.no_grad()
def reconstruct_file(model, path, device, batch_size: int = 16):
    """Encode and decode a whole file clip by clip. Returns (reconstruction, original), both (1, T)."""
    config: Config = model.config
    model.eval()
    original = load_audio(path, config.sample_rate)
    clips = split_into_clips(original, config.clip_samples, pad=True)
    recon = torch.cat([model(clips[i:i + batch_size].to(device))[0].cpu()
                       for i in range(0, len(clips), batch_size)])
    recon = recon.reshape(1, -1)[:, :original.shape[-1]]
    return recon, original


@torch.no_grad()
def codebook_usage(model, dataset, device, every: int = 10, batch_size: int = 64) -> np.ndarray:
    """Token counts per RVQ stage over every `every`-th clip. Returns (num_quantizers, codebook_size)."""
    config: Config = model.config
    model.eval()
    subset = dataset[::every] if isinstance(dataset, torch.Tensor) else dataset.clips[::every]
    counts = torch.zeros(config.num_quantizers, config.codebook_size, dtype=torch.long)
    for i in range(0, len(subset), batch_size):
        codes = model.encode(subset[i:i + batch_size].to(device)).cpu()   # (B, frames, Q)
        for q in range(config.num_quantizers):
            counts[q] += torch.bincount(codes[..., q].flatten(), minlength=config.codebook_size)
    return counts.numpy()


def perplexity(counts: np.ndarray) -> float:
    """exp(entropy) of a token distribution: the effective number of codes in use."""
    p = counts / counts.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def opus_baseline(manifest_path, config: Config, bitrate_kbps: float | None = None) -> float:
    """Mean per-clip SI-SNR of Opus at the codec's bitrate, computed on the same clips as the model.

    Requires `ffmpeg` built with libopus on PATH.
    """
    bitrate_kbps = bitrate_kbps or config.bitrate_kbps
    scores = []
    with tempfile.TemporaryDirectory() as tmp:
        ref_path, opus_path, dec_path = (os.path.join(tmp, n) for n in ("ref.wav", "x.opus", "dec.wav"))
        for entry in read_manifest(manifest_path):
            if entry["duration"] < config.clip_seconds:
                continue
            original = load_audio(entry["path"], config.sample_rate)
            _write_wav(ref_path, original, config.sample_rate)
            _ffmpeg("-i", ref_path, "-c:a", "libopus", "-b:a", f"{bitrate_kbps:g}k", opus_path)
            _ffmpeg("-i", opus_path, "-ar", str(config.sample_rate), "-ac", "1", dec_path)
            decoded = load_audio(dec_path, config.sample_rate)

            n = min(original.shape[-1], decoded.shape[-1])
            ref_clips = split_into_clips(original[:, :n], config.clip_samples)
            dec_clips = split_into_clips(decoded[:, :n], config.clip_samples)
            scores.extend(si_snr(d, r).item() for d, r in zip(dec_clips, ref_clips))
    return float(np.mean(scores))


def _write_wav(path, waveform, sample_rate):
    import torchaudio
    torchaudio.save(path, waveform, sample_rate)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)
