"""Training objectives and metrics."""

import torch
from auraloss.freq import MultiResolutionSTFTLoss

from .config import Config


def si_snr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-invariant signal-to-noise ratio in dB, averaged over the batch."""
    target = target - target.mean(dim=-1, keepdim=True)
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    scale = (estimate * target).sum(dim=-1, keepdim=True) / (target.pow(2).sum(dim=-1, keepdim=True) + eps)
    s_target = scale * target
    noise = estimate - s_target
    ratio = s_target.pow(2).sum(dim=-1) / (noise.pow(2).sum(dim=-1) + eps)
    return (10 * torch.log10(ratio + eps)).mean()


def build_mel_loss(config: Config, device) -> MultiResolutionSTFTLoss:
    """Multi-resolution mel-STFT loss (spectral convergence + log and linear magnitude),
    following EnCodec. The smallest EnCodec scale (64) was dropped because it was unstable here."""
    return MultiResolutionSTFTLoss(
        fft_sizes=config.mel_scales,
        hop_sizes=[s // 4 for s in config.mel_scales],
        win_lengths=config.mel_scales,
        scale="mel",
        n_bins=config.mel_bins,
        sample_rate=config.sample_rate,
        device=device,
        w_sc=1.0,
        w_log_mag=1.0,
        w_lin_mag=1.0,
        eps=1e-8,
    )
