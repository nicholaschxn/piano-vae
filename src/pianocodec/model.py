"""Convolutional encoder/decoder with residual vector quantization.

The encoder/decoder follow the EnCodec (Défossez et al., 2022) design at a
smaller scale. Module names and ordering are kept identical to the original
training code so existing checkpoints load without key remapping.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from vector_quantize_pytorch import ResidualVQ

from .config import Config

# torch.nn.utils.weight_norm is deprecated in favour of
# torch.nn.utils.parametrizations.weight_norm, but the two produce different
# state_dict keys. The legacy version is kept for checkpoint compatibility.
weight_norm = nn.utils.weight_norm


class ResidualUnit(nn.Module):
    """Dilated conv -> ELU -> conv -> ELU, with a skip connection."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(channels, channels, kernel_size=3,
                                  dilation=dilation, padding=dilation)),
            nn.ELU(),
            weight_norm(nn.Conv1d(channels, channels, kernel_size=3, padding=1)),
            nn.ELU(),
        )

    def forward(self, x):
        return x + self.net(x)


class ConvBlock(nn.Module):
    """Residual unit followed by a strided conv that downsamples by `stride`."""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.res = ResidualUnit(in_channels)
        self.conv = weight_norm(nn.Conv1d(in_channels, out_channels,
                                          kernel_size=2 * stride, stride=stride,
                                          padding=stride // 2))

    def forward(self, x):
        return self.conv(self.res(x))


class ConvDecodeBlock(nn.Module):
    """Mirror of ConvBlock: transposed conv upsamples by `stride`, then residual unit."""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.conv = weight_norm(nn.ConvTranspose1d(in_channels, out_channels,
                                                   kernel_size=2 * stride, stride=stride,
                                                   padding=stride // 2))
        self.res = ResidualUnit(out_channels)

    def forward(self, x):
        return self.res(self.conv(x))


class Encoder(nn.Module):
    """(B, 1, T) -> (B, latent_dim, T // hop_length).

    Channels go 1 -> 32 -> 64 -> 128 -> 256 -> latent_dim, with one
    downsampling block per entry in `strides`.
    """

    def __init__(self, latent_dim: int, strides: list):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(1, 32, kernel_size=7, padding=3)),
            nn.ELU(),
            ConvBlock(32, 64, stride=strides[0]),
            ConvBlock(64, 128, stride=strides[1]),
            ConvBlock(128, 256, stride=strides[2]),
            weight_norm(nn.Conv1d(256, latent_dim, kernel_size=7, padding=3)),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """(B, latent_dim, T') -> (B, 1, T' * hop_length), output squashed to [-1, 1]."""

    def __init__(self, latent_dim: int, strides: list):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(latent_dim, 256, kernel_size=7, padding=3)),
            nn.ELU(),
            ConvDecodeBlock(256, 128, stride=strides[2]),
            ConvDecodeBlock(128, 64, stride=strides[1]),
            ConvDecodeBlock(64, 32, stride=strides[0]),
            weight_norm(nn.Conv1d(32, 1, kernel_size=7, padding=3)),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class PianoCodec(nn.Module):
    """Encoder -> residual VQ -> decoder."""

    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config or Config()
        c = self.config
        if len(c.strides) != 3:
            raise ValueError("Encoder/Decoder are built for exactly three downsampling stages.")

        self.encoder = Encoder(c.latent_dim, c.strides)
        self.decoder = Decoder(c.latent_dim, c.strides)
        self.quantizer = ResidualVQ(
            dim=c.latent_dim,
            num_quantizers=c.num_quantizers,
            codebook_size=c.codebook_size,
            decay=c.ema_decay,
            commitment_weight=c.commitment_weight,
            kmeans_init=c.kmeans_init,
            threshold_ema_dead_code=c.dead_code_threshold,
        )

    def forward(self, x):
        """Returns (reconstruction, commitment loss, codes of shape (B, frames, num_quantizers))."""
        z = self.encoder(x).permute(0, 2, 1)          # (B, frames, latent_dim)
        z_q, codes, commit_loss = self.quantizer(z)
        x_recon = self.decoder(z_q.permute(0, 2, 1))
        return self._match_length(x_recon, x.shape[-1]), commit_loss.sum(), codes

    @torch.no_grad()
    def encode(self, x):
        """Waveform (B, 1, T) -> integer codes (B, frames, num_quantizers)."""
        z = self.encoder(x).permute(0, 2, 1)
        _, codes, _ = self.quantizer(z)
        return codes

    @torch.no_grad()
    def decode(self, codes, length: int | None = None):
        """Integer codes (B, frames, Q) -> waveform (B, 1, T). Q may be fewer than num_quantizers."""
        codebooks = self.quantizer.codebooks              # (num_quantizers, codebook_size, dim)
        z_q = sum(codebooks[q][codes[..., q]] for q in range(codes.shape[-1]))
        audio = self.decoder(z_q.permute(0, 2, 1))
        return audio if length is None else self._match_length(audio, length)

    def codebook(self, index: int) -> torch.Tensor:
        """Embedding table of one RVQ stage, shape (codebook_size, latent_dim)."""
        return self.quantizer.codebooks[index].detach()

    @staticmethod
    def _match_length(x, length: int):
        x = x[..., :length]
        if x.shape[-1] < length:
            x = F.pad(x, (0, length - x.shape[-1]))
        return x


def save_checkpoint(path, model: PianoCodec, optimizer=None, **metadata):
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "config": model.config.to_dict(),
        **metadata,
    }, path)


def load_checkpoint(path, device="cpu", config: Config | None = None):
    """Load a checkpoint. Older checkpoints without a stored config use `config` or the defaults."""
    checkpoint = torch.load(path, map_location=device)
    if config is None:
        config = Config.from_dict(checkpoint["config"]) if "config" in checkpoint else Config()
    model = PianoCodec(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
