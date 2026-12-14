"""Hyperparameters for the codec. Defaults reproduce the reported model."""

from dataclasses import asdict, dataclass, field
import math


@dataclass
class Config:
    # Audio
    sample_rate: int = 16_000          # 16 kHz mono, following Dieleman et al. (2018)
    clip_seconds: int = 4

    # Architecture
    latent_dim: int = 128              # EnCodec uses 128
    strides: list = field(default_factory=lambda: [2, 2, 2])
    codebook_size: int = 512
    num_quantizers: int = 8            # RVQ depth; 1 gives a plain VQ-VAE
    commitment_weight: float = 0.25    # van den Oord et al. (2017)
    ema_decay: float = 0.99            # EnCodec
    kmeans_init: bool = True           # SoundStream
    dead_code_threshold: int = 2

    # Mel / multi-resolution STFT loss
    mel_scales: list = field(default_factory=lambda: [256, 512, 1024, 2048])
    mel_bins: int = 64

    # Optimization
    batch_size: int = 32
    learning_rate: float = 1.5e-4      # EnCodec's rate, scaled for batch size
    betas: tuple = (0.5, 0.9)          # EnCodec
    grad_clip: float = 1.0
    num_epochs: int = 100
    lr_patience: int = 3               # ReduceLROnPlateau patience (epochs)
    early_stopping_patience: int = 8
    num_workers: int = 2
    seed: int = 0

    # Derived quantities
    @property
    def clip_samples(self) -> int:
        return self.clip_seconds * self.sample_rate

    @property
    def hop_length(self) -> int:
        """Waveform samples per latent frame (total downsampling factor)."""
        return math.prod(self.strides)

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def frames_per_clip(self) -> int:
        return self.clip_samples // self.hop_length

    @property
    def bitrate_kbps(self) -> float:
        bits_per_frame = self.num_quantizers * math.log2(self.codebook_size)
        return bits_per_frame * self.frame_rate / 1000

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)
