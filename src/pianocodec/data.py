"""Audio loading, manifests, and the MAESTRO clip dataset."""

import json
import os
from pathlib import Path

import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset

from .config import Config


def load_audio(path, sample_rate: int) -> torch.Tensor:
    """Load a file as mono at `sample_rate`, peak-normalized to [-1, 1]. Returns (1, samples)."""
    waveform, sr = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = T.Resample(sr, sample_rate)(waveform)
    return waveform / (waveform.abs().max() + 1e-8)


def write_manifest(audio_dir, manifest_path) -> int:
    """Write a JSONL manifest of every readable .wav in `audio_dir`. Returns the number skipped."""
    skipped = 0
    with open(manifest_path, "w") as f:
        for path in sorted(Path(audio_dir).glob("*.wav")):
            try:
                info = torchaudio.info(str(path))
            except Exception as e:  # corrupt or truncated files exist in some shards
                print(f"Skipping {path.name}: {e}")
                skipped += 1
                continue
            entry = {
                "path": str(path),
                "duration": info.num_frames / info.sample_rate,
                "sample_rate": info.sample_rate,
            }
            f.write(json.dumps(entry) + "\n")
    return skipped


def read_manifest(manifest_path) -> list[dict]:
    with open(manifest_path) as f:
        return [json.loads(line) for line in f]


def split_into_clips(waveform: torch.Tensor, clip_samples: int, pad: bool = False) -> torch.Tensor:
    """(1, T) -> (N, 1, clip_samples). Drops the remainder unless `pad`, which zero-pads it."""
    length = waveform.shape[-1]
    if pad and length % clip_samples:
        waveform = torch.nn.functional.pad(waveform, (0, clip_samples - length % clip_samples))
    usable = waveform.shape[-1] // clip_samples * clip_samples
    return waveform[:, :usable].reshape(-1, 1, clip_samples)


class MaestroClips(Dataset):
    """Fixed-length clips from every file in a manifest, held in RAM.

    Preloading keeps the GPU fed on Colab, where reading WAVs from Drive is
    the bottleneck. The full MAESTRO train split at 16 kHz mono is a few GB.
    """

    def __init__(self, manifest_path, config: Config | None = None):
        self.config = config or Config()
        clips = []
        for entry in read_manifest(manifest_path):
            if entry["duration"] < self.config.clip_seconds:
                continue
            waveform = load_audio(entry["path"], self.config.sample_rate)
            clips.append(split_into_clips(waveform, self.config.clip_samples))
        self.clips = torch.cat(clips) if clips else torch.empty(0, 1, self.config.clip_samples)
        print(f"Loaded {len(self.clips)} clips from {os.path.basename(str(manifest_path))}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        return self.clips[idx]
