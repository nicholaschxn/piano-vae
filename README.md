# Piano RVQ Codec

This project contains Python code for training a neural audio codec (convolutional variational autoencoder with residual vector quantization) on MAESTRO and analyzing what the learned codebooks encode using MAESTRO's aligned MIDI.

## Codebase Structure

### Folders
- `src/pianocodec`: source code 
- `src/pianocodec/analysis`: aligning tokens with MIDI, NMI, etc.
- `scripts`: command line entry
- `notebooks`: demo notebook (reconstruction, listening, decoding with fewer codebooks).

### Code
- `scripts/prepare_data.py`: prepare MAESTRO data
- `scripts/train.py`: model training
- `scripts/evaluate.py`: model evaluation
- `scripts/analyze.py`: analyze codebook

## Usage

Run `pip install -e .` from the repository folder.

```bash
python scripts/prepare_data.py --data-dir data 
python scripts/train.py --data-dir data --out checkpoints/rvq8
python scripts/evaluate.py --checkpoint checkpoints/rvq8/best_sisnr.pt --data-dir data --opus
python scripts/analyze.py --checkpoint checkpoints/rvq8/best_sisnr.pt --data-dir data --out results
```

## Results

On the MAESTRO test set (4-second clips), the default model (8 codebooks × 512 entries, 144 kbps) reaches 33.0 dB SI-SNR, against 36.5 dB for Opus at the same bitrate.

## Training notes

- The loss is `-SI-SNR + multi-resolution mel-STFT loss + commitment loss`. Waveform L1 is logged but not optimized.
- The encoder downsamples by 8 (strides `[2, 2, 2]`), so 16 kHz audio becomes 2,000 latent frames/s. Bitrate is `num_quantizers × log2(codebook_size) × 2000`.
- `MaestroClips` loads every clip into RAM up front. This avoids I/O stalls on Colab but needs a few GB for the full training split.
- Audio is converted to mono, resampled to 16 kHz, and peak-normalized per file. Files are cut into non-overlapping 4-second clips, and clips are encoded independently.
- Early stopping and LR halving both track validation SI-SNR. `best_sisnr.pt`, `best_mel.pt` and `last.pt` are written to the output folder.
- `--num-quantizers 1` trains a plain single-codebook VQ-VAE.
- The model uses the legacy `torch.nn.utils.weight_norm` so that checkpoints from the original notebooks load without remapping keys.

## Analysis notes

- `build_token_table` samples one latent frame every 100 ms and records the tokens for all codebooks, the MIDI state at that instant (held keys, last onset velocity, sustain pedal, polyphony, time since last onset), and RMS over a 50 ms window.
- Pitch features are computed on a table with one row per (frame, sounding key), so frames with more held keys contribute more rows.
- Mutual information with 512-way token labels is biased upward on finite samples. Compare scores against `shuffled_nmi_baseline`.