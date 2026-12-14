# Piano RVQ Codec

A neural audio codec for solo piano, trained from scratch on [MAESTRO](https://magenta.tensorflow.org/datasets/maestro), plus an interpretability study of what its discrete codes represent.

The model compresses 16 kHz piano audio into 8 parallel streams of discrete tokens at 144 kbps using a convolutional encoder/decoder and residual vector quantization (RVQ), in the style of [SoundStream](https://arxiv.org/abs/2107.03312) and [EnCodec](https://arxiv.org/abs/2210.13438). Because MAESTRO pairs every recording with note-level MIDI captured from the performance, the codes can be compared against ground truth for pitch, velocity, pedalling, and note timing, which lets us ask what each RVQ stage actually learns.

*Course project for TTIC 31220 (Spring 2026). <!-- TODO: add collaborators / link to report -->*

## Results

Held-out MAESTRO test set, 6,997 four-second clips:

| Codec | Bitrate | SI-SNR (dB) ↑ | Mel-STFT loss ↓ |
|---|---|---|---|
| **This model** (8 × 512-entry RVQ) | 144 kbps | **33.0** | 0.256 |
| Opus | 144 kbps | 36.5 | — |

The codec gets within 3.5 dB of Opus at the same bitrate with a compact, fully convolutional model trained on Colab (best checkpoint at epoch 15). (The Opus figure was computed per file in the original experiments; `scripts/evaluate.py --opus` now scores Opus on exactly the same 4-second clips as the model.)

Codebook utilization on the test set:

| RVQ stage | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Codes used (of 512) | 327 | 504 | 511 | 512 | 512 | 512 | 512 | 512 |
| Perplexity | 144 | 291 | 227 | 273 | 279 | 281 | 289 | 298 |

The first stage (codebook 0) is the least evenly used: about a third of its codes are never selected, even with dead-code replacement enabled. The later stages, which model progressively finer residuals, use nearly the whole codebook.

<!-- TODO: link 2-3 audio samples (original vs reconstruction), e.g. hosted on GitHub Pages or in a release -->

## What do the codes encode?

Latent frames (one every 0.5 ms, sampled every 100 ms) are aligned with the MIDI state at that instant: which keys are held, the velocity of the most recent note, sustain pedal, polyphony, and time since the last onset, alongside the local RMS energy of the audio. `scripts/analyze.py` builds this frame-level table for every codebook and reports normalized mutual information between tokens and each attribute, plus per-token heatmaps.

![Token usage by velocity, codebook 0](assets/velocity_token_usage_cb0.png)

In codebook 0, quiet passages (pp–mp) are covered by a handful of very frequent tokens, while loud passages are spread across a much wider set of roughly 300 tokens, and the remaining codes are essentially unused. Token choice in the coarsest RVQ stage is therefore strongly tied to dynamics. The equivalent pitch-class heatmap for the last stage (codebook 7) shows no comparable structure, consistent with later stages encoding fine residual detail rather than musical attributes.

<!-- TODO: add the NMI table from results/nmi.csv and 1-2 sentences on which features each stage captures -->

## Model

```
waveform (1 × T, 16 kHz)
  └─ Conv1d(1→32, k=7) → ELU
  └─ 3 × [ResidualUnit → strided Conv1d]   channels 32→64→128→256, total stride 8
  └─ Conv1d(256→128, k=7)                  latent: 128-d at 2,000 frames/s
  └─ Residual VQ: 8 stages × 512 codes     8 × 9 bits × 2,000 Hz = 144 kbps
  └─ Decoder mirrors the encoder with transposed convs, Tanh output
```

Training objective: `−SI-SNR + multi-resolution mel-STFT loss + commitment loss`, with Adam (lr 1.5e-4, β = (0.5, 0.9)), gradient clipping, LR halving on SI-SNR plateaus, and early stopping. Weight normalization throughout.

Design choices and where they come from: 16 kHz mono audio follows Dieleman et al. ([2018](https://arxiv.org/abs/1806.10474)) on piano generation; the residual-unit encoder/decoder, EMA codebook updates (decay 0.99), Adam betas, and multi-scale mel loss follow EnCodec; k-means codebook initialization follows SoundStream; and the 0.25 commitment weight follows the original [VQ-VAE](https://arxiv.org/abs/1711.00937). <!-- TODO: one sentence on why SI-SNR replaced waveform L1 in the loss, if you compared them --> Setting `--num-quantizers 1` trains a plain single-codebook VQ-VAE, which was the first baseline.

## Repository layout

```
src/pianocodec/
  config.py           hyperparameters and derived quantities (frame rate, bitrate)
  model.py            encoder, decoder, RVQ codec, checkpoint I/O
  losses.py           SI-SNR and multi-resolution mel-STFT loss
  data.py             audio loading, manifests, in-memory clip dataset
  train.py            training loop
  evaluate.py         metrics, full-file reconstruction, codebook usage, Opus baseline
  analysis/
    midi_features.py  align tokens with MIDI ground truth
    information.py    mutual information and usage correlations
    plots.py          heatmaps, usage distributions, UMAP / t-SNE
scripts/              prepare_data.py, train.py, evaluate.py, analyze.py
notebooks/demo.ipynb  Colab demo: reconstruct, listen, decode with fewer codebooks
```

## Usage

```bash
pip install -e ".[analysis]"

# Download MAESTRO audio and MIDI, write manifests (add --small for one shard per split)
python scripts/prepare_data.py --data-dir data

python scripts/train.py --data-dir data --out checkpoints/rvq8
python scripts/evaluate.py --checkpoint checkpoints/rvq8/best_sisnr.pt --data-dir data --opus
python scripts/analyze.py --checkpoint checkpoints/rvq8/best_sisnr.pt --data-dir data --out results
```

Training holds all clips in RAM (a few GB for the full training split at 16 kHz) to avoid I/O stalls on Colab. Pretrained weights: <!-- TODO: link checkpoint (e.g. GitHub release or Hugging Face) -->.

## Limitations

Audio is peak-normalized per file and mono at 16 kHz, so this is not a drop-in general-purpose codec. Clips are encoded independently in 4-second windows, so full-length reconstructions may show artifacts at clip boundaries. The model was trained and evaluated only on MAESTRO's recording conditions (Yamaha Disklavier performances), so quality on other pianos and rooms is untested. Mutual information with 512-way token labels is biased upward on finite samples, so the analysis reports a shuffled-token chance level alongside the scores.
