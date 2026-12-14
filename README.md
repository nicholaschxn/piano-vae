# Discrete Neural Representation Learning for Piano Audio

*TTIC 31220 (Spring 2026)*


Python code for training a neural audio codec (convolutional variational autoencoder with residual vector quantization) on MAESTRO and analyzing what the learned codebooks encode using MAESTRO's aligned MIDI; paper linked <a href="https://nicholaschxn.github.io/assets/pdfs/vae-paper.pdf" target="_blank">here</a>.

## Codebase Structure

### Folders
- `src/pianocodec`: source code 
- `src/pianocodec/analysis`: aligning tokens with MIDI, NMI, etc.
- `scripts`: command line entry
- `notebooks`: demo notebook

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

