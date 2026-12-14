"""Evaluate a checkpoint on the test set, report codebook utilization, and optionally compare to Opus.

    python scripts/evaluate.py --checkpoint checkpoints/rvq8/best_sisnr.pt --data-dir data --opus
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pianocodec.data import MaestroClips
from pianocodec.evaluate import codebook_usage, evaluate, opus_baseline, perplexity
from pianocodec.losses import build_mel_loss
from pianocodec.model import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--opus", action="store_true", help="also score Opus at the same bitrate (needs ffmpeg)")
    parser.add_argument("--out", type=Path, default=None, help="write metrics as JSON here")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    config = model.config
    print(f"Loaded {args.checkpoint} (epoch {ckpt.get('epoch', '?')}), "
          f"{sum(p.numel() for p in model.parameters()):,} parameters, {config.bitrate_kbps:.0f} kbps")

    manifest = args.data_dir / f"{args.split}.jsonl"
    dataset = MaestroClips(manifest, config)
    loader = DataLoader(dataset, batch_size=config.batch_size)
    metrics = evaluate(model, loader, build_mel_loss(config, device), device)
    print(f"{args.split}: SI-SNR {metrics['sisnr']:.2f} dB | mel {metrics['mel']:.4f} | L1 {metrics['l1']:.4f}")

    counts = codebook_usage(model, dataset, device)
    metrics["codebooks"] = []
    print("\nCodebook  used/size  perplexity")
    for q, c in enumerate(counts):
        used, ppl = int((c > 0).sum()), perplexity(c)
        metrics["codebooks"].append({"codebook": q, "used": used, "perplexity": ppl})
        print(f"{q:>8}  {used:>4}/{config.codebook_size}  {ppl:>10.1f}")

    if args.opus:
        metrics["opus_sisnr"] = opus_baseline(manifest, config)
        print(f"\nOpus @ {config.bitrate_kbps:.0f} kbps: SI-SNR {metrics['opus_sisnr']:.2f} dB")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
