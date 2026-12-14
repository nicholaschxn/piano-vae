"""Probe what each RVQ codebook encodes using MAESTRO's aligned MIDI.

    python scripts/analyze.py --checkpoint checkpoints/rvq8/best_sisnr.pt --data-dir data --out results

Writes nmi.csv, the frame-level token table (token_table.pkl), and figures.
"""

import argparse
from pathlib import Path

import torch

from pianocodec.analysis import plots
from pianocodec.analysis.information import (explode_pitches, feature_nmi, shuffled_nmi_baseline,
                                             usage_feature_correlation)
from pianocodec.analysis.midi_features import build_token_table, match_audio_midi
from pianocodec.data import MaestroClips
from pianocodec.evaluate import codebook_usage
from pianocodec.model import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--codebooks", type=int, nargs="+", default=[0, 7],
                        help="codebooks to draw detailed figures for")
    parser.add_argument("--no-embeddings", action="store_true", help="skip UMAP/t-SNE")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, device)
    config = model.config

    dataset = MaestroClips(args.data_dir / f"{args.split}.jsonl", config)
    usage = codebook_usage(model, dataset, device)
    del dataset

    pairs = match_audio_midi(args.data_dir / args.split, args.data_dir / "midi")
    print(f"Building token table from {len(pairs)} audio/MIDI pairs...")
    table = build_token_table(model, pairs, device)
    table.to_pickle(args.out / "token_table.pkl")
    print(f"{len(table):,} frames")

    nmi = feature_nmi(table, config.num_quantizers)
    nmi.to_csv(args.out / "nmi.csv")
    print("\nNormalized mutual information (token vs feature):")
    print(nmi.round(4).to_string())
    print(f"Chance level (shuffled codebook-0 tokens vs RMS): {shuffled_nmi_baseline(table, 0, 'rms'):.4f}")

    pitched = explode_pitches(table)
    for q in args.codebooks:
        usage_feature_correlation(table, q, usage[q]).to_csv(args.out / f"usage_corr_cb{q}.csv")
        figs = {
            f"usage_cb{q}": plots.usage_distribution(usage[q], f"Codebook {q} token usage"),
            f"velocity_cb{q}": plots.token_condition_heatmap(table, q, "velocity", plots.VELOCITY_BINS, usage[q]),
            f"rms_cb{q}": plots.token_condition_heatmap(table, q, "rms", plots.RMS_BINS, usage[q],
                                                        only_sounding=False),
            f"onset_cb{q}": plots.token_condition_heatmap(table, q, "time_since_last_note",
                                                          plots.ONSET_BINS, usage[q]),
            f"pitch_class_cb{q}": plots.pitch_class_heatmap(pitched, q, usage[q]),
        }
        if not args.no_embeddings:
            vectors = model.codebook(q).cpu().numpy()
            for method in ("umap", "tsne"):
                emb = plots.embed_codebook(vectors, method)
                figs[f"{method}_cb{q}"] = plots.codebook_embedding(emb, usage[q], f"{method.upper()} of codebook {q}")
        for name, fig in figs.items():
            fig.savefig(args.out / f"{name}.png", dpi=150, bbox_inches="tight")
    print(f"\nWrote results to {args.out}/")


if __name__ == "__main__":
    main()
