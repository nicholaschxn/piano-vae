"""Train the codec.

    python scripts/train.py --data-dir data --out checkpoints/rvq8
    python scripts/train.py --data-dir data --out checkpoints/vq --num-quantizers 1
"""

import argparse
from pathlib import Path

from pianocodec import Config
from pianocodec.data import MaestroClips
from pianocodec.train import train


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/run"))
    parser.add_argument("--epochs", type=int, default=defaults.num_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--num-quantizers", type=int, default=defaults.num_quantizers)
    parser.add_argument("--codebook-size", type=int, default=defaults.codebook_size)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args()

    config = Config(num_epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
                    num_quantizers=args.num_quantizers, codebook_size=args.codebook_size, seed=args.seed)
    train_ds = MaestroClips(args.data_dir / "train.jsonl", config)
    valid_ds = MaestroClips(args.data_dir / "valid.jsonl", config)
    train(config, train_ds, valid_ds, args.out)


if __name__ == "__main__":
    main()
