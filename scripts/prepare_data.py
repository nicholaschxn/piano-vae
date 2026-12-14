"""Download MAESTRO audio shards and MIDI, extract them, and write manifests.

    python scripts/prepare_data.py --data-dir data            # full train/valid/test
    python scripts/prepare_data.py --data-dir data --small    # one shard per split, for quick runs

Layout produced:
    data/{train,valid,test}/*.wav
    data/midi/*.midi
    data/{train,valid,test}.jsonl
"""

import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from pianocodec.data import write_manifest

AUDIO_URL = "https://zenodo.org/records/14858022/files/{shard}.tar?download=1"
MIDI_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"

SHARDS = {
    "train": [f"maestro_train_{i:06d}" for i in range(5)],
    "valid": ["maestro_valid_000000", "maestro_valid_000001"],
    "test": ["maestro_test_000000", "maestro_test_000001"],
}
SMALL_SHARDS = {"train": ["maestro_train_000001"], "valid": ["maestro_valid_000001"],
                "test": ["maestro_test_000000"]}


def download(url: str, dest: Path):
    if dest.exists():
        print(f"  {dest.name} already downloaded")
        return
    print(f"  downloading {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def extract_wavs(tar_path: Path, out_dir: Path):
    """Extract only .wav members, flattened into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(".wav"):
                member.name = Path(member.name).name   # flatten, and prevents path traversal
                tar.extract(member, out_dir)


def extract_midi(zip_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith((".midi", ".mid")):
                (out_dir / Path(name).name).write_bytes(zf.read(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--small", action="store_true", help="one shard per split")
    parser.add_argument("--skip-midi", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()

    archive_dir = args.data_dir / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    shards = SMALL_SHARDS if args.small else SHARDS

    for split in args.splits:
        print(f"[{split}]")
        for shard in shards[split]:
            tar_path = archive_dir / f"{shard}.tar"
            download(AUDIO_URL.format(shard=shard), tar_path)
            extract_wavs(tar_path, args.data_dir / split)
            if not args.keep_archives:
                tar_path.unlink()
        skipped = write_manifest(args.data_dir / split, args.data_dir / f"{split}.jsonl")
        n = sum(1 for _ in open(args.data_dir / f"{split}.jsonl"))
        print(f"  {n} files in manifest ({skipped} unreadable files skipped)")

        overlap = {p.name for p in (args.data_dir / split).glob("*.wav")}
        for other in args.splits:
            if other < split and (args.data_dir / other).exists():
                shared = overlap & {p.name for p in (args.data_dir / other).glob("*.wav")}
                if shared:
                    print(f"  WARNING: {len(shared)} files appear in both {other} and {split}")

    if not args.skip_midi:
        print("[midi]")
        zip_path = archive_dir / "maestro-v3.0.0-midi.zip"
        download(MIDI_URL, zip_path)
        extract_midi(zip_path, args.data_dir / "midi")
        if not args.keep_archives:
            zip_path.unlink()


if __name__ == "__main__":
    main()
