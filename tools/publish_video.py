"""Put a flight's side-by-side and stacked videos in their own numbered folder: video/NN-<label>/{horizontal,vertical}.mp4.

NN is the next free version number (01, 02, ...), so every run keeps its own folder with exactly these two videos.
"""
import argparse
from pathlib import Path
import re
import shutil


def next_version(folder):
    used = [int(m[1]) for p in folder.iterdir() if p.is_dir() and (m := re.match(r"(\d+)-", p.name))]
    return max(used, default=0) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("horizontal", type=Path, help="side-by-side video")
    parser.add_argument("vertical", type=Path, help="stacked video")
    parser.add_argument("label", help="short name of this version, for example teacher-mask-detector")
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[1] / "video")
    args = parser.parse_args()
    for source in (args.horizontal, args.vertical):
        if not source.is_file() or source.stat().st_size < 10_000:
            raise SystemExit(f"{source} is missing or empty, so no video folder was created.")
    args.folder.mkdir(parents=True, exist_ok=True)
    target = args.folder / f"{next_version(args.folder):02d}-{args.label}"
    target.mkdir()
    shutil.copy2(args.horizontal, target / "horizontal.mp4")
    shutil.copy2(args.vertical, target / "vertical.mp4")
    print(target)


if __name__ == "__main__":
    main()
