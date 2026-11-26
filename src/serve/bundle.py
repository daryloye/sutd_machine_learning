"""Copy only the files the API needs into dist/models/<track>, for the Docker image.

models/ holds every trained model (about 190 MB, mostly random forests). The API
only loads manifest.json, the best regressor and the best classifier, so the
image ships those and nothing else.

Usage:
    python -m src.serve.bundle                      # all three tracks that exist
    python -m src.serve.bundle --track maths        # one track
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.utils import get_logger, read_json

log = get_logger("bundle")

# track name -> folder written by `make all`, `make common` and `make science`
TRACKS = {"maths": "models", "common": "models/common", "science": "models/science_2025"}


def bundle(src: Path, dst: Path) -> list[str]:
    manifest = read_json(src / "manifest.json")
    files = ["manifest.json",
             f"reg_{manifest['best_regressor']}.joblib",
             f"clf_{manifest['best_classifier']}.joblib"]
    missing = [f for f in files if not (src / f).exists()]
    if missing:
        raise FileNotFoundError(f"{src} is missing {missing}; train that track first")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in files:
        shutil.copy2(src / f, dst / f)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=sorted(TRACKS), action="append",
                        help="track to bundle (repeatable); default: every track that has been trained")
    parser.add_argument("--out", default="dist/models")
    args = parser.parse_args()

    tracks = args.track or [t for t, d in TRACKS.items() if (Path(d) / "manifest.json").exists()]
    if not tracks:
        raise SystemExit("No trained models found. Run `make all` first.")
    for t in tracks:
        files = bundle(Path(TRACKS[t]), Path(args.out) / t)
        size = sum((Path(args.out) / t / f).stat().st_size for f in files) / 1e6
        log.info("%s: %s (%.1f MB)", t, ", ".join(files), size)


if __name__ == "__main__":
    main()
