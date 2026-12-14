"""Download the FORCE 2020 lithology dataset (about 160 MB) into data/raw.

    python scripts/download_data.py

Source: github.com/bolgebrygg/Force-2020-Machine-Learning-competition (lithology_competition/data).
Licence: CC BY 4.0 (Zenodo record 10.5281/zenodo.4351156); the original well data is from the
Norwegian government under NLOD 2.0. Cite Bormann et al. (2020) when you use it.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master/lithology_competition/data/"
FILES = {
    "train.zip": 91_653_972,
    "leaderboard_test_features.csv": 31_688_732,
    "leaderboard_test_target.csv": 3_694_123,
    "hidden_test.csv": 30_292_497,
}


def download(name: str, size: int, out: Path) -> None:
    target = out / name
    if target.exists() and target.stat().st_size == size:
        print(f"  {name}: already downloaded")
        return
    print(f"  {name}: {size / 1e6:.0f} MB ...", flush=True)
    with urllib.request.urlopen(BASE + name, timeout=120) as response, open(target, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    if target.stat().st_size != size:
        raise RuntimeError(f"{name}: expected {size} bytes, got {target.stat().st_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Downloading FORCE 2020 data into {out}/")
    for name, size in FILES.items():
        download(name, size, out)
    if not (out / "train.csv").exists():
        with zipfile.ZipFile(out / "train.zip") as z:
            z.extract("train.csv", out)
    print("Done: train.csv (98 wells), leaderboard_test_*.csv (10 wells), hidden_test.csv (10 blind wells)")


if __name__ == "__main__":
    main()
