"""Download Kaggle transaction datasets using KAGGLE_API_TOKEN from .env.

Datasets:
  india  Credit card spending habits in India (~0.3 MB) -> data/raw/india_spending/
  ibm    IBM/TabFormer 24M synthetic transactions (~2.4 GB unzipped) -> data/raw/ibm/

Usage:
  python scripts/fetch_kaggle.py              # both
  python scripts/fetch_kaggle.py --only ibm
"""
import argparse
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "india": ("thedevastator/analyzing-credit-card-spending-habits-in-india", "india_spending"),
    "ibm": ("ealtman2019/credit-card-transactions", "ibm"),
}


def token():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("KAGGLE_API_TOKEN=") and line.split("=", 1)[1].strip():
            return line.split("=", 1)[1].strip()
    raise SystemExit("KAGGLE_API_TOKEN missing in .env — create one at https://www.kaggle.com/settings/api")


def fetch(name):
    ref, folder = DATASETS[name]
    dest = ROOT / "data" / "raw" / folder
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "dataset.zip"

    print(f"[{name}] downloading {ref} ...")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
    with requests.get(url, headers={"Authorization": f"Bearer {token()}"}, stream=True, timeout=120) as r:
        r.raise_for_status()
        done = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if done % (100 << 20) < (1 << 20):
                    print(f"  {done >> 20} MB...")
    print(f"  downloaded {zip_path.stat().st_size >> 20} MB, extracting...")

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    zip_path.unlink()
    for f in sorted(dest.iterdir()):
        print(f"  {f.relative_to(ROOT)} ({f.stat().st_size >> 20} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=DATASETS)
    args = ap.parse_args()
    for name in ([args.only] if args.only else DATASETS):
        fetch(name)
    print("done.")
