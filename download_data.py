#!/usr/bin/env python3
"""
Download UCI Online Retail, Amazon (Beauty 5-core + metadata), and optionally RetailRocket.
Saves files into a `data/` directory (or DATA_DIR) for use with main_colab.py.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


# Default: project directory or env
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", SCRIPT_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# URLs (Stanford SNAP, UCI)
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
# SNAP Amazon (Beauty 5-core + metadata)
AMAZON_REVIEWS_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz"
AMAZON_META_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz"
# UCI alternate (some mirrors use different paths)
UCI_ALT_URL = "https://cdn.uci-ics-mlr-prod.aws.uci.edu/352/online+retail.zip"


def download(url: str, dest: Path, desc: str = "") -> bool:
    print(f"Downloading {desc or url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        print(f"  -> {dest}")
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False


def download_uci(data_dir: Path) -> bool:
    """Download UCI Online Retail and save as CSV."""
    zip_path = data_dir / "online_retail.zip"
    if not zip_path.exists():
        if not download(UCI_ZIP_URL, zip_path, "UCI Online Retail (zip)"):
            if not download(UCI_ALT_URL, zip_path, "UCI Online Retail (alt)"):
                return False
    out_csv = data_dir / "Online_Retail.csv"
    if out_csv.exists():
        print("UCI: CSV already exists, skipping.")
        return True
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            names = z.namelist()
            xlsx = [n for n in names if n.lower().endswith(".xlsx")]
            csv_in_zip = [n for n in names if n.lower().endswith(".csv")]
            if xlsx:
                import pandas as pd
                with z.open(xlsx[0]) as f:
                    df = pd.read_excel(io.BytesIO(f.read()))
                df.to_csv(out_csv, index=False)
                print(f"UCI: Converted {xlsx[0]} -> {out_csv}")
            elif csv_in_zip:
                with z.open(csv_in_zip[0]) as fin, open(out_csv, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
                print(f"UCI: Extracted {csv_in_zip[0]} -> {out_csv}")
            else:
                print("UCI: No xlsx/csv found in zip.")
                return False
        return True
    except Exception as e:
        print(f"UCI extract failed: {e}")
        return False


def download_amazon(data_dir: Path) -> bool:
    """Download Amazon Beauty 5-core reviews + metadata, write reviews.csv and metadata.csv."""
    reviews_gz = data_dir / "reviews_Beauty_5.json.gz"
    meta_gz = data_dir / "meta_Beauty.json.gz"
    if not reviews_gz.exists():
        if not download(AMAZON_REVIEWS_URL, reviews_gz, "Amazon Beauty reviews"):
            return False
    if not meta_gz.exists():
        if not download(AMAZON_META_URL, meta_gz, "Amazon Beauty metadata"):
            return False
    reviews_csv = data_dir / "reviews.csv"
    metadata_csv = data_dir / "metadata.csv"
    if reviews_csv.exists() and metadata_csv.exists():
        print("Amazon: CSVs already exist, skipping.")
        return True
    try:
        rows = []
        with gzip.open(reviews_gz, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    rows.append({
                        "reviewerID": d.get("reviewerID", ""),
                        "asin": d.get("asin", ""),
                        "unixReviewTime": d.get("unixReviewTime", 0),
                        "overall": d.get("overall", 0),
                    })
                except json.JSONDecodeError:
                    continue
        import pandas as pd
        df_rev = pd.DataFrame(rows)
        df_rev = df_rev.rename(columns={"reviewerID": "user_id", "asin": "item_id", "unixReviewTime": "timestamp"})
        df_rev = df_rev[["user_id", "item_id", "timestamp"]].drop_duplicates(subset=["user_id", "item_id"])
        df_rev.to_csv(reviews_csv, index=False)
        print(f"Amazon: Wrote {reviews_csv} ({len(df_rev)} rows)")
        import ast
        price_by_asin = {}
        with gzip.open(meta_gz, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = ast.literal_eval(line)  # McAuley files use Python dict literal
                except (SyntaxError, ValueError):
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                asin = d.get("asin", "")
                if not asin:
                    continue
                price = d.get("price")
                if price is not None:
                    try:
                        p = float(price)
                        if 0 < p < 1e6:
                            price_by_asin[asin] = p
                    except (TypeError, ValueError):
                        pass
                if asin not in price_by_asin:
                    price_by_asin[asin] = 1.0
        # Ensure every item in reviews has a price (default 1.0)
        for asin in df_rev["item_id"].unique():
            if asin not in price_by_asin:
                price_by_asin[asin] = 1.0
        df_meta = pd.DataFrame([{"asin": a, "price": p} for a, p in price_by_asin.items()])
        df_meta.to_csv(metadata_csv, index=False)
        print(f"Amazon: Wrote {metadata_csv} ({len(df_meta)} rows)")
        return True
    except Exception as e:
        print(f"Amazon convert failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# RetailRocket subfolder under data (Kaggle often unzips to "archive (3)" or "archive(3)")
RETAILROCKET_SUBDIR = "archive (3)"  # or "archive(3)" depending on extract


def download_retailrocket(data_dir: Path) -> bool:
    """Download RetailRocket via Kaggle API if available; else print instructions.
    Looks for events.csv in data_dir/archive(3)/ or data_dir/archive (3)/ or data_dir/."""
    for sub in ("archive(3)", "archive (3)", ""):
        events_path = (data_dir / sub / "events.csv") if sub else (data_dir / "events.csv")
        if events_path.exists():
            print("RetailRocket: events.csv already exists at", events_path)
            return True
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "kaggle", "datasets", "download",
                "-d", "retailrocket/ecommerce-dataset",
                "-p", str(data_dir),
                "--unzip",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            # Kaggle often unzips to archive (3)/ or similar; find events.csv
            archive_dir = data_dir / RETAILROCKET_SUBDIR
            archive_dir.mkdir(parents=True, exist_ok=True)
            for p in data_dir.rglob("events*.csv"):
                if p.name.lower().startswith("events"):
                    dest = archive_dir / "events.csv"
                    if p.resolve() != dest.resolve():
                        shutil.copy2(str(p), str(dest))
                    print("RetailRocket:", dest)
                    return True
            if (data_dir / "events.csv").exists():
                return True
        print("Kaggle API failed or dataset structure changed.")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"Kaggle download error: {e}")
    print(
        "RetailRocket: Download manually from https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset\n"
        "  Unzip and place 'events.csv' in:\n  " + str(data_dir / RETAILROCKET_SUBDIR)
    )
    return False


def main():
    import argparse
    p = argparse.ArgumentParser(description="Download datasets for revenue-aware recsys")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Output data directory")
    p.add_argument("--uci", action="store_true", default=True, help="Download UCI Online Retail")
    p.add_argument("--no-uci", action="store_false", dest="uci")
    p.add_argument("--amazon", action="store_true", default=True, help="Download Amazon Beauty")
    p.add_argument("--no-amazon", action="store_false", dest="amazon")
    p.add_argument("--retailrocket", action="store_true", default=True, help="Try RetailRocket (Kaggle)")
    p.add_argument("--no-retailrocket", action="store_false", dest="retailrocket")
    args = p.parse_args()
    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    if args.uci:
        ok = download_uci(data_dir) and ok
    if args.amazon:
        ok = download_amazon(data_dir) and ok
    if args.retailrocket:
        ok = download_retailrocket(data_dir) and ok
    print(f"Data directory: {data_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
