"""Download and prepare Phishing URL datasets (Kaggle Phishing Site URLs + UCI PhiUSIIL)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

UCI_PHIUSIIL_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)
KAGGLE_PHISHING_MIRROR_URL = (
    "https://raw.githubusercontent.com/73Simeon/phishing-ml/master/phishing_site_urls.csv"
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_UCI_CSV_PATH = DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
RAW_KAGGLE_CSV_PATH = DATA_DIR / "kaggle_phishing_urls.csv"
PREPARED_CSV_PATH = DATA_DIR / "phishing_urls.csv"


def download_datasets(force: bool = False) -> None:
    """Download UCI PhiUSIIL and Kaggle Phishing Site URLs datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_UCI_CSV_PATH.exists() or force:
        print(f"Downloading UCI PhiUSIIL dataset from:\n  {UCI_PHIUSIIL_ZIP_URL}")
        resp = requests.get(UCI_PHIUSIIL_ZIP_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_members:
                raise RuntimeError(f"No CSV found inside zip: {zf.namelist()}")
            with zf.open(csv_members[0]) as src_file, open(RAW_UCI_CSV_PATH, "wb") as dst_file:
                dst_file.write(src_file.read())
        print(f"Saved UCI dataset to {RAW_UCI_CSV_PATH}")
    else:
        print(f"Found existing UCI dataset at {RAW_UCI_CSV_PATH}")

    if not RAW_KAGGLE_CSV_PATH.exists() or force:
        print(f"Downloading Kaggle Phishing Site URLs from:\n  {KAGGLE_PHISHING_MIRROR_URL}")
        resp = requests.get(KAGGLE_PHISHING_MIRROR_URL, timeout=120)
        resp.raise_for_status()
        RAW_KAGGLE_CSV_PATH.write_bytes(resp.content)
        print(f"Saved Kaggle dataset to {RAW_KAGGLE_CSV_PATH}")
    else:
        print(f"Found existing Kaggle dataset at {RAW_KAGGLE_CSV_PATH}")


def _is_clean_url(url: str) -> bool:
    return bool(url) and url.isascii() and " " not in url and "." in url and len(url) > 4


def _load_kaggle_subset(n_per_class: int, random_state: int) -> pd.DataFrame:
    df = pd.read_csv(RAW_KAGGLE_CSV_PATH).dropna()
    df["URL"] = df["URL"].astype(str).str.strip()
    df = df[df["URL"].map(_is_clean_url)]
    df["url"] = df["URL"].str.replace(r"^https?://", "", regex=True)

    safe = df[df["Label"] == "good"][["url"]].drop_duplicates(subset=["url"])
    safe["label"] = 0
    safe["source"] = "Kaggle_Phishing_URLs"

    phish = df[df["Label"] == "bad"][["url"]].drop_duplicates(subset=["url"])
    phish["label"] = 1
    phish["source"] = "Kaggle_Phishing_URLs"

    n_each = min(n_per_class, len(safe), len(phish))
    return pd.concat(
        [
            safe.sample(n=n_each, random_state=random_state),
            phish.sample(n=n_each, random_state=random_state),
        ],
        ignore_index=True,
    )


def _load_uci_subset(n_per_class: int, random_state: int) -> pd.DataFrame:
    df = pd.read_csv(RAW_UCI_CSV_PATH)
    url_col = "URL" if "URL" in df.columns else "url"
    label_col = "label" if "label" in df.columns else "Label"

    if "IsHTTPS" in df.columns:
        https_by_label = df.groupby(label_col)["IsHTTPS"].mean().to_dict()
        legit_raw_label = max(https_by_label, key=https_by_label.get)
    else:
        legit_raw_label = 1

    clean = pd.DataFrame(
        {
            "url": df[url_col].astype(str).str.strip().str.replace(r"^https?://", "", regex=True),
            "label": (df[label_col] != legit_raw_label).astype(int),
            "source": "UCI_PhiUSIIL",
        }
    ).dropna()
    clean = clean[clean["url"].map(_is_clean_url)].drop_duplicates(subset=["url"])

    safe = clean[clean["label"] == 0]
    phish = clean[clean["label"] == 1]
    n_each = min(n_per_class, len(safe), len(phish))
    return pd.concat(
        [
            safe.sample(n=n_each, random_state=random_state),
            phish.sample(n=n_each, random_state=random_state),
        ],
        ignore_index=True,
    )


def prepare_balanced_dataset(
    sample_per_class: int = 20000,
    random_state: int = 42,
) -> Path:
    """Combine Kaggle Phishing Site URLs (75%) + UCI PhiUSIIL (25%) into a balanced dataset.

    Labels:
      0 = safe (legitimate)
      1 = phishing
    """
    download_datasets(force=False)

    kaggle_each = int(sample_per_class * 0.75)
    uci_each = sample_per_class - kaggle_each

    kaggle_part = _load_kaggle_subset(kaggle_each, random_state)
    uci_part = _load_uci_subset(uci_each, random_state)

    combined = (
        pd.concat([kaggle_part, uci_part], ignore_index=True)
        .drop_duplicates(subset=["url"])
        .reset_index(drop=True)
    )

    safe_df = combined[combined["label"] == 0]
    phish_df = combined[combined["label"] == 1]
    n_final = min(len(safe_df), len(phish_df))

    balanced = (
        pd.concat(
            [
                safe_df.sample(n=n_final, random_state=random_state),
                phish_df.sample(n=n_final, random_state=random_state),
            ],
            ignore_index=True,
        )
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    balanced.to_csv(PREPARED_CSV_PATH, index=False)
    print(
        f"Prepared balanced combined dataset: {len(balanced)} rows "
        f"({n_final} safe, {n_final} phishing)"
    )
    print("Source breakdown:")
    print(balanced.groupby(["source", "label"]).size())
    print(f"Saved to {PREPARED_CSV_PATH}")
    return PREPARED_CSV_PATH


if __name__ == "__main__":
    download_datasets()
    prepare_balanced_dataset()
