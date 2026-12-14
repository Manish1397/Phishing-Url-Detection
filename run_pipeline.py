"""End-to-end runner for dataset download, feature analysis, and model training."""

from __future__ import annotations

import argparse

from src.analyze_features import run_analysis
from src.download_dataset import download_datasets, prepare_balanced_dataset
from src.train_model import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phishing URL Detection pipeline.")
    parser.add_argument(
        "--sample-per-class",
        type=int,
        default=20000,
        help="Number of Safe and Phishing URLs to sample for training/analysis (default: 20000).",
    )
    parser.add_argument(
        "--whois",
        action="store_true",
        help="Also query live WHOIS domain ages for a balanced sample during analysis.",
    )
    args = parser.parse_args()

    print("[1/3] Downloading & preparing Phishing URL Datasets (UCI + CIC/PhishTank)...")
    download_datasets()
    prepare_balanced_dataset(sample_per_class=args.sample_per_class)

    print("\n[2/3] Running comparative feature analysis (Safe vs Phishing)...")
    run_analysis(include_whois=args.whois, force=True)

    print("\n[3/3] Training classifiers and generating accuracy report...")
    train_and_evaluate()

    print("\nPipeline complete! Start the web app with: python app.py")


if __name__ == "__main__":
    main()
