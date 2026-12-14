"""Exploratory comparative analysis of Phishing vs Safe URL features."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.download_dataset import PREPARED_CSV_PATH, prepare_balanced_dataset
from src.feature_extractor import (
    LEXICAL_FEATURE_NAMES,
    extract_features,
    lookup_domain_age_days,
    normalize_url,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
FEATURES_CSV_PATH = DATA_DIR / "extracted_features.csv"
DOMAIN_AGE_SAMPLE_PATH = DATA_DIR / "domain_age_sample.csv"

ANALYSIS_METRICS = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "at_symbol_count",
    "special_char_count",
    "digit_count",
    "has_ip_address",
    "subdomain_count",
    "prefix_suffix_hyphen",
    "suspicious_tld",
    "url_entropy",
    "hostname_entropy",
    "suspicious_keyword_count",
    "brand_impersonation",
    "brand_typosquatting",
]


def build_feature_dataframe(force: bool = False) -> pd.DataFrame:
    """Extract lexical & DSA string features for the prepared dataset."""
    if FEATURES_CSV_PATH.exists() and not force:
        return pd.read_csv(FEATURES_CSV_PATH)

    if not PREPARED_CSV_PATH.exists():
        prepare_balanced_dataset()

    df = pd.read_csv(PREPARED_CSV_PATH)
    print(f"Extracting {len(LEXICAL_FEATURE_NAMES)} features from {len(df)} URLs...")
    records = [extract_features(url, include_domain_age=False) for url in df["url"]]
    feat_df = pd.DataFrame(records)
    feat_df["url"] = df["url"].values
    feat_df["label"] = df["label"].values

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(FEATURES_CSV_PATH, index=False)
    print(f"Saved extracted features to {FEATURES_CSV_PATH}")
    return feat_df


def sample_domain_ages(
    df: pd.DataFrame,
    sample_per_class: int = 25,
    force: bool = False,
) -> pd.DataFrame:
    """Run live WHOIS domain age lookups on a balanced sample of unique hostnames."""
    if DOMAIN_AGE_SAMPLE_PATH.exists() and not force:
        return pd.read_csv(DOMAIN_AGE_SAMPLE_PATH)

    rows: list[tuple[str, int]] = []
    for label_val in (0, 1):
        subset = df[df["label"] == label_val]
        seen_hosts: set[str] = set()
        for url in subset["url"]:
            host = (urlparse(normalize_url(str(url))).hostname or "").lower()
            if host and "." in host and host not in seen_hosts:
                seen_hosts.add(host)
                rows.append((host, label_val))
            if len(seen_hosts) >= sample_per_class:
                break

    print(f"Querying WHOIS domain age for {len(rows)} sampled domains...")
    results: list[dict[str, object]] = []

    def _query(item: tuple[str, int]) -> dict[str, object]:
        host, lbl = item
        age = lookup_domain_age_days(host)
        return {"hostname": host, "label": lbl, "domain_age_days": age}

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_query, item) for item in rows]
        for fut in as_completed(futures):
            results.append(fut.result())

    age_df = pd.DataFrame(results)
    age_df.to_csv(DOMAIN_AGE_SAMPLE_PATH, index=False)
    print(f"Saved WHOIS domain age sample to {DOMAIN_AGE_SAMPLE_PATH}")
    return age_df


def generate_comparison_charts(feat_df: pd.DataFrame, age_df: pd.DataFrame | None) -> None:
    """Create comparative plots for Safe vs Phishing URLs."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = feat_df[feat_df["label"] == 0]
    phish = feat_df[feat_df["label"] == 1]

    # 1. Length, special chars, and entropy comparison (mean +/- bar / distribution)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Phishing vs Safe URLs: Length, Special Characters & Entropy", fontsize=14, fontweight="bold")

    panels = [
        ("url_length", "URL Length (characters)", (0, 200)),
        ("hostname_length", "Hostname Length (characters)", (0, 60)),
        ("special_char_count", "Special Character Count", (0, 30)),
        ("url_entropy", "Shannon Entropy (bits/char)", (2.0, 5.5)),
    ]

    for ax, (col, title, xlim) in zip(axes.flat, panels):
        safe_vals = safe[col].clip(lower=xlim[0], upper=xlim[1])
        phish_vals = phish[col].clip(lower=xlim[0], upper=xlim[1])
        ax.hist(safe_vals, bins=30, alpha=0.6, label=f"Safe (mean={safe[col].mean():.2f})", color="#2ca02c", density=True)
        ax.hist(phish_vals, bins=30, alpha=0.6, label=f"Phishing (mean={phish[col].mean():.2f})", color="#d62728", density=True)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "length_and_entropy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Binary/rate indicators comparison
    rate_features = [
        ("has_ip_address", "IP in URL"),
        ("prefix_suffix_hyphen", "Hyphen in Domain"),
        ("suspicious_tld", "Suspicious TLD"),
        ("brand_impersonation", "Brand Impersonation"),
        ("brand_typosquatting", "Typosquatting"),
        ("is_shortened_url", "URL Shortener"),
    ]
    labels = [lbl for _, lbl in rate_features]
    safe_rates = [safe[col].mean() * 100 for col, _ in rate_features]
    phish_rates = [phish[col].mean() * 100 for col, _ in rate_features]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.5))
    b1 = ax.bar(x - width / 2, safe_rates, width, label="Safe URLs", color="#2ca02c")
    b2 = ax.bar(x + width / 2, phish_rates, width, label="Phishing URLs", color="#d62728")
    ax.set_ylabel("Percentage of URLs (%)")
    ax.set_title("Cybersecurity Indicator Prevalence: Safe vs Phishing URLs", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "security_indicators_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Domain Age Comparison (if valid WHOIS data exists)
    if age_df is not None and not age_df.empty:
        valid_age = age_df[age_df["domain_age_days"] >= 0]
        if not valid_age.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            safe_ages = valid_age[valid_age["label"] == 0]["domain_age_days"] / 365.25
            phish_ages = valid_age[valid_age["label"] == 1]["domain_age_days"] / 365.25
            ax.boxplot([safe_ages.values, phish_ages.values], tick_labels=["Safe Domains", "Phishing Domains"])
            ax.set_ylabel("Domain Age (Years)")
            ax.set_title("WHOIS Domain Age Comparison: Safe vs Phishing (Sampled)", fontsize=13, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(REPORTS_DIR / "domain_age_comparison.png", dpi=150)
            plt.close(fig)


def run_analysis(include_whois: bool = False, force: bool = False) -> dict[str, object]:
    """Run full comparative feature analysis and persist reports and charts."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    feat_df = build_feature_dataframe(force=force)

    safe = feat_df[feat_df["label"] == 0]
    phish = feat_df[feat_df["label"] == 1]

    comparison_rows: list[dict[str, object]] = []
    lines = [
        "=" * 78,
        "PHISHING vs SAFE URL FEATURE ANALYSIS REPORT",
        f"Dataset size: {len(feat_df)} URLs ({len(safe)} Safe, {len(phish)} Phishing)",
        "=" * 78,
        f"{'Feature':<28} {'Safe Mean':>12} {'Phish Mean':>12} {'Safe Med':>10} {'Phish Med':>10}",
        "-" * 78,
    ]

    for col in ANALYSIS_METRICS:
        s_mean = float(safe[col].mean())
        p_mean = float(phish[col].mean())
        s_med = float(safe[col].median())
        p_med = float(phish[col].median())
        comparison_rows.append(
            {
                "feature": col,
                "safe_mean": round(s_mean, 4),
                "phishing_mean": round(p_mean, 4),
                "safe_median": round(s_med, 4),
                "phishing_median": round(p_med, 4),
            }
        )
        lines.append(f"{col:<28} {s_mean:>12.4f} {p_mean:>12.4f} {s_med:>10.2f} {p_med:>10.2f}")

    age_df: pd.DataFrame | None = None
    domain_age_summary: dict[str, object] = {}
    if include_whois or DOMAIN_AGE_SAMPLE_PATH.exists():
        age_df = sample_domain_ages(feat_df, sample_per_class=25, force=include_whois and force)
        valid = age_df[age_df["domain_age_days"] >= 0]
        if not valid.empty:
            s_age = valid[valid["label"] == 0]["domain_age_days"]
            p_age = valid[valid["label"] == 1]["domain_age_days"]
            domain_age_summary = {
                "safe_sampled": int(len(s_age)),
                "phishing_sampled": int(len(p_age)),
                "safe_mean_days": round(float(s_age.mean()), 1) if len(s_age) else None,
                "phishing_mean_days": round(float(p_age.mean()), 1) if len(p_age) else None,
                "safe_median_days": round(float(s_age.median()), 1) if len(s_age) else None,
                "phishing_median_days": round(float(p_age.median()), 1) if len(p_age) else None,
            }
            lines.extend(
                [
                    "-" * 78,
                    "WHOIS DOMAIN AGE SAMPLE COMPARISON (days)",
                    f"  Safe domains (n={domain_age_summary['safe_sampled']}): "
                    f"mean={domain_age_summary['safe_mean_days']} days, median={domain_age_summary['safe_median_days']} days",
                    f"  Phishing domains (n={domain_age_summary['phishing_sampled']}): "
                    f"mean={domain_age_summary['phishing_mean_days']} days, median={domain_age_summary['phishing_median_days']} days",
                ]
            )

    lines.append("=" * 78)
    report_text = "\n".join(lines)
    print(report_text)

    (REPORTS_DIR / "feature_analysis_report.txt").write_text(report_text, encoding="utf-8")

    summary_payload = {
        "total_urls": int(len(feat_df)),
        "safe_count": int(len(safe)),
        "phishing_count": int(len(phish)),
        "comparison": comparison_rows,
        "domain_age_summary": domain_age_summary,
    }
    (REPORTS_DIR / "feature_comparison.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    generate_comparison_charts(feat_df, age_df)
    print(f"\nSaved analysis report and charts to {REPORTS_DIR}")
    return summary_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Phishing vs Safe URL features.")
    parser.add_argument("--whois", action="store_true", help="Sample live WHOIS domain ages.")
    parser.add_argument("--force", action="store_true", help="Recompute extracted features.")
    args = parser.parse_args()
    run_analysis(include_whois=args.whois, force=args.force)
