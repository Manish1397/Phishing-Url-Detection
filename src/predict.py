"""Predict whether a URL is Safe or Phishing with feature breakdown and WHOIS domain age."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.feature_extractor import (
    LEXICAL_FEATURE_NAMES,
    explain_url_risk,
    extract_features,
    strip_scheme,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "phishing_detector.pkl"


@lru_cache(maxsize=1)
def load_model_bundle() -> dict[str, Any]:
    """Load the trained classifier bundle from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'python -m src.train_model' first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def _calibrate_with_domain_age(phish_prob: float, feats: dict[str, Any]) -> float:
    """Apply principled log-odds adjustment using live WHOIS domain age and structural safety."""
    domain_age = feats.get("domain_age_days", -1)
    if not isinstance(domain_age, int) or domain_age < 0:
        return phish_prob

    p = min(max(phish_prob, 1e-4), 1.0 - 1e-4)
    logit = math.log(p / (1.0 - p))

    has_red_flag = any(
        [
            feats.get("has_ip_address", 0) == 1,
            feats.get("at_symbol_count", 0) > 0,
            feats.get("brand_impersonation", 0) == 1,
            feats.get("brand_typosquatting", 0) == 1,
            feats.get("suspicious_tld", 0) == 1,
            feats.get("has_punycode", 0) == 1,
            feats.get("is_shortened_url", 0) == 1,
        ]
    )

    if domain_age < 90:
        logit += 1.8
    elif domain_age >= 1825 and feats.get("uses_https", 0) == 1 and not has_red_flag:
        # Established 5+ year HTTPS domain with no lexical impersonation/IP/TLD red flags
        logit -= 4.2

    calibrated = 1.0 / (1.0 + math.exp(-logit))
    return float(calibrated)


def predict_url(url: str, check_whois: bool = True) -> dict[str, Any]:
    """Classify a URL as 'safe' or 'phishing' with confidence and risk explanations."""
    bundle = load_model_bundle()
    model = bundle["model"]
    input_mode = bundle.get("input_mode", "array")
    feature_names = bundle.get("feature_names", LEXICAL_FEATURE_NAMES)

    feats = extract_features(url, include_domain_age=check_whois, return_details=True)

    if input_mode == "dataframe":
        row = {name: float(feats[name]) for name in feature_names}
        row["url"] = strip_scheme(url)
        model_input = pd.DataFrame([row])[feature_names + ["url"]]
    else:
        model_input = np.array([[float(feats[name]) for name in feature_names]], dtype=float)

    probs = model.predict_proba(model_input)[0]
    raw_phish_prob = float(probs[1])
    phish_prob = _calibrate_with_domain_age(raw_phish_prob, feats)
    safe_prob = 1.0 - phish_prob

    pred_label = 1 if phish_prob >= 0.5 else 0
    verdict = "Phishing" if pred_label == 1 else "Safe"
    confidence = phish_prob if pred_label == 1 else safe_prob

    if phish_prob >= 0.80:
        risk_level = "High"
    elif phish_prob >= 0.45:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    reasons = explain_url_risk(feats)
    details = feats.pop("_details", {})

    return {
        "url": url,
        "verdict": verdict,
        "label": pred_label,
        "confidence": round(confidence * 100, 2),
        "phishing_probability": round(phish_prob * 100, 2),
        "safe_probability": round(safe_prob * 100, 2),
        "risk_level": risk_level,
        "model_name": bundle.get("model_name", "Classifier"),
        "reasons": reasons,
        "details": details,
        "features": feats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a URL as Safe or Phishing.")
    parser.add_argument("url", help="Target URL to analyze")
    parser.add_argument(
        "--no-whois", action="store_true", help="Skip live WHOIS domain age lookup"
    )
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    args = parser.parse_args()

    result = predict_url(args.url, check_whois=not args.no_whois)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=" * 68)
    print(f"URL         : {result['url']}")
    print(f"Verdict     : {result['verdict'].upper()} ({result['confidence']}% confidence)")
    print(f"Risk Level  : {result['risk_level']} (Phishing prob: {result['phishing_probability']}%)")
    print(f"Model       : {result['model_name']}")
    domain_age = result["features"].get("domain_age_days", -1)
    if domain_age != -1:
        print(f"Domain Age  : {domain_age} days (~{domain_age / 365.25:.1f} years)")
    print("-" * 68)
    print("Key Findings:")
    for reason in result["reasons"]:
        print(f"  - {reason}")
    print("=" * 68)


if __name__ == "__main__":
    main()
