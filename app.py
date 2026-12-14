"""Flask web dashboard for Phishing URL Detection."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from src.predict import predict_url

ROOT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = ROOT_DIR / "reports"

app = Flask(__name__)


def _load_json_report(filename: str) -> dict:
    path = REPORTS_DIR / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@app.route("/")
def index():
    accuracy_report = _load_json_report("accuracy_report.json")
    feature_comparison = _load_json_report("feature_comparison.json")
    available_charts = {
        "length_entropy": (REPORTS_DIR / "length_and_entropy_comparison.png").exists(),
        "security_indicators": (REPORTS_DIR / "security_indicators_comparison.png").exists(),
        "domain_age": (REPORTS_DIR / "domain_age_comparison.png").exists(),
        "model_comparison": (REPORTS_DIR / "model_comparison.png").exists(),
        "confusion_matrix": (REPORTS_DIR / "confusion_matrix.png").exists(),
        "feature_importance": (REPORTS_DIR / "feature_importance.png").exists(),
    }
    return render_template(
        "index.html",
        accuracy_report=accuracy_report,
        feature_comparison=feature_comparison,
        charts=available_charts,
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    payload = request.get_json(silent=True) or {}
    url = str(payload.get("url", "")).strip()
    check_whois = bool(payload.get("check_whois", True))

    if not url:
        return jsonify({"error": "Please enter a valid URL."}), 400

    try:
        result = predict_url(url, check_whois=check_whois)
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        return jsonify({"error": f"Failed to analyze URL: {exc}"}), 500


@app.route("/reports/<path:filename>")
def serve_report_asset(filename: str):
    return send_from_directory(REPORTS_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
