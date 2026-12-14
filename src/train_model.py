"""Train and evaluate ML classifiers for Phishing URL Detection."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.analyze_features import build_feature_dataframe
from src.feature_extractor import LEXICAL_FEATURE_NAMES, strip_scheme

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_PATH = MODELS_DIR / "phishing_detector.pkl"


def build_candidate_models() -> dict[str, tuple[str, object]]:
    """Return candidate classifiers: (input_mode, estimator)."""
    hybrid_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), LEXICAL_FEATURE_NAMES),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    max_features=20000,
                    sublinear_tf=True,
                ),
                "url",
            ),
        ]
    )

    return {
        "Logistic Regression": (
            "array",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        "Decision Tree": (
            "array",
            DecisionTreeClassifier(max_depth=16, random_state=42),
        ),
        "Random Forest": (
            "array",
            RandomForestClassifier(
                n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
            ),
        ),
        "Gradient Boosting": (
            "array",
            GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42
            ),
        ),
        "Hybrid (Lexical + Char N-gram)": (
            "dataframe",
            Pipeline(
                [
                    ("pre", hybrid_preprocessor),
                    ("clf", LogisticRegression(C=5.0, max_iter=1000, random_state=42)),
                ]
            ),
        ),
    }


def train_and_evaluate() -> dict[str, object]:
    """Train classifiers on extracted lexical/DSA features and generate accuracy reports."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_df = build_feature_dataframe(force=False).copy()
    feat_df["url"] = feat_df["url"].astype(str).map(strip_scheme)

    X_df = feat_df[LEXICAL_FEATURE_NAMES + ["url"]]
    X_arr = feat_df[LEXICAL_FEATURE_NAMES].values
    y = feat_df["label"].values

    idx = np.arange(len(feat_df))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.20, random_state=42, stratify=y
    )

    X_df_train, X_df_test = X_df.iloc[train_idx], X_df.iloc[test_idx]
    X_arr_train, X_arr_test = X_arr[train_idx], X_arr[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    models = build_candidate_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results: list[dict[str, object]] = []
    trained_models: dict[str, tuple[str, object]] = {}

    for name, (mode, model) in models.items():
        print(f"Training {name}...")
        X_tr = X_df_train if mode == "dataframe" else X_arr_train
        X_te = X_df_test if mode == "dataframe" else X_arr_test

        cv_scores = cross_val_score(
            model, X_tr, y_train, cv=cv, scoring="accuracy", n_jobs=-1
        )
        model.fit(X_tr, y_train)
        trained_models[name] = (mode, model)

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        results.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
                "cv_accuracy_std": round(float(cv_scores.std()), 4),
                "test_accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(auc), 4),
                "confusion_matrix": cm.tolist(),
                "classification_report": classification_report(
                    y_test, y_pred, target_names=["Safe (0)", "Phishing (1)"], digits=4
                ),
            }
        )

    best_entry = max(results, key=lambda r: (r["f1_score"], r["test_accuracy"]))
    best_name = str(best_entry["model"])
    best_mode, best_model = trained_models[best_name]

    bundle = {
        "model_name": best_name,
        "input_mode": best_mode,
        "model": best_model,
        "feature_names": LEXICAL_FEATURE_NAMES,
        "metrics": best_entry,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    lines = [
        "=" * 84,
        "PHISHING URL DETECTION - MODEL ACCURACY REPORT",
        f"Train samples: {len(y_train)} | Test samples: {len(y_test)} | Lexical Features: {len(LEXICAL_FEATURE_NAMES)}",
        "=" * 84,
        f"{'Model':<32} {'CV Acc':>8} {'Test Acc':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>8}",
        "-" * 84,
    ]
    for r in results:
        lines.append(
            f"{r['model']:<32} "
            f"{r['cv_accuracy_mean']*100:>7.2f}% "
            f"{r['test_accuracy']*100:>8.2f}% "
            f"{r['precision']*100:>9.2f}% "
            f"{r['recall']*100:>7.2f}% "
            f"{r['f1_score']*100:>7.2f}% "
            f"{r['roc_auc']:>8.4f}"
        )
    lines.extend(
        [
            "=" * 84,
            f"BEST MODEL: {best_name} (Test Accuracy: {best_entry['test_accuracy']*100:.2f}%, F1: {best_entry['f1_score']*100:.2f}%)",
            "-" * 84,
            "Classification Report (Best Model):",
            str(best_entry["classification_report"]),
            "=" * 84,
        ]
    )
    report_text = "\n".join(lines)
    print("\n" + report_text)
    (REPORTS_DIR / "accuracy_report.txt").write_text(report_text, encoding="utf-8")

    json_payload = {
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "feature_count": len(LEXICAL_FEATURE_NAMES),
        "best_model": best_name,
        "models": results,
    }
    (REPORTS_DIR / "accuracy_report.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )

    # Plot 1: Model comparison bar chart
    fig, ax = plt.subplots(figsize=(11, 5.5))
    names = [r["model"] for r in results]
    accs = [r["test_accuracy"] * 100 for r in results]
    f1s = [r["f1_score"] * 100 for r in results]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w / 2, accs, w, label="Test Accuracy (%)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, f1s, w, label="F1-Score (%)", color="#ff7f0e")
    ax.set_ylim(max(0, min(accs + f1s) - 10), 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("Classifier Performance Comparison (Test Split)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Confusion matrix of best model
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(best_entry["confusion_matrix"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_arr, display_labels=["Safe", "Phishing"])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Plot 3: Top lexical feature importances from Random Forest
    rf_model = trained_models["Random Forest"][1]
    if hasattr(rf_model, "feature_importances_"):
        importances = pd.Series(rf_model.feature_importances_, index=LEXICAL_FEATURE_NAMES)
        top_imp = importances.sort_values(ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(9, 6))
        top_imp.plot(kind="barh", ax=ax, color="#2b6cb0")
        ax.set_xlabel("Gini Feature Importance (Random Forest)")
        ax.set_title("Top 15 Most Important Lexical/DSA Features", fontsize=12, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
        plt.close(fig)

    print(f"Saved best model to {MODEL_PATH}")
    return json_payload


if __name__ == "__main__":
    train_and_evaluate()
