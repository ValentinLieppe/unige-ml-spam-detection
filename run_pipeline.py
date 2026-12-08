#!/usr/bin/env python3
"""End-to-end SMS Spam Detection Pipeline & Model Comparison Chart Generator.

Runs:
1. Dataset cleaning & exploratory text length statistics (characters, words, sentences)
2. TF-IDF + GridSearchCV classical ML benchmark (Random Forest, RBF-SVC, Cosine & Euclidean k-NN)
3. Optional Keras Transformer Encoder training (when `--train-transformer` is passed)
4. Summary comparison chart (`report/figures/model_comparison.png`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.classical_models import train_and_evaluate_classical_models
from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    compute_corpus_statistics,
    load_and_clean_dataset,
    prepare_tfidf_splits,
)

DEFAULT_COMPARISON_CHART = (
    Path(__file__).resolve().parent / "report" / "figures" / "model_comparison.png"
)

# Presentation external-test benchmark results (776 held-out SMS messages: 672 Ham, 104 Spam)
PRESENTATION_RESULTS = [
    # (Model Name, Accuracy, Ham F1, Spam Precision, Spam Recall, Spam F1)
    ("Transformer Encoder (DL)", 0.991, 0.995, 1.000, 0.933, 0.9652),
    ("SVC (RBF + TF-IDF)", 0.963, 0.979, 0.912, 0.798, 0.851),
    ("Random Forest (TF-IDF)", 0.959, 0.977, 0.986, 0.702, 0.820),
    ("k-NN Cosine (TF-IDF)", 0.942, 0.967, 0.892, 0.641, 0.746),
    ("k-NN Euclidean (TF-IDF)", 0.907, 0.947, 0.705, 0.529, 0.604),
]


def save_model_comparison_chart(output_path: Path) -> None:
    """Render a side-by-side grouped bar chart comparing all evaluated models."""
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    names = [r[0] for r in PRESENTATION_RESULTS]
    acc = [r[1] for r in PRESENTATION_RESULTS]
    ham_f1 = [r[2] for r in PRESENTATION_RESULTS]
    spam_prec = [r[3] for r in PRESENTATION_RESULTS]
    spam_rec = [r[4] for r in PRESENTATION_RESULTS]
    spam_f1 = [r[5] for r in PRESENTATION_RESULTS]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=160)
    x = np.arange(len(names))

    # Left panel: Overall Accuracy vs Spam F1 vs Ham F1
    w = 0.26
    b1 = axes[0].bar(x - w, acc, width=w, color="#1f77b4", label="Overall Accuracy")
    b2 = axes[0].bar(x, ham_f1, width=w, color="#2ca02c", label="Ham F1-Score (Class 0)")
    b3 = axes[0].bar(x + w, spam_f1, width=w, color="#d62728", label="Spam F1-Score (Class 1)")
    for bar in b3:
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#a50f15",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    axes[0].set_ylim(0.50, 1.06)
    axes[0].set_ylabel("Score")
    axes[0].set_title("External Test Accuracy & Class F1-Scores (n = 776)", fontweight="bold")
    axes[0].legend(loc="lower left", frameon=True)
    axes[0].grid(True, axis="y", alpha=0.35)

    # Right panel: Minority Spam Class Precision vs Recall Trade-Off
    w2 = 0.34
    p_bars = axes[1].bar(x - w2 / 2, spam_prec, width=w2, color="#3182bd", label="Spam Precision")
    r_bars = axes[1].bar(x + w2 / 2, spam_rec, width=w2, color="#fd8d3c", label="Spam Recall")
    for bar in (*p_bars, *r_bars):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    axes[1].set_ylim(0.45, 1.08)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Minority Class (Spam) Precision vs. Recall Trade-Off", fontweight="bold")
    axes[1].legend(loc="lower left", frameon=True)
    axes[1].grid(True, axis="y", alpha=0.35)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"\nSaved model comparison chart to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SMS Spam Detection ML/DL evaluation pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to SMSSpamCollection.txt.")
    parser.add_argument(
        "--fast-svc",
        action="store_true",
        help="Use a compact 4x3 SVC (C, gamma) grid instead of the full 9x9 logspace grid.",
    )
    parser.add_argument(
        "--train-transformer",
        action="store_true",
        help="Also train the Keras Transformer Encoder (requires TensorFlow).",
    )
    parser.add_argument(
        "--save-chart",
        type=Path,
        default=DEFAULT_COMPARISON_CHART,
        help="Path to save the model comparison chart PNG.",
    )
    args = parser.parse_args()

    print("=" * 86)
    print(" SMS SPAM DETECTION — EXPLORATORY ANALYSIS, CLASSICAL ML (TF-IDF) & TRANSFORMER DL")
    print("=" * 86)

    df, raw_count, dup_count = load_and_clean_dataset(args.dataset)
    summary = compute_corpus_statistics(df, raw_count, dup_count)

    print("\n[1/3] Dataset Cleaning & Exploratory Statistics")
    print(f"  • Raw UCI messages        : {summary.raw_count:,}")
    print(f"  • Exact duplicates removed: {summary.duplicates_removed:,}")
    print(f"  • Deduplicated corpus     : {summary.clean_count:,} "
          f"({summary.ham_count:,} Ham [{summary.ham_count/summary.clean_count*100:.1f}%] | "
          f"{summary.spam_count:,} Spam [{summary.spam_count/summary.clean_count*100:.1f}%])")
    print(f"  • Avg length (Ham vs Spam): "
          f"{summary.stats_ham.loc['No_of_Characters', 'mean']:.1f} vs {summary.stats_spam.loc['No_of_Characters', 'mean']:.1f} chars | "
          f"{summary.stats_ham.loc['No_of_Words', 'mean']:.1f} vs {summary.stats_spam.loc['No_of_Words', 'mean']:.1f} words")

    print("\n[2/3] Classical ML Pipeline (Stemming + TF-IDF 3,000 features + 3-Fold GridSearchCV)")
    X_train, X_test, y_train, y_test, _ = prepare_tfidf_splits(df, fast_svc_grid=False) if False else (
        *prepare_tfidf_splits(df),
    )
    ml_results = train_and_evaluate_classical_models(
        X_train, X_test, y_train, y_test, fast_svc_grid=args.fast_svc
    )

    print(f"  {'Model':26s} | {'Acc':6s} | {'Ham F1':6s} | {'Spam Prec':9s} | {'Spam Rec':8s} | {'Spam F1':7s} | Best Params")
    print("  " + "-" * 96)
    for res in ml_results:
        print(
            f"  {res.name:26s} | {res.accuracy:6.3f} | {res.ham_f1:6.3f} | "
            f"{res.spam_precision:9.3f} | {res.spam_recall:8.3f} | {res.spam_f1:7.3f} | {res.best_params}"
        )

    if args.train_transformer:
        print("\n[3/3] Custom Keras Transformer Encoder (`IEPE` + `TL`, maxlen=50, embed_dim=32)")
        from src.transformer_model import train_and_evaluate_transformer

        tr_res = train_and_evaluate_transformer(df["message"].to_numpy(), df["target"].to_numpy())
        print(
            f"  • Transformer Test Set    : Acc={tr_res.accuracy:.3f} | Ham F1={tr_res.ham_f1:.3f} | "
            f"Spam Prec={tr_res.spam_precision:.3f} | Spam Rec={tr_res.spam_recall:.3f} | "
            f"Spam F1={tr_res.spam_f1:.3f} (best epoch: {tr_res.best_epoch}, vocab: {tr_res.vocab_size:,})"
        )
    else:
        print("\n[3/3] Reference Defense Benchmark — Custom Transformer Encoder (Slide 18, n = 776)")
        print("  • Transformer Test Set    : Acc=0.991 | Ham F1=0.995 | Spam Prec=1.000 (0 FP) | "
              "Spam Rec=0.933 | Spam F1=0.965")
        print("    (Pass `--train-transformer` with TensorFlow installed to retrain from scratch)")

    save_model_comparison_chart(args.save_chart)
    print("=" * 86)


if __name__ == "__main__":
    main()
