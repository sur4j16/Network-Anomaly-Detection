import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PALETTE = {
    "normal": "#3B8BD4",
    "anomaly": "#E8593C",
    "model_colors": ["#534AB7", "#3B8BD4", "#1D9E75", "#EF9F27"],
    "bg": "#FAFAFA",
}
plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["bg"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 11,
})


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_dir: str = "reports") -> str:
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_pct, annot=True, fmt=".1%", cmap="Blues",
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
        ax=ax, linewidths=0.5, cbar=False,
    )
    # Overlay counts
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.7, f"n={cm[i, j]:,}",
                    ha="center", va="center", fontsize=9, color="gray")

    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    path = os.path.join(save_dir, f"confusion_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_roc_curves(models_data: list, save_dir: str = "reports") -> str:
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (title, metric_fn) in zip(
        axes,
        [
            ("ROC Curve", lambda yt, ys: roc_curve(yt, ys)[:2]),
            ("Precision-Recall Curve", lambda yt, ys: precision_recall_curve(yt, ys)[:2][::-1]),
        ]
    ):
        for i, d in enumerate(models_data):
            color = PALETTE["model_colors"][i % len(PALETTE["model_colors"])]
            x, y = metric_fn(d["y_true"], d["y_score"])
            auc_val = auc(x, y)
            ax.plot(x, y, color=color, lw=2, label=f"{d['name']} (AUC={auc_val:.3f})")

        if "ROC" in title:
            ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
        else:
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right" if "ROC" in title else "upper right", fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.grid(alpha=0.2)

    plt.tight_layout()
    path = os.path.join(save_dir, "roc_pr_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_model_comparison(all_metrics: list, save_dir: str = "reports") -> str:
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(all_metrics)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    df_plot = df[["model"] + metrics].melt(id_vars="model", var_name="Metric", value_name="Score")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Grouped bar chart
    ax = axes[0]
    x = np.arange(len(metrics))
    width = 0.8 / len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        offset = (i - len(df) / 2 + 0.5) * width
        bars = ax.bar(x + offset, [row[m] for m in metrics], width,
                      label=row["model"],
                      color=PALETTE["model_colors"][i % len(PALETTE["model_colors"])],
                      alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15)
    ax.set_ylim([0, 1.12])
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — All Metrics", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.2)

    # F1 / AUC highlight
    ax2 = axes[1]
    df_sorted = df.sort_values("f1", ascending=True)
    colors = [PALETTE["model_colors"][i % len(PALETTE["model_colors"])]
              for i in range(len(df_sorted))]
    bars = ax2.barh(df_sorted["model"], df_sorted["f1"], color=colors, alpha=0.85)
    for bar, v in zip(bars, df_sorted["f1"]):
        ax2.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{v:.3f}", va="center", fontsize=10)
    ax2.set_xlim([0, 1.1])
    ax2.set_title("F1 Score Ranking", fontsize=13, fontweight="bold")
    ax2.set_xlabel("F1 Score")
    ax2.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_feature_importance(importance_dict: dict, model_name: str,
                             top_n: int = 15, save_dir: str = "reports") -> str:
    os.makedirs(save_dir, exist_ok=True)
    top = dict(list(importance_dict.items())[:top_n])
    features = list(top.keys())[::-1]
    scores = list(top.values())[::-1]

    norm_scores = np.array(scores) / max(scores)
    colors = [PALETTE["model_colors"][0] if s > 0.5 else PALETTE["model_colors"][1]
              for s in norm_scores]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(features, scores, color=colors, alpha=0.85)
    for bar, v in zip(bars, scores):
        ax.text(v + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"{model_name} — Top {top_n} Features", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    path = os.path.join(save_dir, f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_anomaly_score_distribution(scores: np.ndarray, y_true: np.ndarray,
                                     model_name: str, save_dir: str = "reports") -> str:
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # KDE distributions
    ax = axes[0]
    for label, color, name in [(0, PALETTE["normal"], "Normal"), (1, PALETTE["anomaly"], "Anomaly")]:
        mask = y_true == label
        if mask.sum() > 0:
            ax.hist(scores[mask], bins=50, color=color, alpha=0.6, label=name,
                    density=True, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title(f"{model_name} — Score Distribution", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.2)

    # Sorted scores colored by true label
    ax2 = axes[1]
    sorted_idx = np.argsort(scores)
    colors_sorted = [PALETTE["anomaly"] if y_true[i] == 1 else PALETTE["normal"]
                     for i in sorted_idx]
    ax2.scatter(range(len(scores)), scores[sorted_idx], c=colors_sorted,
                s=0.5, alpha=0.4)
    ax2.set_xlabel("Sample Index (sorted by score)")
    ax2.set_ylabel("Anomaly Score")
    ax2.set_title("Score Landscape", fontsize=13, fontweight="bold")
    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(color=PALETTE["normal"], label="Normal"),
        Patch(color=PALETTE["anomaly"], label="Anomaly"),
    ])
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    path = os.path.join(save_dir, f"score_dist_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def generate_full_report(all_metrics: list, models_data: list, save_dir: str = "reports") -> str:
    """Plotting helpers."""
    os.makedirs(save_dir, exist_ok=True)

    df = pd.DataFrame(all_metrics)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Model Evaluation Summary", fontsize=16,
                 fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Metrics table
    ax0 = fig.add_subplot(gs[0, :2])
    ax0.axis("off")
    table_data = [[row["model"]] + [f"{row[m]:.3f}" for m in metrics]
                  for _, row in df.iterrows()]
    col_labels = ["Model"] + [m.upper() for m in metrics]
    table = ax0.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#534AB7")
        table[0, j].set_text_props(color="white", fontweight="bold")
    ax0.set_title("Metrics Summary", fontsize=12, fontweight="bold", pad=8)

    #F1 bar
    ax1 = fig.add_subplot(gs[0, 2])
    df_s = df.sort_values("f1")
    ax1.barh(df_s["model"], df_s["f1"],
             color=PALETTE["model_colors"][:len(df_s)], alpha=0.85)
    ax1.set_xlim([0, 1.1])
    ax1.set_title("F1 Score", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.2)

    #ROC curves
    ax2 = fig.add_subplot(gs[1, 0])
    for i, d in enumerate(models_data):
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_score"])
        roc_auc_val = auc(fpr, tpr)
        ax2.plot(fpr, tpr, lw=2, color=PALETTE["model_colors"][i],
                 label=f"{d['name']} ({roc_auc_val:.2f})")
    ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
    ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR")
    ax2.set_title("ROC Curves", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2)

    # PR curves
    ax3 = fig.add_subplot(gs[1, 1])
    for i, d in enumerate(models_data):
        prec, rec, _ = precision_recall_curve(d["y_true"], d["y_score"])
        ap = average_precision_score(d["y_true"], d["y_score"])
        ax3.plot(rec, prec, lw=2, color=PALETTE["model_colors"][i],
                 label=f"{d['name']} (AP={ap:.2f})")
    ax3.set_xlim([0, 1]); ax3.set_ylim([0, 1.02])
    ax3.set_xlabel("Recall"); ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curves", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.2)

    # Score dist for best model
    ax4 = fig.add_subplot(gs[1, 2])
    best = max(all_metrics, key=lambda x: x["f1"])
    best_data = next(d for d in models_data if d["name"] == best["model"])
    for label, color, name in [(0, PALETTE["normal"], "Normal"), (1, PALETTE["anomaly"], "Anomaly")]:
        mask = best_data["y_true"] == label
        if mask.sum() > 0:
            ax4.hist(best_data["y_score"][mask], bins=40, color=color, alpha=0.6,
                     label=name, density=True, edgecolor="white", linewidth=0.3)
    ax4.set_title(f"Score Dist ({best['model']})", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Anomaly Score"); ax4.set_ylabel("Density")
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.2)

    path = os.path.join(save_dir, "full_report.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Full report saved → {path}")
    return path
