import os
import sys
import json
import logging
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_loader import NetworkDataLoader
from feature_engineering import prepare_data
from models import (
    IsolationForestDetector,
    RandomForestDetector,
    XGBoostDetector,
    AutoencoderDetector,
)
from evaluation import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_model_comparison,
    plot_feature_importance,
    plot_anomaly_score_distribution,
    generate_full_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def train_and_evaluate(
    n_samples: int = 50000,
    data_path: str = None,
    models_dir: str = "models",
    reports_dir: str = "reports",
):
    logger.info("Starting Training")

    
    loader = NetworkDataLoader(data_dir="data")
    df = loader.load_kdd99(data_path) if data_path else loader.generate_synthetic_data(n_samples)
    
    X_train, X_val, X_test, y_train, y_val, y_test, engineer = prepare_data(df)
    os.makedirs(models_dir, exist_ok=True)
    engineer.save(os.path.join(models_dir, "feature_engineer.joblib"))

    feature_names = engineer.selected_features
    
    models = [
        IsolationForestDetector(),
        RandomForestDetector(n_estimators=200),
        XGBoostDetector(),
        AutoencoderDetector(epochs=30, encoding_dim=8),
    ]

    all_metrics = []
    models_data = [] 

    for model in models:
        logger.info(f"Training {model.name}")

        model.fit(X_train, y_train, X_val, y_val)
        metrics = model.evaluate(X_test, y_test)
        all_metrics.append(metrics)

        y_score = model.predict_proba(X_test)
        models_data.append({
            "name": model.name,
            "y_true": y_test,
            "y_score": y_score,
        })

        # Individual plots
        y_pred = model.predict(X_test)
        plot_confusion_matrix(y_test, y_pred, model.name, reports_dir)
        plot_anomaly_score_distribution(y_score, y_test, model.name, reports_dir)

        # Feature importance
        if hasattr(model, "get_feature_importance") and feature_names:
            fi = model.get_feature_importance(feature_names)
            plot_feature_importance(fi, model.name, save_dir=reports_dir)
            logger.info(f"  Top 3 features: {list(fi.keys())[:3]}")

        model.save(models_dir)

    # Comparison plot
    logger.info("\nGenerating comparison plots...")
    plot_roc_curves(models_data, reports_dir)
    plot_model_comparison(all_metrics, reports_dir)
    report_path = generate_full_report(all_metrics, models_data, reports_dir)

    # Saving the metrics as json
    metrics_path = os.path.join(reports_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Print training summary
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete")
    logger.info("=" * 60)
    logger.info(f"{'Model':<22} {'F1':>8} {'AUC':>8} {'Precision':>10} {'Recall':>8}")
    logger.info("-" * 60)
    for m in sorted(all_metrics, key=lambda x: x["f1"], reverse=True):
        logger.info(
            f"{m['model']:<22} {m['f1']:>8.4f} {m['roc_auc']:>8.4f} "
            f"{m['precision']:>10.4f} {m['recall']:>8.4f}"
        )

    best = max(all_metrics, key=lambda x: x["f1"])
    logger.info(f"\nBest model: {best['model']} (F1={best['f1']:.4f})")
    logger.info(f"\nReport: {report_path}")
    logger.info(f"Metrics JSON: {metrics_path}")
    return all_metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train anomaly detection models")
    parser.add_argument("--samples", type=int, default=50000, help="Synthetic data size")
    parser.add_argument("--data", type=str, default=None, help="Path to KDD99 CSV")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    train_and_evaluate(
        n_samples=args.samples,
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )
