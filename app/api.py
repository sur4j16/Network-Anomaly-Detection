"""Flask API for model inference."""


from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import os
import sys
import logging
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

#Load Model
_model = None
_engineer = None

def get_model():
    global _model, _engineer
    if _model is None:
        try:
            from src.models import RandomForestDetector
            from src.feature_engineering import FeatureEngineer
            models_dir = os.path.join(os.path.dirname(__file__), "../models")
            _model = RandomForestDetector.load(
                os.path.join(models_dir, "random_forest.joblib")
            )
            _engineer = FeatureEngineer.load(
                os.path.join(models_dir, "feature_engineer.joblib")
            )
            logger.info("Model and feature engineer loaded.")
        except Exception as e:
            logger.error(f"Could not load model: {e}")
    return _model, _engineer


REQUIRED_FIELDS = [
    "duration", "src_bytes", "dst_bytes", "count",
    "serror_rate", "same_srv_rate", "diff_srv_rate",
]

DEFAULT_SAMPLE = {
    "duration": 0.5,
    "protocol_type": 1,
    "service": 2,
    "flag": 0,
    "src_bytes": 500,
    "dst_bytes": 2000,
    "land": 0,
    "wrong_fragment": 0,
    "urgent": 0,
    "hot": 0,
    "num_failed_logins": 0,
    "logged_in": 1,
    "count": 10,
    "srv_count": 10,
    "serror_rate": 0.05,
    "rerror_rate": 0.0,
    "same_srv_rate": 0.85,
    "diff_srv_rate": 0.08,
    "dst_host_count": 100,
    "dst_host_srv_count": 90,
    "dst_host_same_srv_rate": 0.85,
    "dst_host_serror_rate": 0.05,
    "is_anomaly": 0,
    "attack_category": "normal",
}


def build_sample(data: dict) -> pd.DataFrame:
    sample = DEFAULT_SAMPLE.copy()
    sample.update({k: v for k, v in data.items() if k in DEFAULT_SAMPLE})
    return pd.DataFrame([sample])


#Routes
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "network-anomaly-api",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "single prediction",
            "POST /predict/batch": "multiple prediction",
            "GET  /model/info": "Model metadata",
            "GET  /demo": "Run demo prediction",
        },
    })



@app.route("/predict", methods=["POST"])
def predict():
    """Predict anomaly score for one connection."""
    t0 = time.time()
    data = request.get_json(force=True, silent=True) or {}

    model, engineer = get_model()
    if model is None or engineer is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    try:
        sample_df = build_sample(data)
        X = engineer.transform(sample_df)
        score = float(model.predict_proba(X)[0])
        prediction = int(model.predict(X)[0])

        return jsonify({
            "is_anomaly": bool(prediction),
            "score": round(score, 4),
            "label": "anomaly" if prediction == 1 else "normal",
            "latency_ms": round((time.time() - t0) * 1000, 2),
        })
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 400


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Predict anomaly scores for multiple connections."""
    t0 = time.time()
    body = request.get_json(force=True, silent=True) or {}
    connections = body.get("connections", [])

    if not connections:
        return jsonify({"error": "Provide a 'connections' list in the request body."}), 400
    if len(connections) > 1000:
        return jsonify({"error": "Batch size limited to 1000."}), 400

    model, engineer = get_model()
    if model is None or engineer is None:
        return jsonify({"error": "Model not loaded."}), 503

    try:
        rows = [build_sample(c).iloc[0] for c in connections]
        batch_df = pd.DataFrame(rows)
        X = engineer.transform(batch_df)
        scores = model.predict_proba(X).tolist()
        preds = model.predict(X).tolist()

        results = [
            {
                "index": i,
                "is_anomaly": bool(p),
                "score": round(s, 4),
                "label": "anomaly" if p else "normal",
            }
            for i, (s, p) in enumerate(zip(scores, preds))
        ]

        anomaly_count = sum(1 for r in results if r["is_anomaly"])
        return jsonify({
            "results": results,
            "summary": {
                "total": len(results),
                "anomalies": anomaly_count,
                "normal": len(results) - anomaly_count,
                "anomaly_rate": round(anomaly_count / len(results), 4),
            },
            "latency_ms": round((time.time() - t0) * 1000, 2),
        })
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({"error": str(e)}), 400


@app.route("/model/info", methods=["GET"])
def model_info():
    model, engineer = get_model()
    return jsonify({
        "model_type": "Random Forest Classifier",
        "loaded": model is not None,
        "n_estimators": getattr(getattr(model, "model", None), "n_estimators", None),
        "features": engineer.selected_features if engineer else None,
        "n_features": len(engineer.selected_features) if engineer else None,
    })


@app.route("/demo", methods=["GET"])
def demo():
    """Run a demo prediction on a synthetic malicious connection."""
    malicious = {
        "duration": 0,
        "src_bytes": 0,
        "dst_bytes": 0,
        "count": 511,
        "serror_rate": 1.0,
        "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0,
    }
    with app.test_client() as c:
        resp = c.post("/predict", json=malicious)
        result = resp.get_json()
    result["description"] = "High SYN error rate example"
    result["input"] = malicious
    return jsonify(result)


if __name__ == "__main__":
    logger.info("Starting Network Anomaly Detection API on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
