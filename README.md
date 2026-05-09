# Network Traffic Anomaly Detection

Built this to learn how ML can be used in cybersecurity, especially for detecting suspicious network traffic. Four different models, a live dashboard, and a REST API.

---

## What it does

Takes raw network connection records (bytes sent, duration, error rates, etc.) and figures out whether they look like normal traffic or an attack. Trained on the KDD Cup 99 dataset — a benchmark used by security researchers for years.

I ended up building four separate models so I could actually compare approaches rather than just picking one and hoping for the best:

- **Isolation Forest** — works without labelled attack data
- **Random Forest** — solid all-rounder, tells you which features actually matter
- **XGBoost** — usually the most accurate, handles the class imbalance well
- **Autoencoder** — reconstruction-based model trained on normal traffic patterns

XGBoost performed best overall (F1 ~0.95, AUC ~0.98), but the main goal was comparing how different approaches behave on the same traffic.

---

## Project layout

```
network_anomaly_detection/
├── data/
│   └── synthetic_network_traffic.csv
├── src/
│   ├── data_loader.py           # loads KDD99 or generates synthetic data
│   ├── feature_engineering.py  # cleaning, scaling, feature creation
│   ├── models.py                # all 4 models with a shared base class
│   └── evaluation.py           # charts, confusion matrix, ROC curves
├── app/
│   ├── dashboard.py             # Streamlit dashboard
│   └── api.py                   # Flask REST API
├── models/                      # saved .joblib and .keras files
├── reports/                     # generated PNGs and metrics.json
├── tests/
│   └── test_pipeline.py
├── train.py
└── requirements.txt
```

---

## Getting started

```bash
pip install -r requirements.txt

# train everything (uses synthetic data by default, takes ~3-5 min)
python train.py

# or point it at the real KDD99 dataset if you have it
python train.py --data path/to/kddcup.data
```

Once training is done, models are saved to `models/` and charts land in `reports/`.

```bash
# open the dashboard
streamlit run app/dashboard.py

# or start the API
python app/api.py
```

---

## The dashboard

Dashboard pages:

- **Overview** — metrics table, radar chart, traffic breakdown by category
- **Live monitor** — simulated traffic stream with live anomaly scoring
- **Traffic analyser** — enter your own connection values, get a score back with a gauge chart
- **Model comparison** — side-by-side bars, heatmap, score distributions

---

## API

## API

````bash
# start API
python app/api.py

# single prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"count": 511, "serror_rate": 1.0}'

# batch prediction
curl -X POST http://localhost:5000/predict/batch \
  -d '{"connections": [{...}, {...}]}'

---

## Feature engineering

The raw dataset has 41 columns but a lot of them are noisy or redundant. I created 8 new features from domain knowledge before letting SelectKBest pick the top 20:

| Feature               | Description                             |
| --------------------- | --------------------------------------- |
| `bytes_ratio`         | Ratio between sent and received traffic |
| `connection_rate`     | Connections per second                  |
| `error_rate_combined` | Combined SYN/RST error rate             |
| `host_diversity`      | Service spread across hosts             |
| `bytes_per_second`    | Normalised throughput                   |
| `high_serror`         | High SYN error flag                     |
| `zero_dst_bytes`      | No response from destination            |
| `log_count`           | Log-scaled connection count             |

Scaling uses RobustScaler since the traffic distributions contain large outliers.

---

## Results

Tested on a held-out 20% of the data the models never saw during training:

| Model            | F1    | AUC   | Precision | Recall |
| ---------------- | ----- | ----- | --------- | ------ |
| XGBoost          | ~0.95 | ~0.98 | ~0.94     | ~0.96  |
| Random Forest    | ~0.94 | ~0.97 | ~0.93     | ~0.95  |
| Autoencoder      | ~0.82 | ~0.89 | ~0.83     | ~0.81  |
| Isolation Forest | ~0.78 | ~0.86 | ~0.80     | ~0.76  |

Numbers are on synthetic data.

---

## Running tests

```bash
pytest tests/ -v --tb=short
# 20 tests covering data loading, preprocessing, all 4 models, and chart generation
````

---

## Tech used

Python, pandas, numpy, scikit-learn, XGBoost, TensorFlow/Keras, Streamlit, Plotly, Flask, pytest, joblib

---
