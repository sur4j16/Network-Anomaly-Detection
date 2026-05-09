import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "count", "srv_count",
    "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_serror_rate",
]
ENGINEERED_FEATURES = [
    "bytes_ratio", "connection_rate", "error_rate_combined",
    "host_diversity", "bytes_per_second",
]


class FeatureEngineer:
    def __init__(self):
        self.scaler = RobustScaler()
        self.label_encoders = {}
        self.pca = None
        self.feature_selector = None
        self.selected_features = None
        self.feature_columns = None

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate domain-specific network traffic features."""
        df = df.copy()

        # Byte ratios
        total_bytes = df["src_bytes"] + df["dst_bytes"] + 1
        df["bytes_ratio"] = df["src_bytes"] / total_bytes
        df["bytes_total"] = np.log1p(total_bytes)

        # Connection rate features (high rates = DDoS/scan)
        df["connection_rate"] = df["count"] / (df["duration"] + 1)
        df["srv_connection_rate"] = df["srv_count"] / (df["duration"] + 1)

        # Combined error rates
        df["error_rate_combined"] = (df["serror_rate"] + df["rerror_rate"]) / 2

        # Host diversity
        df["host_diversity"] = df["diff_srv_rate"] * df["dst_host_count"]

        # Bytes per second
        df["bytes_per_second"] = np.log1p(
            (df["src_bytes"] + df["dst_bytes"]) / (df["duration"] + 0.001)
        )

        # Flag anomaly (SYN flood indicators)
        df["high_serror"] = (df["serror_rate"] > 0.5).astype(int)
        df["zero_dst_bytes"] = (df["dst_bytes"] == 0).astype(int)

        # Log-transform heavily skewed columns
        for col in ["src_bytes", "dst_bytes", "duration", "count", "srv_count"]:
            if col in df.columns:
                df[f"log_{col}"] = np.log1p(df[col])

        return df

    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode categorical columns."""
        df = df.copy()
        cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
        for col in cats:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    # Handle unseen categories gracefully
                    df[col] = df[col].astype(str).map(
                        lambda x, le=le: le.transform([x])[0]
                        if x in le.classes_ else -1
                    )
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list:
        """Return all numeric feature columns available in df."""
        exclude = ["is_anomaly", "attack_category", "label"]
        return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, float, int]]

    def fit_transform(self, df: pd.DataFrame, target_col: str = "is_anomaly"):
        """Fit preprocessing pipeline."""
        logger.info("Starting feature engineering pipeline...")

        df = self.create_features(df)
        logger.info(f"After feature engineering: {df.shape[1]} columns")

        df = self.encode_categoricals(df, fit=True)

        self.feature_columns = self.get_feature_columns(df)
        logger.info(f"Feature columns: {len(self.feature_columns)}")

        X = df[self.feature_columns].fillna(0).values
        y = df[target_col].values

        X_scaled = self.scaler.fit_transform(X)

        k = min(20, X_scaled.shape[1])
        self.feature_selector = SelectKBest(mutual_info_classif, k=k)
        X_selected = self.feature_selector.fit_transform(X_scaled, y)

        mask = self.feature_selector.get_support()
        self.selected_features = [self.feature_columns[i] for i, m in enumerate(mask) if m]
        logger.info(f"Selected top {k} features: {self.selected_features[:5]}...")

        return X_selected, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted pipeline."""
        df = self.create_features(df)
        df = self.encode_categoricals(df, fit=False)
        X = df[self.feature_columns].fillna(0).values
        X_scaled = self.scaler.transform(X)
        return self.feature_selector.transform(X_scaled)

    def save(self, path: str):
        joblib.dump(self, path)
        logger.info(f"Feature engineer saved to {path}")

    @classmethod
    def load(cls, path: str):
        return joblib.load(path)


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1):
    """Prepare train/val/test splits."""
    engineer = FeatureEngineer()
    X, y = engineer.fit_transform(df)

    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Second split: train vs val
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
    )

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    logger.info(f"Anomaly rate — Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")

    return X_train, X_val, X_test, y_train, y_val, y_test, engineer


if __name__ == "__main__":
    from data_loader import NetworkDataLoader
    loader = NetworkDataLoader()
    df = loader.generate_synthetic_data(n_samples=10000)
    X_train, X_val, X_test, y_train, y_val, y_test, eng = prepare_data(df)
    print(f"X_train shape: {X_train.shape}")
    print(f"Selected features: {eng.selected_features}")
