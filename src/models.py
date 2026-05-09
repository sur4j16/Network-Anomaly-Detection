import numpy as np
import os
import logging
import joblib
from abc import ABC, abstractmethod
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score,
    f1_score, precision_score, recall_score, average_precision_score
)
import xgboost as xgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Base detector

class BaseAnomalyDetector(ABC):
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.threshold = 0.5

    @abstractmethod
    def fit(self, X_train, y_train=None, X_val=None, y_val=None): ...

    @abstractmethod
    def predict(self, X) -> np.ndarray: ...

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray: ...

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.predict(X_test)
        y_score = self.predict_proba(X_test)

        metrics = {
            "model": self.name,
            "accuracy": float((y_pred == y_test).mean()),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_score)),
            "avg_precision": float(average_precision_score(y_test, y_score)),
        }
        logger.info(f"\n{'='*50}\n{self.name} Evaluation\n{'='*50}")
        for k, v in metrics.items():
            if k != "model":
                logger.info(f"  {k:20s}: {v:.4f}")
        logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Normal','Anomaly'])}")
        return metrics

    def save(self, models_dir: str = "models"):
        os.makedirs(models_dir, exist_ok=True)
        path = os.path.join(models_dir, f"{self.name.lower().replace(' ', '_')}.joblib")
        joblib.dump(self, path)
        logger.info(f"Saved {self.name} → {path}")
        return path

    @classmethod
    def load(cls, path: str):
        return joblib.load(path)


# Isolation Forest

class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest wrapper."""
    def __init__(self, contamination: float = 0.2, n_estimators: int = 200):
        super().__init__("Isolation Forest")
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, X_train, y_train=None, X_val=None, y_val=None):
        logger.info(f"Training {self.name} on {X_train.shape[0]} samples...")
        if y_train is not None:
            X_normal = X_train[y_train == 0]
            logger.info(f"Training on {X_normal.shape[0]} normal samples only")
            self.model.fit(X_normal)
        else:
            self.model.fit(X_train)
        return self

    def predict(self, X) -> np.ndarray:
        raw = self.model.predict(X)
        return ((raw == -1) * 1).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        scores = self.model.decision_function(X)
        min_s, max_s = scores.min(), scores.max()
        if max_s - min_s > 0:
            normalized = 1 - (scores - min_s) / (max_s - min_s)
        else:
            normalized = np.zeros_like(scores)
        return normalized


# Random Forest

class RandomForestDetector(BaseAnomalyDetector):
    """Random Forest classifier."""
    def __init__(self, n_estimators: int = 200, max_depth: int = None):
        super().__init__("Random Forest")
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, X_train, y_train=None, X_val=None, y_val=None):
        logger.info(f"Training {self.name} on {X_train.shape[0]} samples...")
        self.model.fit(X_train, y_train)
        if X_val is not None:
            val_f1 = f1_score(y_val, self.model.predict(X_val))
            logger.info(f"  Validation F1: {val_f1:.4f}")
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self, feature_names: list) -> dict:
        importances = self.model.feature_importances_
        return dict(sorted(
            zip(feature_names, importances), key=lambda x: x[1], reverse=True
        ))


# XGBoost

class XGBoostDetector(BaseAnomalyDetector):
    """XGBoost classifier."""
    def __init__(self):
        super().__init__("XGBoost")
        self.model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=4,
            eval_metric="aucpr",
            early_stopping_rounds=20,
            random_state=42,
            use_label_encoder=False,
            verbosity=0,
        )

    def fit(self, X_train, y_train=None, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
        )
        logger.info(f"  Best iteration: {self.model.best_iteration}")
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self, feature_names: list) -> dict:
        importances = self.model.feature_importances_
        return dict(sorted(
            zip(feature_names, importances), key=lambda x: x[1], reverse=True
        ))


#Autoencoder
class AutoencoderDetector(BaseAnomalyDetector):
    """Autoencoder-based detector."""
    def __init__(self, encoding_dim: int = 8, epochs: int = 50, batch_size: int = 256):
        super().__init__("Autoencoder")
        self.encoding_dim = encoding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.reconstruction_threshold = None
        self.history = None

    def _build_model(self, input_dim: int):
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, models, regularizers

            inputs = tf.keras.Input(shape=(input_dim,))
            # Encoder
            x = layers.Dense(64, activation="relu",
                              kernel_regularizer=regularizers.l2(1e-4))(inputs)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(32, activation="relu")(x)
            x = layers.BatchNormalization()(x)
            encoded = layers.Dense(self.encoding_dim, activation="relu",
                                   name="encoding")(x)
            # Decoder
            x = layers.Dense(32, activation="relu")(encoded)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(64, activation="relu")(x)
            outputs = layers.Dense(input_dim, activation="linear")(x)

            model = models.Model(inputs, outputs, name="autoencoder")
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss="mse"
            )
            return model
        except ImportError:
            logger.warning("TensorFlow not available. Autoencoder will use sklearn PCA fallback.")
            return None

    def fit(self, X_train, y_train=None, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        self.model = self._build_model(X_train.shape[1])

        if self.model is None:
            # PCA fallback
            from sklearn.decomposition import PCA
            self.model = PCA(n_components=self.encoding_dim)
            X_normal = X_train[y_train == 0] if y_train is not None else X_train
            self.model.fit(X_normal)
            self._use_pca = True
        else:
            self._use_pca = False
            import tensorflow as tf
            X_normal = X_train[y_train == 0] if y_train is not None else X_train
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    patience=5, restore_best_weights=True, monitor="val_loss"
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    patience=3, factor=0.5, verbose=0
                ),
            ]
            val_data = (X_val, X_val) if X_val is not None else None
            self.history = self.model.fit(
                X_normal, X_normal,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_data=val_data,
                callbacks=callbacks,
                verbose=0,
            )
            logger.info(f"  Final val loss: {self.history.history.get('val_loss', ['N/A'])[-1]}")

        # Reconstruction threshold
        X_normal = X_train[y_train == 0] if y_train is not None else X_train
        errors = self._reconstruction_error(X_normal)
        self.reconstruction_threshold = float(np.percentile(errors, 95))
        logger.info(f"  Reconstruction threshold (95th pct): {self.reconstruction_threshold:.6f}")
        return self

    def _reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        if self._use_pca:
            X_reduced = self.model.transform(X)
            X_reconstructed = self.model.inverse_transform(X_reduced)
        else:
            X_reconstructed = self.model.predict(X, verbose=0)
        return np.mean(np.square(X - X_reconstructed), axis=1)

    def predict(self, X) -> np.ndarray:
        errors = self._reconstruction_error(X)
        return (errors > self.reconstruction_threshold).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        errors = self._reconstruction_error(X)
        min_e, max_e = errors.min(), errors.max()
        if max_e - min_e > 0:
            return (errors - min_e) / (max_e - min_e)
        return np.zeros_like(errors)

    def save(self, models_dir: str = "models"):
        os.makedirs(models_dir, exist_ok=True)
        if not self._use_pca and self.model is not None:
            keras_path = os.path.join(models_dir, "autoencoder_keras.keras")
            self.model.save(keras_path)
            logger.info(f"Keras model saved → {keras_path}")
        return super().save(models_dir)


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=2000, n_features=20, weights=[0.8, 0.2], random_state=42)
    X_train, X_test = X[:1600], X[1600:]
    y_train, y_test = y[:1600], y[1600:]

    for Model in [IsolationForestDetector, RandomForestDetector, XGBoostDetector]:
        det = Model()
        det.fit(X_train, y_train, X_test, y_test)
        metrics = det.evaluate(X_test, y_test)
        print(f"{metrics['model']}: F1={metrics['f1']:.3f}, AUC={metrics['roc_auc']:.3f}")
