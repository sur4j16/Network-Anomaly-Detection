import sys
import os
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# Test fixtures

@pytest.fixture(scope="module")
def small_df():
    from src.data_loader import NetworkDataLoader
    loader = NetworkDataLoader(data_dir="/tmp/test_data")
    return loader.generate_synthetic_data(n_samples=2000, anomaly_ratio=0.2)


@pytest.fixture(scope="module")
def prepared_data(small_df):
    from src.feature_engineering import prepare_data
    return prepare_data(small_df)


# Data loader tests

class TestDataLoader:
    def test_generate_returns_dataframe(self, small_df):
        assert isinstance(small_df, pd.DataFrame)

    def test_columns_present(self, small_df):
        assert "is_anomaly" in small_df.columns
        assert "attack_category" in small_df.columns

    def test_anomaly_rate(self, small_df):
        rate = small_df["is_anomaly"].mean()
        assert 0.1 < rate < 0.35, f"Anomaly rate {rate} outside expected range"

    def test_no_all_nan_columns(self, small_df):
        nan_cols = small_df.isnull().all()
        assert not nan_cols.any(), f"All-NaN columns: {nan_cols[nan_cols].index.tolist()}"

    def test_attack_categories(self, small_df):
        cats = set(small_df["attack_category"].unique())
        expected = {"normal", "dos", "probe", "r2l", "u2r"}
        assert cats == expected, f"Unexpected categories: {cats - expected}"


# Feature engineering tests

class TestFeatureEngineering:
    def test_prepared_data_shapes(self, prepared_data):
        X_train, X_val, X_test, y_train, y_val, y_test, eng = prepared_data
        assert X_train.shape[0] > 0
        assert X_train.shape[1] > 0
        assert X_train.shape[1] == X_test.shape[1], "Feature count mismatch"

    def test_labels_binary(self, prepared_data):
        *_, y_train, y_val, y_test, _ = prepared_data
        for y in [y_train, y_val, y_test]:
            assert set(np.unique(y)).issubset({0, 1})

    def test_no_nan_in_features(self, prepared_data):
        X_train, _, X_test, *_ = prepared_data
        assert not np.isnan(X_train).any()
        assert not np.isnan(X_test).any()

    def test_selected_features_nonempty(self, prepared_data):
        *_, engineer = prepared_data
        assert len(engineer.selected_features) > 0

    def test_transform_consistency(self, prepared_data):
        X_train, _, _, _, _, _, engineer = prepared_data
        from src.data_loader import NetworkDataLoader
        loader = NetworkDataLoader(data_dir="/tmp")
        new_df = loader.generate_synthetic_data(n_samples=100)
        X_new = engineer.transform(new_df)
        assert X_new.shape[1] == X_train.shape[1]


# Model tests

class TestModels:
    @pytest.fixture(autouse=True)
    def setup(self, prepared_data):
        self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test, _ = prepared_data

    def _check_model(self, model):
        model.fit(self.X_train, self.y_train, self.X_val, self.y_val)

        preds = model.predict(self.X_test)
        assert len(preds) == len(self.y_test)
        assert set(np.unique(preds)).issubset({0, 1})

        proba = model.predict_proba(self.X_test)
        assert len(proba) == len(self.y_test)
        assert np.all(proba >= 0) and np.all(proba <= 1)

        metrics = model.evaluate(self.X_test, self.y_test)
        assert metrics["f1"] >= 0.0
        assert metrics["roc_auc"] >= 0.5, f"AUC below random: {metrics['roc_auc']}"
        return metrics

    def test_isolation_forest(self):
        from src.models import IsolationForestDetector
        m = self._check_model(IsolationForestDetector(contamination=0.2))
        assert m["roc_auc"] > 0.5

    def test_random_forest(self):
        from src.models import RandomForestDetector
        m = self._check_model(RandomForestDetector(n_estimators=50))
        assert m["f1"] > 0.3

    def test_xgboost(self):
        from src.models import XGBoostDetector
        m = self._check_model(XGBoostDetector())
        assert m["f1"] > 0.3

    def test_feature_importance_rf(self, prepared_data):
        from src.models import RandomForestDetector
        *_, engineer = prepared_data
        model = RandomForestDetector(n_estimators=20)
        model.fit(self.X_train, self.y_train)
        fi = model.get_feature_importance(engineer.selected_features)
        assert len(fi) > 0
        assert all(v >= 0 for v in fi.values())

    def test_save_and_load(self, tmp_path):
        from src.models import RandomForestDetector
        model = RandomForestDetector(n_estimators=10)
        model.fit(self.X_train, self.y_train)

        save_path = model.save(str(tmp_path))
        loaded = RandomForestDetector.load(save_path)

        original_preds = model.predict(self.X_test)
        loaded_preds = loaded.predict(self.X_test)
        assert np.array_equal(original_preds, loaded_preds)


# Evaluation tests
class TestEvaluation:
    def test_confusion_matrix_plot(self, tmp_path):
        from src.evaluation import plot_confusion_matrix
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 1])
        path = plot_confusion_matrix(y_true, y_pred, "Test Model", str(tmp_path))
        assert os.path.exists(path)

    def test_model_comparison_plot(self, tmp_path):
        from src.evaluation import plot_model_comparison
        metrics = [
            {"model": "Model A", "accuracy": 0.9, "precision": 0.88,
             "recall": 0.85, "f1": 0.86, "roc_auc": 0.92, "avg_precision": 0.87},
            {"model": "Model B", "accuracy": 0.88, "precision": 0.85,
             "recall": 0.80, "f1": 0.82, "roc_auc": 0.89, "avg_precision": 0.83},
        ]
        path = plot_model_comparison(metrics, str(tmp_path))
        assert os.path.exists(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
