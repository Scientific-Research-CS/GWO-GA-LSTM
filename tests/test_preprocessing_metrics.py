import numpy as np
import pandas as pd

from gwo_ga_lstm.metrics import classification_metrics
from gwo_ga_lstm.preprocessing import prepare_dataset


def test_prepare_dataset_maps_benign_and_scales_from_training():
    rows = 30
    data = pd.DataFrame(
        {
            "f1": np.arange(rows, dtype=float),
            "f2": np.r_[np.full(rows - 2, np.nan), 1.0, 2.0],
            "ignored_text": ["x"] * rows,
            "Label": ["BENIGN"] * 15 + ["DDoS"] * 15,
        }
    )
    split = prepare_dataset(data, random_state=4)
    assert split.x_train.shape == (18, 2)
    assert split.x_val.shape == (6, 2)
    assert split.x_test.shape == (6, 2)
    assert set(np.unique(split.y_train)) == {0, 1}
    assert np.all(split.x_train >= 0) and np.all(split.x_train <= 1)
    assert split.feature_names == ["f1", "f2"]


def test_metrics_use_standard_false_positive_rate():
    result = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert result["accuracy"] == 0.75
    assert result["precision"] == 2 / 3
    assert result["recall"] == 1.0
    assert result["f1"] == 0.8
    assert result["fpr"] == 0.5
    assert result["false_positives"] == 1
