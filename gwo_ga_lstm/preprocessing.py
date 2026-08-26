"""Data preparation for CICDDoS2019-style flow CSV files.

The paper describes min-max scaling and a binary Normal/DDoS target.  This module
fits every preprocessing object on the training partition only, which prevents the
validation and test sets from leaking information into feature selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


_LABEL_NAMES = ("label", "class", "target", "attack", "is_attack")
_NORMAL_LABELS = {"0", "benign", "normal", "legitimate", "normal traffic"}


@dataclass
class DatasetSplit:
    """Prepared train/validation/test arrays and the fitted feature scaler."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    scaler: MinMaxScaler

    @property
    def n_features(self) -> int:
        return self.x_train.shape[1]


def _csv_paths(path: str | Path) -> list[Path]:
    source = Path(path)
    if source.is_file():
        if source.suffix.lower() not in {".csv", ".txt"}:
            raise ValueError(f"Expected a CSV file, got: {source}")
        return [source]
    if source.is_dir():
        paths = sorted(source.rglob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"No CSV files found below {source}")
        return paths
    raise FileNotFoundError(f"Dataset path does not exist: {source}")


def load_cic_dataset(path: str | Path, label_column: Optional[str] = None) -> pd.DataFrame:
    """Load and concatenate one CSV or all CSVs in a directory.

    CICDDoS2019 is distributed as multiple large CSVs.  Reading a directory is
    therefore supported directly; all files must expose a compatible label column.
    """

    frames = []
    for csv_path in _csv_paths(path):
        frame = pd.read_csv(csv_path, low_memory=False)
        if frame.empty:
            continue
        frames.append(frame)
    if not frames:
        raise ValueError("The dataset contains no rows")
    data = pd.concat(frames, ignore_index=True, sort=False)
    if label_column is None:
        label_column = _find_label_column(data.columns)
    if label_column not in data.columns:
        raise KeyError(f"Label column {label_column!r} is not present in the data")
    return data


def _find_label_column(columns: Iterable[object]) -> str:
    by_lower = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in _LABEL_NAMES:
        if candidate in by_lower:
            return by_lower[candidate]
    raise KeyError(
        "Could not infer the label column. Pass label_column explicitly "
        "(for CICDDoS2019 this is normally 'Label')."
    )


def _binary_labels(values: pd.Series) -> np.ndarray:
    """Map CIC labels to 0=normal and 1=attack."""

    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.isna().any():
            raise ValueError("Numeric labels contain missing or non-numeric values")
        return (numeric.to_numpy(dtype=np.float32) > 0).astype(np.int64)

    normalized = values.astype(str).str.strip().str.lower()
    return (~normalized.isin(_NORMAL_LABELS)).astype(np.int64).to_numpy()


def _numeric_features(data: pd.DataFrame, label_column: str) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    labels = _binary_labels(data[label_column])
    candidate = data.drop(columns=[label_column]).copy()

    # CIC flow exports can contain spaces, infinities, and identifier columns.  A
    # numeric coercion retains all usable traffic features and drops non-feature text.
    numeric = candidate.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    usable = [name for name in numeric.columns if not numeric[name].isna().all()]
    numeric = numeric[usable]
    if numeric.shape[1] == 0:
        raise ValueError("No numeric feature columns remain after parsing the CSV")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0.0)
    return numeric, labels, [str(name) for name in numeric.columns]


def prepare_dataset(
    data: pd.DataFrame,
    *,
    label_column: Optional[str] = None,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
) -> DatasetSplit:
    """Clean, stratify, and min-max scale a dataframe.

    ``validation_size`` is expressed as a fraction of the full dataset, matching
    the common 60/20/20 split used by the paper's workflow.
    """

    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size and validation_size must be between 0 and 1")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1")
    if label_column is None:
        label_column = _find_label_column(data.columns)
    if label_column not in data.columns:
        raise KeyError(f"Label column {label_column!r} is not present in the data")

    features, labels, feature_names = _numeric_features(data, label_column)
    x = features.to_numpy(dtype=np.float32)
    y = labels.astype(np.int64)
    if np.unique(y).size < 2:
        raise ValueError("Both normal and attack samples are required")

    x_train, x_other, y_train, y_other = train_test_split(
        x, y, test_size=test_size + validation_size, stratify=y, random_state=random_state
    )
    relative_val = validation_size / (test_size + validation_size)
    x_val, x_test, y_val, y_test = train_test_split(
        x_other, y_other, test_size=1.0 - relative_val, stratify=y_other, random_state=random_state
    )

    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)
    return DatasetSplit(x_train, y_train, x_val, y_val, x_test, y_test, feature_names, scaler)


def prepare_path(
    path: str | Path,
    *,
    label_column: Optional[str] = None,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
) -> DatasetSplit:
    """Convenience wrapper combining :func:`load_cic_dataset` and preparation."""

    data = load_cic_dataset(path, label_column=label_column)
    return prepare_dataset(
        data,
        label_column=label_column,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_state,
    )
