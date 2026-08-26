"""End-to-end implementation of the paper's GWO-GA-LSTM framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .ga import GAConfig, GAResult, GeneticAlgorithm, Hyperparameters
from .gwo import BinaryGreyWolfOptimizer, GWOConfig, GWOResult, paper_fitness
from .metrics import classification_metrics
from .model import LSTMClassifier, TrainConfig
from .preprocessing import DatasetSplit, prepare_path


@dataclass(frozen=True)
class PipelineConfig:
    """Experiment settings; the paper's discovered LSTM values are the defaults."""

    random_state: int = 42
    test_size: float = 0.20
    validation_size: float = 0.20
    batch_size: int = 256
    selection_epochs: int = 3
    ga_epochs: int = 5
    final_epochs: int = 20
    baseline_units: int = 32
    baseline_dropout: float = 0.20
    baseline_learning_rate: float = 0.001
    gwo: GWOConfig = field(default_factory=GWOConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    device: Optional[str] = None


@dataclass
class DetectionResult:
    """Artifacts produced by a fitted experiment."""

    model: LSTMClassifier
    data: DatasetSplit
    selected_indices: np.ndarray
    selected_features: list[str]
    hyperparameters: Hyperparameters
    metrics: dict[str, float | int]
    gwo: GWOResult
    ga: GAResult

    def summary(self) -> dict:
        return {
            "selected_features": self.selected_features,
            "selected_feature_count": len(self.selected_features),
            "hyperparameters": {
                "hidden_units": self.hyperparameters.hidden_units,
                "dropout": self.hyperparameters.dropout,
                "learning_rate": self.hyperparameters.learning_rate,
            },
            "metrics": self.metrics,
            "gwo_evaluations": self.gwo.evaluations,
            "ga_evaluations": self.ga.evaluations,
        }


class GwoGaLstmPipeline:
    """Sequential BGWO -> GA -> final LSTM detector."""

    def __init__(self, config: PipelineConfig = PipelineConfig()) -> None:
        self.config = config
        self.result: Optional[DetectionResult] = None

    def _train_config(self, *, epochs: int, params: Hyperparameters) -> TrainConfig:
        return TrainConfig(
            epochs=epochs,
            batch_size=self.config.batch_size,
            hidden_units=params.hidden_units,
            dropout=params.dropout,
            learning_rate=params.learning_rate,
            seed=self.config.random_state,
            device=self.config.device,
        )

    def fit(self, dataset_path: str | Path, label_column: Optional[str] = None) -> DetectionResult:
        data = prepare_path(
            dataset_path,
            label_column=label_column,
            test_size=self.config.test_size,
            validation_size=self.config.validation_size,
            random_state=self.config.random_state,
        )

        def feature_objective(mask: np.ndarray) -> float:
            indices = np.flatnonzero(mask)
            if indices.size == 0:
                return 1.0
            params = Hyperparameters(
                self.config.baseline_units,
                self.config.baseline_dropout,
                self.config.baseline_learning_rate,
            )
            candidate = LSTMClassifier(len(indices), self._train_config(epochs=self.config.selection_epochs, params=params))
            candidate.fit(data.x_train[:, indices], data.y_train)
            validation_predictions = candidate.predict(data.x_val[:, indices])
            score = classification_metrics(data.y_val, validation_predictions)
            return paper_fitness(float(score["accuracy"]), mask, self.config.gwo.accuracy_weight)

        gwo = BinaryGreyWolfOptimizer(data.n_features, self.config.gwo).optimize(feature_objective)
        selected_indices = np.flatnonzero(gwo.mask)

        def hyperparameter_objective(params: Hyperparameters) -> float:
            candidate = LSTMClassifier(
                len(selected_indices), self._train_config(epochs=self.config.ga_epochs, params=params)
            )
            candidate.fit(data.x_train[:, selected_indices], data.y_train)
            predictions = candidate.predict(data.x_val[:, selected_indices])
            return float(classification_metrics(data.y_val, predictions)["f1"])

        ga = GeneticAlgorithm(self.config.ga).optimize(hyperparameter_objective)
        final_model = LSTMClassifier(
            len(selected_indices), self._train_config(epochs=self.config.final_epochs, params=ga.hyperparameters)
        )
        final_model.fit(data.x_train[:, selected_indices], data.y_train)
        test_predictions = final_model.predict(data.x_test[:, selected_indices])
        metrics = classification_metrics(data.y_test, test_predictions)

        self.result = DetectionResult(
            model=final_model,
            data=data,
            selected_indices=selected_indices,
            selected_features=[data.feature_names[i] for i in selected_indices],
            hyperparameters=ga.hyperparameters,
            metrics=metrics,
            gwo=gwo,
            ga=ga,
        )
        return self.result

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict from already scaled full-width features after fitting."""

        if self.result is None:
            raise RuntimeError("fit must be called before predict")
        return self.result.model.predict(np.asarray(x)[:, self.result.selected_indices])
