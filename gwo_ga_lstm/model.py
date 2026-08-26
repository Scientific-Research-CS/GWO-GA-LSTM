"""PyTorch LSTM classifier used by the optimization pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int) -> None:
    """Make candidate-model comparisons as repeatable as practical."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LSTMNetwork(nn.Module):
    """One LSTM layer followed by dropout and a binary logit head.

    Flow records are represented as one-step sequences by default.  Keeping the
    sequence dimension explicit makes the implementation compatible with real
    temporal windows without changing the network.
    """

    def __init__(self, input_size: int, hidden_units: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        last_output = sequence_output[:, -1, :]
        return self.output(self.dropout(last_output)).squeeze(-1)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 256
    hidden_units: int = 109
    dropout: float = 0.31
    learning_rate: float = 0.0097
    seed: int = 42
    device: Optional[str] = None


class LSTMClassifier:
    """Trainable wrapper with a scikit-learn-like interface."""

    def __init__(self, input_size: int, config: TrainConfig) -> None:
        if input_size < 1:
            raise ValueError("input_size must be positive")
        if config.hidden_units < 1 or config.epochs < 1 or config.batch_size < 1:
            raise ValueError("epochs, batch_size, and hidden_units must be positive")
        if not 0 <= config.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if config.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.input_size = input_size
        self.config = config
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        seed_everything(config.seed)
        self.network = LSTMNetwork(input_size, config.hidden_units, config.dropout).to(self.device)
        self.history: list[float] = []

    @staticmethod
    def _tensor_data(x: np.ndarray, y: Optional[np.ndarray] = None) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        values = np.asarray(x, dtype=np.float32)
        if values.ndim == 2:
            values = values[:, None, :]
        if values.ndim != 3:
            raise ValueError("x must have shape (samples, features) or (samples, timesteps, features)")
        targets = None if y is None else torch.as_tensor(np.asarray(y, dtype=np.float32))
        return torch.as_tensor(values), targets

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LSTMClassifier":
        features, targets = self._tensor_data(x, y)
        assert targets is not None
        if features.shape[-1] != self.input_size:
            raise ValueError(f"Expected {self.input_size} features, got {features.shape[-1]}")
        loader = DataLoader(
            TensorDataset(features, targets),
            batch_size=min(self.config.batch_size, len(features)),
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        self.network.train()
        self.history = []
        for _ in range(self.config.epochs):
            total_loss = 0.0
            count = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.network(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(batch_x)
                count += len(batch_x)
            self.history.append(total_loss / max(count, 1))
        return self

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        features, _ = self._tensor_data(x)
        if features.shape[-1] != self.input_size:
            raise ValueError(f"Expected {self.input_size} features, got {features.shape[-1]}")
        self.network.eval()
        probabilities = torch.sigmoid(self.network(features.to(self.device)))
        return probabilities.cpu().numpy()

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        return (self.predict_proba(x) >= threshold).astype(np.int64)

    def state_dict(self) -> dict:
        """Return a CPU copy suitable for serialization."""

        return {key: value.detach().cpu() for key, value in self.network.state_dict().items()}
