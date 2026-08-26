"""GWO-GA-LSTM: DDoS detection with binary GWO and GA-optimized LSTM."""

from .pipeline import DetectionResult, PipelineConfig, GwoGaLstmPipeline
from .preprocessing import DatasetSplit, load_cic_dataset, prepare_dataset

__all__ = [
    "DatasetSplit",
    "DetectionResult",
    "GwoGaLstmPipeline",
    "PipelineConfig",
    "load_cic_dataset",
    "prepare_dataset",
]

__version__ = "0.1.0"
