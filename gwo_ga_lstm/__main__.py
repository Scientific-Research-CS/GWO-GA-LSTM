"""CLI: python -m gwo_ga_lstm --data path/to/csv-or-directory"""

from __future__ import annotations

import argparse
import json

from .ga import GAConfig
from .gwo import GWOConfig
from .pipeline import GwoGaLstmPipeline, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the paper's GWO-GA-LSTM DDoS detector")
    parser.add_argument("--data", required=True, help="CIC CSV file or directory of CSV files")
    parser.add_argument("--label", default=None, help="Label column (default: infer Label/Class/Target)")
    parser.add_argument("--gwo-population", type=int, default=10)
    parser.add_argument("--gwo-iterations", type=int, default=10)
    parser.add_argument("--ga-population", type=int, default=10)
    parser.add_argument("--ga-generations", type=int, default=10)
    parser.add_argument("--selection-epochs", type=int, default=3)
    parser.add_argument("--ga-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20, help="Final LSTM training epochs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="PyTorch device, e.g. cpu or cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig(
        random_state=args.seed,
        batch_size=args.batch_size,
        selection_epochs=args.selection_epochs,
        ga_epochs=args.ga_epochs,
        final_epochs=args.epochs,
        device=args.device,
        gwo=GWOConfig(
            population_size=args.gwo_population,
            iterations=args.gwo_iterations,
            seed=args.seed,
        ),
        ga=GAConfig(
            population_size=args.ga_population,
            generations=args.ga_generations,
            seed=args.seed,
        ),
    )
    result = GwoGaLstmPipeline(config).fit(args.data, label_column=args.label)
    print(json.dumps(result.summary(), indent=2))


if __name__ == "__main__":
    main()
