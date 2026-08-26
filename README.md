# GWO-GA-LSTM DDoS detector

A Python implementation of **“Enhancing Cyber-Resilience in the Internet of Vehicles via Metaheuristic-Optimized Long Short-Term Memory Neural Networks”**.

The implementation follows the paper's four stages:

1. Clean CICDDoS2019 flow CSVs, convert `BENIGN`/`Normal` to 0 and attacks to 1, then fit min-max scaling on the training split only.
2. Run Binary Grey Wolf Optimizer (BGWO) over a boolean feature mask. Its fitness is
   `0.95 * (1 - validation_accuracy) + 0.05 * selected_feature_fraction`.
3. Run a Genetic Algorithm over `[hidden_units, dropout, learning_rate]`, using tournament selection, simulated binary crossover, polynomial mutation, and validation F1 as the objective. Learning rate is searched logarithmically from `1e-4` to `1e-1`.
4. Train the selected one-layer LSTM with Adam and report accuracy, precision, recall, F1, FPR, and the confusion counts on unseen test data.

The paper reports a discovered configuration of 109 hidden units, 0.31 dropout, and 0.0097 learning rate, and a nine-feature solution. The paper does not publish the names of those nine features or the exact population/generation settings, so this implementation performs the search rather than hard-coding an undocumented mask.

## Install

Python 3.10+ is recommended.

```bash
python -m pip install -e .
```

## Run

`--data` may be one CIC CSV or a directory containing the CSV files:

```bash
python -m gwo_ga_lstm \
  --data ./CICDDoS2019 \
  --label Label \
  --gwo-population 20 --gwo-iterations 30 \
  --ga-population 20 --ga-generations 30 \
  --selection-epochs 5 --ga-epochs 10 --epochs 30
```

For a quick smoke run, use small populations and epochs:

```bash
python -m gwo_ga_lstm --data ./sample.csv \
  --gwo-population 3 --gwo-iterations 1 \
  --ga-population 2 --ga-generations 1 \
  --selection-epochs 1 --ga-epochs 1 --epochs 1
```

The output is JSON containing selected column names, optimized hyperparameters, and test metrics. Use `--device cuda` to run on a CUDA-capable PyTorch installation.

## Dataset expectations

The loader accepts numeric traffic-flow columns and a label column. It automatically ignores text columns such as IP addresses and timestamps after numeric coercion. The label can be numeric (`0`/`1`) or textual; `BENIGN`, `normal`, `legitimate`, and `0` are treated as normal and every other label as an attack. If the column is not named `Label`, `Class`, `Target`, `Attack`, or `Is_Attack`, pass `--label` explicitly.

A flow row is represented as a one-step sequence `(batch, 1, features)`, matching the tabular flow formulation in the paper while retaining an explicit sequence axis for future temporal windows.

## Important reproducibility note

The paper contains headline metrics but omits the exact feature names, optimizer population sizes, split indices, baseline classifier details, and hardware. Results therefore depend on the downloaded CICDDoS2019 release, random seed, and search budget. The reported FPR is computed conventionally as `FP / (FP + TN)`.
