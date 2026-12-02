# SimPilot
SimPilot compares label acquisition policies for numeric regression at matched budgets. Its three registered algorithms sample uniformly, rank candidates by tree disagreement, or select a diverse batch from a high-disagreement shortlist. A paired experiment can run an ordered list of versioned variants with independent label histories, shared starting examples, shared learner settings and a named reference policy. [Three-variant demo and policy configuration](docs/v2/m9-policies.md)

## Run the synthetic demo

On Ubuntu 24.04, install Python 3.12 with venv support and gnuplot with the pngcairo terminal (`python3-venv` and `gnuplot-nox`). Run these commands from the project root. Choose new output paths for later runs.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m simpilot run --config examples/paired.json --mode development --out artifacts/clean-demo
.venv/bin/python -m simpilot reproduce --bundle artifacts/clean-demo --out artifacts/clean-repeat
```

Open `artifacts/clean-demo/report.md` for the two learning curves or `validation_summary.csv` for the values behind them. This demo generates synthetic Friedman data locally. Development mode scores validation at each budget. For explicit final-mode evaluation, the engine first freezes every trajectory, records test inspection, then reconstructs each checkpoint. [Run and reproduction guide](docs/reproduce.md)

## Mixed numeric and categorical regression

Select numeric or categorical feature roles in the upload form, or declare them in dataset contract version 2. Choose whether to reject or impute blank feature cells. Each acquisition checkpoint fits its own encoder on the labels acquired so far. The forest receives median-imputed numeric inputs and one-hot categorical inputs, with separate missing and unknown-category indicators.

For the local Forest Fires download, place the pinned CSV at `datasets/forest+fires/forestfires.csv` and run the [mixed-input example](examples/forestfires-mixed.json) from the project root. It uses month and weekday as categorical inputs and predicts burned area for held-out observations on the same population.

```bash
.venv/bin/python -m simpilot run --mode development --config examples/forestfires-mixed.json --out artifacts/mixed-demo
```

## Real-data result

On I-Cheng Yeh’s UCI Concrete Compressive Strength dataset, uniform acquisition produced the lowest mean validation MAE at 100 labels on the chosen split. The budget includes 20 initial labels. All five predeclared paired seeds completed.

| Acquisition policy | MAE (MPa) | RMSE (MPa) |
| --- | ---: | ---: |
| Uniform random | 7.1873 | 9.4990 |
| Forest disagreement | 8.4301 | 11.0175 |
| Disagreement with within-batch diversity | 7.5812 | 9.4301 |

[M10 experiment, paired effects and measured curves](docs/v2/m10-concrete.md)

The 1,030 observations span 427 exact mixture formulations. Measurements of one formulation stay in the same partition across ages. Results describe one grouped validation split; the five seeds vary the sampling and fitting randomness. Label acquisition is simulated from already measured outcomes. [Dataset attribution, conversion and example config](examples/concrete/README.md) · [Measured curve data](docs/concrete-validation.csv)

![Validation learning curves, paired error table and predictions from the concrete workbench run](docs/screenshots/concrete-validation.png)

## How the workbench runs

- **Engine and CLI.** The `simpilot` package validates roles and numeric values, partitions IDs and groups, runs the private label oracle and policies, and exports checksummed bundles. It runs independently of Django.
- **Web and queue.** Django handles CSV inspection, configuration and run submission. PostgreSQL stores frozen specifications, run attempts, progress and artifact references. The worker claims one attempt in a short transaction, runs the engine, verifies the files and publishes the result. The UI can cancel, retry or recover stale attempts. [Database, server and worker setup](docs/workbench.md)
- **Reports.** Each completed bundle contains histories, per-seed metrics, predictions, timing, split IDs and charts. The primary metric is MAE in the target unit. The displayed error bars summarize the spread over paired seeds.

## Checks and release scope

The GitHub Actions workflow defines separate engine and PostgreSQL 16 jobs on pushes, pull requests and manual dispatch. The test scripts use generated fixtures. Network access is needed for dependency installation; the test data and the smoke run are local. From an activated Python 3.12 environment on Ubuntu:

```bash
python -m pip install -r requirements.lock
bash scripts/ci-engine.sh
python -m pip install -r requirements-workbench.lock
bash scripts/ci-postgres.sh
```

The PostgreSQL script needs a non-root OS user and the Ubuntu PostgreSQL 16 server and client binaries. It creates, tests and stops its own cluster in a private temporary directory. [CI workflow](.github/workflows/tests.yml) · [Verification record](docs/progress.md) · [Two-minute demonstration](docs/demo.md)

The local single-owner workbench, three acquisition policies, synthetic and concrete examples, recovery and verified exports are implemented. External simulator integration, additional task types and hosted multi-user operation are future work.
