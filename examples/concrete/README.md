# Predicting concrete compressive strength

The M7 development example asks how accurately a random forest can predict strength in MPa for previously unseen mixture formulations at a specified age. The seven ingredient amounts (kg/m³) and age (days) are available at prediction time. The measured strength is the sole target. The five paired seeds, budgets and split are in paired.json.

## Data attribution and conversion

I-Cheng Yeh (1998), *Concrete Compressive Strength*, UCI Machine Learning Repository. DOI 10.24432/C5PK67. The data are available under Creative Commons Attribution 4.0. [Dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) · [License](https://creativecommons.org/licenses/by/4.0/)

The preparation script uses the repository's original nine-column CSV, checks its SHA-256, preserves every observation and appends mixture_id. The key hashes the seven ingredient quantities normalized as decimal numbers. Age stays a model input and does not enter the group key. Measurements of the same exact formulation are assigned together. This does not resolve dependencies between similar formulations or establish coverage of all concrete designs.

## Run locally

From the repository root with the documented engine environment and gnuplot installed:

```sh
.venv/bin/python examples/concrete/prepare.py
.venv/bin/python -m simpilot validate --config examples/concrete/paired.json --out artifacts/concrete-check
.venv/bin/python -m simpilot run --config examples/concrete/paired.json --mode development --out artifacts/concrete-dev
```

The first command downloads the public CSV. To use an already downloaded original file, pass `--source path/to/data.csv`. The conversion requires only Python's standard library. The synthetic demo and CI do not depend on this download. Choose unused result directories when rerunning.

The recorded example has 1,030 observations and 427 exact mixtures. Of those mixtures, 181 occur at multiple ages. All rows were retained, including 25 repeated records beyond first occurrences. At 100 labels the five-seed mean validation MAE was 7.1873 MPa under random acquisition and 8.4301 MPa under forest disagreement. The holdout test population remains sealed.
