# Reproduce the paired report

Use the repository root as the working directory. The recorded environment used Ubuntu, Python 3.12.3 and gnuplot 6.0 with the pngcairo terminal. On Ubuntu install python3-venv and gnuplot-nox if needed. From a fresh checkout with those prerequisites:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m unittest discover -s tests -v
```

All output directories must be new. For a sealed development run and its standalone report:

```sh
.venv/bin/python -m simpilot run --config examples/paired.json --mode development --out artifacts/my-dev
.venv/bin/python -m simpilot report --bundle artifacts/my-dev --out artifacts/my-validation-report
```

The following commands inspect the test population. Use the same frozen configuration and reference bundle. The final path repeats selection, freezes all histories, checks the reference, records inspection and reconstructs every checkpoint before reporting its test predictions.

```sh
.venv/bin/python -m simpilot run --config examples/paired.json --mode final --reference artifacts/my-dev --out artifacts/my-final
.venv/bin/python -m simpilot reproduce --bundle artifacts/my-final --out artifacts/my-reproduction
```

For the already completed run, use artifacts/m4-final as the reproduction input. Report-only rendering reads the supplied bundle; it neither runs acquisition nor accesses the source dataset. CSV reproductions can pass --data PATH to reproduce and must match the original byte hash. The default synthetic configuration regenerates its source.

The final bundle's report.md links the two learning curves. Each summary CSV gives the mean and sample standard deviation over paired seeds at each budget. metrics.csv and predictions.csv retain individual seed, model, split and budget; acquisitions.jsonl preserves request order. The shared audit database lives under artifacts/evaluation-audit in the project root. Retain it together with run outputs to preserve inspection history. Source hashes and requirements.lock are recorded in each final bundle. A clean source revision is unavailable for this workspace.
