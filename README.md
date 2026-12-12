# SimPilot

SimPilot helps you decide which samples to measure when labels cost time or money. Give it a dataset with known outcomes and a label budget. It hides the training outcomes, lets different methods choose which ones to reveal, and compares their predictions on the same validation rows.

For example, if you have strength measurements for 240 specimens, you can ask how well a model would predict strength after seeing just 100 of them.

## Run locally

Use Ubuntu 24.04 or Ubuntu 24.04 in WSL, with Python 3.12. Install the system dependencies once, then start the app as your normal user.

```bash
sudo apt install git make python3-venv postgresql-16 gnuplot-nox
git clone https://github.com/shahrianali/simpilot.git
cd simpilot
make run
```

Open [the local workbench](http://127.0.0.1:8765/). The first launch installs the Python dependencies, prepares PostgreSQL, and starts the web app and experiment worker. Ctrl+C stops the web app and worker. Your local database and uploaded files persist under `.m5/`. Use `PORT=8766 make run` if port 8765 is busy.

## Try your first experiment

1. Select **Try the synthetic example**. The app opens a generated materials dataset with its four columns already mapped.
2. Select **Review experiment**. The default methods start with the same 20 labels, acquire 10 per round, and stop at 100. One samples randomly. The other chooses rows where the trees in a random forest disagree most.
3. Keep **Development · validation only** selected and choose **Queue experiment**. Refresh the run page to see the worker's progress.
4. Open **View results**. Compare mean absolute error (MAE) at the same label count. An MAE of 3 MPa means predictions missed the measured strength by 3 MPa on average. **Download verified ZIP** gives you the underlying predictions and metrics.

The [in-app user guide](http://127.0.0.1:8765/guide/) is available from the navigation. Final evaluation is a separate action that records an inspection of the held-out test set.

## Bring your own dataset

Choose **CSV file** on the workbench, add a source description, and select **Inspect dataset**. Use a UTF-8 comma-separated file with unique headers, 200–10,000 observations, up to 50 input columns, and a maximum file size of 10 MiB. The web experiment predicts one numeric target. Each row needs a known target so SimPilot can replay the learning process.

On **Map your columns**, use the sample values to assign each column a role.

| Role | Example | When to use it |
| --- | --- | --- |
| Numeric input | Thickness in mm | A number available when making the prediction |
| Categorical input | Material grade | A known category or type |
| Target | Measured strength | The single outcome you want to predict |
| Row ID | Specimen ID | An optional unique identifier |
| Group | Batch ID | Related rows that must stay in the same partition |
| Other output | A second laboratory result | A measured outcome to exclude from inputs |
| Ignore | Operator notes | A column you want to leave out |

If an input is missing, choose whether to reject blanks or fill them using labeled training rows. Review the split sizes before queuing. Small numbers of distinct groups can leave too few examples for evaluation.

## How experiments work

Django handles uploads, mapping, and run submission. PostgreSQL stores the frozen experiment settings and worker progress. The independent Python engine partitions the data into a training pool, validation set, and final test set. At each budget it fits a model from the revealed pool labels, measures validation error, and saves the predictions. Paired seeds let you compare methods from matching starting samples.

In one held-out experiment, choosing well-spaced inputs ranked first on the two development datasets, but random sampling gave lower average error on both new datasets. The workbench makes these outcomes visible so you can choose a method using evidence from your own task. [Experiment and results](docs/v2/m22-recommendation.md)

## More workflows

- [Workspace setup and sharing](docs/workbench.md#collaborative-workbench) covers owner and viewer access, quotas, and worker configuration. Set `SIMPILOT_WORKSPACE_REQUIRED=1` for collaborative mode.
- [CLI and reproduction guide](docs/reproduce.md) explains how to replay an experiment from a saved bundle.
- [Experiment history](docs/progress.md) includes the classification, forecasting, uncertainty, and simulation studies, with their commands and measured results.

## Verify the installation

From the repository root with the local environment prepared, run both suites as a normal user. Each script invocation starts a disposable PostgreSQL cluster.

```bash
source .venv/bin/activate
bash scripts/ci-postgres.sh engine
bash scripts/ci-postgres.sh
```

The first command tests the engine and CLI replay. The second tests the workbench, including the database, workers, permissions, and HTTP workflows. [GitHub Actions workflow](.github/workflows/tests.yml)
