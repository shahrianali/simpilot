# M17 — When is it worth measuring the same input again?

At the same cost, repeating a noisy measurement helped on one held-out response and hurt on the other. The adaptive policy also kept repeating measurements when noise was negligible. The experiment therefore gives no general reason to prefer this rule to visiting new inputs.

## Results at 60 simulated cost units

Each cell averages the same three seeds. MAE measures the distance from the true noiseless response in synthetic response units. Lower is better. Coverage visits the available input farthest from the measured inputs. The fixed policy follows a repeat schedule chosen during development.

| Function | Instrument | Adaptive MAE | Coverage MAE | Fixed MAE | Adaptive repeats | Lowest mean MAE among 12 policies |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Kink | Input-dependent noise | 0.07883 | 0.09595 | 0.09096 | 39.3 | Gain without cost weighting |
| Bump | Input-dependent noise | 0.29835 | 0.26988 | 0.30439 | 39.3 | Coverage |
| Kink | Nearly noiseless | 0.04637 | 0.04709 | 0.04460 | 38.0 | New sites only, integrated gain |
| Bump | Nearly noiseless | 0.44648 | 0.31152 | 0.41908 | 38.0 | Coverage |
| Kink | Uniform noise | 0.19740 | 0.15917 | 0.14787 | 32.0 | Local gain |
| Bump | Uniform noise | 0.39759 | 0.39851 | 0.34586 | 32.0 | Fixed 50% |
| Kink | Reversed noise profile | 0.47674 | 0.34107 | 0.40252 | 39.3 | Coverage |
| Bump | Reversed noise profile | 0.64356 | 0.61513 | 0.77283 | 39.3 | GP IMSPE |
| Kink | Correlated repeats | 0.42867 | 0.12821 | 0.35971 | 39.3 | New-site uncertainty per cost |
| Bump | Correlated repeats | 0.53207 | 0.33662 | 0.47715 | 39.3 | New sites only, integrated gain |

The kink changes slope at 0.37. The bump concentrates the signal around 0.83. Both are outside the five-term predictor's function family. The adaptive selector uses assumed noise, locations and costs to anticipate reductions in uncertainty. Its choices therefore do not respond to an unexpected bump. Under correlated repeats, several readings at one location share the same random offset. The biggest individual loss against coverage was 0.69808 MAE on the correlated kink, seed 59.

## What drove the result?

The following averages give each of the ten family/instrument combinations equal weight. Fresh MAE uses an independently noisy response at each evaluation point. Curve MAE is the mean latent MAE at integer budgets 12 through 60 inclusive, carrying the most recent fit forward. Hits count trajectories that ever reached the prespecified latent MAE of 0.25, including during initialization. Query time measures cumulative selection time per trajectory on the original machine. It excludes measurement and downstream evaluation.

| Policy | Final latent MAE | Fresh MAE | Curve MAE | Mean sites | Mean repeats | Hits / 30 | Mean query ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive integrated gain per cost | 0.35461 | 0.68019 | 0.37933 | 19.7 | 37.6 | 14 | 3.02 |
| Same rule restricted to new sites | 0.28298 | 0.64411 | 0.34545 | 51.9 | 0 | 16 | 3.27 |
| Same rule with a flat selection noise profile | 0.36709 | 0.68548 | 0.39737 | 22.9 | 34.4 | 15 | 3.42 |
| Single-site variance reduction per cost | 0.33945 | 0.68311 | 0.39104 | 14.1 | 43.2 | 14 | 3.36 |
| Integrated gain without cost weighting | 0.34223 | 0.68162 | 0.40355 | 20.1 | 32.9 | 15 | 3.19 |
| Coverage | 0.27031 | 0.63587 | 0.34274 | 45.3 | 0 | 15 | 3.36 |

Removing the repeat option improved average latent error. The quiet runs directly failed the planned check that the policy would largely avoid redundant readings. These are descriptive results from two held-out functions and three seeds. A real instrument with genuine replicate readings and measured costs would be needed to draw a practical cost-saving conclusion. [All 120 policy summaries, including per-seed costs to target](m17-results.json)

## Protocol and evidence

- Development used the quadratic function and seeds 11, 29 and 47. At the end of development the selected schedule repeated every second post-initial action under noise and every fourth in the quiet regime. The noisy schedule also applied to the three stress regimes. The earlier wave pilot is recorded in [the progress log](../progress.md#m17-started--controlled-new-versus-repeat-pilot).
- Confirmation crossed two fresh function families, five instrument regimes, twelve policies and seeds 13, 37 and 59. Each trajectory began with the same six sites for its seed, drawn from 101 sites. Quiet measurements cost one unit each. Elsewhere, a new site's parity determined whether its first reading cost one or two units. Repeats cost one. A new-only selector reserves its last affordable one-unit site when necessary to spend the full budget.
- Every policy fit the same ridge predictor with inverse-variance observation weights, using only acquired readings. The evaluator scored a separate 200-point midpoint grid. The assumed standard deviations were 0.25 below 0.65 and 1.5 above or at 0.65, 0.001 throughout for the quiet instrument, and 0.75 throughout for uniform noise. The reversed-noise instrument swapped the two actual scales. The correlated instrument used within-site correlation 0.8 while the model continued to assume independence.
- The adaptive rule scores each affordable action by its predicted one-step reduction in average latent variance across 101 sites per charged unit. Each event records site, replicate number, observed value, score, action cost, cumulative cost and evaluation errors. The observation generator keys each reading to family, regime, seed, site and replicate. Policies sharing that address receive the same reading. The six initialization events have no selection score.
- The forest comparator uses dispersion among 64 trees to choose new sites. The Gaussian-process comparator uses a finite-grid one-step integrated mean squared prediction error (IMSPE) criterion, with a squared-exponential kernel of length scale 0.2. The research question here concerns the cost-aware allocation rule under a paired downstream fit. Replicate-versus-explore design and IMSPE have established precedent. [Binois et al.](https://arxiv.org/abs/1710.03206)

## Reproduction

From the repository root with its Python dependencies installed, choose a fresh output directory for each run.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.replication_confirmation --out artifacts/m17-closure-replay
.venv/bin/python -m unittest discover -s tests -p test_replication.py
```

The closure replay matched the original protocol, all 12 development trajectories, and every scientific field of all 360 held-out trajectories, including selected rows, readings, scores and errors. Only elapsed query time was excluded from the comparison. A separate calculation checked all 18,383 held-out observation records for cost and replicate accounting, verified identical readings at shared addresses, independently refit the final weighted regression for every trajectory and reconstructed the curve means and target-crossing costs. The concrete final test stayed sealed. The shared project inspection ledger returned zero for its dataset version.
