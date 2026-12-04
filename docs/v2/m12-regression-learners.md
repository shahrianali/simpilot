# M12 regression learner comparison

At 100 training labels, CatBoost had the lowest mean validation MAE for each of the three acquisition policies on both datasets. Random acquisition gave CatBoost its lowest concrete MAE (6.7478 MPa). GSx gave it its lowest Friedman MAE (1.9966 synthetic response units). Concrete RMSE favored CatBoost with iGS (8.5517 MPa).

## Protocol

Each seed started all nine learner/policy combinations with the same 20 pool labels. Eight batches of 10 brought each trajectory to 100. A fresh model was fit and scored at each checkpoint. Random and GSx acquired identical ordered rows across learners at every round. iGS used the current learner’s predictions, so subsequent batches could differ. Random and GSx therefore isolate the learner effect on identical training samples. The iGS rows compare coupled learner and selection decisions.

The split seed was 4101. Concrete used a mixture-group split (736 pool, 163 validation, 131 test) and acquisition seeds 11, 29, 47, 71 and 101. Synthetic Friedman used 1,400 pool, 300 validation and 300 test rows, generation seed 2026, and acquisition seeds 11, 29 and 47. Only validation rows were scored. The concrete final-test ledger recorded zero inspections before and after the benchmark.

Settings were fixed in advance for these runs. The historical random forest used 64 trees, maximum depth 10 and minimum leaf size 2. Linear regression used ordinary least squares with an intercept on the original numeric inputs. CPU CatBoost 1.2.8 used 64 boosting iterations, depth 6, learning rate 0.1 and RMSE loss. The forest and CatBoost received the same derived checkpoint seed. Linear regression is deterministic. Each benchmark process was limited to one CPU. No hyperparameter search or validation-based early stopping was used.

## Validation results at 100 labels

MAE and RMSE are the arithmetic means of the seed-specific metrics. The SD column measures the sample standard deviation of MAE across acquisition seeds on the single fixed validation split. Lower error is better. The two datasets use different response scales.

### Concrete (MPa)

| Learner | Acquisition | Mean MAE | MAE seed SD | Mean RMSE |
| --- | --- | ---: | ---: | ---: |
| Random forest | Random | 7.1873 | 0.5423 | 9.4990 |
| Random forest | GSx | 7.2668 | 0.7886 | 9.1380 |
| Random forest | iGS | 7.4116 | 0.4303 | 9.4363 |
| Linear regression | Random | 9.1452 | 0.3034 | 11.9880 |
| Linear regression | GSx | 9.3775 | 0.3285 | 11.9600 |
| Linear regression | iGS | 9.6795 | 0.3564 | 12.1716 |
| CatBoost | Random | 6.7478 | 0.3719 | 8.7377 |
| CatBoost | GSx | 7.0314 | 0.7226 | 8.6829 |
| CatBoost | iGS | 6.9697 | 0.7104 | 8.5517 |

### Friedman (synthetic response units)

| Learner | Acquisition | Mean MAE | MAE seed SD | Mean RMSE |
| --- | --- | ---: | ---: | ---: |
| Random forest | Random | 2.4314 | 0.0476 | 3.0176 |
| Random forest | GSx | 2.1701 | 0.0451 | 2.7313 |
| Random forest | iGS | 2.3405 | 0.0388 | 2.9611 |
| Linear regression | Random | 2.2250 | 0.0577 | 2.8623 |
| Linear regression | GSx | 2.2398 | 0.0538 | 2.8475 |
| Linear regression | iGS | 2.4010 | 0.1077 | 3.0383 |
| CatBoost | Random | 2.1683 | 0.0938 | 2.7246 |
| CatBoost | GSx | 1.9966 | 0.0227 | 2.5071 |
| CatBoost | iGS | 2.1439 | 0.1973 | 2.6913 |

## Reproduce locally

From the project root, activate the project virtual environment and prepare the grouped concrete CSV as described in the existing concrete example. Install the optional benchmark dependency. Use a fresh output directory for each run.

```bash
python -m pip install -r requirements.lock
python -m pip install 'catboost==1.2.8'
OPENBLAS_NUM_THREADS=1 python -m simpilot.benchmark --config examples/concrete/m12.json --out artifacts/concrete-models-new
OPENBLAS_NUM_THREADS=1 python -m simpilot.benchmark --config examples/m12-friedman.json --out artifacts/friedman-models-new
```

To check continuity with an existing sealed forest run, append `--reference artifacts/m12-concrete` or `--reference artifacts/m12-friedman`. The comparison checks the configuration, partition IDs and archived forest trajectories. Each output directory contains the split, configuration, library versions, ordered acquisitions, validation predictions, checkpoint timings and metrics. The completed `summary.json` contains MAE and RMSE at every checkpoint for every combination.

The results describe these two validation splits and fixed settings. The small number of seeds measures sensitivity to the starting labels and sampling choices. Performance on new mixtures or independent dataset samples remains an open question.
