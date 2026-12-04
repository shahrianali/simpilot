# M13 missing-data trial

Using the training average to fill a missing input reduced mean absolute error from 2.6914 to 2.6759 synthetic response units at 100 labels, a 0.58% reduction. All three seeds favored the average at that budget. The gain was small and varied by seed. The current median remains the default. This trial supports the average as an option for this particular missing-data scenario.

## What changed

We used the M12 synthetic Friedman population and deliberately hid the first input, x1, using a fixed 30% mask. This produced 452 missing values among 1,400 pool rows and 91 among 300 validation rows. The finding describes the simulated loss of one measurement. It does not estimate a real sensor failure rate.

The current approach fills a missing number with the median of the observed training values. The candidate uses their arithmetic mean. Both keep a flag so the model can tell when a value was missing. Both use zero if the training column is entirely missing. The proposed change tests whether the different placement of filled values changes the forest’s predictions.

## How the trial stayed paired

We split the original rows before masking. The mask is a deterministic function of the stable row ID and mask seed 1301. Its constructor receives development features only. The runner admits a pinned generator and builds the mask internally, without importing fitted objects, label-based diagnostics or externally chosen rows. The spec records the original dataset, split, derived inputs and validation ID/target fingerprints before model fitting.

Both arms shared one random acquisition history for each seed. They used 20 initial labels and eight batches of 10, the same checkpoint learner seeds, 64-tree forest and zero tuning trials. Each checkpoint fit its fill values from the revealed rows alone. Evaluation checked the ordered validation IDs and targets against the frozen fingerprint. The primary outcome was mean fill minus median fill in MAE at 100 labels. Before fitting, the rule assigned support if all three differences were negative, harm if all three were positive, and no clear benefit otherwise.

## Results at 100 labels

| Paired seed | Median-fill MAE | Mean-fill MAE | Mean minus median |
| ---: | ---: | ---: | ---: |
| 11 | 2.6914 | 2.6669 | −0.0245 |
| 29 | 2.5471 | 2.5449 | −0.0021 |
| 47 | 2.8358 | 2.8157 | −0.0201 |
| **Average** | **2.6914** | **2.6759** | **−0.0156** |

The sample SD of the three paired differences was 0.0118. Mean RMSE moved from 3.3845 to 3.3668. Mean fill had lower average MAE at eight of nine checkpoints. At 30 labels, median fill had the lower error by 0.0122.

| Validation rows | Count | Median-fill MAE | Mean-fill MAE |
| --- | ---: | ---: | ---: |
| x1 missing | 91 | 2.9477 | 2.9461 |
| x1 observed | 209 | 2.5798 | 2.5582 |

Most of the aggregate improvement came from rows with observed x1. Changing filled training values can also change the trees used for those rows. Total fitting and evaluation time across the 27 checkpoints per arm was 0.99 seconds for median and 0.96 seconds for mean in the original run. These single-run timings are descriptive. The evidence covers one fixed split and one simulated missingness pattern.

## Run and verify

From the repository root, with the project environment active, choose two new output directories.

```bash
python -m simpilot.intervention --out artifacts/m13-first
python -m simpilot.intervention --reference artifacts/m13-first --out artifacts/m13-repeat
```

The output includes the frozen specification, partition IDs, shared acquisition histories, fitted fill values, validation predictions, slice errors, timings and all nine paired checkpoints. Replay checks scientific equality and excludes elapsed times. The recorded result file SHA-256 is `bde4187ecafaa3c1f295d3fe704f60a127ec3f31568d6dc9bd61860f94098b88`. All 54 model checkpoints matched the archived M12 random trajectory’s training IDs, learner seeds, validation IDs and targets. We independently recalculated each MAE and RMSE from predictions. The concrete final-test ledger recorded zero inspections before and after the trial.

[Historical Friedman protocol](../../examples/m12-friedman.json) · [Trial implementation](../../simpilot/intervention.py) · [Verification log](../progress.md)
