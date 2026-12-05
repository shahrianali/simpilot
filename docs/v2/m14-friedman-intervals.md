# M14 · 90% prediction intervals on Friedman

The intervals contained the observed response in **828 of 900 predictions (92.0%)**. Their average width from lower to upper endpoint was **10.56 synthetic response units**. Each of three forests predicted the same 300 validation rows. For example, on its first row the seed-11 forest predicted 18.79, gave a range of 13.64 to 23.95, and the observed value was 18.85.

| Training seed | Responses inside interval | Coverage | Full width |
| ---: | ---: | ---: | ---: |
| 11 | 276 / 300 | 92.0% | 10.310 |
| 29 | 274 / 300 | 91.3% | 10.029 |
| 47 | 278 / 300 | 92.7% | 11.331 |

## How the range was chosen

We used the original complete synthetic Friedman features and noisy response, generation seed 2026 and historical split seed 4101. Before acquisition, a uniform draw with seed 1401 reserved 100 rows from the 1,400-row pool for calibration. Each forest acquired 100 training labels from the remaining 1,300 rows: 20 to start, then eight batches of 10. Only the final 64-tree model was fitted. Each run used 200 labels of supervision, including calibration. The 300 existing validation labels were used for scoring. The Friedman and concrete final tests stayed sealed.

For each forest, we sorted the 100 absolute prediction errors on calibration rows and took the 91st smallest error. This uses the one-based finite-sample rank `ceil(0.90 × (n + 1))`. The chosen error is the distance from the point prediction to each endpoint. Endpoints count as covered. Every prediction from one forest therefore has the same width. If the required rank exceeds the calibration sample size, the implementation gives an unbounded interval. [Split-conformal method](https://arxiv.org/abs/2107.07511)

## Where coverage varied

In the prespecified group with x1 below 0.5, 407 of 432 predictions were covered (94.2%, 144 distinct rows). At x1 of 0.5 or above, 421 of 468 were covered (90.0%, 156 distinct rows). Both groups had an average width of 10.56. The 90% target applies across draws when calibration and future examples are exchangeable and the predictor is fitted independently of calibration. Coverage on any particular row, subgroup or validation sample can vary.

This is a development result on one historical validation split. All three fits shared the calibration and evaluation rows. Replay verifies the computation. Independent confirmation on freshly generated data and testing under a change in the input distribution remain open.

## Reproduce

From the repository root with the project environment active, choose two new output directories.

```bash
python -m simpilot.conformal --out artifacts/m14-first
python -m simpilot.conformal --reference artifacts/m14-first --out artifacts/m14-repeat
```

The output records partition IDs, label histories, model settings, calibration predictions and residuals, interval endpoints, actual responses and coverage by seed and slice. The two measured runs produced byte-identical row-level results and summaries. The summary SHA-256 was `344e9c94451eeb8893cdbb92506cf46ebebfaea4215418f343d42238e62db908`. [Verification log](../progress.md)

## Independent confirmation and input shift

We rebuilt the three original forests and verified their acquisition histories, settings, calibration scores, radii and historical validation predictions against the saved M14 run. We then applied the frozen radii to two fresh samples. Both used the same Friedman response and noise generator. The ordinary sample used 500 rows (generation seed 14021). For the shift we generated 5,000 independent rows (seed 14022) and took the first 500 whose first input was at least 0.8. Selection used only that input. Each population was scored by all three forests.

| Training seed | Fresh hits / 500 | High-input hits / 500 | Full width in either sample |
| ---: | ---: | ---: | ---: |
| 11 | 446 | 456 | 10.310 |
| 29 | 461 | 439 | 10.029 |
| 47 | 470 | 457 | 11.331 |
| **Combined coverage and mean width** | **91.8%** | **90.1%** | **10.557** |

The ordinary sample closely reproduced the historical 92.0% coverage. Average coverage was 1.7 percentage points lower on the high-input sample. One of the three forests covered more of the shifted rows. These counts describe one fresh sample per population and do not establish the size of a general shift effect. The widths stayed fixed because each forest used its original calibration radius for every prediction. The usual 90% coverage assurance assumes that future cases and calibration cases are exchangeable. The deliberately shifted population changes that assumption.

From the project root, first create the reference with the command above, then run:

```bash
python -m simpilot.conformal_shift --reference artifacts/m14-first --out artifacts/m14-fresh-shift
```

Each model still uses 100 training and 100 calibration labels. The 1,000 additional distinct responses were used exclusively for evaluation. The output includes the generator settings, source hashes, per-seed endpoints and aggregate coverage and width.
