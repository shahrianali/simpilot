# M22 — Can earlier experiments tell us which acquisition policy to use?

Choosing well-spaced inputs (GSx) gave the lowest average error on both development families. It lost to random sampling on average on both fresh families. This rule produces an auditable suggestion, but these results do not support making GSx the automatic default.

| Held-out validation family | Random | Tree disagreement | Disagreement + diversity | GSx (recommended) | iGS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 3.991 | 4.194 | 3.907 | 4.044 | 3.679 |
| Yacht | 0.737 | 0.710 | 0.686 | 1.201 | 0.684 |

Entries are final validation mean absolute errors averaged over three paired seeds. Smaller is better. Compare within each row because the response scales differ. On Airfoil, GSx lost to random for every seed, by 0.015 to 0.095 error units. On Yacht it beat random once by 0.008 and lost twice, by 0.188 and 1.214. iGS, which also uses the responses observed so far, had the lowest average error on both families. That comparison used the confirmation outcomes and would need fresh families before promoting iGS. [Seed-level results](m22-confirmation.json)

## Decision before confirmation

1. Restrict the evidence to complete M12 numeric-regression validation bundles with the same forest, 20 initial labels, 10-label batches, a total of 100 labels and unit label cost. Read only development metrics from Friedman and concrete. Use their three shared seeds (11, 29 and 47).
2. Average final MAE over the seeds for each family and policy. Rank the five policies within each family, averaging tied positions. Give both families equal weight. Choose the supported candidate with the lowest average rank. For exact ties prefer random, then sort by policy ID.
3. At recommendation time the caller supplies the task contract and available policy IDs. The decision uses the saved ranks and abstains on an incompatible contract or an empty supported candidate set. Its uncertainty statement describes the two-family evidence base. The ranks are descriptive and have no probability interpretation. The classification, missingness, repeated-measurement and fidelity experiments address different objectives or costs and do not enter this comparison. [Frozen rule and development measurements](m22-rule.json)

## Independent family evaluation

Use previously inventoried Airfoil Self-Noise and Yacht Hydrodynamics files, pinned by SHA-256. Predict the last column using all preceding numeric columns. Keep all frequency measurements for the same Airfoil setup together, grouping by the four other predictors. Keep all speeds for a yacht hull together, grouping by its five shape descriptors. This evaluates transfer to unseen setups. Apply the existing group split with seed 4101. Airfoil validation covers 238 rows in 16 setups and Yacht validation covers 56 rows in four hulls. Each selection policy sees the same initial pool IDs per seed and acquires exactly 100 distinct pool labels. Score the final forest on validation only.

The two families and three seeds give limited evidence about transfer. All three seeds use the same validation setups within each family. No test-set scoring or model tuning was needed. The decision file is written before reading either confirmation source. [Evaluation runner](../../simpilot/recommendation_trial.py)

## Run in the project environment

The recommendation CLI works from the checked-in evidence without a dataset or database. The confirmation command needs the two local files listed in the [dataset inventory](dataset-inventory.csv) and a fresh output directory.

```bash
.venv/bin/python -m simpilot.recommendation --rule docs/v2/m22-rule.json --contract examples/m22-contract.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.recommendation_trial --out artifacts/my-m22-run
```

To reconstruct the rule from the original M12 bundles, call `simpilot.recommendation.freeze(Path("artifacts"))`. The output contains each metrics file's source hash and all 30 development MAEs. The confirmation output contains the frozen decision, family splits, training histories, validation predictions and all policy summaries.
