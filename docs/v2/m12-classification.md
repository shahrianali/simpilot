# M12 classification validation

SimPilot can now compare learners that predict categories and policies that decide which examples to label. On the synthetic three-class dataset, CatBoost with margin sampling reached a mean macro-F1 of 0.9287 at 100 labels. Random selection with the same learner reached 0.8104. A different pair, logistic regression with margin sampling, gave the lowest mean log loss, 0.2398. Macro-F1 rewards correct decisions across all declared classes. Log loss also measures how confidently the learner assigns probabilities.

## Results at 100 labels

These are means over three paired seeds on one validation split. The SD column measures variation across these seeds. Higher macro-F1 and lower log loss and Brier score are better.

| Learner | Sampling | Macro-F1 | F1 seed SD | Log loss | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| Random forest | Random | 0.8093 | 0.0429 | 0.4500 | 0.1560 |
| Random forest | Margin | 0.9202 | 0.0049 | 0.2902 | 0.1197 |
| Random forest | Entropy | 0.9117 | 0.0090 | 0.3689 | 0.1274 |
| Logistic regression | Random | 0.7847 | 0.0329 | 0.4041 | 0.1677 |
| Logistic regression | Margin | 0.8932 | 0.0000 | 0.2398 | 0.0917 |
| Logistic regression | Entropy | 0.9045 | 0.0037 | 0.2518 | 0.0937 |
| CatBoost | Random | 0.8104 | 0.0469 | 0.3254 | 0.1543 |
| CatBoost | Margin | 0.9287 | 0.0074 | 0.3011 | 0.1202 |
| CatBoost | Entropy | 0.9234 | 0.0112 | 0.2774 | 0.1076 |

## What each run did

- The versioned synthetic generator used 1,000 examples, 10 numeric features, three classes with generation weights 70/20/10, 1% label flips and generation seed 2026. Split seed 4101 gave 700 pool, 150 validation and 150 sealed test rows. A separate binary CSV fixture exercises the same classification path. These benchmark scores describe the synthetic multiclass example.
- Paired seeds 11, 29 and 47 each provided a common random start of 20 labels, followed by eight batches of 10. The oracle charged each label once. Training used only revealed rows. The benchmark dropped test rows before fitting or scoring. Each run reused its checkpoint classifier for acquisition and validation.
- Margin ranks candidates by the smallest gap between the top two probabilities. Entropy ranks by the largest sum of `-p log(p)` across classes, with zero terms contributing zero. Both rank only remaining pool IDs, use one fitted model per batch, and break ties by ascending stable ID.
- Probability columns follow the declared class order. Unseen classes receive zero probability. With only one observed class, the predictor uses its empirical prior and uncertainty policies draw from the paired random stream until another class appears or the budget runs out. Each checkpoint records class discovery, fallback, validation labels, predictions and probabilities. For a numerical log loss only, the assigned probability is floored at 1e-15. The multiclass Brier score sums squared errors across classes before averaging over rows.
- Macro-F1 includes every declared class, assigning zero to an undefined class F1. Tied predicted classes use the first declared class. If validation lacks a class, its recall, balanced accuracy and macro one-vs-rest AUC are recorded as undefined with a reason. A separate empirical class-prior reference uses the acquired labels at each checkpoint.
- Each process used one CPU. The forest used 64 trees, maximum depth 10 and minimum leaf size 2. Logistic regression used training-fitted standardization, L2 regularization, C=1 and the Newton-CG solver with at most 500 iterations. CPU CatBoost 1.2.8 used 64 iterations, depth 6 and learning rate 0.1. The acquisition budget included no hyperparameter search or validation-driven stopping.

## Reproduce the comparison

Run from the project root in the project virtual environment. Choose two new output directories.

```bash
python -m pip install -r requirements.lock
python -m pip install 'catboost==1.2.8'
OPENBLAS_NUM_THREADS=1 python -m simpilot.benchmark --config examples/m12-classification.json --out artifacts/class-first
OPENBLAS_NUM_THREADS=1 python -m simpilot.benchmark --config examples/m12-classification.json --reference artifacts/class-first --out artifacts/class-repeat
```

The benchmark writes a manifest, partition IDs, one trajectory file per learner, and a summary at all nine label budgets. Replay checks the configuration, partition IDs, acquisitions, fallback decisions, predictions and validation scores. The project compares floating-point results with relative tolerance 1e-8 and absolute tolerance 1e-10 and excludes wall-clock timing from replay equality.

The M12 comparison suite runs from the command line. The Django workbench continues to run its existing regression workflow. [Regression comparison](m12-regression-learners.md) · [Verification record](../progress.md)
