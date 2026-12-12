# M1 and M2

The workspace was empty on inspection. The Python package now validates explicit CSV roles, records source and parser identities, preserves groups across partitions, and runs an initial-label regression experiment independently of Django.

## Executed commands and observed results

Commands below are the Linux commands executed through the RTK WSL wrapper from the project root.

- `python3 -m venv .venv && .venv/bin/pip install scikit-learn==1.5.2` installed the project dependencies after an initial system Python import found scikit-learn missing.
- `.venv/bin/pip freeze > requirements.lock` recorded the environment. For a fresh environment use `.venv/bin/pip install -r requirements.lock`. Fresh lockfile installation has not been separately exercised.
- `.venv/bin/python -m simpilot validate --config examples/demo.json --out artifacts/check` validated the synthetic configuration and saved the manifest and partition IDs.
- `.venv/bin/python -m simpilot run --config examples/demo.json --mode development --out artifacts/demo-dev` fitted both predictors on 20 of 1,400 pool rows. On the 300 validation rows, mean MAE/RMSE were 4.140381/5.190501 and forest MAE/RMSE were 3.613818/4.437847. The 300 test rows remained sealed. Use a fresh output directory for another run.
- `.venv/bin/python -m unittest discover -s tests -v` passed six tests. T01–T05 cover invalid input/roles, reproducible identities, partitions, feature exclusions and fitting inputs. A 400-row CSV was run in two fresh CLI processes and all output files matched byte for byte.
- `.venv/bin/pip check` reported no broken requirements.

## Generic CSV

Copy examples/demo.json, replace dataset with {"source":"csv","path":"data/example.csv"}, and replace columns with your actual features, target, optional id/group, declared_outputs and ignored lists. Set units to the known target units or “unknown”. Every header needs one role. Keep 200–10,000 rows and at least 20 held-out observations per evaluation partition. Run validate first. Results are specific to the declared population, feature availability, split and initial sample.

## Handoff

Read simpilot/data.py, simpilot/engine.py and artifacts/demo-dev/result.json. The latter records the precise validation metrics, forest settings and ordered training IDs. The single checkpoint provides no evidence about active selection or final generalization. M3 onward is pending.

Understanding question: Why must both predictors use exactly the same 20 revealed targets?

Next bounded task: implement M3's per-trajectory hidden-label oracle and verify that it rejects evaluation IDs and isolates label counts before adding acquisition policies.

## M3 partial — per-trajectory label oracle

Each baseline run creates its own LabelOracle from the frozen pool targets. Initial labels now pass through its batch reveal interface. Each accepted request records its round, seed, ordered requested IDs, newly charged IDs and cumulative unique-label count. Repeated requests return their labels. A batch containing a duplicate, evaluation ID or unknown ID fails before any ledger or count change. The CLI saves the ledger in result.json.

### Oracle checks

`.venv/bin/python -m unittest discover -s tests -v` passed all nine tests. T08 exercised validation, test and unknown IDs after a valid prefix, duplicate IDs within a batch, and repeat and mixed requests. T21 exercised two oracle instances initialized from the same pool mapping, including independent charges for the same ID. The six existing foundation and reproduction tests also passed.

### CLI verification

`.venv/bin/python -m simpilot run --config examples/demo.json --mode development --out artifacts/oracle-initial` completed. Python assertions on the saved result verified one reveal event, requested and newly charged IDs equal to the ordered initial IDs, a cumulative charge of 20, and validation metrics identical to the M2 demo. Test evaluation remained sealed.

Read simpilot/oracle.py, tests/test_oracle.py and artifacts/oracle-initial/result.json. The next bounded M3 task is the uniform random acquisition policy. This session ends at the oracle.

## M3 partial — uniform random acquisition

The engine can acquire one uniform random batch for a trajectory. The oracle supplies an immutable snapshot of unrevealed pool IDs. The policy sorts those IDs for deterministic input order and samples without replacement using a local random generator. The engine derives its seed from the base seed, the purpose "random_acquisition" and the round index, then records it and the ordered batch through the oracle.

### Fixed-seed reproduction

Ran `.venv/bin/python -m unittest discover -s tests -v` twice. The first run exposed a test fixture error from reversing a frozenset. After constructing an ordered fixture, all 12 tests passed. Seed 123 produced the same ordered batch of ten with reversed candidate order and an intervening draw using another seed.

### Eligibility and uniqueness

The integration check began with 20 revealed IDs, drew ten more, then drew every remaining candidate. It checked membership against the frozen pool minus prior reveals, uniqueness within each batch, ledger-seed replay, and unique label counts. A further request against the empty pool failed without a ledger update. Duplicate candidates and invalid batch sizes were also rejected.

Read simpilot/policies.py, simpilot/engine.py (acquire_random), and tests/test_random_policy.py. This step covers the engine's single-batch interface. Forest disagreement and budget-loop orchestration remain pending.

## M3 partial — one forest-disagreement batch

The engine projects the trajectory's remaining pool IDs onto feature vectors, calls each fitted tree once for the candidate batch, then reveals the top requested IDs. Ranking uses descending sample variance across trees and ascending stable string ID for ties. The ledger records the selected IDs, their sample standard deviations in the same order, and the fitted forest's seed. Random and initialization events use null scores.

### Ranking and eligibility

Ran `.venv/bin/python -m unittest discover -s tests -v`. All 15 tests passed. In T11 the eligible rows had variances 18, 8, 8 and 0. Both trees saw only the four eligible inputs. The two-row batch contained the variance-18 row followed by the smaller ID at the variance-8 cutoff. Reversing tied candidate insertion order gave the same winner.

### Hidden-label isolation

T06 ran the same frozen split, initial 20 reveals and learner seed with two private label mappings. Every unrevealed pool target changed. The 64-tree forest selected the same seven ordered IDs with identical scores, while the labels actually returned for those seven differed. Additional checks covered an oversized batch and fewer than two trees.

The policy and one-batch entry point are in simpilot/policies.py and simpilot/engine.py. The checks are in tests/test_disagreement.py. The next bounded task is the budget loop, including initialization charges and the partial final batch.

## M3 complete — paired budget loop

The paired development CLI starts both policies with identical ordered initial IDs for each seed. Each trajectory owns its oracle and stops at the fixed total, counting initialization. Each checkpoint refits the forest from scratch in ascending stable row-ID order with a shared round-specific learner seed. The bundle records the fixed split, ordered reveal events, forest settings, validation predictions and errors for both predictors, and durations. Selection timing includes revealing the selected batch.

### Protocol and isolation checks

Ran `.venv/bin/python -m unittest discover -s tests -v`: all 18 passed. T07 mutated test targets on a frozen split and compared all fit inputs, fit seeds, histories and scientific checkpoints. T09 exercised 20 → 23 → 25, initialization-only runs, and invalid budgets. T10 checked actual training rows, shared initialization, validation rows and per-round forest parameters across both policies and two seeds. The earlier oracle, policy and foundation checks passed in the same suite.

### Executed synthetic comparison

Ran `.venv/bin/python -m simpilot run --config examples/paired.json --mode development --out artifacts/m3-paired`. Output inspection with Python assertions found six trajectories and 54 validation checkpoints, with 100 distinct charged IDs per trajectory and prediction IDs matching the validation split. Test results remain sealed.

| Seed | Random forest MAE under random acquisition | Random forest MAE under disagreement |
| --- | ---: | ---: |
| 11 | 2.384892 | 2.390912 |
| 29 | 2.429380 | 2.491542 |
| 47 | 2.479976 | 2.597127 |

These are measured validation values at 100 labels on one synthetic split. Each policy started at 20 labels and added batches of ten. Full precision, RMSE, mean-predictor results and intermediate checkpoints are in artifacts/m3-paired/trajectories.json. Use a fresh --out directory to repeat.

Read simpilot/engine.py (compare), tests/test_comparison.py, and examples/paired.json. Understanding question: why can the highest-disagreement batch include redundant examples? Next bounded task: M4's same-environment reproduction gate for paired development runs before final reporting.

## M4 complete — report, frozen final evaluation and reproduction

### Validation charts and tables

Ran `.venv/bin/python -m simpilot report --bundle artifacts/m4-reproduction --out artifacts/m4-validation`. The two earlier attempts in artifacts/m4-validation-report and artifacts/m4-validation-curves were incomplete. Fixed the event export's overlapping seed fields and the gnuplot coordinate format before the successful run. Metrics were recalculated from saved predictions; chart means and upper/lower sample-SD coordinates were checked using gnuplot table mode. The successful validation-only report reads the saved development bundle.

### Tests and final execution

- `.venv/bin/python -m unittest discover -s tests -v` passed all 20 tests. The small M4 fixture uses 240 synthetic rows and generation seed 2025, exercises both modes and reproduction, checks frozen histories and rendering, and verifies that a changed specification inherits prior inspection history.
- `.venv/bin/python -m simpilot run --config examples/paired.json --mode final --reference artifacts/m4-reproduction --out artifacts/m4-final` completed all six trajectories. The development outputs matched the reference before scoring test. The first inspection is recorded in inspection.json and the project audit database.
- `.venv/bin/python -m simpilot reproduce --bundle artifacts/m4-final --out artifacts/m4-final-reproduced` passed the same-environment comparison. The inspection record contains one prior inspection of this split. This is a repeat of the same evidence.
- A separate Python file comparison found exact byte matches for acquisitions.jsonl, frozen_histories.json, metrics.csv, predictions.csv and both summary tables. Checked all 18 final artifact sizes and SHA-256 digests. The exported tables contain 432 metric values and 64,800 predictions across both predictors, both splits and 54 checkpoints.

### Actual result at 100 labels

| Split | Random MAE | Disagreement MAE | Random RMSE | Disagreement RMSE |
| --- | ---: | ---: | ---: | ---: |
| Validation | 2.431416 | 2.493193 | 3.017617 | 3.140542 |
| Test | 2.397881 | 2.531823 | 2.983290 | 3.189864 |

Mean paired test MAE difference (random minus disagreement) was -0.133942. Random sampling had lower average error at this budget on the fixed synthetic split. Generalization to other datasets, budgets or real acquisition costs is unverified. Reproduction used the existing pinned environment; a fresh installation and clean source revision were not verified.

Read artifacts/m4-final/report.md, docs/reproduce.md and tests/test_reporting.py. Understanding question: what does the variation across the three seeds tell you when the held-out population is fixed? Next bounded task: M5 persistence around the existing engine after owner review.

## M5 — PostgreSQL persistence and one local runner

Added the Django workbench with dataset/spec/run identities, numbered attempts, metric and artifact records, and a final-inspection record. Database triggers protect frozen records from updates. A queue submission validates the existing CLI configuration. Claim and publication are short PostgreSQL transactions; the same engine performs the scientific work. Setup and the two management commands are documented in docs/workbench.md.

### Executed verification

Used a private PostgreSQL 16 cluster on a project-local Unix socket, Django 5.2.19 and psycopg 3.3.9.

- `.venv/bin/python manage.py migrate` applied both migrations. `manage.py makemigrations --check --dry-run` reported no changes.
- `.venv/bin/python manage.py test workbench -v 2` passed two PostgreSQL integration tests. Two simultaneous connections raced for one attempt; exactly one claimed it. The published references matched the manifest and file checksums. Scientific outputs matched the same engine configuration executed directly. The second test verified an invalidated token cannot publish.
- `.venv/bin/python -m unittest discover -s tests -v` passed all 20 engine checks. `.venv/bin/pip check` found no broken requirements.
- `.venv/bin/python manage.py enqueue_run --config examples/runner-smoke.json --key m5-smoke-v1` queued attempt 3265fe88-9e65-4d97-b85b-1583a18ac344. `manage.py run_next` completed it. A Django shell query confirmed succeeded, development mode, 24 metric points, 15 artifact references and a complete manifest. This demo used synthetic generation seed 5026. The primary M4 test set was not rescored.
- `docker compose config --quiet` succeeded with a temporary local password. The actual execution and row-lock tests used native PostgreSQL; Compose container startup remains unverified.

Read workbench/models.py, workbench/service.py and workbench/tests.py. Owner question: why can two runs share one frozen specification yet need separate attempts? Next bounded task: M6 dataset inspection and submission views around this queue, followed by cancellation/retry/recovery.

## M6 closed — local web workflow and recovery

The local UI and JSON API now cover CSV import, role selection, frozen specifications, submission, progress, comparison, report and verified ZIP export. Training runs in the separate worker. A retry preserves prior attempts. Failed, interrupted and cancelled attempts expose only recorded checkpoints.

Closeout on 2026-12-01 used the project's private PostgreSQL 16 cluster. After restarting it, pg_isready confirmed the private socket on port 55439 accepted connections. The following commands ran against disposable Django test databases:

- `.venv/bin/python manage.py test workbench.tests.QueueTests -v 2` — both M5 tests passed. Concurrent claimers produced one owner, CLI and runner outputs matched, the manifest matched the stored artifact records and the obsolete token could not publish.
- `.venv/bin/python manage.py test workbench.test_workflow.WebWorkflow -v 2` — both M6 tests passed. Verified injected publication failure, stale recovery, retry history, partial results, final-mode fixture export, idempotency, cancellation, CSRF, size limits and escaping.
- `.venv/bin/python manage.py check` — no issues. `.venv/bin/python manage.py makemigrations --check --dry-run` — no migration drift.

Earlier M6 verification passed all 20 engine tests and completed upload through download in Chromium at 1280 and 390 pixels. Those browser runs used the one-shot runner. This closeout reran the PostgreSQL checks; it did not repeat the browser runs or inspect the primary M4 test set. See docs/workbench.md for the server and worker commands.

## M7 started — real-data development example

Added the attributed UCI Concrete Compressive Strength adapter, a byte-pinned generic CSV configuration, and a reproducible preparation recipe in examples/concrete. No changes were needed to ingestion, splitting, the learner or acquisition policies.

Executed the preparation script on the original UCI CSV and ran `.venv/bin/python -m simpilot validate --config examples/concrete/paired.json --out artifacts/m7-concrete-check`, followed by `.venv/bin/python -m simpilot run --config examples/concrete/paired.json --mode development --out artifacts/m7-concrete-dev`. All five predeclared seeds (11, 29, 47, 71, 101) and both policies finished. A separate check read the saved split and grouped CSV and found zero shared mixture IDs between partitions, 90 validation checkpoints and sealed test status.

The pool/validation/test partitions contain 736/163/131 observations from 298/64/65 distinct formulations. At 100 labels random acquisition achieved 7.1873 MPa mean validation MAE and 9.4990 MPa RMSE. Forest disagreement achieved 8.4301 MPa and 11.0175 MPa, respectively. Raw scores, predictions and plots are retained in artifacts/m7-concrete-dev.

M7 remains in progress. Next bounded task: verify the documented demo from a clean environment and wire offline engine and PostgreSQL checks into CI. The portfolio README, architecture overview, screenshots and short demonstration still need release review.

## M7 release handoff — clean execution and CI

Verified on 2026-12-01 under Ubuntu 24.04 / WSL. Copied the project source and example inputs to an empty directory at artifacts/m7-clean/src. Excluded previous bundles, virtual environments, caches and database state. Created fresh Python 3.12.3 environments for the engine and the workbench and installed each lock file with pip --no-cache-dir. Both pip checks passed. The host supplied Python, gnuplot 6.0 and PostgreSQL 16 binaries.

### Clean engine and real-data demo

- Ran `bash scripts/ci-engine.sh` in the engine-only environment. All 20 tests passed, including sealed development runs, final evaluation on a separate fixture and reproduction. The smoke config validated, ran, and reproduced its ordered acquisitions.
- Ran `python -m simpilot run --config examples/paired.json --mode development --out artifacts/clean-demo` and `python -m simpilot reproduce --bundle artifacts/clean-demo --out artifacts/clean-repeat`. All six trajectories finished. Histories, metrics and prediction tables matched byte for byte.
- From the clean copy, ran `python examples/concrete/prepare.py` against UCI, then the documented concrete validate and development run commands. The transformed CSV reproduced its pinned hash. All 10 trajectories (five paired seeds) finished. The metrics, predictions and acquisition tables matched the earlier M7 development run byte for byte. The concrete test set remained sealed. At 100 labels, mean validation MAE was 7.1873 MPa under random acquisition and 8.4301 MPa under disagreement.

### PostgreSQL, browser and CI

- Ran `bash scripts/ci-postgres.sh` in the separate workbench environment. It initialized an empty, private PostgreSQL 16 cluster, applied all three migrations, passed Django checks with no migration drift, passed all four database/web tests and shut down the temporary server.
- Exercised the clean web app on another empty cluster using headless Chromium. Uploaded the freshly prepared concrete CSV, declared eight features and a mixture group, froze the five-seed configuration, submitted development mode, ran the worker, then opened the measured comparison. The web bundle's histories, metrics and predictions exactly matched the clean CLI bundle. Captured both release screenshots under docs/screenshots.
- Added .github/workflows/tests.yml with independent engine and PostgreSQL jobs. Each invokes the same verified CI script. actionlint 1.7.7 validated the workflow with no diagnostics. Docker Hub returned HTTP 403 while probing postgres:16, so the verified CI job uses a native, isolated PostgreSQL 16 cluster. Tests require no external dataset.
- This workspace has no configured Git remote. Hosted GitHub Actions status is unverified. Source, commands, lock files and measured results are available locally.

Release entry points are README.md, docs/demo.md and .github/workflows/tests.yml. The portfolio includes an architecture overview, two-minute demo, attributed real dataset, numeric table, screenshots, limitations and clean setup instructions. The test scripts and local release verification complete the M7 implementation.

## M8 closed — verified migration baseline (2026-12-01)

Verified the historical M2 CLI and paired development paths independently. The older M2 run samples and fits in a different order. Two portable synthetic reference fixtures are now exercised by the existing engine CI job. The full Friedman and concrete development repeats matched the historical ordered acquisitions, checkpoint predictions and metrics across 54 and 90 checkpoints respectively. The concrete test set stayed sealed, with zero recorded inspections for its dataset version in the local audit ledger.

The local engine script passed all 20 original tests before the addition and all 22 afterward, including its CLI smoke run and reproduction. The PostgreSQL script passed all four database/web tests on a disposable PostgreSQL 16 cluster. With no Git metadata, the M7 archive digest and a member comparison identify the starting source. The added data were inventoried separately, including format considerations for future adapters.

[Baseline, commands, measurements and source map](v2/m8-baseline.md) · [Dataset inventory and preparation notes](v2/datasets.md). Next milestone: M9, versioned policy variants across the existing engine and consumers.

## M9 closed — versioned policy variants (2026-12-01)

Paired runs can declare an ordered list of policy variants and a reference ID. The CLI, web form/API, worker, frozen recipes, replay, metric rows, plots and reports preserve that identity. The third synthetic fixture is a second random stream. The diversity algorithm belongs to M10. Explicit configurations use protocol 2. Legacy configs retain protocol 1 and its original scientific hash.

### Engine and CLI

- `source .venv/bin/activate && bash scripts/ci-engine.sh` passed 29 tests plus validation, run and reproduction of the legacy smoke example. Coverage includes insertion/reordering, hidden outcomes, invalid variants, partial batches, separate streams, chart coordinates, signed seed-matched differences and three-variant final reconstruction on a temporary synthetic fixture.
- Ran `python -m simpilot validate --config examples/multi-policy.json --out artifacts/m9/check`, `python -m simpilot run --config examples/multi-policy.json --mode development --out artifacts/m9/development` and `python -m simpilot reproduce --bundle artifacts/m9/development --out artifacts/m9/repeat`. All completed. Byte comparisons of acquisitions.jsonl, predictions.csv and metrics.csv passed.
- Ran `.venv/bin/python -m simpilot reproduce --bundle artifacts/m3-paired --out artifacts/m9-legacy-friedman` and `.venv/bin/python -m simpilot reproduce --bundle artifacts/m7-concrete-dev --out artifacts/m9-legacy-concrete`. The time-independent scientific trajectories matched across all 54 Friedman and 90 concrete checkpoints. Seven scientific files in each rerun also matched the M8 files byte for byte. The concrete development bundle stayed sealed and the local ledger had zero inspections for its dataset version.

### PostgreSQL and web

- `source .venv/bin/activate && bash scripts/ci-postgres.sh` passed all five database/web tests on fresh PostgreSQL 16. Django checks and the migration drift check passed. The M9 integration checked three variant IDs and 36 metric points through the worker and results view.
- A headless Chromium smoke check exercised the Django-rendered editor's add/remove controls, serialized order, parameters and reference, and return to legacy defaults. Hosted CI was not run.

[Example, contract and measured demo](v2/m9-policies.md). Next bounded task: M10, implement and test the predeclared disagreement shortlist and within-batch diversity policy before evaluating it on concrete validation.

## M10 completed — disagreement with within-batch diversity

The primary concrete validation MAE at 100 labels was 7.1873 MPa for random, 8.4301 for legacy disagreement and 7.5812 for the hybrid. All 15 concrete and 9 synthetic trajectories finished. Both legacy policies reproduced their historical selection and prediction trajectories on the original splits. The concrete test set stayed sealed, with zero recorded inspections in the local ledger.

Local commands and outcomes (from the project root in the active environment):

- `python -m simpilot run --mode development --config examples/concrete/m10.json --out artifacts/m10-concrete` — 135 validation checkpoints.
- `python -m simpilot run --mode development --config examples/m10-friedman.json --out artifacts/m10-friedman` — 81 validation checkpoints.
- `python -m simpilot reproduce --bundle artifacts/m10-concrete --out artifacts/m10-concrete-repeat` — passed the saved-history, prediction and metric comparison.
- `python -m examples.concrete.m10_analysis artifacts/m10-concrete docs/v2/m10-concrete-curves.csv` and the same command with friedman in both paths — exported the individual checkpoints and batch diagnostics.
- `bash scripts/ci-engine.sh` — 32 tests passed, including identity controls, tie handling, hidden labels, partial batches and synthetic-only final reconstruction, followed by a successful CLI smoke run and reproduction.
- `bash scripts/ci-postgres.sh` — all six database/web tests passed on a fresh PostgreSQL 16 cluster, including a three-policy M10 run through the worker and sealed results. Django checks and the migration drift check passed.

[Benchmark report, uncertainty, limitations and artifact guide](v2/m10-concrete.md).

## M11 first increment verified (2026-12-02)

M10 closeout used its stored evidence. Diversifying the shortlist lowered concrete validation MAE by 0.849 MPa relative to disagreement. Uniform sampling retained a 0.394 MPa advantage over the hybrid. The concrete manifest remains sealed and the read-only local audit query found zero inspections.

CLI configs and JSON API submissions can now declare a versioned numeric regression contract. The engine and queue check input availability, supported types, missing values, target access and deployment population before ingestion. The declaration is part of the frozen scientific specification. Historical configuration hashes remain reproducible. [Contract fields and example](decisions.md#m11-first-increment--explicit-numeric-regression-contract)

- `bash scripts/ci-engine.sh` passed 34 tests and the CLI smoke reproduction. Tests compared grouped IDs, predictions and errors with and without the explicit contract and rejected incompatible declarations before ingestion.
- `bash scripts/ci-postgres.sh` passed 7 tests on a disposable PostgreSQL 16 cluster. The API rejected incompatible submissions without creating an experiment or attempt, and the worker preserved a valid contract through publication.
- Temporary synthetic CLI runs exercised `validate`, `run --mode development` and `reproduce`. Three invalid CLI validations produced no output bundle. The valid replay reproduced four files byte-for-byte: scientific specification, frozen history, metrics and predictions.

Next bounded increment: train-fitted categorical encoding and an explicit missing-value policy for mixed regression, with held-out-category and acquisition-geometry checks.

## M11 second increment verified (2026-12-02)

Implemented mixed-feature regression in CLI, form, API, worker, selection and replay. The Forest Fires development example uses the previously downloaded CSV and a temporary output directory. With seed 11 and 14 labels the run finished on 361 pool, 78 validation and 78 sealed test rows. It is an executable example on one split. No raw download or workbook was added to the release.

- `bash scripts/ci-engine.sh` passed 37 tests plus CLI smoke reproduction. A grouped synthetic CSV exercises empty numeric and categorical features and a category present only in evaluation. At every checkpoint the test independently verifies medians and vocabulary against acquired rows. Synthetic final reconstruction and replay matched specifications, histories, predictions and metrics byte for byte.
- `bash scripts/ci-postgres.sh` passed all 8 tests on a disposable PostgreSQL 16 cluster, including mixed column roles through the upload form, frozen-spec review, worker and results endpoint. Django checks and the migration drift check passed.
- `python -m simpilot run --config examples/forestfires-mixed.json --mode development --out <temporary>/dev` completed. A read-only check of the concrete M10 manifest and local inspection ledger confirmed sealed status and zero inspections.

## M12 started — five-policy regression comparison

Compared the three M10 policies with GSx and iGS using the same forest, historical splits, paired seeds and label budgets (20 initial, batches of 10, total 100). All 25 concrete and 15 synthetic trajectories completed, totaling 360 checkpoint fits before replay. The M10 splits and scientific trajectories matched the archived development runs. Final-budget forest MAE, averaged across acquisition seeds:

| Validation set | Random | Tree disagreement | Disagreement + diversity | GSx | iGS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Concrete, 5 seeds, MPa | 7.1873 | 8.4301 | 7.5812 | 7.2668 | 7.4116 |
| Friedman, 3 seeds, synthetic response units | 2.4314 | 2.4932 | 2.6153 | 2.1701 | 2.3405 |

Concrete random-minus-GSx was -0.0795 MPa (paired seed SD 0.5155); random-minus-iGS was -0.2243 (SD 0.7228). GSx beat random on 3 of 5 seeds despite its slightly worse mean. On Friedman, both greedy policies beat random on every tested seed. These comparisons describe one validation split per dataset.

Commands executed locally:

- `python -m simpilot run --mode development --config examples/concrete/m12.json --out artifacts/m12-concrete`
- `python -m simpilot run --config examples/m12-friedman.json --mode development --out artifacts/m12-friedman`
- `python -m simpilot reproduce --bundle artifacts/m12-concrete --out artifacts/m12-concrete-repeat` passed. Acquisitions, frozen histories, predictions and metrics matched byte for byte. The concrete manifest remained sealed and its local inspection count was zero.
- `bash scripts/ci-engine.sh` passed 39 tests plus smoke reproduction. A hand-calculated fixture checks iGS utilities 9 and 4 and its within-batch pseudo-reference. Other tests cover GSx coverage, stable ties, hidden-label perturbation, and final replay using a disposable mixed regression fixture.
- `bash scripts/ci-postgres.sh` passed all 8 worker/web tests on fresh PostgreSQL 16, including publication of all five policies. No migration drift.

Remaining M12 work includes explicit multi-learner comparison with linear and CatBoost regressors. Margin/entropy require the pending classification contract, class ordering, probabilities and one-class fallback from M11. No hosted CI or public release was requested for this increment.

## M12 regression learner comparison

Completed the numeric learner comparison for concrete and synthetic Friedman. At 100 labels, CatBoost had the lowest mean MAE under each shared policy. Its best concrete result was 6.7478 MPa with random acquisition, and its best Friedman result was 1.9966 response units with GSx. The [comparison report](v2/m12-regression-learners.md) gives all 18 results, seed variation, model settings and reproduction commands.

Successful local benchmark commands (from the project root):

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0 .venv/bin/python -m simpilot.benchmark --config examples/concrete/m12.json --reference artifacts/m12-concrete --out artifacts/m12-concrete-models
OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -m simpilot.benchmark --config examples/m12-friedman.json --reference artifacts/m12-friedman --out artifacts/m12-friedman-models
OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -m simpilot.benchmark --config examples/m12-friedman.json --reference artifacts/m12-friedman --out artifacts/m12-friedman-models-repeat
```

- Both split files and all shared forest trajectories matched the earlier M12 evidence. A separate check recalculated MAE and RMSE from the saved validation predictions at all 405 concrete and 243 Friedman checkpoints, including their cross-seed summaries. It checked the validation IDs, pool membership, and cumulative budgets through 100 distinct labels. The local concrete audit ledger showed zero final inspections before and after the benchmark.
- The full Friedman replay matched both model-dependent and model-independent acquisitions, predictions and errors within the project's scientific comparison tolerances. The extra full concrete replay did not run. Earlier incomplete directories named `m12-learners-*` came from the initial CatBoost input-format error. The successful directories above contain all three models.
- `taskset -c 2 .venv/bin/python -m unittest discover -s tests -v` passed all 42 engine tests, including the optional CatBoost replay test. With the virtual environment active, `OPENBLAS_NUM_THREADS=1 taskset -c 3 bash scripts/ci-postgres.sh` passed all 8 PostgreSQL tests, Django checks and the migration drift check.
- Classification contracts and the margin/entropy comparison are still pending. The concrete final test remains sealed.

## M12 complete — classification and regression comparisons

Completed the remaining classification comparison through the benchmark CLI. Random, margin and entropy ran with a random forest, logistic regression and CatBoost on three paired seeds. All 27 trajectories used 100 distinct pool labels. At that budget, CatBoost with margin had the highest mean macro-F1 (0.9287), and logistic regression with margin had the lowest mean log loss (0.2398). The [classification report](v2/m12-classification.md) and [regression report](v2/m12-regression-learners.md) include all combinations and their scope.

Commands executed from the project root:

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0 .venv/bin/python -m simpilot.benchmark --config examples/m12-classification.json --out artifacts/m12-classification-validated
OPENBLAS_NUM_THREADS=1 taskset -c 0 .venv/bin/python -m simpilot.benchmark --config examples/m12-classification.json --reference artifacts/m12-classification-validated --out artifacts/m12-classification-replay
OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -m simpilot.benchmark --config examples/concrete/m12.json --reference artifacts/m12-concrete --out artifacts/m12-concrete-models-closure
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 taskset -c 2 bash scripts/ci-engine.sh
OPENBLAS_NUM_THREADS=1 taskset -c 3 bash scripts/ci-postgres.sh
```

- The classification replay matched selections, predictions, probabilities and metrics for every learner. The split and summary matched byte for byte. An independent calculation from the stored predictions verified macro-F1, log loss and Brier scores at all 243 checkpoints, their means and seed SDs, validation IDs, pool membership and exact label counts.
- The full concrete development replay matched the existing three learners' histories, predictions, metrics and summaries. A read-only audit found zero concrete final-test inspections.
- The engine suite passed all 47 tests, including hand-calculated acquisition rankings, stable ties, class-column alignment, binary cold-start fallback and recovery, hidden-label perturbation, and a binary CSV replay. CLI smoke validation and reproduction also passed. All eight PostgreSQL tests passed on a fresh PostgreSQL 16 cluster with clean system and migration checks.
- M12 delivers a CLI comparison suite. The optional pretrained learner was omitted. The next bounded milestone is M13: one paired missing-data intervention with fixed evaluation rows and targets.

## M13 complete — one paired missing-data trial

Compared mean and median fill on a controlled missing-input version of the M12 Friedman validation experiment. With 100 labels, mean fill reduced final MAE from 2.6914 to 2.6759 synthetic response units. The paired benefit ranged from 0.0021 to 0.0245 over three seeds. The [report](v2/m13-missing-data.md) includes the evidence limits, validation slices and replay instructions.

Commands executed locally:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.intervention --out artifacts/m13-friedman-missing
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.intervention --reference artifacts/m13-friedman-missing --out artifacts/m13-friedman-missing-repeat
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 taskset -c 2 bash scripts/ci-engine.sh
OPENBLAS_NUM_THREADS=1 taskset -c 3 bash scripts/ci-postgres.sh
```

The scientific replay matched, and `cmp` found byte-identical result summaries. A separate audit verified every acquisition, learner seed, validation ID and target against the historical M12 random traces and recalculated all 54 checkpoint MAEs and RMSEs. A read-only count of concrete final inspections was zero before and after the runs. All 51 engine tests and the CLI smoke reproduction passed. All eight PostgreSQL tests, system checks and migration checks passed on a fresh PostgreSQL 16 cluster.

## M14 started — 90% split-conformal intervals

On the historical Friedman validation rows, 828 of 900 predictions across three seeds contained the observed response. Mean full width was 10.557 synthetic response units. Each fit used 100 training labels and 100 additional calibration labels. See the [experiment report](v2/m14-friedman-intervals.md) for seed and slice results, limits and reproduction instructions.

Commands executed locally:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.conformal --out artifacts/m14-friedman-90
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.conformal --reference artifacts/m14-friedman-90 --out artifacts/m14-friedman-90-repeat
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 taskset -c 2 bash scripts/ci-engine.sh
OPENBLAS_NUM_THREADS=1 taskset -c 3 bash scripts/ci-postgres.sh
```

Replay passed, and byte comparisons of both row-level runs and summaries matched. A separate calculation sorted the calibration residuals and rebuilt all 900 intervals, hit flags and the mean width. It verified disjoint roles, the original validation/test IDs and exactly 100 distinct eligible training labels per seed. The local concrete audit ledger showed zero final inspections before and after the experiment. All 54 engine tests and the CLI smoke reproduction passed, as did eight PostgreSQL tests, Django system checks and migration checks. Independent confirmation and shift evaluation are available as later M14 tasks.

## M14 fresh Friedman and input-shift evaluation

Ran `.venv/bin/python -m simpilot.conformal_shift --reference artifacts/m14-friedman-90 --out artifacts/m14-friedman-shift`. The reference replay matched all three original fits' historical predictions and calibration evidence. Fresh ordinary coverage was 1,377/1,500 and high-input coverage was 1,352/1,500. Both had mean width 10.5566. Independently checked every saved endpoint pair's width and inclusion flag and recomputed both aggregate results. The concrete final inspection count was zero. [Method, per-seed results and reproduction](v2/m14-friedman-intervals.md#independent-confirmation-and-input-shift)

## M14 closed

The 90% Friedman intervals covered 91.8% of fresh ordinary responses and 90.1% under the high-input shift. Both mean widths were 10.56 units. Independent samples, unchanged calibration and slice results complete this reliability experiment.

## M15 started — shared inspection ledger

Applied PostgreSQL migration 0004 to the local project database. Imported 36 historical events; a repeat imported zero. A read-only comparison matched all six historical fields across both databases and counted zero inspections for concrete. On a disposable PostgreSQL cluster a CLI final run from another working directory was visible to the worker, and a later CLI development run saw both synthetic inspections. All nine workbench tests passed. Reproduce the integration check with `bash scripts/ci-postgres.sh`; run the engine suite against its own disposable ledger with `bash scripts/ci-postgres.sh engine`. [Cutover instructions](workbench.md#shared-final-test-inspection-history)

The disposable engine run passed all 54 tests and the CLI smoke reproduction.

## M15 complete — offline import and local artifact publication

The standalone CLI can explicitly record local-only inspection history and import it into PostgreSQL once per event. The worker and results endpoints use a common local artifact store. A simulated database registration failure after the filesystem rename left an identifiable orphan bundle, a failed attempt with zero registered artifacts, and one durable shared inspection. The results endpoint returned incomplete status.

Ran `bash scripts/ci-postgres.sh engine` (54 engine tests and CLI reproduction passed) and `bash scripts/ci-postgres.sh` (offline synthetic final and repeat-import checks, 10 PostgreSQL tests, system and migration checks passed). A read-only count on the project database confirmed zero concrete final inspections. [Operating instructions](workbench.md#offline-cli-and-unregistered-bundles)

## M16 started — synthetic observation retries

The local PostgreSQL adapter accepts a stable request key and an integer sample. Its synthetic measurement squares the sample and records one label unit per receipt. With a migrated workbench database, repeat `python manage.py observe_synthetic trial-7 7` to retrieve the original receipt. Use a new key for an intentional new measurement.

Ran `bash scripts/ci-postgres.sh` on a disposable PostgreSQL cluster. All 12 tests passed. A lost-response test committed the provider charge, interrupted delivery, reconnected, retried twice and recovered 49 with one total label unit. Two concurrent submissions also shared one receipt. A different sample under the same key was rejected. A read-only count showed zero concrete final inspections. External provider integration, reservations, delayed responses and cancellation remain later M16 work.

## M16 complete — durable observation requests and measured costs

The manual provider CLI supports reservations, pending work, lost replies, cancellation, terminal delivery and reconciliation. The local demo reserved two of three units, reported an unknown charge while unresolved, then accepted the value 48 and a charge of two. Repeating delivery returned the same receipt, with two spent and one available.

Ran `bash scripts/ci-postgres.sh` (15 tests, migration and system checks passed) and `bash scripts/ci-postgres.sh engine` (54 tests plus successful CLI replay). Tests exercised reconnects, simultaneous submissions, explicit new replicates, delayed and late responses, charged cancellations and failures, immutable receipts, scope isolation and budget overruns. Applied migrations 0005 and 0006 to the project database. A read-only count confirmed zero concrete final inspections. [Commands and operational scope](workbench.md#m16-manual-observation-protocol)

## M17 started — controlled new-versus-repeat pilot

Ran `OPENBLAS_NUM_THREADS=1 python -m simpilot.replication --out artifacts/m17-pilot`. Across 48 trajectories the seeds were 11, 29 and 47. Six common initial sites counted toward each 60-unit budget. A quadratic development task chose between one repeat every four or every two subsequent actions. The selected fixed schedule was then applied to a held-out sinusoidal response. The target was the noiseless mean on a uniform evaluation grid. All methods used the same five-term regression basis and noise-weighted fit with an identity prior precision. The adaptive rule maximized the modeled one-step reduction in average prediction variance across pool sites per unit of cost. The policy knew the synthetic instrument's noise profile in advance. Each seed, function, regime, site and replicate keyed an independent Gaussian noise draw; a retry of the same address reproduces its reading.

| Held-out MAE at 60 units | Random new | Coverage new | Uncertainty new | Uncertainty/cost new | Development-selected fixed | Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input-dependent noise, unequal setup costs | 0.19045 | 0.06299 | 0.07077 | 0.06326 | 0.09758 | 0.08736 |
| Nearly noiseless, equal costs | 0.000262 | 0.000237 | 0.000235 | 0.000235 | 0.000236 | 0.000252 |

The adaptive method averaged 40 repeats in the noisy case and 41 in the nearly noiseless case. It failed the planned near-noiseless check and lost to new-site coverage on both tasks. These results cover a small synthetic benchmark whose regression basis can represent both function families. Further M17 work includes the legacy forest and published replication baselines, noise-model ablations, and assumption-breaking regimes.

The focused unit test passed (receipt identity, cost accounting and an independent least-squares reconstruction). A second benchmark run produced byte-identical trajectories. The pilot has no concrete input or final-test scoring path.

### M17 forest and GP baselines

Ran `OPENBLAS_NUM_THREADS=1 python -m simpilot.replication --out artifacts/m17-baselines`. Added the existing 64-tree disagreement selector restricted to affordable new sites, and a one-step Gaussian-process IMSPE selector over both new and repeat actions. Every acquisition policy used the same downstream predictor. The GP comparator uses unit signal variance, squared-exponential length scale 0.2, known instrument noise and a uniform sum over 101 sites. It maximizes one-step integrated variance reduction among affordable actions. This finite-grid adaptation implements the myopic criterion; the paper also studies continuous optimization and multistep lookahead. [Binois, Huang, Gramacy and Ludkovski](https://arxiv.org/abs/1710.03206)

| Held-out regime | Forest disagreement MAE | GP IMSPE MAE | GP mean repeats | Pilot adaptive MAE | New-site coverage MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy, unequal costs | 0.12376 | 0.09620 | 26.0 | 0.08736 | 0.06299 |
| Nearly noiseless, equal costs | 0.000326 | 0.000153 | 16.7 | 0.000252 | 0.000237 |

Coverage sampling retained the lowest noisy-case error on this held-out wave. The GP selector gave the lowest nearly noiseless error across the eight policies despite repeating some sites. Three seeds on a single held-out family do not establish which policy generalizes. All 60 trajectories spent 60 units each, and all 48 original trajectories matched the archived pilot. Three focused tests passed, including a direct posterior-refit check of GP selection and an independent tree-variance ranking check. Noise-model ablations and assumption-breaking regimes remain open.

## M17 complete — held-out new-versus-repeat confirmation

Twelve policies spent exactly 60 simulated cost units on each of two held-out functions, five instruments and three seeds. In the primary noisy condition, adaptive allocation beat new-site coverage on the kink (0.07883 versus 0.09595 latent MAE) and lost on the bump (0.29835 versus 0.26988). Under negligible noise it still repeated 38 times out of 60. The broad performance hypothesis was unsupported and the planned repeat-avoidance check failed. [Full report and reproduction instructions](v2/m17-new-versus-repeat.md)

Ran the following commands in the repository's WSL environment.

```bash
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simpilot.replication_confirmation --out artifacts/m17-closure-replay
.venv/bin/python -m unittest discover -s tests -p test_replication.py
env 'PATH=/home/ali/active learning/.venv/bin:/usr/local/bin:/usr/bin:/bin' OPENBLAS_NUM_THREADS=1 taskset -c 2 bash scripts/ci-postgres.sh engine
```

The replay produced 120 policy summaries. A separate read-only comparison matched every scientific trajectory field, checked 18,383 held-out receipts and independently reconstructed all 360 final latent errors. All four focused tests, all 58 engine tests and the CLI reproduction passed. A read-only count on the shared project PostgreSQL ledger returned zero concrete final inspections.

## M18 started — validated heat simulation

Ran `.venv/bin/python -m simpilot.multifidelity --out artifacts/m18-heat/result.json`. Maximum absolute differences from the analytical temperature were 0.011091 (low) and 0.002581 (high). Each allocation used 65,536 grid-point updates. Mean absolute error against held-out high-fidelity temperatures was 0.001480 for 64 low runs, 0.004396 for eight high runs, and 0.000545 for 32 low plus four paired high runs. The low simulations provided coverage across diffusivity values and the four high simulations corrected their bias. Costs measure solver work in this synthetic problem. Runtime savings and adaptive allocation remain untested.

Repeated the command with output path `artifacts/m18-heat/replay.json`. The two JSON files matched byte for byte with `cmp`. Ran `.venv/bin/python -m unittest discover -s tests -p test_multifidelity.py` to check grouping, matched charges and scores. The project PostgreSQL ledger returned zero concrete final inspections.

## M18 adaptive fine-run comparison

Both mixed allocations spent 65,536 grid-point updates and used identical coarse observations and 78 held-out fine targets. Fixed fine design IDs were 0, 854, 1792 and 2646. The sequential rule chose 0, 2646, 1280 and 598 in purchase order. Mean absolute error fell from 0.0005450834 to 0.0003978093 (27.0%) on this deterministic heat problem. The comparison measures the combined placement rule, including the midpoint initialization.

Ran `.venv/bin/python -m simpilot.multifidelity --out artifacts/m18-adaptive/result.json` and repeated with `artifacts/m18-adaptive/replay.json`. Both files matched with `cmp`. Compared all three original allocations, evaluation IDs and targets against the archived M18 result and matched them exactly. Ran `.venv/bin/python -m unittest discover -s tests -p test_multifidelity.py` (two tests passed). The project ledger recorded zero concrete final inspections.

## M18 closed — coarse-signal stress tests

All four allocations used 65,536 observed training updates and the same 78 fine evaluation designs. Results below are dimensionless mean absolute errors.

| Coarse readout | Coarse only | Fine only | Fixed mixed | Adaptive mixed |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.001480 | 0.004396 | 0.000545 | 0.000398 |
| Constant +0.1 bias | 0.100614 | 0.004396 | 0.000545 | 0.000398 |
| Flat zero | 0.246783 | 0.004396 | 0.021334 | 0.018196 |

Ran the following in WSL. An independent artifact check matched the original allocations to the previous adaptive experiment, verified all three sets of targets and checked every training design and charge. Two multi-fidelity tests passed. The project ledger recorded zero concrete final inspections.

```bash
for signal in original biased flat; do
  .venv/bin/python -m simpilot.multifidelity --coarse-signal "$signal" --out "artifacts/m18-close/$signal.json"
done
.venv/bin/python -m unittest discover -s tests -p test_multifidelity.py
```

## M19 started — measured CPU batch sizing

Ran the following fresh processes on the same 2,048 synthetic designs. Both completed 16,777,216 grid-point updates with identical ordered output hashes. Batches of 8 took 1.312 s with 30,728 KiB peak RSS. Batches of 128 took 0.157 s with 31,348 KiB peak RSS. These are single local observations. A 1,024-byte workspace was rejected before solving, exited with status 1 and recorded the reason. Two tests passed, including a partial final batch compared byte-for-byte with the scalar reference.

```bash
for bytes in 16384 262144; do
  .venv/bin/python -m simpilot.heat_scale --designs 2048 --workspace-bytes "$bytes" --out "artifacts/m19-heat/$bytes.json"
done
.venv/bin/python -m simpilot.heat_scale --designs 2048 --workspace-bytes 1024 --out artifacts/m19-heat/rejected.json
.venv/bin/python -m unittest discover -s tests -p test_heat_scale.py
```

Next measure peak memory as design count grows at fixed workspace, then test bounded worker concurrency and deterministic outputs.

## M19 complete — bounded CPU execution and concurrent workers

Local WSL, Intel Core i7-12700H. Each heat measurement used a new process pinned to CPU 5 with one BLAS thread, 256 KiB of planned array workspace and 128 designs per batch. The table shows median solve time and the highest whole-process peak RSS across three computed runs per size. Each set of three produced the same SHA-256 digest for its ordered response values.

| Designs | Batches | Grid-point updates | Median seconds | Highest peak RSS (KiB) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 16 | 16,777,216 | 0.101 | 31,152 |
| 8,192 | 64 | 67,108,864 | 0.410 | 31,212 |
| 32,768 | 256 | 268,435,456 | 1.605 | 31,164 |

All nine admissible runs completed. A separate 1,024-byte request exited unsuccessfully and saved a failure record before solving. Peak RSS includes the Python runtime and NumPy. These measurements cover the heat solver on this host. The forest scorer separately bounds its tree-prediction matrix by chunking candidates. Its exact full-pool comparison covered 2,049 candidates, a final singleton and ties. Input storage and the global ordering still scale with pool size.

Two separate development worker processes ran overlapping attempts against a disposable PostgreSQL queue. Both outputs matched a serial worker byte-for-byte for acquisitions, predictions and metrics. The capacity test exercised a third waiting attempt and exclusive final scheduling. A read-only count on the project ledger returned zero concrete final inspections.

Commands executed from the WSL repository (fresh paths required on rerun):

```bash
export OPENBLAS_NUM_THREADS=1
for n in 2048 8192 32768; do
  for rep in 1 2 3; do
    taskset -c 5 .venv/bin/python -m simpilot.heat_scale --designs "$n" --workspace-bytes 262144 --out "artifacts/m19-closure/$n-$rep.json"
  done
done
.venv/bin/python -m simpilot.heat_scale --designs 32768 --workspace-bytes 262144 --plan-only --out artifacts/m19-closure/plan.json
.venv/bin/python -m simpilot.heat_scale --designs 32768 --workspace-bytes 1024 --out artifacts/m19-closure/failure.json
.venv/bin/python -m unittest discover -s tests -p test_disagreement.py
.venv/bin/python manage.py enqueue_run --config examples/runner-smoke.json --plan-only
.venv/bin/python manage.py enqueue_run --config examples/runner-smoke.json --plan-only --mode final
export PATH="$PWD/.venv/bin:$PATH"
taskset -c 4 bash scripts/ci-postgres.sh engine
taskset -c 2,3 bash scripts/ci-postgres.sh
```

The smoke preview counted two trajectories, six development fits, four acquisition batches and 28 logical labels. Previewing final mode added six reconstruction fits. [Worker configuration](workbench.md#m19-local-cpu-workers)

Final regression run passed all 63 engine tests, CLI validation and replay, all 17 PostgreSQL/workbench tests, and Django system and migration checks. All four focused disagreement checks passed.

## M20 started — authenticated workspace directory

The workbench now supports sign-in, workspace creation, owner-managed viewer access and revocation. An unrelated account cannot list or open a private directory entry. Existing uploads and runs still belong to the legacy local workflow. Next, scope uploaded dataset metadata, previews and stored bytes to workspaces, including checks on the existing routes.

Ran `OPENBLAS_NUM_THREADS=1 taskset -c 2,3 bash scripts/ci-postgres.sh` with the project virtual environment. All 19 PostgreSQL/workbench tests passed. The two workspace tests exercised password sign-in, sign-out, CSRF, creator ownership, visibility, owner-only membership changes, repeated grants and revocation. Applied `python manage.py migrate --noinput` to the project PostgreSQL database. `python manage.py makemigrations --check --dry-run` found no pending model changes. A read-only count returned zero concrete final inspections. [Local workspace setup](workbench.md#m20-local-workspace-directory)

## M20 complete — local collaborative workbench

Workspace owners can submit and share development results. Isolation now covers upload storage, dataset versions, specifications, run keys, attempts, results and evidence downloads. Owners have a bounded manual-observation budget. Viewer revocation applies to previously issued URLs and sessions. The local HTTP exercise signed in both roles, opened a workspace, fetched results, downloaded a verified ZIP and confirmed that revocation denied the next download. Public infrastructure and paid providers were outside this run. [Operating instructions and quotas](workbench.md#collaborative-workbench)

Ran `OPENBLAS_NUM_THREADS=1 taskset -c 2,3 bash scripts/ci-postgres.sh` with the project environment. All 21 PostgreSQL/workbench tests passed, including live HTTP, duplicate content in separate private stores, scoped idempotency, upload and attempt quotas, viewer restrictions, owner-only observation reservations, and export checks against a fixture credential. The first HTTP fixture run failed before login because the Django test server had no static URL. The corrected test and full suite passed. Applied migration 0008 using `python manage.py migrate --noinput` on the project database. Three legacy runs, four uploads and two specifications remained in their original scope. Migration checks found no pending changes and the concrete inspection ledger count was zero.

## M21 started — one-day bike-rental forecast

Fit 351 daily training examples through 2011-12-31. Predicted 366 consecutive days in 2012, using each previous day's observed count when it became available. Validation MAE was 838.33 rentals/day for the three-lag regression and 1,110.40 for the same-weekday baseline. This is one chronological validation year. The local dataset hash was `a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be`.

Executed in the WSL project environment:

```bash
.venv/bin/python -m simpilot.forecast --csv datasets/bike+sharing+dataset/day.csv --out artifacts/m21-bike/daily.json
.venv/bin/python -m simpilot.forecast --csv datasets/bike+sharing+dataset/day.csv --out artifacts/m21-bike/replay.json
cmp artifacts/m21-bike/{daily,replay}.json
.venv/bin/python -m unittest discover -s tests -p test_forecast.py
OPENBLAS_NUM_THREADS=1 taskset -c 4 bash scripts/ci-postgres.sh engine
```

Replay matched byte for byte. Independently checked the origin, target date, count and weekly baseline for every prediction and recomputed both MAEs. Two focused forecast tests passed, covering unavailable future observations and missing dates. All 65 engine tests and the CLI replay passed. Next evaluate the frozen forecasts by season to identify periods where the weekly baseline was stronger.

## M21 complete — seasonal bike-rental forecast comparison

Grouped the 366 saved one-day forecasts by the target date's season in the original bike table. The weekly baseline predicted the count from the same weekday one week earlier. The regression used counts from one, seven and fourteen days earlier. Each model and its forecasts remained fixed throughout this comparison.

| Source season and 2012 dates | Days | Weekly mean absolute error | Regression mean absolute error | Days weekly was closer |
| --- | ---: | ---: | ---: | ---: |
| 1 · Jan 1–Mar 20 and Dec 21–31 | 91 | 1,097.27 | 788.41 | 34 |
| 2 · Mar 21–Jun 20 | 92 | 1,234.82 | 958.48 | 36 |
| 3 · Jun 21–Sep 22 | 94 | 818.46 | 774.40 | 46 |
| 4 · Sep 23–Dec 20 | 89 | 1,303.54 | 832.70 | 32 |
| Whole validation year | 366 | 1,110.40 | 838.33 | 148 |

Errors are rentals per day. The weekly rule won on individual days in every season, with zero ties. It came closest over June 21–September 22. For example, on June 23 there were 7,458 rentals. Last week's 7,702 was closer than the regression forecast of 6,187. Over each season as a whole, the regression still had smaller average errors. These results describe the 2012 validation year.

Commands executed in WSL with the project environment:

```bash
.venv/bin/python -m simpilot.forecast_seasons --forecast artifacts/m21-bike/daily.json --csv datasets/bike+sharing+dataset/day.csv
cmp artifacts/m21-bike/{daily,replay}.json
.venv/bin/python -m unittest discover -s tests -p 'test_forecast*.py'
OPENBLAS_NUM_THREADS=1 taskset -c 4 bash scripts/ci-postgres.sh engine
```

The two saved forecast files matched byte for byte. An independent SQLite join reproduced all four group sizes, win counts and rounded errors. All four focused tests, all 67 engine tests and the CLI replay passed. The project PostgreSQL ledger returned zero concrete final inspections.

## M22 complete — final roadmap milestone

The M12 validation evidence recommended GSx for the 100-label numeric forest protocol. At the same budget, random sampling beat that recommendation on average on both fresh engineering families. iGS had the lowest average error on both. The result supports treating cross-family advice as uncertain. [Report, reproduction and all five policy comparisons](v2/m22-recommendation.md)

Ran the recommendation CLI with the tracked rule and contract. Ran the confirmation module twice on CPUs 2 and 3 with one BLAS thread, writing to `artifacts/m22-confirmation` and `artifacts/m22-replay`. Byte comparisons matched the two decision files, both families' training IDs and row-level predictions, and the summaries. Rebuilt the rule from the M12 metrics, checked group separation and the paired 20-row starts, verified 100 distinct pool labels per trajectory, and independently recalculated all 30 final MAEs. A read-only count in the shared PostgreSQL ledger returned zero concrete final inspections.

Ran `.venv/bin/python -m unittest discover -s tests -p test_recommendation.py` (three tests passed), and `OPENBLAS_NUM_THREADS=1 taskset -c 4 bash scripts/ci-postgres.sh engine` in the project virtual environment (70 engine tests and the CLI smoke replay passed).

## Guided workbench and local launch

Added an in-app guide, a synthetic materials dataset with a preset mapping, sample values next to custom column roles, and in-form feedback on missing or duplicate roles. The README now follows a first run from installation through validation results. The example uses the same workspace permissions, upload quota, worker, and evidence export as a custom dataset.

Ran both repository suites in the project virtual environment using `bash scripts/ci-postgres.sh engine` and `bash scripts/ci-postgres.sh` with a disposable PostgreSQL cluster per suite. All 70 engine tests and 22 workbench tests passed, including CLI replay, migrations, workspace access, and the guided-import test. A Chromium walkthrough launched the app with `make run` against a fresh data directory. At 1,280 pixels it ran the example with default settings. At 390 pixels it uploaded a 240-row custom CSV, verified the missing-target message, mapped the roles, and submitted the experiment. Both runs completed, displayed a validation chart, opened the report, and downloaded a ZIP with valid entries and metrics. The checked pages fit both viewport widths. These walkthroughs used synthetic data and development mode.
