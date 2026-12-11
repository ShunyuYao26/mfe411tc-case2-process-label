# Predicting a recorded manufacturing process label

This is the code companion to the MFE411TC Case 2 report. It reproduces a completed experiment on 2,798 records. The questions are whether the measured inputs predict the recorded binary label, which fixed model the development rule selected, and which variable families warrant an engineering review. The business meaning of 0 and 1, the unit represented by a row and the time at which each measurement becomes available are unconfirmed.

## Run locally

Use 64-bit CPython **3.13.2**. Windows x64 is the verified platform. Obtain the original CSV through the authorised course channel and keep it outside the checkout. Use the original header, all 23 numeric inputs and the numeric target `Y`, in the supplied column and row order. Editing, sorting or re-exporting the file can change its fingerprint. No other course files or previous outputs are needed.

The following PowerShell commands start in the checkout. The example uses sibling locations for a virtual environment, an authorised data directory and a **new** output directory. Set the three paths to suit your machine. Use the Python executable explicitly so shell activation is unnecessary.

```powershell
$venv = "..\case2-venv"
$data = "..\private-input\Cut.csv"
$out  = "..\private-replay"
python --version
python -m venv $venv
$py = Join-Path $venv "Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -I -B reproduce.py replay --data $data --output $out
& $py -I -B reproduce.py verify --data $data --output $out
```

`replay` runs the audit, development comparison, lock checks, final forest fit and holdout verification in that order. It only publishes a completed run into the specified local output directory. `verify` checks an existing **trusted, locally generated** replay and recalculates scores from saved predictions, without fitting or inference. It also inspects the saved estimator using joblib. Both commands require the same CSV. The analysis runs locally. Installing packages requires access to the pinned wheels or an appropriate package index.

## Source map

| File | Responsibility |
| --- | --- |
| `reproduce.py` | Command-line entry point, environment and path checks, stage ordering |
| `src/audit.py` | Data quality, duplicate and correlation checks, grouped split reconstruction and diagnostic plots |
| `src/compare_models.py` | Fold-local feature handling, fixed models, out-of-fold predictions, grouped permutation and error analysis |
| `src/development_figures.py` | Plots built from development fold scores, confusion counts and permutation results |
| `src/verify_development.py` | Independent weighted counts and tied-score average precision, fold membership and OOF coverage |
| `src/final_test.py` | Lock preflight, full-development refit, holdout evaluation and independent verification |
| `stage2_config.toml` | Archived parameters, priority order, tolerance, seeds and input/manifest fingerprints |
| `reference.json` | Frozen model identity and whole-file SHA-256 references for the historical run |
| `requirements.txt` | Pinned analysis and plotting dependencies |
| `.gitattributes`, `.gitignore` | Preserve lock configuration bytes on checkout and limit Git additions to reviewed files |

## What the replay verifies

1. **Audit and splits.** A group is the complete tuple of the 23 raw inputs. Group numbers follow first appearance. Repeated observations remain in the data. The first split from shuffled five-fold stratified group splitting (seed 411) reserves 560 rows for testing. The 2,238 development rows receive four validation folds with the same splitter (seed 412). The numeric label is used for stratification. The input hash identifies the exact source version, and the independently archived manifest hash verifies every reconstructed row, group, partition and fold. No per-record lookup table accompanies this code.
2. **Development comparison.** Each fold uses its own training rows to drop constants and subsequent exact copies in CSV order. This retained 19 inputs in every fold. Only logistic regression learns training-fold means and scales. Row identifiers, order, group, fold and target are outside the estimator input. The five fixed configurations are majority class, logistic regression, shallow tree, random forest and XGBoost. The TOML file records their settings. The replay uses the recorded seeds, a single numerical thread, and native classification decisions.
3. **Historical decision.** The original rule used the mean of four row-weighted macro-F1 scores. It preferred the first model in the above order within 0.01 of the highest mean. XGBoost led (0.994823); the forest (0.987193) met the tolerance and had higher priority. This was a project preference, with no statistical equivalence claim. The replay requires the recorded forest and checks the rule. A disagreement stops execution before the holdout. There is no search, alternative winner or threshold parameter.
4. **Interpretation and holdout.** The pipeline reproduces development-only coefficients and joint variable-family permutations on validation rows (10 repetitions, base seed 411 plus fold number). The locked forest uses 200 trees, depth 8, minimum leaf size 5, square-root feature sampling, Gini splits, bootstrap sampling, seed 411 and one worker. It is refitted on all development rows. Native predictions and probabilities are saved for that forest alone.

## Finding the evidence

All paths in this table are relative to the **private output directory**.

| Report evidence | Local files |
| --- | --- |
| Audit, duplicates and split counts | `results/summary.json`, `results/group_composition.csv`, `results/split_summary.csv`, `results/split_manifest.csv`, `figures/` |
| Four-fold means and sample standard deviations | `results/stage2/comparison.csv`; underlying folds in `fold_metrics.csv` in the same directory |
| Pooled OOF predictions and scores | `results/stage2/oof_predictions.csv`, `pooled_metrics.csv` and `confusion.csv` in the same directory |
| Development interpretation and checks | `results/stage2/permutation.csv`, `logistic_coefficients.csv`, `fold_check.csv`, `field_audit.csv`, three development plots and `selection.json` |
| Final metrics, row predictions and matrix | `results/stage3/final/metrics.csv`, `test_predictions.csv` and `confusion.csv` in the same directory |
| Verification | `results/stage3/preflight.json`, `results/stage3/verification.json`, `results/stage3/final/sha256.json` and `replay.json` |

For each weighting, the four-fold mean gives equal weight to folds. The pooled OOF score is calculated once over all development predictions. In group-weighted scoring, each row receives the reciprocal of its complete input group's size. The final holdout is a separate population of 560 rows in 511 groups. The expected row-level macro-F1 is 0.993127, accuracy 0.994643 and balanced accuracy 0.990000. Rows of the confusion matrix are true labels 0 and 1; columns are predicted labels 0 and 1: `[[410, 0], [3, 147]]`. Equal group weighting gives macro-F1 0.992571. The original report contains the interpretation of this evaluation.

## Troubleshooting and scope

- **Fingerprint or version mismatch.** Check the unchanged source bytes, row order, original configuration, Python build and pinned packages. Whole-file checks on predictions include floating-point probabilities. Different numerical libraries or platforms may change last digits. The strict replay will identify the mismatch. Timing, timestamps, system descriptions, rendered images and binary model serialisation are outside the cross-run byte reference.
- **Output already exists.** Use `verify` to inspect a completed replay. If a fresh replay is required, choose a new output path. Avoid Python's optimised mode because validation uses assertions.
- **Publication.** Share only the reviewed code with the permitted audience. Keep the input, plots, split manifests, model, row predictions and private output directory local. Obtain package wheels separately if running offline.
- **Interpretation.** Exact-group separation does not establish independence across batches, disc cycles, nearby settings or time. Permutation results describe predictive associations among correlated variables. The experiment cannot establish a defect definition, a replacement threshold, prospective performance or commercial savings.

OpenAI Codex assisted in preparing the local analysis code and its reproducibility checks. The student is responsible for reviewing the implementation, results and disclosure under the module's instructions.
