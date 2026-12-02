# Bank Marketing: Handling Class Imbalance

CP322 Machine Learning group project (Group 13, Wilfrid Laurier University).

Only about 11% of customers in the UCI Bank Marketing data subscribe to a term deposit. This project compares three ways of handling that imbalance across three models, and reports which works best and what each one costs.

| | |
| --- | --- |
| **Task** | Binary classification: will the client subscribe (`y`) before the call is made? |
| **Data** | `bank-additional-full.csv`: 41,188 calls (41,176 after removing duplicates), 11.27% "yes" |
| **Strategies** | A: Baseline (do nothing) · B: Class weighting · C: SMOTE oversampling |
| **Models** | Logistic Regression · Neural Network (PyTorch MLP) · Decision Tree |
| **Design** | 3 models × 3 strategies = 9 runs, same 5 CV folds, one locked 80/20 test set |

## Results (test set, threshold 0.5)

| Model | Strategy | PR-AUC | ROC-AUC | Precision | Recall | F1 | Brier | Extra wasted calls per extra subscriber |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Baseline | 0.454 | 0.800 | 0.645 | 0.211 | 0.318 | 0.078 | – |
| | Weighted | 0.447 | 0.800 | 0.359 | 0.645 | 0.461 | 0.162 | 2.39 |
| | SMOTE | 0.445 | 0.799 | 0.348 | 0.656 | 0.455 | 0.162 | 2.50 |
| Neural Network | Baseline | **0.479** | **0.805** | 0.633 | 0.269 | 0.378 | **0.076** | – |
| | Weighted | 0.471 | 0.803 | 0.374 | 0.652 | 0.475 | 0.161 | 2.45 |
| | SMOTE | 0.463 | 0.801 | 0.358 | **0.673** | 0.468 | 0.162 | 2.60 |
| Decision Tree | Baseline | 0.441 | 0.800 | **0.656** | 0.240 | 0.352 | 0.077 | – |
| | Weighted | 0.446 | 0.795 | 0.398 | 0.626 | 0.487 | 0.159 | 2.13 |
| | SMOTE | 0.419 | 0.783 | 0.490 | 0.539 | **0.513** | 0.127 | **1.46** |

**Key findings**
- **Ranking quality didn't improve.** Neither weighting nor SMOTE raised PR-AUC or ROC-AUC; the baseline Neural Network ranked customers best.
- **Recall roughly tripled** (about 21–27% → 54–67%), at the cost of more calls to non-subscribers and lower precision.
- **Probabilities became miscalibrated.** The Brier score roughly doubled, and the mean predicted probability
