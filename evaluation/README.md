# CP322 — Tanish Lad: Unified Evaluation
Run from the project root: `python evaluation/evaluate.py` or open `evaluation/03_model_evaluation.ipynb` and run all cells.
Dependencies: numpy, pandas, matplotlib, scikit-learn, jupyter (notebook only).
The evaluator reads team NPZ exports from results/ and writes CSV tables and PNG charts to evaluation/output/. All nine required runs are included for Logistic Regression, Neural Network, and Decision Tree.
Changes in cost metrics are measured against the baseline of the same model. PR-AUC means average precision. No monetary call cost is assumed. Training times are the supplied final fit times; hardware and timing scope may differ. They are not controlled end-to-end runtime benchmarks. Optional threshold tuning is not included.
