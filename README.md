# Explainable IDS — Zero-Day Attack Detection with SHAP

Hybrid intrusion detection system built on NSL-KDD that combines:
1. A **supervised classifier** (XGBoost) — high precision on known attack types.
2. An **unsupervised anomaly detector** (Isolation Forest, trained on normal traffic only) — generalizes to attack types never seen in training.
3. A **SHAP-based explainability layer** on both models, so every alert comes with a ranked, human-readable list of which features drove the decision.

**Read `IDS_Project_Report.docx` first** — full write-up of methodology, results, and case studies.

## Key result

On attack types **never present in training** (a true zero-day test), the anomaly
detector holds **83.8% recall** vs. **37.6%** for the supervised model alone.
The hybrid combination keeps high precision on known attacks *and* strong
zero-day recall. See `reports/metrics.json` and `figures/recall_comparison.png`.

## Project structure

```
data/               NSL-KDD train/test files
src/
  data_loader.py     loads NSL-KDD, maps attack labels, flags zero-day attack types
  preprocess.py      one-hot encoding + scaling
  train.py           trains both models, evaluates known vs. zero-day, saves everything
  explain.py         SHAP global + per-instance ("why was this flagged") explanations
  plots.py           ROC curves, confusion matrix, recall comparison chart
models/              trained models (xgb_classifier.joblib, isolation_forest.joblib, scaler.joblib)
figures/             all generated charts
reports/
  metrics.json               full metrics: overall / known-attacks / zero-day, per model
  explainability_cases.json  4 worked examples with SHAP feature attributions
IDS_Project_Report.docx       full write-up
```

## Reproducing from scratch

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib joblib
cd src
python3 train.py      # trains models, writes metrics.json + model artifacts
python3 explain.py    # SHAP explanations, global + per-case
python3 plots.py       # evaluation charts
```

## Extending this further (good next steps for the internship writeup)

- Swap in a larger/more current dataset (CICIDS2017/2018, UNSW-NB15) for
  production-relevant traffic patterns.
- Replace Isolation Forest with an autoencoder for a deep-learning anomaly
  score, and adapt `explain.py`'s reconstruction-error attribution accordingly.
- Wrap `explain_instance()` in a small Flask/FastAPI endpoint so a SOC
  dashboard can request a live explanation for any alert ID.
- Tune the hybrid decision rule (currently OR-based) against a target
  false-positive budget using the ROC curves in `figures/roc_curves.png`.
