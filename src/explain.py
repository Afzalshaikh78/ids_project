"""
Explainability layer for the hybrid IDS.

Core idea addressed by this project: anomaly detectors generalize well to
unseen attacks, but analysts get a bare "malicious" flag with no reasoning.
Here we attach SHAP (SHapley Additive exPlanations) to BOTH the supervised
classifier and the unsupervised anomaly detector, so every alert -- known
attack or zero-day -- comes with a ranked list of which features drove the
decision and by how much, in the model's own native units.
"""
import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, "..", "models")
FIG_DIR = os.path.join(_HERE, "..", "figures")
REPORT_DIR = os.path.join(_HERE, "..", "reports")


def load_artifacts():
    clf = joblib.load(f"{MODEL_DIR}/xgb_classifier.joblib")
    iso = joblib.load(f"{MODEL_DIR}/isolation_forest.joblib")
    X_test = pd.read_pickle(f"{MODEL_DIR}/X_test.pkl")
    test_meta = pd.read_pickle(f"{MODEL_DIR}/test_meta.pkl")
    y_test = np.load(f"{MODEL_DIR}/y_test.npy")
    is_zero_day = np.load(f"{MODEL_DIR}/is_zero_day.npy")
    clf_proba = np.load(f"{MODEL_DIR}/clf_proba.npy")
    iso_score = np.load(f"{MODEL_DIR}/iso_score.npy")
    return clf, iso, X_test, test_meta, y_test, is_zero_day, clf_proba, iso_score


def top_features_from_shap(shap_row, feature_names, x_row, k=5):
    order = np.argsort(-np.abs(shap_row))[:k]
    out = []
    for idx in order:
        out.append({
            "feature": feature_names[idx],
            "value": round(float(x_row[idx]), 3),
            "shap_contribution": round(float(shap_row[idx]), 4),
            "direction": "pushes toward MALICIOUS" if shap_row[idx] > 0 else "pushes toward NORMAL",
        })
    return out


def explain_instance(idx, clf_explainer, iso_explainer, X_test, feature_names,
                      clf_proba, iso_score, test_meta, k=5):
    x_row = X_test.iloc[idx].values
    row_df = X_test.iloc[[idx]]

    clf_shap = clf_explainer.shap_values(row_df)
    if isinstance(clf_shap, list):
        clf_shap = clf_shap[1]
    clf_shap = np.asarray(clf_shap).reshape(-1)

    iso_shap = np.asarray(iso_explainer.shap_values(row_df)).reshape(-1)
    # Flip sign: TreeExplainer explains IsolationForest's raw decision_function,
    # where LOWER = more anomalous. We negate so positive SHAP = "more anomalous".
    iso_shap = -iso_shap

    true_label = test_meta.loc[idx, "label"]
    true_category = test_meta.loc[idx, "attack_category"]

    return {
        "test_index": int(idx),
        "true_label": true_label,
        "true_category": true_category,
        "supervised_prob_malicious": round(float(clf_proba[idx]), 4),
        "anomaly_score_0to1": round(float(iso_score[idx]), 4),
        "supervised_top_reasons": top_features_from_shap(clf_shap, feature_names, x_row, k),
        "anomaly_top_reasons": top_features_from_shap(iso_shap, feature_names, x_row, k),
    }


def main():
    clf, iso, X_test, test_meta, y_test, is_zero_day, clf_proba, iso_score = load_artifacts()
    feature_names = list(X_test.columns)

    print("Building SHAP TreeExplainers (this fits background stats once)...")
    clf_explainer = shap.TreeExplainer(clf)
    iso_explainer = shap.TreeExplainer(iso)

    # ---------- Global explainability: which features matter most overall ----------
    bg_idx = np.random.RandomState(42).choice(len(X_test), size=1500, replace=False)
    X_bg = X_test.iloc[bg_idx]

    print("Computing global SHAP values for supervised classifier (sample of 1500)...")
    clf_shap_vals = clf_explainer.shap_values(X_bg)
    if isinstance(clf_shap_vals, list):
        clf_shap_vals = clf_shap_vals[1]

    plt.figure()
    shap.summary_plot(clf_shap_vals, X_bg, feature_names=feature_names,
                       show=False, max_display=15)
    plt.title("Global feature importance — Supervised classifier (known-attack detector)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/shap_summary_supervised.png", dpi=150)
    plt.close()

    print("Computing global SHAP values for anomaly detector, zero-day subset only...")
    zeroday_idx_all = np.where(is_zero_day)[0]
    zd_sample = np.random.RandomState(42).choice(
        zeroday_idx_all, size=min(800, len(zeroday_idx_all)), replace=False)
    X_zd = X_test.iloc[zd_sample]
    iso_shap_vals = -np.asarray(iso_explainer.shap_values(X_zd))

    plt.figure()
    shap.summary_plot(iso_shap_vals, X_zd, feature_names=feature_names,
                       show=False, max_display=15)
    plt.title("Global feature importance — Anomaly detector, explaining ZERO-DAY flags")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/shap_summary_anomaly_zeroday.png", dpi=150)
    plt.close()

    # ---------- Per-instance explanations: analyst-facing case studies ----------
    print("Generating per-instance explanations for representative alerts...")
    cases = {}

    # Case 1: a zero-day attack the anomaly detector correctly catches
    zd_correct = np.where(is_zero_day & (iso_score > 0.5))[0]
    if len(zd_correct):
        i = zd_correct[0]
        cases["zero_day_caught_by_anomaly_detector"] = explain_instance(
            i, clf_explainer, iso_explainer, X_test, feature_names,
            clf_proba, iso_score, test_meta)

    # Case 2: a zero-day attack the supervised classifier MISSES but anomaly catches
    zd_missed_by_clf = np.where(is_zero_day & (clf_proba < 0.5) & (iso_score > 0.5))[0]
    if len(zd_missed_by_clf):
        i = zd_missed_by_clf[0]
        cases["zero_day_missed_by_supervised_but_caught_by_anomaly"] = explain_instance(
            i, clf_explainer, iso_explainer, X_test, feature_names,
            clf_proba, iso_score, test_meta)

    # Case 3: a known attack (both models agree)
    known_attack_idx = np.where((~is_zero_day) & (y_test == 1) & (clf_proba > 0.5))[0]
    if len(known_attack_idx):
        i = known_attack_idx[0]
        cases["known_attack_example"] = explain_instance(
            i, clf_explainer, iso_explainer, X_test, feature_names,
            clf_proba, iso_score, test_meta)

    # Case 4: a normal sample correctly left alone (to show explanations aren't one-sided)
    normal_idx = np.where((y_test == 0) & (clf_proba < 0.3) & (iso_score < 0.3))[0]
    if len(normal_idx):
        i = normal_idx[0]
        cases["normal_traffic_example"] = explain_instance(
            i, clf_explainer, iso_explainer, X_test, feature_names,
            clf_proba, iso_score, test_meta)

    with open(f"{REPORT_DIR}/explainability_cases.json", "w") as f:
        json.dump(cases, f, indent=2)

    for name, c in cases.items():
        print(f"\n=== {name} (true: {c['true_label']} / {c['true_category']}) ===")
        print(f"Supervised P(malicious)={c['supervised_prob_malicious']}, "
              f"Anomaly score={c['anomaly_score_0to1']}")
        print("Top anomaly-driving features:")
        for r in c["anomaly_top_reasons"]:
            print(f"  - {r['feature']} = {r['value']}  ({r['direction']}, "
                  f"SHAP={r['shap_contribution']})")

    print("\nSaved: figures/shap_summary_supervised.png, "
          "figures/shap_summary_anomaly_zeroday.png, reports/explainability_cases.json")


if __name__ == "__main__":
    main()
