"""
Train a hybrid IDS:
  1. Supervised classifier (XGBoost) - strong on attack types it has seen.
  2. Unsupervised anomaly detector (Isolation Forest, trained ONLY on normal
     traffic) - doesn't need attack labels at all, so it can flag deviations
     from "normal" regardless of whether the attack pattern was ever labeled.
  3. Hybrid score = combination of both, used as the final IDS verdict.

Evaluation deliberately splits the test set into:
  - "known" attacks   (attack types that DO appear in training)
  - "zero-day" attacks (attack types that NEVER appear in training)
so we can see, in numbers, exactly how much anomaly detection buys us
on truly unseen attack patterns vs. the supervised model alone.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
from xgboost import XGBClassifier

from data_loader import load_nslkdd
from preprocess import build_features

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "..", "data")
MODEL_DIR = os.path.join(_HERE, "..", "models")
REPORT_DIR = os.path.join(_HERE, "..", "reports")

ZERO_DAY_ATTACKS = {
    "apache2", "httptunnel", "mailbomb", "mscan", "named", "processtable",
    "ps", "saint", "sendmail", "snmpgetattack", "snmpguess", "sqlattack",
    "udpstorm", "worm", "xlock", "xsnoop", "xterm",
}


def evaluate(y_true, y_pred, y_score, name):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    except ValueError:
        metrics["roc_auc"] = None
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"{k:>10}: {v:.4f}" if v is not None else f"{k:>10}: n/a")
    return metrics


def main():
    train, test = load_nslkdd(f"{DATA_DIR}/KDDTrain+.txt", f"{DATA_DIR}/KDDTest+.txt")
    X_train, X_test, scaler, feature_names = build_features(train, test)
    y_train = train["binary_label"].values
    y_test = test["binary_label"].values

    is_zero_day = test["label"].isin(ZERO_DAY_ATTACKS).values
    is_known_attack = (y_test == 1) & (~is_zero_day)
    is_normal = y_test == 0

    print(f"Test set: {is_normal.sum()} normal, {is_known_attack.sum()} known-attack, "
          f"{is_zero_day.sum()} zero-day (unseen attack) samples")

    # ---------- 1. Supervised model ----------
    print("\nTraining XGBoost supervised classifier...")
    clf = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        n_jobs=-1, random_state=42,
    )
    clf.fit(X_train, y_train)
    clf_proba = clf.predict_proba(X_test)[:, 1]
    clf_pred = (clf_proba >= 0.5).astype(int)

    # ---------- 2. Unsupervised anomaly detector (normal-only training) ----------
    print("Training Isolation Forest on NORMAL traffic only (no attack labels used)...")
    normal_mask_train = y_train == 0
    iso = IsolationForest(
        n_estimators=300, contamination=0.1, max_samples=0.5,
        random_state=42, n_jobs=-1,
    )
    iso.fit(X_train[normal_mask_train])
    # decision_function: higher = more normal. Flip sign -> higher = more anomalous.
    iso_raw = -iso.decision_function(X_test)
    # min-max normalize anomaly score to [0,1] for combination with clf_proba
    iso_score = (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min())
    iso_pred = (iso.predict(X_test) == -1).astype(int)

    # ---------- 3. Hybrid ----------
    # A weighted average dilutes the anomaly detector's key advantage (catching
    # attack patterns the classifier has never seen). Instead we use an
    # OR-style combination: flag as an attack if EITHER the supervised model
    # is confident (catches known attacks with high precision) OR the
    # anomaly detector sees a strong deviation from normal (catches unseen
    # attacks the classifier was never trained on). hybrid_score (used for
    # ROC-AUC/ranking) is the max of the two calibrated scores.
    hybrid_score = np.maximum(clf_proba, iso_score)
    hybrid_pred = ((clf_proba >= 0.5) | (iso_pred == 1)).astype(int)

    results = {}
    for label, mask in [("ALL", np.ones(len(y_test), dtype=bool)),
                         ("KNOWN attacks vs normal", is_normal | is_known_attack),
                         ("ZERO-DAY attacks vs normal", is_normal | is_zero_day)]:
        results[label] = {}
        results[label]["supervised_xgb"] = evaluate(
            y_test[mask], clf_pred[mask], clf_proba[mask], f"{label} | Supervised XGBoost")
        results[label]["anomaly_isoforest"] = evaluate(
            y_test[mask], iso_pred[mask], iso_score[mask], f"{label} | Anomaly IsolationForest")
        results[label]["hybrid"] = evaluate(
            y_test[mask], hybrid_pred[mask], hybrid_score[mask], f"{label} | Hybrid")

    with open(f"{REPORT_DIR}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    joblib.dump(clf, f"{MODEL_DIR}/xgb_classifier.joblib")
    joblib.dump(iso, f"{MODEL_DIR}/isolation_forest.joblib")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.joblib")
    joblib.dump(feature_names, f"{MODEL_DIR}/feature_names.joblib")

    # Save test artifacts needed by the explainability step
    X_test.to_pickle(f"{MODEL_DIR}/X_test.pkl")
    np.save(f"{MODEL_DIR}/y_test.npy", y_test)
    np.save(f"{MODEL_DIR}/is_zero_day.npy", is_zero_day)
    np.save(f"{MODEL_DIR}/hybrid_score.npy", hybrid_score)
    np.save(f"{MODEL_DIR}/clf_proba.npy", clf_proba)
    np.save(f"{MODEL_DIR}/iso_score.npy", iso_score)
    test.reset_index(drop=True).to_pickle(f"{MODEL_DIR}/test_meta.pkl")

    print("\nSaved models, scaler, and evaluation artifacts.")


if __name__ == "__main__":
    main()
