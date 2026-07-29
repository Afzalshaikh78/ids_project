"""Preprocessing: categorical encoding + scaling, shared between models."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

CATEGORICAL = ["protocol_type", "service", "flag"]


def build_features(train, test):
    """
    One-hot encode categorical fields (fit on train, align test columns),
    then standard-scale everything. Returns X_train, X_test as DataFrames
    (kept as DataFrames, not raw arrays, so SHAP explanations later can
    report human-readable feature names to the analyst).
    """
    feature_cols = [c for c in train.columns if c not in
                    ("label", "attack_category", "binary_label")]

    train_f = pd.get_dummies(train[feature_cols], columns=CATEGORICAL)
    test_f = pd.get_dummies(test[feature_cols], columns=CATEGORICAL)

    # Align columns: service/flag values that appear only in test (or only
    # in train) get zero-filled so both matrices have identical schema.
    train_f, test_f = train_f.align(test_f, join="outer", axis=1, fill_value=0)
    train_f = train_f.sort_index(axis=1)
    test_f = test_f.sort_index(axis=1)

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(train_f), columns=train_f.columns, index=train_f.index
    )
    X_test = pd.DataFrame(
        scaler.transform(test_f), columns=test_f.columns, index=test_f.index
    )
    return X_train, X_test, scaler, list(train_f.columns)
