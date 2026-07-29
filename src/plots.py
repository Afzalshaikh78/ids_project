import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, "..", "models")
FIG_DIR = os.path.join(_HERE, "..", "figures")

y_test = np.load(f"{MODEL_DIR}/y_test.npy")
is_zero_day = np.load(f"{MODEL_DIR}/is_zero_day.npy")
clf_proba = np.load(f"{MODEL_DIR}/clf_proba.npy")
iso_score = np.load(f"{MODEL_DIR}/iso_score.npy")
hybrid_score = np.load(f"{MODEL_DIR}/hybrid_score.npy")

is_normal = y_test == 0
is_known = (y_test == 1) & (~is_zero_day)

# ---------- ROC curves: full test set vs zero-day-only subset ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for ax, mask, title in [
    (axes[0], np.ones(len(y_test), dtype=bool), "ROC — Full test set (known + zero-day)"),
    (axes[1], is_normal | is_zero_day, "ROC — Normal vs ZERO-DAY attacks only"),
]:
    for score, name, style in [
        (clf_proba, "Supervised (XGBoost)", "--"),
        (iso_score, "Anomaly detector (IsolationForest)", "-."),
        (hybrid_score, "Hybrid IDS", "-"),
    ]:
        fpr, tpr, _ = roc_curve(y_test[mask], score[mask])
        ax.plot(fpr, tpr, style, label=f"{name} (AUC={auc(fpr, tpr):.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/roc_curves.png", dpi=150)
plt.close()

# ---------- Confusion matrix: hybrid model, zero-day subset ----------
mask = is_normal | is_zero_day
hybrid_pred_zd = ((clf_proba[mask] >= 0.5) | (iso_score[mask] >= (
    # reconstruct iso_pred threshold boundary roughly at the score matching predict()==-1;
    # for plotting purposes use 0.5 on normalized score as a consistent cut
    0.5))).astype(int)
cm = confusion_matrix(y_test[mask], hybrid_pred_zd)
disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"])
fig, ax = plt.subplots(figsize=(5, 4.5))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Hybrid IDS — Confusion Matrix\n(Normal vs Zero-Day Attacks)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/confusion_matrix_zeroday.png", dpi=150)
plt.close()

# ---------- Bar chart: recall comparison known vs zero-day, per model ----------
from sklearn.metrics import recall_score

recalls = {"Supervised\n(XGBoost)": [], "Anomaly\n(IsolationForest)": [], "Hybrid": []}
for score_arr, pred_arr, model_name in [
    (clf_proba, (clf_proba >= 0.5).astype(int), "Supervised\n(XGBoost)"),
    (iso_score, (iso_score >= 0.5).astype(int), "Anomaly\n(IsolationForest)"),
    (hybrid_score, ((clf_proba >= 0.5) | (iso_score >= 0.5)).astype(int), "Hybrid"),
]:
    m_known = is_normal | is_known
    m_zd = is_normal | is_zero_day
    r_known = recall_score(y_test[m_known], pred_arr[m_known])
    r_zd = recall_score(y_test[m_zd], pred_arr[m_zd])
    recalls[model_name] = [r_known, r_zd]

fig, ax = plt.subplots(figsize=(7.5, 5))
x = np.arange(3)
width = 0.35
known_vals = [recalls[m][0] for m in recalls]
zd_vals = [recalls[m][1] for m in recalls]
ax.bar(x - width/2, known_vals, width, label="Known attacks", color="#4C72B0")
ax.bar(x + width/2, zd_vals, width, label="Zero-day (unseen) attacks", color="#DD8452")
ax.set_xticks(x)
ax.set_xticklabels(list(recalls.keys()))
ax.set_ylabel("Recall (Detection Rate)")
ax.set_title("Detection Rate: Known vs Zero-Day Attacks, by Model")
ax.set_ylim(0, 1)
ax.legend()
for i, v in enumerate(known_vals):
    ax.text(i - width/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
for i, v in enumerate(zd_vals):
    ax.text(i + width/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/recall_comparison.png", dpi=150)
plt.close()

print("Saved: roc_curves.png, confusion_matrix_zeroday.png, recall_comparison.png")
