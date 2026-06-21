"""
models/metrics.py — metrik evaluasi MER.

UF1  (Unweighted F1) : rata-rata F1 per kelas, bobot setara. Metrik utama MEGC.
UAR  (Unweighted Avg Recall): rata-rata recall per kelas, bobot setara.
ACC  (akurasi / WAR) : proporsi benar keseluruhan (didominasi kelas mayoritas).
"""
import numpy as np
from sklearn.metrics import f1_score, recall_score, accuracy_score


def compute_metrics(y_true, y_pred, num_classes=5):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(num_classes))
    return {
        "UF1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "UAR": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "ACC": accuracy_score(y_true, y_pred),
    }
