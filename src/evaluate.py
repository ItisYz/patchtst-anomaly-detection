import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

def calc_metrics(y_true, y_pred):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return precision, recall, f1

def search_best_threshold(errors, label, start=0.0, end=1.0, step=0.01):
    best_f1 = 0
    best_th = start
    for th in np.arange(start, end, step):
        pred = (np.array(errors) > th).astype(int)
        _, _, f1 = calc_metrics(label, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return best_th, best_f1
