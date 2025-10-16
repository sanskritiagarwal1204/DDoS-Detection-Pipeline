
from typing import Dict, Any
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             balanced_accuracy_score, confusion_matrix, roc_curve)

def evaluate_with_lowfpr(y_true, proba, thr_default=0.5, fpr_cap=0.01) -> Dict[str, Any]:
    preds = (proba >= thr_default).astype(int)
    res = {
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true))>1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, proba)) if len(set(y_true))>1 else float("nan"),
        "f1@0.5": float(f1_score(y_true, preds)) if len(set(y_true))>1 else float("nan"),
        "bal_acc@0.5": float(balanced_accuracy_score(y_true, preds)) if len(set(y_true))>1 else float("nan"),
        "cm@0.5": confusion_matrix(y_true, preds).tolist(),
    }
    fpr, tpr, thr = roc_curve(y_true, proba)
    best_tpr, best_thr, best_fpr = 0.0, thr_default, 1.0
    for fp, tp, th in zip(fpr, tpr, thr):
        if fp <= fpr_cap and tp >= best_tpr:
            best_tpr, best_thr, best_fpr = tp, th, fp
    low_preds = (proba >= best_thr).astype(int)
    res.update({
        "thr_lowFPR": float(best_thr),
        "TPR@FPR<=1%": float(best_tpr),
        "FPR@chosen": float(best_fpr),
        "f1@lowFPR": float(f1_score(y_true, low_preds)) if len(set(y_true))>1 else float("nan"),
        "bal_acc@lowFPR": float(balanced_accuracy_score(y_true, low_preds)) if len(set(y_true))>1 else float("nan"),
        "cm@lowFPR": confusion_matrix(y_true, low_preds).tolist(),
    })
    return res
