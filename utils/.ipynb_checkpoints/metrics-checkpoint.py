from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    average_precision_score
)

def compute_core_metrics(y_true, y_pred, y_score):

    metrics = {}

    metrics["AUC_PR"] = average_precision_score(y_true, y_score)

    metrics["Recall"] = recall_score(y_true, y_pred)

    metrics["Precision"] = precision_score(y_true, y_pred, zero_division=0)

    metrics["F1"] = f1_score(y_true, y_pred, zero_division=0)

    metrics["BalancedAcc"] = balanced_accuracy_score(y_true, y_pred)

    return metrics