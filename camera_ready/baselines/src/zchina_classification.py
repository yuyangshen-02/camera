"""Categorical evaluation of original-unit ZChina predictions under explicit rules."""
import numpy as np


def validate_rule(rule):
    thresholds = rule.get("thresholds")
    if (not isinstance(thresholds, list) or not thresholds
            or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not np.isfinite(x) for x in thresholds)
            or thresholds != sorted(set(thresholds))):
        raise ValueError("Provide finite, strictly ascending ZChina thresholds; no default is assumed")
    if rule.get("equality_class") not in {"lower", "upper"}:
        raise ValueError("Explicit equality_class=lower or upper is required")
    k = len(thresholds) + 1
    if not isinstance(rule.get("class_names"), list) or len(rule["class_names"]) != k or any(not isinstance(x, str) or not x for x in rule["class_names"]):
        raise ValueError("Provide one class name per ascending ZChina interval")
    if len(set(rule["class_names"])) != k:
        raise ValueError("Classification names must be distinct")
    if k == 2 and (type(rule.get("positive_class")) is not int or rule["positive_class"] not in {0, 1}):
        raise ValueError("Binary positive_class must explicitly be 0 (lower Z) or 1 (higher Z)")
    if not isinstance(rule.get("definition_source"), str) or not rule["definition_source"].strip():
        raise ValueError("Record the agreed classification definition source")
    return k


def categorical_labels(values, rule):
    validate_rule(rule)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite, original-unit, one-dimensional ZChina scores")
    # left: equality stays in lower interval; right: equality belongs to upper.
    return np.searchsorted(rule["thresholds"], values, side="left" if rule["equality_class"] == "lower" else "right")


def classification_metrics(actual, predicted, rule):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or not len(actual):
        raise ValueError("Targets and predictions must be nonempty and aligned")
    k = validate_rule(rule)
    true_class, pred_class = categorical_labels(actual, rule), categorical_labels(predicted, rule)
    metrics = dict(count=len(actual), accuracy=float(accuracy_score(true_class, pred_class)),
        class_names=rule["class_names"], true_class_counts=np.bincount(true_class, minlength=k).tolist(),
        predicted_class_counts=np.bincount(pred_class, minlength=k).tolist(),
        confusion_matrix_true_rows_predicted_columns=confusion_matrix(true_class, pred_class, labels=range(k)).tolist(),
        f1_macro=float(f1_score(true_class, pred_class, labels=range(k), average="macro", zero_division=0)))
    if k == 2:
        positive = rule["positive_class"]
        binary_true, binary_pred = (true_class == positive).astype(int), (pred_class == positive).astype(int)
        metrics.update(f1=float(f1_score(binary_true, binary_pred, average="binary", zero_division=0)),
                       f1_average="binary for explicitly designated positive class",
                       positive_class=positive, auc_score="negative predicted ZChina" if positive == 0 else "predicted ZChina")
        if len(np.unique(binary_true)) == 2:
            score = -predicted if positive == 0 else predicted
            metrics["auc"] = float(roc_auc_score(binary_true, score))
            metrics["auc_unavailable_reason"] = None
        else:
            metrics.update(auc=None, auc_unavailable_reason="Test set has only one binary class")
    else:
        metrics.update(f1=metrics["f1_macro"], f1_average="macro over all defined classes; zero_division=0",
                       auc=None, auc_unavailable_reason="A scalar regression score has no multiclass probability matrix; no probabilities were invented")
    return metrics, true_class, pred_class
