"""ROC and precision-recall curves for binary multitask classifications.

Issue: https://github.com/deepchem/deepchem/issues/2037

These utilities return full curves per task rather than aggregating variable-length
arrays through :class:`deepchem.metrics.Metric` (which assumes scalar metrics).
"""

from typing import Any, Dict, Optional, Sequence
import warnings

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def _prepare_inputs(y_true: Any, y_pred: Any, w: Optional[Any],
                    task_names: Optional[Sequence[str]]):
    """Normalize common DeepChem binary multitask shapes and validate sizes."""
    labels = np.asarray(y_true)
    if labels.ndim == 1:
        labels = labels[:, np.newaxis]
    elif labels.ndim == 3 and labels.shape[2] == 2:
        # One-hot format accepted by DeepChem metrics for binary classification.
        labels = labels[:, :, 1]
    elif labels.ndim != 2:
        raise ValueError("y_true must have shape (N,), (N,T) or (N,T,2)")

    n_samples, n_tasks = labels.shape
    if n_samples == 0 or n_tasks == 0:
        raise ValueError("y_true must contain at least one sample and task")

    predictions = np.asarray(y_pred)
    if predictions.ndim == 1 and n_tasks == 1:
        scores = predictions[:, np.newaxis]
    elif predictions.ndim == 2:
        if predictions.shape == (n_samples, n_tasks):
            scores = predictions
        elif n_tasks == 1 and predictions.shape == (n_samples, 2):
            scores = predictions[:, 1:2]
        else:
            raise ValueError("y_pred must have shape (N,T) or (N,T,2)")
    elif predictions.ndim == 3 and predictions.shape == (n_samples, n_tasks, 2):
        scores = predictions[:, :, 1]
    else:
        raise ValueError("y_pred must have shape (N,), (N,T), (N,2) for one task, or (N,T,2)")

    if scores.shape != labels.shape:
        raise ValueError("Incompatible y_true and y_pred shapes")

    if w is None:
        weights = np.ones((n_samples, n_tasks), dtype=float)
    else:
        weights = np.asarray(w, dtype=float)
        if weights.ndim == 0:
            weights = np.full((n_samples, n_tasks), float(weights))
        elif weights.shape == (n_samples,):
            weights = np.broadcast_to(weights[:, np.newaxis], (n_samples, n_tasks))
        elif weights.shape == (n_samples, 1):
            weights = np.broadcast_to(weights, (n_samples, n_tasks))
        elif weights.shape != (n_samples, n_tasks):
            raise ValueError("w must be scalar, (N,), (N,1) or (N,T)")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("w must contain finite, nonnegative values")

    if task_names is None:
        names = ["task_%d" % i for i in range(n_tasks)]
    else:
        names = list(task_names)
        if len(names) != n_tasks or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("task_names must contain one nonempty string per task")
        if len(set(names)) != len(names):
            raise ValueError("task_names must be unique")

    return labels, scores, weights, names


def _compute_multitask_curves(y_true: Any,
                              y_pred: Any,
                              w: Optional[Any],
                              task_names: Optional[Sequence[str]],
                              curve_type: str,
                              on_invalid: str) -> Dict[str, Dict[str, Any]]:
    if on_invalid not in ("raise", "skip"):
        raise ValueError("on_invalid must be 'raise' or 'skip'")
    labels, scores, weights, names = _prepare_inputs(y_true, y_pred, w, task_names)
    output: Dict[str, Dict[str, Any]] = {}

    for index, name in enumerate(names):
        valid = weights[:, index] > 0
        yt, yp = labels[valid, index], scores[valid, index]

        if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
            raise ValueError("Task %r contains nonfinite labels or prediction scores on valid samples" % name)
        if not np.all((yt == 0) | (yt == 1)):
            raise ValueError("Task %r has nonbinary labels (expected 0 or 1)" % name)
        if np.unique(yt).size != 2:
            message = "Task %r requires both binary classes after masking missing labels" % name
            if on_invalid == "raise":
                raise ValueError(message)
            warnings.warn(message + "; skipped", RuntimeWarning, stacklevel=2)
            continue

        if curve_type == "roc":
            fpr, tpr, thresholds = roc_curve(yt, yp, drop_intermediate=False)
            output[name] = {
                "fpr": fpr,
                "tpr": tpr,
                "thresholds": thresholds,
                "auc": float(auc(fpr, tpr)),
                "n_samples": int(yt.size),
            }
        else:
            precision, recall, thresholds = precision_recall_curve(yt, yp)
            output[name] = {
                "precision": precision,
                "recall": recall,
                "thresholds": thresholds,
                "auc": float(auc(recall, precision)),
                "n_samples": int(yt.size),
            }
    return output


def multitask_roc_curve(y_true: Any,
                        y_pred: Any,
                        w: Optional[Any] = None,
                        task_names: Optional[Sequence[str]] = None,
                        on_invalid: str = "raise") -> Dict[str, Dict[str, Any]]:
    """Compute a complete ROC curve separately for every binary task.

    Parameters
    ----------
    y_true: array-like
        Binary labels, shape (N,), (N,T) or one-hot (N,T,2).
    y_pred: array-like
        Positive-class scores, shape (N,) or (N,T), or per-class scores
        of shape (N,T,2). For a single task, (N,2) is also accepted.
    w: array-like, optional
        Nonnegative weight/mask: w == 0 excludes the corresponding sample
        from that task. Positive weight magnitudes are NOT applied as sample
        weights in this first version; values above zero mean present label.
    task_names: sequence of str, optional
        One unique name per task; defaults to task_0, task_1, ...
    on_invalid: {'raise', 'skip'}, default 'raise'
        How to handle an all-missing or single-class task after masking.

    Returns
    -------
    dict
        task_name -> {'fpr', 'tpr', 'thresholds', 'auc', 'n_samples'}.
        Curves contain NumPy arrays; no averaging across tasks occurs.

    Notes
    -----
    The ROC curve requires positive and negative examples in each task.
    This API is separate from `Metric` to avoid aggregating varying-length
    curve outputs. Not intended for multiclass or multilabel targets.
    """
    return _compute_multitask_curves(y_true, y_pred, w, task_names, "roc", on_invalid)


def multitask_precision_recall_curve(
        y_true: Any,
        y_pred: Any,
        w: Optional[Any] = None,
        task_names: Optional[Sequence[str]] = None,
        on_invalid: str = "raise") -> Dict[str, Dict[str, Any]]:
    """Compute a complete precision-recall curve per binary task.

    Inputs and handling of missing labels are identical to
    :func:`multitask_roc_curve`. Each task returns `precision`, `recall`,
    `thresholds`, trapezoidal `auc`, and `n_samples`. PR `auc` is not the same
    as sklearn's `average_precision_score`. The precision and recall arrays
    have one more element than `thresholds`, as in scikit-learn.
    """
    return _compute_multitask_curves(y_true, y_pred, w, task_names, "pr", on_invalid)
