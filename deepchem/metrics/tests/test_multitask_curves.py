"""Regression and correctness tests for issue deepchem/deepchem#2037."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.metrics import (auc, precision_recall_curve, roc_curve)
from deepchem.metrics.multitask_curves import (
    multitask_roc_curve, multitask_precision_recall_curve)


@pytest.fixture
def example():
    y = np.array([[1, 1], [0, 1], [1, 0], [0, 0],
                  [1, 1], [0, 0], [1, 0], [0, 1]], dtype=int)
    scores = np.array([[.91, .88], [.20, .72], [.72, .23], [.33, .16],
                       [.81, .94], [.12, .31], [.66, .21], [.26, .61]])
    probabilities = np.stack([1-scores, scores], axis=2)
    weights = np.ones_like(y, dtype=float)
    weights[0, 1] = 0
    weights[5, 0] = 0
    return y, scores, probabilities, weights, ['NR-AR', 'SR-p53']


def test_roc_matches_sklearn_for_each_masked_task(example):
    y, scores, pred, w, names = example
    result = multitask_roc_curve(y, pred, w, names)
    assert list(result) == names
    for i, name in enumerate(names):
        valid = w[:, i] > 0
        fpr, tpr, thresholds = roc_curve(y[valid, i], scores[valid, i], drop_intermediate=False)
        assert_allclose(result[name]['fpr'], fpr)
        assert_allclose(result[name]['tpr'], tpr)
        assert_allclose(result[name]['thresholds'], thresholds)
        assert_allclose(result[name]['auc'], auc(fpr, tpr))
        assert result[name]['n_samples'] == int(valid.sum())


def test_pr_matches_sklearn_for_each_masked_task(example):
    y, scores, pred, w, names = example
    result = multitask_precision_recall_curve(y, pred, w, names)
    for i, name in enumerate(names):
        valid = w[:, i] > 0
        p, r, thresholds = precision_recall_curve(y[valid, i], scores[valid, i])
        assert_allclose(result[name]['precision'], p)
        assert_allclose(result[name]['recall'], r)
        assert_allclose(result[name]['thresholds'], thresholds)
        assert_allclose(result[name]['auc'], auc(r, p))


def test_positive_class_scores_2d(example):
    y, scores, _, w, names = example
    r = multitask_roc_curve(y, scores, w, names)
    assert set(r) == set(names)


def test_without_weights_and_default_names(example):
    y, scores, _, _, _ = example
    r = multitask_roc_curve(y, scores)
    assert list(r) == ['task_0', 'task_1']


def test_single_task_flat_arrays():
    y = [0, 1, 1, 0]
    p = [.1, .9, .8, .2]
    assert list(multitask_roc_curve(y, p)) == ['task_0']
    assert list(multitask_precision_recall_curve(y, p)) == ['task_0']


def test_single_task_two_column_class_probs():
    y = np.array([0, 1, 0, 1])
    p = np.array([[.9, .1], [.2, .8], [.7, .3], [.1, .9]])
    r = multitask_roc_curve(y, p)
    assert_allclose(r['task_0']['auc'], 1)


def test_3d_onehot_labels(example):
    y, scores, pred, w, names = example
    onehot_y = np.stack([1-y, y], axis=2)
    a = multitask_roc_curve(onehot_y, pred, w, names)
    b = multitask_roc_curve(y, scores, w, names)
    for n in names:
        assert_allclose(a[n]['fpr'], b[n]['fpr'])


def test_missing_label_of_one_task_not_excluded_from_other(example):
    y, scores, _, w, names = example
    r = multitask_roc_curve(y, scores, w, names)
    assert r[names[0]]['n_samples'] == len(y) - 1
    assert r[names[1]]['n_samples'] == len(y) - 1


def test_1d_weight_applies_to_all_tasks(example):
    y, scores, _, _, _ = example
    w = np.array([1, 0, 1, 1, 1, 1, 1, 1])
    result = multitask_roc_curve(y, scores, w)
    assert result['task_0']['n_samples'] == 7
    assert result['task_1']['n_samples'] == 7


def test_zero_weight_all_task_raises(example):
    y, scores, _, w, _ = example
    w[:, 1] = 0
    with pytest.raises(ValueError, match='requires both binary classes'):
        multitask_roc_curve(y, scores, w)


def test_skip_single_class_warning():
    y = np.array([[0, 1], [1, 1], [1, 1], [0, 1]])
    p = np.array([[.1, .9], [.8, .8], [.7, .7], [.2, .6]])
    with pytest.warns(RuntimeWarning, match='skipped'):
        result = multitask_precision_recall_curve(y, p, on_invalid='skip')
    assert list(result) == ['task_0']


@pytest.mark.parametrize('fn', [multitask_roc_curve, multitask_precision_recall_curve])
def test_empty_input_rejected(fn):
    with pytest.raises(ValueError):
        fn(np.empty((0, 2)), np.empty((0, 2)))


@pytest.mark.parametrize('fn', [multitask_roc_curve, multitask_precision_recall_curve])
def test_mismatched_shapes_rejected(fn, example):
    y, _, _, _, _ = example
    with pytest.raises(ValueError):
        fn(y, np.zeros((len(y), 3)))


def test_mismatched_weight_shape_rejected(example):
    y, scores, _, _, _ = example
    with pytest.raises(ValueError, match='w must'):
        multitask_roc_curve(y, scores, np.ones((len(y), 4)))


def test_duplicate_task_names_rejected(example):
    y, scores, _, _, _ = example
    with pytest.raises(ValueError, match='unique'):
        multitask_roc_curve(y, scores, task_names=['dup', 'dup'])


def test_nonbinary_valid_labels_rejected(example):
    y, scores, _, _, _ = example
    y[0, 0] = 5
    with pytest.raises(ValueError, match='nonbinary'):
        multitask_roc_curve(y, scores)


def test_nonfinite_valid_scores_rejected(example):
    y, scores, _, _, _ = example
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'):
        multitask_roc_curve(y, scores)


def test_nonfinite_score_excluded_when_masked(example):
    y, scores, _, w, _ = example
    scores[0, 1] = np.nan
    result = multitask_roc_curve(y, scores, w)
    assert len(result) == 2


def test_invalid_on_invalid_rejected(example):
    y, scores, _, _, _ = example
    with pytest.raises(ValueError, match='on_invalid'):
        multitask_roc_curve(y, scores, on_invalid='ignore')


def test_negative_weights_rejected(example):
    y, scores, _, w, _ = example
    w[1, 0] = -1
    with pytest.raises(ValueError, match='nonnegative'):
        multitask_roc_curve(y, scores, w)


def test_roc_auc_of_perfect_predictions():
    y = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
    scores = np.array([[.1, .9], [.9, .1], [.2, .8], [.8, .2]])
    result = multitask_roc_curve(y, scores)
    assert all(np.isclose(v['auc'], 1) for v in result.values())


def test_pr_threshold_array_one_shorter(example):
    y, scores, _, w, names = example
    result = multitask_precision_recall_curve(y, scores, w, names)
    for res in result.values():
        assert len(res['precision']) == len(res['thresholds']) + 1
        assert len(res['recall']) == len(res['thresholds']) + 1
