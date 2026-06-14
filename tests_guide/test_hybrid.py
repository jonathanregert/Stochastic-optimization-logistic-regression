import numpy as np

from lib.hybrid import HybridLogisticRegression


def test_hybrid_fit_runs():
    A = np.array([[1.0], [-1.0], [2.0], [-2.0]])
    b = np.array([1, -1, 1, -1])

    model = HybridLogisticRegression(
        l1=0.0,
        l2=0.01,
        max_iter=20,
        switch_epoch=1,
    )

    model.fit(A, b)

    assert hasattr(model, "coef_")
    assert model.coef_.shape == (1,)
    assert np.isfinite(model._empirical_risk(model.coef_))


def test_hybrid_predicts_simple_dataset():
    A = np.array([[1.0], [-1.0], [2.0], [-2.0]])
    b = np.array([1, -1, 1, -1])

    model = HybridLogisticRegression(
        l1=0.0,
        l2=0.01,
        max_iter=40,
        switch_epoch=1,
    )

    np.random.seed(0)
    model.fit(A, b)

    assert model.score(A, b) >= 0.75