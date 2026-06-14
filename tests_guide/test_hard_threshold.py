import numpy as np

from lib.hard_threshold import (
    HardThresholdLogisticRegression,
    project_l0,
)


def test_project_l0_ball_keeps_s_largest_coordinates():
    x = np.array([1.0, -5.0, 2.0, 0.5])
    projected = project_l0(x, sparsity=2)

    assert np.sum(np.abs(projected) > 1e-12) == 2
    assert projected[1] == x[1]
    assert projected[2] == x[2]
    assert projected[0] == 0.0
    assert projected[3] == 0.0


def test_hard_threshold_respects_sparsity():
    A = np.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [-2.0, -1.0, 0.0],
    ])
    b = np.array([1, -1, 1, -1])

    model = HardThresholdLogisticRegression(
        l2=0.01,
        max_iter=20,
        sparsity=1,
    )

    model.fit(A, b)

    assert np.sum(np.abs(model.coef_) > 1e-12) <= 1
    assert np.isfinite(model._empirical_risk(model.coef_))


def test_hard_threshold_fit_runs():
    A = np.array([[1.0], [-1.0], [2.0], [-2.0]])
    b = np.array([1, -1, 1, -1])

    model = HardThresholdLogisticRegression(
        l2=0.01,
        max_iter=20,
        sparsity=1,
    )

    model.fit(A, b)

    assert hasattr(model, "coef_")
    assert model.coef_.shape == (1,)