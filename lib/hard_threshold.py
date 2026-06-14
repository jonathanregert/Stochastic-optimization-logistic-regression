import numpy as np

from .linear_model import LogisticRegression
from .regularize import reg_l2


def project_l0(x, sparsity):
    """
    Keep only the largest coordinates in absolute value.
    """
    sparsity = int(np.clip(sparsity, 1, x.size))

    indices = np.argpartition(np.abs(x), -sparsity)[-sparsity:]

    projected = np.zeros_like(x)
    projected[indices] = x[indices]

    return projected


class HardThresholdLogisticRegression(LogisticRegression):
    """
    Logistic regression with an explicit sparsity constraint.

    The model keeps at most `sparsity` non-zero coefficients.
    """

    def __init__(self, l2=0.05, max_iter=100, sparsity=10):
        super().__init__(solver="gd", l1=0.0, l2=l2, max_iter=max_iter)
        self.sparsity = sparsity

    def fit(self, A, b):
        n, d = A.shape

        L = 0.25 * np.max(np.linalg.norm(A, axis=1) ** 2) + self.l2
        stepsize = 1.0 / L

        x = np.zeros(d)
        coef_tab = [x.copy()]

        for _ in range(self.max_iter):
            x = x - stepsize * self.grad(x, A, b, None)
            x = project_l0(x, self.sparsity)
            coef_tab.append(x.copy())

        self.coef_ = x
        self._coef_tab = np.vstack(coef_tab)

        self._empirical_risk = lambda x_current: (
            np.mean(self._logistic_loss(A, b, x_current))
            + reg_l2(x_current, self.l2)
        )

        return self