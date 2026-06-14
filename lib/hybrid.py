import numpy as np

from lib.linear_model import LogisticRegression as TPLogisticRegression
from lib.solvers import SGD, SAGA
from lib.regularize import reg_l1, reg_l2

class HybridLogisticRegression(TPLogisticRegression):
    """
    Hybrid method: SGD for a few epochs, then SAGA.
    """

    def __init__(self, l1=0.0, l2=0.05, max_iter=100, switch_epoch=5):
        super().__init__(solver="sgd", l1=l1, l2=l2, max_iter=max_iter)
        self.switch_epoch = switch_epoch

    def fit(self, A, b):
        n, d = A.shape

        L = 0.25 * np.max(np.linalg.norm(A, axis=1) ** 2) + self.l2
        mu = self.l2
        x0 = np.zeros(d)

        def grad_for_Ab(x, i):
            return self.grad(x, A, b, i)

        switch_iter = self.switch_epoch * n
        remaining_iter = self.max_iter - switch_iter

        x_sgd, tab_sgd = SGD(
            x0,
            grad_for_Ab,
            self.prox,
            switch_iter,
            n,
            L,
            mu,
        )

        x_saga, tab_saga = SAGA(
            x_sgd,
            grad_for_Ab,
            self.prox,
            remaining_iter,
            n,
            L,
            mu,
        )

        self.coef_ = x_saga
        self._coef_tab = np.vstack([tab_sgd, tab_saga[1:]])

        self._empirical_risk = lambda x: (
            np.mean(self._logistic_loss(A, b, x))
            + reg_l2(x, self.l2)
            + reg_l1(x, self.l1)
        )

        return self