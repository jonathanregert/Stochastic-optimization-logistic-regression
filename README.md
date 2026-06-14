# Stochastic Optimization for Sparse Logistic Regression

This repository implements and compares several optimization methods for
regularized logistic regression, with a focus on stochastic algorithms,
proximal regularization, and sparse models.

The code is written from scratch in Python/NumPy to make the optimization logic
explicit: step-size rules, gradient updates, proximal operators, variance
reduction, and sparsity constraints are implemented directly rather than hidden
behind a machine learning framework.

## Highlights

- Batch gradient descent, stochastic gradient descent, and SAGA solvers.
- Logistic regression with L2 and proximal L1 regularization.
- Soft-thresholding proximal operator for sparse models.
- Hybrid optimizer that starts with SGD and switches to SAGA.
- Hard-thresholding model with an explicit L0-style sparsity constraint.
- Test suite covering core gradient, solver, regularization, and extension
  behavior.
- Notebook and report documenting the experiments and numerical comparisons.

## Methods Implemented

| Component | Purpose |
| --- | --- |
| `GD` | Full-batch gradient descent baseline. |
| `SGD` | Low-cost stochastic updates using one sample per step. |
| `SAGA` | Variance-reduced stochastic optimization with gradient memory. |
| `LogisticRegression` | Binary linear classifier with L1/L2 regularization. |
| `HybridLogisticRegression` | Uses SGD early, then switches to SAGA. |
| `HardThresholdLogisticRegression` | Keeps only the largest coefficients after each gradient step. |

## Repository Structure

```text
.
+-- lib/
|   +-- gd.py                  # Gradient descent
|   +-- sgd.py                 # Stochastic gradient descent
|   +-- saga.py                # SAGA optimizer
|   +-- solvers.py             # Solver wrappers
|   +-- linear_model.py        # Logistic regression model
|   +-- regularize.py          # L1/L2 penalties and proximal tools
|   +-- hybrid.py              # SGD-to-SAGA hybrid model
|   +-- hard_threshold.py      # Explicit sparsity projection
|   +-- datasets.py            # Dataset loading and preprocessing
|   +-- visuals.py             # Plotting helpers
+-- tests_guide/               # Unit tests
+-- data/                      # Student performance dataset
+-- TP4_stochastic_gradient_and_co.ipynb
+-- rendu_final.Rmd            # Detailed experiment report
+-- Makefile
```

## Tech Stack

- Python
- NumPy
- pandas
- scikit-learn
- matplotlib / seaborn
- pytest
- R Markdown for the written report

## Getting Started

Clone the repository:

```bash
git clone https://github.com/jonathanregert/Stochastic-optimization-logistic-regression.git
cd Stochastic-optimization-logistic-regression
```

Install the Python dependencies:

```bash
python3 -m pip install numpy pandas scikit-learn matplotlib seaborn pytest
```

Run the tests:

```bash
make test
```

or directly:

```bash
python3 -m pytest ./tests_guide/
```

## Example Usage

```python
from lib.datasets import load_student_data
from lib.linear_model import LogisticRegression

A_train, A_test, b_train, b_test = load_student_data("data/student-mat.csv")

clf = LogisticRegression(solver="saga", l1=0.01, l2=0.05, max_iter=1000)
clf.fit(A_train, b_train)

print("Test accuracy:", clf.score(A_test, b_test))
```

## Experimental Focus

The experiments compare deterministic and stochastic optimization strategies on
a binary classification problem:

- convergence behavior of GD, SGD, and SAGA;
- impact of L1 and L2 regularization on model sparsity;
- proximal updates for non-smooth regularization;
- trade-offs between fast stochastic updates and variance-reduced methods;
- comparison between indirect L1 sparsity and direct hard-thresholding.

In the reported experiments, SAGA provides the strongest convergence behavior
among the implemented baseline solvers, while the hybrid SGD/SAGA strategy
reaches comparable final quality with a different speed/stability trade-off.

## Skills Demonstrated

- Convex optimization implementation.
- Stochastic and variance-reduced gradient methods.
- Proximal algorithms for non-smooth objectives.
- Sparse linear modeling.
- Numerical experimentation and testing.
- Clean Python project organization for reproducible analysis.
