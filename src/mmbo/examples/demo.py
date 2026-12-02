"""Demo multi-modal datasets built from multi-fidelity test functions.

Each dataset is a dict with one main (high-fidelity) modality and one
auxiliary modality made of several low-fidelity outputs. The auxiliary
modality is observed on a larger grid that contains the main modality's
grid, as in the paper's simulated datasets. All tensors are 2-dimensional,
``(n, n_features)`` or ``(n, n_outputs)``.

Keys:

* ``"X_train_main"``, ``"Y_train_main"``: main modality training data.
* ``"X_train_mm"``, ``"Y_train_mm"``: lists with one tensor each, the
  auxiliary modality training data. They can be passed directly as
  ``X_train_aux`` and ``Y_train_aux`` to :class:`~mmbo.nn.LayeredRegBNN`.
* ``"X_test"``: test inputs, the same points as the auxiliary training
  inputs.
* ``"Y_test_main"``: the main modality at ``X_test``.
* ``"Y_test_mm"``: a list with the auxiliary modality at ``X_test``.

Datasets:

``paciorek_demo``
    The Paciorek function in 4 dimensions. Main modality:
    :func:`~mmbo.examples.testfunc.paciorek_hf` on the grid
    ``{0.475, 0.5625, 0.7375, 0.825}^4`` (256 points). Auxiliary modality:
    :func:`~mmbo.examples.testfunc.paciorek_lf` with ``A2`` in
    ``{0.25, 0.5, 0.75, 1}`` (4 outputs), on the main grid plus the grid
    ``{0.3875, 0.51875, 0.65, 0.71825, 0.9125}^4`` (881 points).

``branin_demo``
    The Branin function in 2 dimensions. Main modality:
    :func:`~mmbo.examples.testfunc.branin_hf` on the grid
    ``{-2, -0.5, 1, 4, 5.5, 7} x {3, 4.5, 6, 9, 10.5, 12}`` (36 points).
    Auxiliary modality: :func:`~mmbo.examples.testfunc.branin_lf` with
    ``A1`` in ``{0, 0.514, 1}`` (3 outputs), on the grid
    ``{-3.5, -2, ..., 8.5} x {1.5, 3, ..., 13.5}`` in steps of 1.5
    (81 points), which contains the main grid.

Examples
--------
>>> from mmbo.examples.demo import paciorek_demo
>>> paciorek_demo["X_train_main"].shape
torch.Size([256, 4])
>>> [y.shape for y in paciorek_demo["Y_train_mm"]]
[torch.Size([881, 4])]

References
----------
I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
Network Surrogates with Conjugate Last-Layer Estimation. *Data Science in
Science*, 5(1), 2678022, Appendix A.
"""
import itertools

import torch

from .testfunc import paciorek_hf, paciorek_lf, branin_hf, branin_lf

__all__ = ["paciorek_demo", "branin_demo"]

def _product_tensor(*args, **kwargs) -> torch.Tensor:
    prod = itertools.product(*args, **kwargs)
    return torch.cat([torch.tensor(x).unsqueeze(0) for x in prod], dim = 0)

## Paciorek Demo

def _make_paciorek_demo():
    # X values
    _xvals = [0.475, 0.5625, 0.7375, 0.825]
    _xvals_mm = [0.3875, 0.51875, 0.65, 0.71825, 0.9125]
    _X_train_main = _product_tensor(_xvals, repeat = 4)
    _X_train_mm = [torch.cat([_X_train_main, _product_tensor(_xvals_mm, repeat = 4)], dim = 0)]
    _X_test = torch.cat([_X_train_main, _product_tensor(_xvals_mm, repeat = 4)], dim = 0)

    # Y values
    _modes_aux = [0.25, 0.5, 0.75, 1.0]
    _Y_train_main = paciorek_hf(_X_train_main)
    _Y_train_mm = [torch.cat([paciorek_lf(_X_train_mm[0], A) for A in _modes_aux], dim = -1)]
    _Y_test_main = paciorek_hf(_X_test)
    _Y_test_mm = [torch.cat([paciorek_lf(_X_test, A) for A in _modes_aux], dim = -1)]

    return {
        "X_train_main": _X_train_main,
        "X_train_mm": _X_train_mm,
        "X_test": _X_test,
        "Y_train_main": _Y_train_main,
        "Y_train_mm": _Y_train_mm,
        "Y_test_main": _Y_test_main,
        "Y_test_mm": _Y_test_mm
    }

paciorek_demo = _make_paciorek_demo()

## Branin Demo

def _make_branin_demo():
    # X values
    dim1_vals = [-5 + 1.5*x for x in [2,3,4,6,7,8]]
    dim2_vals = [0 + 1.5*x for x in [2,3,4,6,7,8]]
    dim1_vals_full = [-5 + 1.5*x for x in [1,2,3,4,5,6,7,8,9]]
    dim2_vals_full = [0 + 1.5*x for x in [1,2,3,4,5,6,7,8,9]]
    X_train_main = _product_tensor(dim1_vals, dim2_vals)
    X_train_mm = [_product_tensor(dim1_vals_full, dim2_vals_full)]
    X_test = _product_tensor(dim1_vals_full, dim2_vals_full)

    # Y values
    modes_aux = [0.0, 0.514, 1.0]
    Y_train_main = branin_hf(X_train_main)
    Y_train_mm = [torch.cat([branin_lf(X_train_mm[0], A) for A in modes_aux], dim = -1)]
    Y_test_main = branin_hf(X_test)
    Y_test_mm = [torch.cat([branin_lf(X_test, A) for A in modes_aux], dim = -1)]

    return {
        "X_train_main": X_train_main,
        "X_train_mm": X_train_mm,
        "X_test": X_test,
        "Y_train_main": Y_train_main,
        "Y_train_mm": Y_train_mm,
        "Y_test_main": Y_test_main,
        "Y_test_mm": Y_test_mm
    }

branin_demo = _make_branin_demo()
