"""Multi-modal Bayesian neural network surrogate models.

mmbo implements Bayesian neural network (BNN) surrogate models for
multi-modal data. The models are fit by stochastic variational inference
(SVI), using the exact conditional posterior of each network's last layer.
This gives more accurate predictions with better-calibrated uncertainty
than mean-field variational inference.

Modules
-------
nn
    The models (:class:`~mmbo.nn.RegBNN`, which is also the joint
    multi-modal model, and :class:`~mmbo.nn.LayeredRegBNN`), their guides,
    posterior sampling and prediction.
training
    :func:`~mmbo.training.do_svi`, which trains a model by SVI until the
    loss stops decreasing.
optim
    Acquisition functions and their optimization, for Bayesian
    optimization with the models.
dist
    Probability distributions used by the models.
mode
    Processing of data modalities, such as dimension reduction of time
    series.
examples
    Test functions and demo datasets.

``import mmbo`` loads ``nn``, ``optim``, ``training`` and ``dist``, as well as
``mmbo.transforms``, which registers constraints and transforms with
:mod:`torch.distributions`. Import ``mmbo.mode`` and ``mmbo.examples``
explicitly.

See the README for a walkthrough of building, training and predicting
with the models.

References
----------
I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
Network Surrogates with Conjugate Last-Layer Estimation. *Data Science in
Science*, 5(1), 2678022. https://doi.org/10.1080/26941899.2026.2678022
"""
from .transforms import *
from . import optim
from . import nn
from . import training