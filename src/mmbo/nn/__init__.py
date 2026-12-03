"""Bayesian neural network surrogate models, their guides, and prediction.

Models
------
RegBNN
    A Bayesian neural network for (multi-output) regression with a
    conjugate last layer. With all modalities concatenated as outputs, it
    is the joint multi-modal model.
LayeredRegBNN
    The layered multi-modal model: one network per auxiliary modality,
    whose outputs are extra inputs to a network for the main modality.

Guides
------
RegBNNGuide, LayeredRegBNNGuide
    Variational guides for the two models. They use a mean-field
    approximation for the hidden layers and the exact conditional
    posterior of each last layer.

Posterior sampling and prediction
---------------------------------
posterior_samples
    Draw samples of the model parameters from a fitted guide.
predictor, predictor_batch
    Turn a model and posterior samples into a function that predicts at
    new inputs.

Normalization
-------------
Normalizer, UnNormalizer, PyroNormalizer, PyroUnNormalizer
    The normalization layers that the models use internally.

Examples
--------
>>> model = RegBNN.from_data(X_train, Y_train, hidden_widths = [256, 256])
>>> guide = RegBNNGuide(model)
>>> svi = pyro.infer.SVI(model, guide, pyro.optim.Adam({"lr": 0.001}),
...                      pyro.infer.Trace_ELBO())
>>> params, losses = do_svi(svi, X_train = X_train, Y_train = Y_train)
>>> samples = posterior_samples(guide, params, 1000,
...                             X_train = X_train, Y_train = Y_train)
>>> Y_pred = predictor(model, samples)(X_test)
"""
from .network import *
from .normalizer import *
from .guide import *