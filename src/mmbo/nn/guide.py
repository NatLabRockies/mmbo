"""Variational guides with conjugate last layers, and posterior sampling.

Defines :class:`RegBNNGuide` and :class:`LayeredRegBNNGuide`, the guides
for the models in :mod:`mmbo.nn.network`, and :func:`posterior_samples`,
which draws samples of the model parameters from a fitted guide.
"""
import math
from contextlib import contextmanager
from typing import Optional, Sequence, Union

from pyro.nn import PyroModule, PyroSample, PyroParam, PyroModuleList
import pyro.distributions as dist
import pyro.distributions.constraints as constraints
import pyro
from pyro.contrib.autoname import scope
import torch
from torch.nn.functional import linear, tanh, relu, elu, softplus, gelu, leaky_relu
from pyro.infer import Predictive

from .network import RegBNN, LayeredRegBNN, _BaseBNN
from ..dist import MatrixNormal
from ..util import pd_inv_with_retry, p2st_with_retry, cholesky_with_retry

__all__ = ["RegBNNGuide", "LayeredRegBNNGuide", "posterior_samples", "allow_prior", "recondition", "recondition_aux"]

def _init_scale(n: int) -> torch.Tensor:
    """Generate a random cholesky factor of a positive definite matrix
    suitable for initializing MatrixNormal scale parameters."""
    k = 2 * n
    sigma = torch.rand(n)
    x = sigma * torch.randn((k,n))
    return torch.linalg.cholesky((torch.eye(n) + x.mT @ x / k) / 2)

def _add_intercept(X: torch.Tensor) -> torch.Tensor:
    """Add a 'column' of ones to the left size of the last dimension.
    If X.shape == (..., k) then the return shape will be (..., k+1)."""
    intercept = torch.ones((*X.shape[:-1], 1), dtype = X.dtype, device = X.device)
    return torch.cat([intercept, X], dim=-1)


class BNNLinearLayerGuide(PyroModule):

    def __init__(self, insize: int, outsize: int):
        super().__init__()
        self.loc = PyroParam(torch.randn((outsize, insize + 1)))
        #self.row_scale = PyroParam(_init_scale(outsize), constraint = constraints.lower_cholesky)
        #self.col_scale = PyroParam(_init_scale(insize + 1), constraint = constraints.lower_cholesky)
        self.scale = PyroParam(torch.rand((outsize, insize + 1)).clamp(min=1e-6), constraint = constraints.positive)
        # Scale the weights by the inverse square root of the input size,
        # known as the Neural Tangent Kernel parameterization?
        self.register_buffer("k", torch.as_tensor(1.0 / math.sqrt(insize)))
        # Sample site for weight/bias matrix - Matrixnormal approximate distribution
        #self.bW = PyroSample(lambda self: MatrixNormal(self.loc, self.row_scale, self.col_scale))
        self.bW = PyroSample(lambda self: dist.Normal(self.loc, self.scale).to_event(2))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        bias = self.bW[:,0]
        weight = self.bW[:,1:]
        return linear(X, self.k * weight, bias)

class BNNActivationLayerGuide(PyroModule):

    def __init__(self, func: str = "relu"):
        super().__init__()
        self.scale_val = PyroParam(torch.as_tensor(1.0), constraint = constraints.positive)
        # Sample site for scaling factor - MAP estimate
        self.scale = PyroSample(lambda self: dist.Delta(self.scale_val))
        self._funcs = {
            "elu": elu, 
            "gelu": gelu,
            "leaky_relu": leaky_relu,
            "relu": relu, 
            "softplus": softplus,
            "tanh": tanh 
        }
        self.func = self._funcs[func]

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.func(self.scale * X)

class _BaseBNNGuide(PyroModule):

    def __init__(self, model: _BaseBNN):
        super().__init__()

        self._model = (model,) # Do not register model as submodule

        self.layers = PyroModuleList([])
        insize = model.n_feat
        for outsize in model.hidden_widths:
            self.layers.append(
                PyroModule[torch.nn.Sequential](
                    BNNLinearLayerGuide(insize, outsize),
                    BNNActivationLayerGuide(model.activation)
                )    
            )
            insize = outsize
        
        # Values used to calculate the full conditional distribution of the last layer parameters
        self._training_activations = None
        self._Y_train = None
        self._posterior_params = {}
        self._allow_prior = False

        # Important note: Because of the caching in PyroModules with PyroSample members,
        # these sampling statements will only be executed once, on the first forward() pass
        # through the module. In the intended use of this class (as a submodule of an outer
        # module), therefore the first call of the model MUST have the training data on which the
        # posterior is calculated, unless it is called inside an allow_prior() context, in which
        # case the last layer distributions fall back to the model's prior. This is intended for
        # when the last layer sites are conditioned on existing posterior samples.
        self.precision = PyroSample(lambda self: 
                dist.Wishart(self._training_nu, scale_tril = self._training_V_tril, validate_args = False)
            )
        self.last_bW = PyroSample(lambda self:
                MatrixNormal(self._training_last_bW_mean.mT, 
                             row_scale_tril = p2st_with_retry(self.precision),
                             col_scale_tril = self._training_Lambda_tril)
            )

    @property
    def model(self):
        return self._model[0]
    
    def _set_last_layer_training(self, activations: torch.Tensor, Y:torch.Tensor):
        assert activations.shape[:-1] == Y.shape[:-1]
        self._training_activations = activations
        self._Y_train = Y
        self._posterior_params = {}

    def _clear_last_layer_training(self):
        self._training_activations = None
        self._Y_train = None
        self._posterior_params = {}

    @property
    def _last_layer_site_names(self):
        """Full names of the sample sites for this network's last layer parameters."""
        return (f"{self._pyro_name}.precision", f"{self._pyro_name}.last_bW")

    @property
    def _last_layer_training_is_set(self):
        return (self._training_activations is not None) and (self._Y_train is not None)

    def _missing_posterior_predictive(self, X, Y, j):
        """Posterior predictive parameters for missing observations in a single
        output. The joint posterior predictive distribution of new observations in
        Bayesian linear regression is multivariate T with 'df' degrees of freedom,
        location 'mu', and lower triangular scale 'Sigma_tril'.
        """
        # Extract/process data
        y = Y[...,j]
        k = self.model.n_out
        y_present = y.isfinite()
        y_obs = y[y_present].unsqueeze(-1) # Make n-by-1
        X_obs = X[y_present,:]
        X_miss = X[y_present.logical_not(),:]
        n_obs = y_present.sum().item()
        n_miss = y_present.logical_not().sum().item()
        # Prior parameters
        a0 = (self.model.nu0 - k + 1) / 2
        b0 = self.model.V0_inv[j,j] / 2
        Lambda0_inv = self.model.Lambda0_inv
        # Posterior parameters
        Lambda_inv = Lambda0_inv + X_obs.mT @ X_obs
        Lambda = pd_inv_with_retry(Lambda_inv)
        mu = Lambda @ X_obs.mT @ y_obs
        a = a0 + n_obs / 2
        b = b0 + (y_obs.mT @ (torch.eye(n_obs, dtype=X_miss.dtype, device=X_miss.device) - X_obs @ Lambda @ X_obs.mT) @ y_obs).squeeze().clamp(min = -1.99 * b0) / 2
        # Compile into posterior predictive and return
        Sigma = (b / a) * (torch.eye(n_miss, dtype=X_miss.dtype, device=X_miss.device) + 
                           X_miss @ Lambda @ X_miss.mT)
        Sigma_tril = cholesky_with_retry(Sigma)
        return {
            "df": 2 * a,
            "mu": (X_miss @ mu).squeeze(-1),
            "Sigma_tril": Sigma_tril
        }
    
    def _get_full_Y(self, X, Y_normed):
        Y_normed_full = Y_normed.clone()
        Y_ismissing = Y_normed_full.isfinite().logical_not()
        col_idx = torch.arange(0, Y_normed_full.shape[-1])
        with scope(prefix = "missing_data"):
            for j in range(Y_normed_full.shape[-1]):
                if Y_ismissing[...,j].any():
                    post_pred = self._missing_posterior_predictive(X, Y_normed_full, j)
                    with scope(prefix = f"{j}"):
                        y_new = pyro.sample(
                            "y_new",
                            dist.MultivariateStudentT(post_pred["df"], post_pred["mu"], post_pred["Sigma_tril"]),
                            infer = {'is_auxiliary': True}
                        )
                    write_to = torch.logical_and(Y_ismissing, col_idx == j)
                    Y_normed_full[write_to] = y_new
        return pyro.sample("Y_normed_full", dist.Delta(Y_normed_full, event_dim = Y_normed_full.ndim))

    @property
    def _training_nu(self):
        if "training_nu" not in self._posterior_params:
            if self._last_layer_training_is_set:
                training_nu = self.model.nu0 + self._Y_train.shape[:-1].numel()
            else:
                assert self._allow_prior, "Last layer training data is not set (outside of an allow_prior() context)."
                training_nu = self.model.nu0
            self._posterior_params["training_nu"] = training_nu
        return self._posterior_params["training_nu"]

    @property
    def _training_V_tril(self):
        if "training_V_tril" not in self._posterior_params:
            if self._last_layer_training_is_set:
                B = self._training_last_bW_mean
                X = self._training_activations
                Y = self._Y_train
                SSE_dist = (Y - X @ B).mT @ (Y - X @ B)
                Prior_dist = B.mT @ self.model.Lambda0_inv @ B
                training_V_tril = p2st_with_retry(self.model.V0_inv + SSE_dist + Prior_dist)
            else:
                assert self._allow_prior, "Last layer training data is not set (outside of an allow_prior() context)."
                training_V_tril = self.model.V0_tril
            self._posterior_params["training_V_tril"] = training_V_tril
        return self._posterior_params["training_V_tril"]
    
    @property
    def _training_last_bW_mean(self):
        if "training_last_bW_mean" not in self._posterior_params:
            if self._last_layer_training_is_set:
                Lambda_tril = self._training_Lambda_tril
                X = self._training_activations
                Y = self._Y_train
                training_last_bW_mean = torch.linalg.multi_dot([Lambda_tril, Lambda_tril.mT, X.mT, Y])
            else:
                assert self._allow_prior, "Last layer training data is not set (outside of an allow_prior() context)."
                # Model stores the mean as (n_out, h_last + 1); this property is the transpose
                training_last_bW_mean = self.model.last_bW_mean.mT
            self._posterior_params["training_last_bW_mean"] = training_last_bW_mean
        return self._posterior_params["training_last_bW_mean"]

    @property
    def _training_Lambda_tril(self):
        if "training_Lambda_tril" not in self._posterior_params:
            if self._last_layer_training_is_set:
                X = self._training_activations
                Lambda_inv = self.model.Lambda0_inv + X.mT @ X
                self._posterior_params["training_Lambda_tril"] = p2st_with_retry(Lambda_inv)
            else:
                assert self._allow_prior, "Last layer training data is not set (outside of an allow_prior() context)."
                self._posterior_params["training_Lambda_tril"] = self.model.Lambda0_tril
        return self._posterior_params["training_Lambda_tril"]

    def forward(self, X: torch.Tensor, Y: Optional[torch.Tensor] = None, label: str = "train"):

        X_normed = self.model.norm.norm(X)
        Y_normed = self.model.unnorm.norm(Y) if Y is not None else None

        # Hidden layers
        activation = X_normed
        for layer in self.layers:
            activation = layer(activation)

        # Last layer

        # Append an intercept to the activations, at the training sites,
        # and scale down by the sqrt of the last width
        h_last = self.model.hidden_widths[-1]
        ll_X = _add_intercept(activation / math.sqrt(h_last))
        
        # Calculate missing Y values (if any) (if needed)
        # If a Y is passed in, calculate missing values. Otherwise, don't
        if Y is not None:
            with scope(prefix=label):
                # Calculate missing Y, store full Y, issue sample statement.
                Y_full = self._get_full_Y(ll_X, Y_normed)
            # Set training data
            self._set_last_layer_training(ll_X, Y_full)

        # Sample the last layer parameters
        # (just need to reference them to issue pyro.sample satements)
        weight = self.last_bW[:,1:]
        bias = self.last_bW[:,0]
        precision = self.precision

        # Clear training data
        self._clear_last_layer_training()

        return self.model.unnorm(linear(activation / math.sqrt(h_last), weight, bias))

        

class RegBNNGuide(PyroModule):
    """Variational guide for :class:`RegBNN`, with a conjugate last layer.

    Approximates the posterior of a :class:`RegBNN` by::

        Q(W, b, Sigma, Phi) = Q'(Phi) p(W_L, b_L, Sigma | Phi, data)

    where ``Phi`` are the parameters of the hidden layers. ``Q'`` is a
    mean-field approximation: independent normal distributions for every
    hidden-layer weight and bias, and point estimates for the activation
    scales ``s_k``. Given the hidden layers, the last layer is a Bayesian
    multivariate linear regression with conjugate priors, so its exact
    conditional posterior is used instead of a fitted approximation::

        Sigma^{-1} | Phi, data ~ Wishart(nu_n, V_n)
        [b_L  W_L] | Sigma, Phi, data ~ MatrixNormal(W_n, Lambda_n, Sigma)

    The parameters ``nu_n``, ``V_n``, ``W_n`` and ``Lambda_n`` are computed in
    closed form from the last hidden layer's activations at the training
    inputs. For any given ``Q'``, this gives a closer approximation (in
    KL-divergence) to the true posterior than any other choice of
    last-layer distribution. It also leaves only ``Q'`` to be optimized.

    Missing outputs (``nan``) are imputed before the last-layer posterior
    is computed. For each output column, the missing values are drawn from
    that column's posterior predictive distribution (a multivariate
    Student-t) under a separate Bayesian linear regression on the observed
    values. The guide always imputes, whatever the value of
    ``sample_missing``, because the conjugate posterior needs complete
    outputs.

    Because the last-layer posterior depends on the training data, the
    guide must be run with the same training data keyword arguments as
    the model, both during training and when drawing posterior samples
    with :func:`~mmbo.nn.posterior_samples`. It accepts the same keyword
    arguments as :meth:`RegBNN.forward`.

    Parameters
    ----------
    model : RegBNN
        The model to approximate. The guide uses its layer widths,
        activation function, normalization and prior hyperparameters.
        The guide keeps a reference to the model, available as
        ``guide.model``, but does not register it as a submodule.

    See Also
    --------
    RegBNN : The matching model.
    LayeredRegBNNGuide : Guide for the layered multi-modal model.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022. https://doi.org/10.1080/26941899.2026.2678022

    Examples
    --------
    >>> model = RegBNN.from_data(X_train, Y_train)
    >>> guide = RegBNNGuide(model)
    >>> svi = pyro.infer.SVI(model, guide, pyro.optim.Adam({"lr": 0.001}),
    ...                      pyro.infer.Trace_ELBO())
    >>> params, losses = do_svi(svi, X_train = X_train, Y_train = Y_train)
    """

    def __init__(self, model: RegBNN):
        super().__init__()

        self.net = _BaseBNNGuide(model.net)
        self._model = (model,)

    @property
    def model(self):
        return self._model[0]
    
    def forward(self, *, 
                X_train: torch.Tensor = None, Y_train: torch.Tensor = None, 
                X_pred: torch.Tensor = None, sample_missing: bool = True):
        # sample_missing is accepted so the guide's signature matches
        # RegBNN.forward (SVI and Predictive pass the same keyword
        # arguments to both). The guide always imputes missing Y values,
        # because its last-layer posterior needs a complete Y.
        # Feed the training data through first (if present)
        if X_train is not None:
            mu = self.net(X_train, Y_train, label="train")
        else:
            mu = None
        # Feed the prediction data through second (if present)
        if X_pred is not None:
            mu_pred = self.net(X_pred, label="pred")
        else:
            mu_pred = None

        return mu_pred if mu_pred is not None else mu


class LayeredRegBNNGuide(PyroModule):
    """Variational guide for :class:`LayeredRegBNN`, with conjugate last layers.

    Applies the approximation of :class:`RegBNNGuide` to each component
    network of a :class:`LayeredRegBNN`. Every network gets a mean-field
    approximation for its hidden layers, point estimates for its
    activation scales, and the exact conditional posterior of its last
    layer given its hidden layers. Missing outputs of every modality are
    imputed as in :class:`RegBNNGuide`.

    Each auxiliary network's last-layer posterior is computed from that
    modality's own training data. The main network's last-layer posterior
    is computed from the main modality's training data, using as inputs
    ``X_train_main`` together with the auxiliary networks' outputs at
    ``X_train_main``. As in the model, each network's parameters are drawn
    once per call and shared by all of its evaluations within the call.

    Because the last-layer posteriors depend on the training data, the
    guide must be run with the same training data keyword arguments as
    the model, both during training and when drawing posterior samples
    with :func:`~mmbo.nn.posterior_samples`. It accepts the same keyword
    arguments as :meth:`LayeredRegBNN.forward`.

    Parameters
    ----------
    model : LayeredRegBNN
        The model to approximate. The guide uses the layer widths,
        activation function, normalization and prior hyperparameters of
        each of its networks. The guide keeps a reference to the model,
        available as ``guide.model``, but does not register it as a
        submodule.

    See Also
    --------
    LayeredRegBNN : The matching model.
    RegBNNGuide : Guide for a single network, with details of the
        approximation.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022. https://doi.org/10.1080/26941899.2026.2678022

    Examples
    --------
    >>> model = LayeredRegBNN.from_data(X_train_main, Y_train_main,
    ...                                 X_train_aux, Y_train_aux)
    >>> guide = LayeredRegBNNGuide(model)
    >>> svi = pyro.infer.SVI(model, guide, pyro.optim.Adam({"lr": 0.001}),
    ...                      pyro.infer.Trace_ELBO())
    >>> params, losses = do_svi(svi,
    ...                         X_train_main = X_train_main, Y_train_main = Y_train_main,
    ...                         X_train_aux = X_train_aux, Y_train_aux = Y_train_aux)
    """

    def __init__(self, model: LayeredRegBNN):
        super().__init__()
        self.aux = PyroModuleList([])
        for net in model.aux:
            self.aux.append(_BaseBNNGuide(net))
        self.main = _BaseBNNGuide(model.main)
        self._model = (model,)

    @property
    def model(self):
        return self._model[0]

    def forward(self, *, 
                X_train_main: Optional[torch.Tensor] = None, Y_train_main: Optional[torch.Tensor] = None,
                X_train_aux: Optional[Sequence[torch.Tensor]] = None, Y_train_aux: Optional[Sequence[torch.Tensor]] = None, 
                X_pred: Optional[torch.Tensor] = None, sample_missing: bool = True):
        # sample_missing is accepted so the guide's signature matches
        # LayeredRegBNN.forward (SVI and Predictive pass the same keyword
        # arguments to both). The guide always imputes missing Y values,
        # because its last-layer posterior needs a complete Y.
        # Training
        if X_train_main is not None:
            # Training data through aux networks (skipped for any network not supplied)
            n_aux = len(self.aux)
            X_train_aux = [None] * n_aux if X_train_aux is None else X_train_aux
            Y_train_aux = [None] * n_aux if Y_train_aux is None else Y_train_aux
            for i in range(n_aux):
                if (X_train_aux[i] is None) != (Y_train_aux[i] is None):
                    raise ValueError(f"X_train_aux[{i}] and Y_train_aux[{i}] must both be supplied or both be None.")
                if X_train_aux[i] is not None:
                    self.aux[i](X_train_aux[i], Y_train_aux[i], label=f"train_aux{i}")

            # Pass main training X through aux networks
            aux_out_train = [self.aux[i](X_train_main, label=f"maintrain_aux{i}") for i in range(len(self.aux))]
            
            # Training data through main network
            # Concatenate training data
            aux_out_train_cat = torch.cat(aux_out_train, dim=-1) # Need same shape as X_train_main except last dimension
            if X_train_main.shape[:-1] != aux_out_train_cat.shape[:-1]:
                X_train_main = X_train_main.unsqueeze(0).expand(*aux_out_train_cat.shape[:-1], -1)
            X_train_main_full = torch.cat([X_train_main, aux_out_train_cat], dim = -1)
            mu = self.main(X_train_main_full, Y_train_main, label="train_main")
        else:
            mu = None

        # Prediction
        if X_pred is not None:
            # Pass prediction X through aux networks
            aux_out_pred = [self.aux[i](X_pred, label=f"pred_aux{i}") for i in range(len(self.aux))]
            aux_out_pred_cat = torch.cat(aux_out_pred, dim=-1) # Needs same shape as X_pred except last dimension
            if X_pred.shape[:-1] != aux_out_pred_cat.shape[:-1]:
                X_pred = X_pred.unsqueeze(0).expand(*aux_out_pred_cat.shape[:-1], -1)
            X_pred_full = torch.cat([X_pred, aux_out_pred_cat], dim = -1)

            # Combined prediction X through main network
            mu_pred = self.main(X_pred_full, label="pred_main")
        else:
            mu_pred = None
        
        return mu_pred if mu_pred is not None else mu


def posterior_samples(guide: Union[RegBNNGuide, LayeredRegBNNGuide], params, num_samples, *args, **kwargs):
    """Draw samples of the model parameters from a fitted guide.

    Runs the guide's model under :class:`pyro.infer.Predictive`, using
    the fitted variational parameters in ``params``. Each sample draws the
    hidden-layer parameters from the guide's approximation, then the
    last-layer parameters from their exact conditional posterior given the
    training data. The result can be passed to :func:`predictor` or
    :func:`predictor_batch` to predict at new inputs.

    The guide's last-layer posterior is computed from the training data,
    so **the same training data keyword arguments used in training must
    be passed here**. Without them, no sample sites are run and an empty
    dict is returned.

    This function puts the guide in evaluation mode; it does not change
    the mode of the model.

    Parameters
    ----------
    guide : RegBNNGuide or LayeredRegBNNGuide
        The fitted guide. Its model is available as ``guide.model``.
    params : dict
        Parameter store state returned by :func:`~mmbo.training.do_svi`.
    num_samples : int
        Number of posterior samples to draw.
    *args, **kwargs
        Passed to the model and guide. Must include the training data:
        ``X_train`` and ``Y_train`` for :class:`RegBNN`, or
        ``X_train_main``, ``Y_train_main``, ``X_train_aux`` and
        ``Y_train_aux`` for :class:`LayeredRegBNN`.

    Returns
    -------
    dict of str to torch.Tensor
        Samples of every sample site in the model, each with a leading
        dimension of size ``num_samples``. These include the network
        parameters (e.g. ``net.last_bW`` and ``net.precision``) and values
        at the training inputs (e.g. ``train/mu``, and ``train/Y_normed_full``
        for the training outputs with missing values imputed). Sites at
        prediction inputs (names starting with ``pred``) are left out.

    Examples
    --------
    >>> samples = posterior_samples(guide, params, 1000,
    ...                             X_train = X_train, Y_train = Y_train)
    >>> Y_pred = predictor(model, samples)(X_test)
    """
    with pyro.get_param_store().scope(params):
        guide.eval()
        pred = Predictive(guide.model, guide = guide, num_samples = num_samples)
        samples = pred.get_samples(*args, **kwargs)
        return {n:samples[n].squeeze(1) for n in samples.keys() if not n.startswith("pred")}

@contextmanager
def allow_prior(guide: PyroModule):
    """Within this context, any _BaseBNNGuide inside `guide` (including `guide` itself) that is
    called without training data falls back to the model's prior for its last layer distributions,
    instead of raising. Intended for when the last layer sites are conditioned on existing
    posterior samples. Previous settings are restored on exit, so nesting is safe."""
    subguides = [m for m in guide.modules() if isinstance(m, _BaseBNNGuide)]
    previous = [m._allow_prior for m in subguides]
    for m in subguides:
        m._allow_prior = True
    try:
        yield guide
    finally:
        for m, p in zip(subguides, previous):
            m._allow_prior = p

def _recondition(guide: Union[RegBNNGuide, LayeredRegBNNGuide], params, samples,
                 resample: Sequence[_BaseBNNGuide], carry_over: Sequence[str], **kwargs):
    """Shared implementation of recondition() and recondition_aux().

    Every parameter site of every subnetwork is held fixed at its value in `samples`, except the
    last layer sites of the subnetworks in `resample`, which are redrawn from their full conditional
    given the (new) training data in kwargs. The model's data-dependent sites (mu, activations,
    etc.) are then regenerated, exactly as in posterior_samples(). Sites in `samples` whose names
    start with any prefix in `carry_over` belong to training data that was not passed in, and are
    copied over unchanged."""
    subguides = [m for m in guide.modules() if isinstance(m, _BaseBNNGuide)]
    prefixes = tuple(f"{m._pyro_name}." for m in subguides)
    resampled = {n for m in resample for n in m._last_layer_site_names}
    kept = {n: v for n, v in samples.items() if n.startswith(prefixes) and n not in resampled}

    with pyro.get_param_store().scope(params), allow_prior(guide):
        guide.eval()
        # Pyro's Predictive does not accept both a guide and posterior samples, so run the guide
        # (as the "model") conditioned on the kept sites, which returns just the redrawn sites...
        redrawn = Predictive(guide, posterior_samples = kept)(**kwargs)
        latent = {**kept, **redrawn}
        # ...then run the model conditioned on all guide sites, returning all model sites
        # exactly as posterior_samples() does.
        new = Predictive(guide.model, posterior_samples = latent, return_sites = None)(**kwargs)
        new = {n: new[n].squeeze(1) for n in new.keys() if not n.startswith("pred")}

    carried = {n: v for n, v in samples.items() if carry_over and n.startswith(tuple(carry_over))}
    return {**new, **carried}

def recondition(guide: Union[RegBNNGuide, LayeredRegBNNGuide], params, samples, **kwargs):
    """Take a fitted guide, existing posterior samples, and new training data, and 'recondition'
    the samples on the new training data. This involves re-drawing the last layer parameters
    (weights, biases, and error covariance) of the main network (the only network of a RegBNNGuide)
    from their full conditional given the new training data and the existing hidden layer samples.
    Presumably the training data would be the same as the data used to train the guide except for
    one or two new observations. Then this function can be thought of as an approximate partial
    posterior update, where retraining would be a more complete posterior update. This function
    leaves posterior samples except for the last layer intact. If full new samples are desired,
    posterior_samples() can be called with the new data.

    kwargs are the training data, as passed to the guide: X_train and Y_train for a RegBNNGuide,
    X_train_main and Y_train_main for a LayeredRegBNNGuide. For a LayeredRegBNNGuide the aux networks
    are left exactly as they are in `samples`, so aux training data may not be passed; use
    recondition_aux() to recondition on new aux data.

    Returns a dictionary with the same structure as posterior_samples()."""
    if isinstance(guide, LayeredRegBNNGuide):
        if kwargs.get("X_train_aux") is not None or kwargs.get("Y_train_aux") is not None:
            raise ValueError("recondition() keeps the aux networks fixed, so aux training data may not "
                             "be passed. Use recondition_aux() to recondition on new aux data.")
        resample = [guide.main]
        carry_over = [f"train_aux{i}/" for i in range(len(guide.aux))]
    else:
        resample = [guide.net]
        carry_over = []
    return _recondition(guide, params, samples, resample, carry_over, **kwargs)

def recondition_aux(guide: LayeredRegBNNGuide, params, samples,
                    X_train_main: torch.Tensor, Y_train_main: torch.Tensor,
                    X_train_aux: Sequence[Optional[torch.Tensor]], Y_train_aux: Sequence[Optional[torch.Tensor]]):
    """Like recondition(), but for new aux training data in a LayeredRegBNNGuide. For each aux
    network i with X_train_aux[i] supplied, its last layer parameters are re-drawn given the new
    aux data. Elements of X_train_aux and Y_train_aux may be None, in which case that aux network
    is left exactly as it is in `samples`. Because the outputs of the aux networks are inputs to
    the main network, the main network's last layer is always re-drawn as well, which is why the
    main training data is required.

    Returns a dictionary with the same structure as posterior_samples()."""
    if len(X_train_aux) != len(guide.aux) or len(Y_train_aux) != len(guide.aux):
        raise ValueError(f"X_train_aux and Y_train_aux must have one element per aux network ({len(guide.aux)}).")
    supplied = [x is not None for x in X_train_aux]
    resample = [guide.main] + [a for a, s in zip(guide.aux, supplied) if s]
    carry_over = [f"train_aux{i}/" for i, s in enumerate(supplied) if not s]
    return _recondition(guide, params, samples, resample, carry_over,
                        X_train_main = X_train_main, Y_train_main = Y_train_main,
                        X_train_aux = X_train_aux, Y_train_aux = Y_train_aux)
