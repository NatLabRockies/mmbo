"""Bayesian neural network models and predictors.

Defines the two surrogate models, :class:`RegBNN` and
:class:`LayeredRegBNN`, and the functions :func:`predictor` and
:func:`predictor_batch` that use posterior samples to predict at new
inputs. The matching guides are in :mod:`mmbo.nn.guide`.
"""
import math
from typing import Sequence, Optional

import torch
from torch.nn.functional import linear, tanh, relu, elu, softplus, gelu, leaky_relu

from pyro.nn import PyroModule, PyroModuleList, PyroSample
import pyro.distributions as dist
import pyro
from pyro.contrib.autoname import scope

from .normalizer import PyroNormalizer, PyroUnNormalizer, mean_std
from ..dist import MatrixNormal, ConditionalMultivariateNormal
from ..util import p2st_with_retry

__all__ = ["RegBNN", "LayeredRegBNN", "predictor", "predictor_batch"]

def _batch_linear(X: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    """A batched version of torch.nn.functional.linear using unsqueeze,
    matrix multiply, and squeeze. Allows for batched weights/biases, e.g.,
    for posterior samples."""
    return (X.unsqueeze(-2) @ weight.mT).squeeze(-2) + bias

class BNNLinearLayer(PyroModule):

    def __init__(self, insize: int, outsize: int, *, weight_scale = 1.0, bias_scale = 1.0):
        super().__init__()
        if (insize < 1) or (outsize < 1):
            raise ValueError(f"insize and outsize must be at least 1. Got {insize} and {outsize}.")
        self.register_buffer("loc", torch.zeros((outsize, insize + 1)))
        self.register_buffer(
            "scale",
            torch.cat(
                 [torch.ones(outsize, 1) * bias_scale, torch.ones(outsize, insize) * weight_scale],
                 dim = -1
            )
        )
        # Scale the weights by the inverse square root of the input size,
        # known as the Neural Tangent Kernel parameterization?
        self.register_buffer("k", torch.as_tensor(1.0 / math.sqrt(insize)))
        # Sample site for full matrix
        self.bW = PyroSample(lambda self: dist.Normal(self.loc, self.scale).to_event(2))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.training:
            bias = self.bW[:,0]
            weight = self.bW[:,1:]
            return linear(X, self.k * weight, bias)
        else:
            # Can this be done all the time?
            bias = self.bW[...,0]
            weight = self.bW[...,1:]
            return _batch_linear(X, self.k * weight, bias)

class BNNActivationLayer(PyroModule):
    
    def __init__(self, func: str = "relu", *, scale_concentration = 2.0, scale_rate = 1.0):
        super().__init__()
        self.register_buffer("scale_concentration", torch.as_tensor(scale_concentration))
        self.register_buffer("scale_rate", torch.as_tensor(scale_rate))
        self._funcs = {
            "elu": elu, 
            "gelu": gelu,
            "leaky_relu": leaky_relu,
            "relu": relu, 
            "softplus": softplus,
            "tanh": tanh
        }
        self.func = self._funcs[func]
        # Sample site for scaling factor
        self.scale = PyroSample(lambda self: dist.Gamma(self.scale_concentration, self.scale_rate))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self.func(self.scale * X)
        else:
            # Can this be done all the time?
            return self.func(self.scale.unsqueeze(-1) * X)

class _BaseBNN(PyroModule):
    def __init__(self, n_feat, n_out, hidden_widths, activation="relu",
                 feature_means = None, feature_stds = None,
                 out_means = None, out_stds = None,
                 prior_variance = 0.01):
        super().__init__()

        if hidden_widths is None:
            hidden_widths = [2 * max(n_feat, n_out)]
        self.n_feat = n_feat
        self.n_out = n_out
        self.hidden_widths = hidden_widths
        self.prior_variance = prior_variance
        self.activation = activation

        self.norm = PyroNormalizer(feature_means, feature_stds)
        self.unnorm = PyroUnNormalizer(out_means, out_stds)

        self.layers = PyroModuleList([])
        insize = n_feat
        for outsize in hidden_widths:
            self.layers.append(
                PyroModule[torch.nn.Sequential](
                    BNNLinearLayer(insize, outsize),
                    BNNActivationLayer(activation)
                )    
            )
            insize = outsize
        
        # Last Layer Priors
        # precision ~ Wishart(V0, nu0)
        # V0_inv = V0^(-1), V0_tril = chol(V0)
        # bW|precision ~ MatrixNormal(0, precision^(-1), Lambda0)
        # Lambda0_inv = Lambda0^(-1), Lambda0_tril = chol(Lambda0)
        self.register_buffer("nu0", torch.as_tensor(self.n_out + 5))
        self.register_buffer("V0_tril", torch.eye(self.n_out) / math.sqrt(4 * self.prior_variance))
        self.register_buffer("V0", torch.eye(self.n_out) / (4 * self.prior_variance))
        self.register_buffer("V0_inv", torch.eye(self.n_out) * (4 * self.prior_variance))
        h_last = self.hidden_widths[-1]
        self.register_buffer("Lambda0_tril", torch.eye(h_last + 1) / math.sqrt(self.prior_variance))
        self.register_buffer("Lambda0", torch.eye(h_last + 1) / self.prior_variance)
        self.register_buffer("Lambda0_inv", torch.eye(h_last + 1) * self.prior_variance)
        self.register_buffer("last_bW_mean", torch.zeros((self.n_out, h_last + 1)))

        self.precision = PyroSample(dist.Wishart(self.nu0, scale_tril = self.V0_tril, validate_args = False))
        self.last_bW = PyroSample(lambda self:
                MatrixNormal(self.last_bW_mean, 
                             row_scale_tril = p2st_with_retry(self.precision),
                             col_scale_tril = self.Lambda0_tril)
            )
        
    def forward(self, X: torch.Tensor, Y: Optional[torch.Tensor] = None, label: str = "train", sample_missing: bool = True):
        
        X_normed = self.norm.norm(X)
        Y_normed = self.unnorm.norm(Y) if Y is not None else None

        def data_plate(idx):
            return pyro.plate_stack(f"data_{idx}", X_normed.shape[:-1], rightmost_dim=-1)

        # Hidden layers
        activation = X_normed
        for idx, layer in enumerate(self.layers):
            activation = layer(activation)
            with scope(prefix=label):
                with data_plate(idx):
                    pyro.deterministic(f"activation_{idx+1}", activation, event_dim=1)
        
        # Last layer
        h_last = self.hidden_widths[-1]
        if self.training:
            ll_linear = linear
        else:
            ll_linear = _batch_linear
        weight = self.last_bW[...,1:]
        bias = self.last_bW[...,0]
        precision = self.precision
        cov_tril = p2st_with_retry(precision)
        with scope(prefix = label):
            with data_plate("last"):
                activation = pyro.deterministic("activation_last", ll_linear(activation, weight / math.sqrt(h_last), bias), event_dim = 1)
                mu_normed = activation
                mu = pyro.deterministic("mu", self.unnorm(mu_normed), event_dim = 1)
                if Y is not None:
                    obs_normed = pyro.sample(
                        "obs_normed", 
                        dist.NanMaskedMultivariateNormal(mu_normed, scale_tril = cov_tril, validate_args = False), 
                        obs = Y_normed
                    )
            if (Y is not None) and sample_missing:
                pyro.sample(
                    "Y_normed_full", 
                    ConditionalMultivariateNormal(mu_normed, obs_normed, scale_tril = cov_tril, validate_args = False).to_event(mu_normed.ndim - 1)
                )
        
        return mu

class RegBNN(PyroModule):
    """Bayesian neural network for (multi-output) regression.

    A fully connected Bayesian neural network (BNN) whose last layer is a
    conjugate Bayesian multivariate linear regression. With ``z_0`` the
    normalized input, hidden layer ``k = 1, ..., L`` computes::

        z_k = act(s_k * (W_{k-1} z_{k-1} / sqrt(h_{k-1}) + b_{k-1}))

    where ``h_{k-1}`` is the width of ``z_{k-1}`` and ``s_k > 0`` scales
    the slope of the activation function. The normalized outputs are
    modeled as::

        mu = b_L + W_L^T z_L / sqrt(h_L)
        y ~ N(mu, Sigma)

    with priors::

        W_k, b_k ~ N(0, 1) elementwise,   k = 0, ..., L - 1
        s_k ~ Gamma(2, 1),                k = 1, ..., L
        Sigma^{-1} ~ Wishart(nu_0, V_0)
        [b_L  W_L] | Sigma ~ MatrixNormal(0, Lambda_0, Sigma)

    The ``1 / sqrt(h)`` factors keep the prior variance of the activations
    finite as the layers get wider, so the network approximates the
    Gaussian process limit of an infinitely wide BNN. Conditional on the
    hidden layers, the last-layer prior is conjugate. This is what allows
    :class:`RegBNNGuide` to use the exact conditional posterior of the last
    layer in variational inference.

    Inputs and outputs are normalized to mean zero and standard deviation
    one inside the network, so the priors apply on the normalized scale.
    Predictions are returned in the original units. Outputs may contain
    ``nan`` to mark missing observations; inputs may not.

    ``RegBNN`` is also the joint multi-modal model: concatenate all
    modalities into one output vector, with ``nan`` wherever a modality
    was not observed.

    A model is usually created with :meth:`from_data`. The training data
    is not stored in the model. It is passed as keyword arguments each
    time the model is run (see :meth:`forward`).

    Parameters
    ----------
    n_feat : int
        Input dimension. Inputs must have this length in their last
        dimension, so a single input dimension still needs shape ``(n, 1)``.
    n_out : int
        Output dimension, with the same convention as ``n_feat``.
    hidden_widths : sequence of int, optional
        Number of neurons in each hidden layer. At least one hidden layer
        is required. Defaults to one layer of width ``2 * max(n_feat, n_out)``.
    activation : {"relu", "elu", "gelu", "leaky_relu", "softplus", "tanh"}, default "relu"
        Activation function applied after each hidden layer.
    feature_means, feature_stds : torch.Tensor of shape (n_feat,)
        Used to normalize the inputs. Computed by :meth:`from_data`, and
        required when calling the constructor directly.
    out_means, out_stds : torch.Tensor of shape (n_out,)
        Used to normalize observed outputs and to un-normalize predictions.
        Computed by :meth:`from_data`, and required when calling the
        constructor directly.
    prior_variance : float, default 0.01
        Prior mean of the observation noise variance, on the normalized
        output scale. The last-layer hyperparameters are
        ``nu_0 = n_out + 5``, ``V_0 = I / (4 * prior_variance)`` (which
        gives ``E[Sigma] = prior_variance * I``), and
        ``Lambda_0 = I / prior_variance`` (which gives the last-layer
        weights and biases a prior variance of order one).

    See Also
    --------
    RegBNNGuide : The matching variational guide.
    LayeredRegBNN : Multi-modal model with one network per auxiliary modality.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022. https://doi.org/10.1080/26941899.2026.2678022

    Examples
    --------
    >>> model = RegBNN.from_data(X_train, Y_train, hidden_widths = [256, 256])
    >>> guide = RegBNNGuide(model)
    """

    def __init__(self, n_feat, n_out, hidden_widths=None, activation="relu",
                 feature_means = None, feature_stds = None,
                 out_means = None, out_stds = None,
                 prior_variance = 0.01):
        
        super().__init__()
        # The constituient base BNN. Contains all the single forward pass logic.
        self.net = _BaseBNN(n_feat, n_out, hidden_widths, activation = activation,
                            feature_means = feature_means, feature_stds = feature_stds,
                            out_means = out_means, out_stds = out_stds,
                            prior_variance = prior_variance)


    @staticmethod
    def from_data(X_train: torch.Tensor, Y_train: torch.Tensor, *args, **kwargs):
        """Create a model sized and normalized for the given training data.

        Sets ``n_feat`` and ``n_out`` from the last dimensions of
        ``X_train`` and ``Y_train``. Sets the normalization layers from the
        mean and standard deviation of each input and output column,
        ignoring ``nan`` values. The data itself is not stored in the
        model, so it must be passed again when training (see
        :func:`~mmbo.training.do_svi`) and when drawing posterior samples
        (see :func:`~mmbo.nn.posterior_samples`).

        Parameters
        ----------
        X_train : torch.Tensor of shape (n, n_feat)
            Training inputs. May not contain ``nan``.
        Y_train : torch.Tensor of shape (n, n_out)
            Training outputs. ``nan`` marks a missing observation.
        *args, **kwargs
            Other arguments to the :class:`RegBNN` constructor:
            ``hidden_widths``, ``activation`` and ``prior_variance``. Do not
            pass ``n_feat``, ``n_out``, or the means and standard deviations;
            these are computed from the data.

        Returns
        -------
        RegBNN
            The new model.

        Examples
        --------
        >>> model = RegBNN.from_data(X_train, Y_train, hidden_widths = [256, 256],
        ...                          activation = "tanh")
        """
        n_feat = X_train.shape[-1]
        n_out = Y_train.shape[-1]
        X_mean,X_std = mean_std(X_train)
        Y_mean,Y_std = mean_std(Y_train)
        model = RegBNN(n_feat, n_out, *args,
                       feature_means = X_mean, feature_stds = X_std,
                       out_means = Y_mean, out_stds = Y_std,
                       **kwargs)
        return model

    def forward(self, *, 
                X_train: torch.Tensor = None, Y_train: torch.Tensor = None, 
                X_pred: torch.Tensor = None, sample_missing: bool = True):
        """Run the model on training data, prediction inputs, or both.

        Not usually called directly. Pyro calls it during training (through
        ``svi.step`` or :func:`~mmbo.training.do_svi`), when drawing
        posterior samples (:func:`~mmbo.nn.posterior_samples`), and when
        predicting (:func:`~mmbo.nn.predictor`). Each of these passes its
        keyword arguments through to this method. All arguments are
        keyword-only.

        The training data, if given, is run through the network first, and
        ``Y_train`` is observed under the likelihood. The prediction inputs,
        if given, are run through the network second, with the same
        parameter values. Sample sites for the two are prefixed ``train/``
        and ``pred/``, respectively.

        Parameters
        ----------
        X_train : torch.Tensor of shape (n, n_feat), optional
            Training inputs.
        Y_train : torch.Tensor of shape (n, n_out), optional
            Training outputs, with ``nan`` for missing observations. If
            omitted while ``X_train`` is given, nothing is observed.
        X_pred : torch.Tensor of shape (n_pred, n_feat), optional
            Inputs at which to predict the mean function.
        sample_missing : bool, default True
            Whether to include a sample site (``train/Y_normed_full``) for
            the training outputs with their missing values imputed. This
            matches the imputation done by :class:`RegBNNGuide`. Passing
            ``False`` skips the computational cost of that site when it isn't
            needed; Pyro then warns that the guide has a sample site that the
            model does not, which is expected.

        Returns
        -------
        torch.Tensor or None
            The mean function ``mu`` in the original output units, at
            ``X_pred`` if given, otherwise at ``X_train``. ``None`` if neither
            is given. Its shape is ``(n_pred, n_out)`` or ``(n, n_out)``.
            In evaluation mode with batched parameter samples (as in
            :func:`~mmbo.nn.predictor_batch`), a leading sample dimension is
            added.
        """

        # Feed the training data through first (if present)
        if X_train is not None:
            mu = self.net(X_train, Y_train, label="train", sample_missing=sample_missing)
        else:
            mu = None
        # Feed the prediction data through second (if present)
        if X_pred is not None:
            mu_pred = self.net(X_pred, label="pred")
        else:
            mu_pred = None

        return mu_pred if mu_pred is not None else mu


def _vector_pack(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Packs an iterable of tensors, each representing a batch of vectors of
    equal dimension, into one 2d tensor with the same length last dimension."""
    assert all(t.ndim >= 2 for t in tensors)
    return torch.cat(tensors, dim=-2)


class LayeredRegBNN(PyroModule):
    """Layered multi-modal Bayesian neural network for regression.

    Combines ``M`` auxiliary networks, one per auxiliary modality, with a
    main network for the main modality (the quantity of interest). Each
    auxiliary network models its own modality from the input ``x``. The
    main network takes ``x`` together with the auxiliary networks' mean
    functions at ``x`` as its input::

        y^(m) ~ N(mu^(m)(x), Sigma^(m)),    m = 1, ..., M
        y     ~ N(mu(x, mu^(1)(x), ..., mu^(M)(x)), Sigma)

    Every network has the same architecture and priors as :class:`RegBNN`,
    with its own last-layer covariance. Because the auxiliary networks
    predict their modalities wherever the main network needs them, the
    modalities can be observed at different input locations. This makes
    the model similar to multi-fidelity surrogates such as co-Kriging,
    but it allows non-linear relationships between modalities.

    During training, each auxiliary network is fit to its own data and
    also evaluated at the main modality's training inputs, with the same
    parameter values. Those evaluations become the extra inputs of the
    main network. In other words, each sample site of an auxiliary
    network (its weights, biases, activation scales and last-layer
    covariance) is drawn once per call to :meth:`forward` and reused for
    every evaluation of that network within the call. It is not redrawn
    between the evaluation on the auxiliary training data, the evaluation
    on the main training inputs, and the evaluation on the prediction
    inputs. The main network therefore sees auxiliary outputs from the
    same posterior draw that is fit to the auxiliary data. Predictions
    are of the main modality's mean function.

    All modalities must have the same input dimension, and their inputs
    are assumed to come from the same distribution. Outputs of any
    modality may contain ``nan`` to mark missing observations.

    A model is usually created with :meth:`from_data`. The training data
    is not stored in the model. It is passed as keyword arguments each
    time the model is run (see :meth:`forward`).

    Parameters
    ----------
    n_feat : int
        Input dimension, shared by all modalities.
    n_out_main : int
        Output dimension of the main modality.
    n_out_aux : sequence of int, default []
        Output dimension of each auxiliary modality. The main network has
        input dimension ``n_feat + sum(n_out_aux)``.
    *args, **kwargs
        Passed to every component network: ``hidden_widths``,
        ``activation`` and ``prior_variance``, as described for
        :class:`RegBNN`. All networks share the same values.
    feature_means, feature_stds : torch.Tensor of shape (n_feat,)
        Used to normalize the inputs of every network. Computed by
        :meth:`from_data`, and required when calling the constructor
        directly.
    out_main_means, out_main_stds : torch.Tensor of shape (n_out_main,)
        Used to normalize the main modality's outputs and un-normalize
        its predictions. Computed by :meth:`from_data`, and required when
        calling the constructor directly.
    out_aux_means, out_aux_stds : sequence of torch.Tensor
        One tensor of shape ``(n_out_aux[m],)`` per auxiliary modality.
        Used to normalize that modality's outputs, and also to normalize
        the auxiliary inputs of the main network. Computed by
        :meth:`from_data`, and required when calling the constructor
        directly.

    See Also
    --------
    LayeredRegBNNGuide : The matching variational guide.
    RegBNN : Single network, also used as the joint multi-modal model.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022. https://doi.org/10.1080/26941899.2026.2678022

    Examples
    --------
    >>> model = LayeredRegBNN.from_data(X_train_main, Y_train_main,
    ...                                 X_train_aux, Y_train_aux,
    ...                                 hidden_widths = [256, 256])
    >>> guide = LayeredRegBNNGuide(model)
    """

    def __init__(self, n_feat: int, n_out_main: int, n_out_aux: Sequence[int] = [], *args,
                 feature_means: Optional[torch.Tensor] = None, feature_stds: Optional[torch.Tensor] = None, 
                 out_main_means: Optional[torch.Tensor] = None, out_main_stds: Optional[torch.Tensor] = None,
                 out_aux_means: Optional[Sequence[torch.Tensor]] = None, out_aux_stds: Optional[Sequence[torch.Tensor]] = None,
                 **kwargs):
        super().__init__()
        
        # Create list of auxiliary networks
        if out_aux_means is None:
            out_aux_means = [None] * len(n_out_aux)
        if out_aux_stds is None:
            out_aux_stds = [None] * len(n_out_aux)
        self.aux = PyroModuleList([])
        for out, means, stds in zip(n_out_aux, out_aux_means, out_aux_stds):
            self.aux.append(
                _BaseBNN(n_feat, out, *args,
                       feature_means = feature_means, feature_stds = feature_stds,
                       out_means = means, out_stds = stds, 
                       **kwargs)
            )
        
        # Assemble the full feature means and stds if provided for the main network
        if out_aux_means is None or feature_means is None:
            feature_main_means = None
        else:
            feature_main_means = torch.cat((feature_means, *out_aux_means), dim = -1)
        if out_aux_stds is None or feature_stds is None:
            feature_main_stds = None
        else:
            feature_main_stds = torch.cat((feature_stds, *out_aux_stds), dim = -1)
        
        # Main network
        self.main = _BaseBNN(n_feat + sum(n_out_aux), n_out_main, *args,
                           feature_means = feature_main_means, feature_stds = feature_main_stds,
                           out_means = out_main_means, out_stds = out_main_stds,
                           **kwargs)
        
    @staticmethod
    def from_data(X_train_main: torch.Tensor, Y_train_main: torch.Tensor,
                  X_train_aux: Sequence[torch.Tensor], Y_train_aux: Sequence[torch.Tensor],
                  *args, **kwargs) -> "LayeredRegBNN":
        """Create a model sized and normalized for the given training data.

        Sets ``n_feat``, ``n_out_main`` and ``n_out_aux`` from the last
        dimensions of the training tensors. The input normalization, shared
        by all networks, uses the mean and standard deviation of the inputs
        of all modalities pooled together. Each modality's output
        normalization uses the mean and standard deviation of that
        modality's outputs. ``nan`` values are ignored throughout. The data
        itself is not stored in the model, so it must be passed again when
        training (see :func:`~mmbo.training.do_svi`) and when drawing
        posterior samples (see :func:`~mmbo.nn.posterior_samples`).

        Parameters
        ----------
        X_train_main : torch.Tensor of shape (n, n_feat)
            Training inputs of the main modality. May not contain ``nan``.
        Y_train_main : torch.Tensor of shape (n, n_out_main)
            Training outputs of the main modality. ``nan`` marks a missing
            observation.
        X_train_aux : sequence of torch.Tensor
            Training inputs of each auxiliary modality, each of shape
            ``(n_m, n_feat)``. The modalities may be observed at different
            input locations and in different numbers. At least one
            auxiliary modality is required.
        Y_train_aux : sequence of torch.Tensor
            Training outputs of each auxiliary modality, each of shape
            ``(n_m, n_out_aux[m])`` and matching ``X_train_aux``. ``nan``
            marks a missing observation.
        *args, **kwargs
            Other arguments to the :class:`LayeredRegBNN` constructor:
            ``hidden_widths``, ``activation`` and ``prior_variance``, shared
            by all networks. Do not pass the dimensions or the means and
            standard deviations; these are computed from the data.

        Returns
        -------
        LayeredRegBNN
            The new model.

        Examples
        --------
        >>> model = LayeredRegBNN.from_data(X_train_main, Y_train_main,
        ...                                 [X_train_aux1, X_train_aux2],
        ...                                 [Y_train_aux1, Y_train_aux2],
        ...                                 hidden_widths = [256, 256])
        """
        X_norm = _vector_pack([X_train_main, *X_train_aux])
        n_feat = X_norm.shape[-1]
        n_out_main = Y_train_main.shape[-1]
        n_out_aux = [y.shape[-1] for y in Y_train_aux]
        
        X_mean,X_std = mean_std(X_norm)
        Y_main_mean,Y_main_std = mean_std(Y_train_main)
        Y_aux_mean,Y_aux_std = list(zip(*(mean_std(y) for y in Y_train_aux)))

        net = LayeredRegBNN(n_feat, n_out_main, n_out_aux, *args,   
                            feature_means = X_mean, feature_stds = X_std,
                            out_main_means = Y_main_mean, out_main_stds = Y_main_std,
                            out_aux_means = Y_aux_mean, out_aux_stds = Y_aux_std,
                            **kwargs)
        
        return net

    def forward(self, *, 
                X_train_main: Optional[torch.Tensor] = None, Y_train_main: Optional[torch.Tensor] = None,
                X_train_aux: Optional[Sequence[torch.Tensor]] = None, Y_train_aux: Optional[Sequence[torch.Tensor]] = None, 
                X_pred: Optional[torch.Tensor] = None, sample_missing: bool = True):

        """Run the model on training data, prediction inputs, or both.

        Not usually called directly. Pyro calls it during training (through
        ``svi.step`` or :func:`~mmbo.training.do_svi`), when drawing
        posterior samples (:func:`~mmbo.nn.posterior_samples`), and when
        predicting (:func:`~mmbo.nn.predictor`). Each of these passes its
        keyword arguments through to this method. All arguments are
        keyword-only.

        If training data is given, it is run through the networks in this
        order:

        1. Each auxiliary network on its own training data, observing
           ``Y_train_aux[m]`` (sample sites prefixed ``train_aux{m}/``).
        2. Each auxiliary network on ``X_train_main`` (prefixed
           ``maintrain_aux{m}/``).
        3. The main network on ``X_train_main`` concatenated with the
           outputs of step 2, observing ``Y_train_main`` (prefixed
           ``train_main/``).

        If ``X_pred`` is given, it is then run through the auxiliary networks
        (prefixed ``pred_aux{m}/``) and, together with their outputs, through
        the main network (prefixed ``pred_main/``). Each network's parameters
        are drawn once per call and shared by all of these steps (see
        :class:`LayeredRegBNN`).
        
        X_train_aux and Y_train_aux may be omitted entirely, or individual 
        elements may be None, in which case the corresponding aux networks are not 
        conditioned on training data (useful when their sites are conditioned on
        existing posterior samples). For each aux network, X and Y must be both
        supplied or both None.

        Parameters
        ----------
        X_train_main : torch.Tensor of shape (n, n_feat), optional
            Training inputs of the main modality. The auxiliary training data
            is used only when this is given.
        Y_train_main : torch.Tensor of shape (n, n_out_main), optional
            Training outputs of the main modality, with ``nan`` for missing
            observations. If omitted while ``X_train_main`` is given, the main
            modality is not observed.
        X_train_aux : sequence of torch.Tensor, optional
            Training inputs of each auxiliary modality, each of shape
            ``(n_m, n_feat)``.
        Y_train_aux : sequence of torch.Tensor, optional
            Training outputs of each auxiliary modality, each of shape
            ``(n_m, n_out_aux[m])``, with ``nan`` for missing observations.
        X_pred : torch.Tensor of shape (n_pred, n_feat), optional
            Inputs at which to predict the main modality's mean function.
        sample_missing : bool, default True
            Whether to include sample sites for the training outputs of each
            modality with their missing values imputed. See
            :meth:`RegBNN.forward`.

        Returns
        -------
        torch.Tensor or None
            The main modality's mean function in the original output units,
            at ``X_pred`` if given, otherwise at ``X_train_main``. ``None`` if
            neither is given. Its shape is ``(n_pred, n_out_main)`` or
            ``(n, n_out_main)``. In evaluation mode with batched parameter
            samples (as in :func:`~mmbo.nn.predictor_batch`), a leading
            sample dimension is added.
        """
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
                    self.aux[i](X_train_aux[i], Y_train_aux[i], label=f"train_aux{i}", sample_missing=sample_missing)
            
            # Pass main training X through aux networks
            aux_out_train = [self.aux[i](X_train_main, label=f"maintrain_aux{i}") for i in range(len(self.aux))]
            
            # Training data through main network
            # Concatenate training data
            aux_out_train_cat = torch.cat(aux_out_train, dim=-1) # Need same shape as X_train_main except last dimension
            if X_train_main.shape[:-1] != aux_out_train_cat.shape[:-1]:
                X_train_main = X_train_main.unsqueeze(0).expand(*aux_out_train_cat.shape[:-1], -1)
            X_train_main_full = torch.cat([X_train_main, aux_out_train_cat], dim = -1)
            mu = self.main(X_train_main_full, Y_train_main, label="train_main", sample_missing=sample_missing)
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


def predictor(model, posterior_samples):
    """Make a function that predicts the mean function at new inputs.

    The returned function runs ``model`` once per posterior sample, each
    time conditioned on that sample's parameter values, and stacks the
    results. Each prediction is of the model's mean function ``mu``,
    not of a noisy observation. For :class:`LayeredRegBNN` it is the
    main modality's mean function.

    The model can be in either training or evaluation mode. The
    predictions are differentiable with respect to the inputs, so they
    can be used in acquisition functions that are optimized by gradient
    (see :mod:`mmbo.optim`). For many samples, :func:`predictor_batch`
    gives the same predictions much faster.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The model whose guide produced ``posterior_samples``.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`posterior_samples`.

    Returns
    -------
    callable
        A function ``f(X_test)`` taking inputs of shape ``(n_test, n_feat)``
        and returning predictions of shape ``(num_samples, n_test, n_out)``
        in the original output units, one per posterior sample.

    See Also
    --------
    predictor_batch : Batched version, faster for many samples.

    Examples
    --------
    >>> samples = posterior_samples(guide, params, 1000,
    ...                             X_train = X_train, Y_train = Y_train)
    >>> Y_pred = predictor(model, samples)(X_test)  # (1000, n_test, n_out)
    >>> Y_mean = Y_pred.mean(dim = 0)
    >>> Y_lower, Y_upper = Y_pred.quantile(torch.tensor([0.05, 0.95]), dim = 0)
    """
    numsamples = next(iter(posterior_samples.values())).shape[0]
    def conditioned_model(idx):
        return pyro.poutine.condition(model, data = {n:posterior_samples[n][idx] for n in posterior_samples})
    def f(X_test):
        return torch.cat(
            [conditioned_model(i)(X_pred = X_test).unsqueeze(0) for i in range(numsamples)],
            dim = 0
        )
    return f

def predictor_batch(model, posterior_samples):
    """Make a function that predicts the mean function at new inputs, batched.

    Gives the same predictions as :func:`predictor`, but runs ``model``
    once with all posterior samples at the same time, using batched matrix
    operations, instead of looping over the samples. This is much faster
    for many samples.

    The batched operations are only used in evaluation mode, so each call
    of the returned function switches ``model`` to evaluation mode and
    then restores the mode it was in before. The model can therefore be in
    either mode, and is left unchanged. The predictions are differentiable
    with respect to the inputs.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The model whose guide produced ``posterior_samples``.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`posterior_samples`.

    Returns
    -------
    callable
        A function ``f(X_test)`` taking inputs of shape ``(n_test, n_feat)``
        and returning predictions of shape ``(num_samples, n_test, n_out)``
        in the original output units, one per posterior sample.
        ``X_test`` must be 2-dimensional.

    See Also
    --------
    predictor : Unbatched version, looping over posterior samples.

    Examples
    --------
    >>> samples = posterior_samples(guide, params, 1000,
    ...                             X_train = X_train, Y_train = Y_train)
    >>> Y_pred = predictor_batch(model, samples)(X_test)  # (1000, n_test, n_out)
    """
    expanded_samples = {n:posterior_samples[n].unsqueeze(1) for n in posterior_samples}
    def f(X_test: torch.Tensor):
        assert X_test.ndim == 2
        # The batched layers are only used in eval mode. Switch to it for
        # this call and restore the caller's mode afterwards.
        was_training = model.training
        model.eval()
        try:
            with pyro.poutine.condition(data = expanded_samples):
                return model(X_pred = X_test)
        finally:
            model.train(was_training)
    return f