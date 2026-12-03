"""Probability distributions used by the models.

* :class:`MatrixNormal`: the matrix normal distribution, used for the
  prior and conditional posterior of each network's last layer.
* :class:`ConditionalMultivariateNormal`: the distribution of the missing
  entries of a vector given its observed entries, used for imputing
  missing outputs.
* :class:`OrderedNormal` and :class:`OrderedHalfNormal`: the order
  statistics of normal and half-normal samples, for priors with ordering
  constraints.

All are Pyro distributions. They can be used in any Pyro model.
"""
import torch
from torch.distributions.utils import _standard_normal

from pyro.distributions import TorchDistribution
import pyro.distributions as dist
from pyro.distributions import constraints

from .transforms import softplus_positive_ordered_vector, real_matrix, nanmaskedreal_vector
from .util import make_positive_definite

__all__ = ["OrderedNormal", "OrderedHalfNormal", "MatrixNormal", "ConditionalMultivariateNormal"]


class OrderedNormal(TorchDistribution):
    """Joint distribution of the order statistics of a normal sample.

    The distribution of ``n`` independent ``N(loc, scale^2)`` draws, sorted
    into increasing order. Its density is ``n!`` times the product of the
    normal densities, on increasing vectors. Useful for placing priors on
    layer biases to impose ordering constraints.

    Parameters
    ----------
    n : int
        Number of draws, the length of each sampled vector.
    loc : float or torch.Tensor
        Mean of each draw.
    scale : float or torch.Tensor
        Standard deviation of each draw.
    validate_args : bool, optional
        Whether to validate the arguments, as for other Pyro distributions.
    """
    
    has_rsample = True
    support = constraints.ordered_vector
    arg_constraints = {
        "loc": constraints.real, 
        "scale": constraints.positive, 
        "n": constraints.positive_integer
        }

    def __init__(self, n, loc, scale, validate_args=None):
        self.loc, self.scale = dist.util.broadcast_all(loc, scale)
        self.loc = self.loc.unsqueeze(-1)
        self.scale = self.scale.unsqueeze(-1)
        self.n = torch.as_tensor(n)

        self.lognfact = torch.lgamma(self.n + 1)
        
        full_shape = torch.broadcast_shapes(self.loc.shape, (n,))
        self.basenorm = dist.Normal(
            self.loc.expand(full_shape),
            self.scale.expand(full_shape)
        ).to_event(1)
        batch_shape = self.basenorm.batch_shape
        event_shape = self.basenorm.event_shape
        self.stdnorm = dist.Normal(0, 1).expand(full_shape).to_event(1)

        super().__init__(batch_shape, event_shape, validate_args = validate_args)

    def rsample(self, sample_shape = torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = self.stdnorm.rsample(sample_shape).sort().values
        return self.loc + self.scale * eps
    
    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        return self.basenorm.log_prob(value) + self.lognfact


class OrderedHalfNormal(TorchDistribution):
    """Joint distribution of the order statistics of a half-normal sample.

    The distribution of ``n`` independent half-normal draws with scale
    ``scale``, sorted into increasing order. Its density is ``n!`` times the
    product of the half-normal densities, on positive increasing vectors.
    Useful for placing priors on layer biases to impose ordering and
    positivity constraints.

    Parameters
    ----------
    n : int
        Number of draws, the length of each sampled vector.
    scale : float or torch.Tensor
        Scale of each draw.
    validate_args : bool, optional
        Whether to validate the arguments, as for other Pyro distributions.
    """
    
    has_rsample = True
    support = softplus_positive_ordered_vector
    arg_constraints = {
        "scale": constraints.positive, 
        "n": constraints.positive_integer
        }

    def __init__(self, n, scale, validate_args=None):
        self.scale = torch.as_tensor(scale).unsqueeze(-1)
        self.n = torch.as_tensor(n)

        self.lognfact = torch.lgamma(self.n + 1)
        
        full_shape = torch.broadcast_shapes(self.scale.shape, (n,))
        self.basenorm = dist.HalfNormal(self.scale.expand(full_shape)).to_event(1)
        batch_shape = self.basenorm.batch_shape
        event_shape = self.basenorm.event_shape
        self.stdnorm = dist.HalfNormal(1).expand(full_shape).to_event(1)

        super().__init__(batch_shape, event_shape, validate_args = validate_args)

    def rsample(self, sample_shape = torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = self.stdnorm.rsample(sample_shape).sort().values
        return self.scale * eps
    
    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        return self.basenorm.log_prob(value) + self.lognfact


class MatrixNormal(TorchDistribution):
    """Matrix normal distribution.

    A random ``n x p`` matrix ``X`` has the matrix normal distribution
    ``MN(M, U, V)`` when its column-stacked vectorization is multivariate
    normal::

        vec(X) ~ N(vec(M), V kron U)

    The row covariance ``U`` (``n x n``) is the covariance among the
    entries of each column, and the column covariance ``V`` (``p x p``) is
    the covariance among the entries of each row. Both are given by their
    lower Cholesky factors. Samples are drawn as
    ``M + chol(U) @ E @ chol(V).T`` with ``E`` a matrix of independent
    standard normals, so the distribution supports reparameterized sampling.

    :class:`~mmbo.nn.RegBNN` uses this as the prior and conditional
    posterior of its last-layer weights and biases, with row covariance
    ``Sigma`` (the covariance of the outputs) and column covariance
    ``Lambda``.

    Parameters
    ----------
    loc : torch.Tensor of shape (..., n, p)
        Mean matrix ``M``.
    row_scale_tril : torch.Tensor of shape (..., n, n)
        Lower Cholesky factor of the row covariance ``U``.
    col_scale_tril : torch.Tensor of shape (..., p, p)
        Lower Cholesky factor of the column covariance ``V``.
    validate_args : bool, optional
        Whether to validate the arguments, as for other Pyro distributions.

    Raises
    ------
    ValueError
        If the shapes of the scale factors do not match ``loc``.

    Notes
    -----
    The event shape is ``(n, p)``. Leading dimensions of the three
    parameters are broadcast together to give the batch shape.
    """

    has_rsample = True
    support = real_matrix
    arg_constraints = {
        "loc": real_matrix,
        "col_scale_tril": constraints.lower_cholesky,
        "row_scale_tril": constraints.lower_cholesky
    }

    def __init__(self, loc, row_scale_tril, col_scale_tril, validate_args = None):
        # Validate shapes
        event_shape = loc.shape[-2:]
        batch_shape = torch.broadcast_shapes(
            loc.shape[:-2], row_scale_tril.shape[:-2], col_scale_tril.shape[:-2]
        )
        if (
            (row_scale_tril.shape[-2:] != (event_shape[0],) * 2)
            or (col_scale_tril.shape[-2:] != (event_shape[1],) * 2)
        ):
            raise ValueError(f"Incompatible parameter shapes: loc={loc.shape}, row_scale_tril={row_scale_tril.shape}, col_scale_tril={col_scale_tril.shape}")
        
        # Expand and store parameters
        loc_full_shape = batch_shape + event_shape
        row_full_shape = batch_shape + (event_shape[0],) * 2
        col_full_shape = batch_shape + (event_shape[1],) * 2

        self.loc = loc.expand(loc_full_shape)
        self.row_scale_tril = row_scale_tril.expand(row_full_shape)
        self.col_scale_tril = col_scale_tril.expand(col_full_shape)

        super().__init__(batch_shape, event_shape, validate_args = validate_args)

    def rsample(self, sample_shape = torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        return self.loc + self.row_scale_tril @ eps @ self.col_scale_tril.mT
    
    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        twopi = torch.tensor(2 * torch.pi, dtype=value.dtype, device=value.device)
        n, p = self.event_shape
        normconst = torch.log(twopi) * n * p / 2
        half_U_logdet = self.row_scale_tril.diagonal(offset=0, dim1=-1, dim2=-2).log().sum(-1)
        half_V_logdet = self.col_scale_tril.diagonal(offset=0, dim1=-1, dim2=-2).log().sum(-1)
        halftrace = torch.linalg.solve_triangular(
            self.col_scale_tril.mT, 
            torch.linalg.solve_triangular(self.row_scale_tril, value - self.loc, upper=False), 
            upper=True, left=False
        )
        trace = halftrace.pow(2).sum(dim=[-2,-1]) # tr(A^T A) = sum of squared elements of A

        return - trace / 2 - normconst - half_U_logdet * p - half_V_logdet * n

    def entropy(self):
        twopi = torch.tensor(2 * torch.pi, 
                             dtype=self.row_scale_tril.dtype, 
                             device=self.row_scale_tril.device)
        n, p = self.event_shape
        half_U_logdet = self.row_scale_tril.diagonal(offset=0, dim1=-1, dim2=-2).log().sum(-1)
        half_V_logdet = self.col_scale_tril.diagonal(offset=0, dim1=-1, dim2=-2).log().sum(-1)
        return n * half_V_logdet + p * half_U_logdet + (torch.log(twopi) + 1) * n * p / 2

class ConditionalMultivariateNormal(TorchDistribution):
    """Multivariate normal distribution of missing values given observed ones.

    A counterpart to :class:`pyro.distributions.NanMaskedMultivariateNormal`.
    ``condition`` is a vector (or batch of vectors) in which finite entries
    are observed and ``nan`` entries are missing. The distribution is over
    complete vectors:

    * The observed entries are fixed at their values in ``condition``.
    * The missing entries follow the conditional multivariate normal
      distribution given the observed entries, under ``N(loc, Sigma)``.

    Samples are complete vectors, with the observed entries copied from
    ``condition`` and the missing entries drawn from their conditional
    distribution. Vectors in a batch may have different patterns of
    missing entries. ``log_prob(value)`` is the conditional log density of
    the missing entries of ``value``, ``log p(value) - log p(observed)``,
    or ``-inf`` if ``value`` does not match ``condition`` at the observed
    entries.

    :class:`~mmbo.nn.RegBNN` uses this for the training outputs with
    missing values imputed (the ``Y_normed_full`` sample site).

    Because the observed entries act like point masses, this distribution
    should not be used with MCMC.

    Parameters
    ----------
    loc : torch.Tensor of shape (..., k)
        Mean of the unconditioned distribution.
    condition : torch.Tensor of shape (..., k)
        Observed values, with ``nan`` for missing entries. Its batch shape
        is broadcast with that of ``loc``.
    covariance_matrix, precision_matrix, scale_tril : torch.Tensor of shape (..., k, k), optional
        Covariance of the unconditioned distribution, given in exactly one
        of these three forms, as for
        :class:`pyro.distributions.MultivariateNormal`.
    validate_args : bool, optional
        Whether to validate the arguments, as for other Pyro distributions.

    Raises
    ------
    ValueError
        If the last dimensions of ``loc`` and ``condition`` differ.
    """

    arg_constraints = {
        "loc": constraints.real_vector,
        "condition": nanmaskedreal_vector,
        "covariance_matrix": constraints.positive_definite,
        "precision_matrix": constraints.positive_definite,
        "scale_tril": constraints.lower_cholesky,
    }
    support = nanmaskedreal_vector
    has_rsample = True

    def __init__(self, loc, condition, 
                 covariance_matrix=None, precision_matrix=None, scale_tril=None, 
                 validate_args=None):
        
        # Make sure any batch dimensions of condition get incorporated into the underlying distribution
        if loc.shape[-1] != condition.shape[-1]:
            raise ValueError(f"Last dimension of condition ({condition.shape[-1:]}) must match last dimension of loc ({loc.shape[-1:]})")

        self.unconditioned = dist.NanMaskedMultivariateNormal(
            loc.expand(torch.broadcast_shapes(loc.shape, condition.shape)), 
            covariance_matrix = covariance_matrix,
            precision_matrix = precision_matrix,
            scale_tril = scale_tril,
            validate_args = validate_args
        )

        batch_shape = self.unconditioned.batch_shape
        event_shape = self.unconditioned.event_shape

        # Save the condition values broadcasted to the full distribution shape
        self.condition = condition.expand(batch_shape + event_shape)

        super().__init__(batch_shape, event_shape, validate_args = validate_args)
        
    @property
    def covariance_matrix(self):
        return self.unconditioned.covariance_matrix
    
    @property
    def precision_matrix(self):
        return self.unconditioned.precision_matrix
    
    @property
    def scale_tril(self):
        return self.unconditioned.scale_tril
    
    @property
    def loc(self):
        return self.unconditioned.loc
    
    def rsample(self, sample_shape = torch.Size()):

        shape = self._extended_shape(sample_shape)

        result = self.condition.expand(shape).clone() # sample_shape + batch_shape + event_shape
        is_observed =  self.condition.isfinite() # batch_shape + event_shape
        patterns = sorted(set(map(tuple, is_observed.reshape(-1, *self.event_shape).tolist()))) 

        for pattern in patterns:
            col_obs = torch.tensor(pattern, dtype = torch.bool, device = result.device) # event_shape
            col_miss = col_obs.logical_not() # event_shape
            batch_mask = (is_observed == col_obs).all(-1) # batch_shape
            if all(pattern):
                continue
            elif not any(pattern):
                # No conditioning, just use full distribution
                conditional = dist.MultivariateNormal(self.loc[batch_mask], scale_tril = self.scale_tril[batch_mask], validate_args = self._validate_args)
            else:
                # Compute conditional distribution
                mu1 = self.loc[batch_mask][:,col_miss]
                mu2 = self.loc[batch_mask][:,col_obs]
                Sigma11 = self.covariance_matrix[batch_mask][:,col_miss][:,:,col_miss]
                Sigma22 = self.covariance_matrix[batch_mask][:,col_obs][:,:,col_obs]
                Sigma12 = self.covariance_matrix[batch_mask][:,col_miss][:,:,col_obs]
                x = self.condition[batch_mask][:,col_obs]
                premul = torch.linalg.solve(Sigma22.mT, Sigma12.mT).mT # Sigma12 @ Sigma22^(-1)
                mu = mu1 + (premul @ (x - mu2).unsqueeze(-1)).squeeze(-1)
                Sigma = make_positive_definite(Sigma11 - premul @ Sigma12.mT)
                conditional = dist.MultivariateNormal(mu, Sigma, validate_args = self._validate_args)
            # Insert random samples into the appropriate places
            write_to = torch.logical_and(batch_mask.unsqueeze(-1), col_miss)
            result[...,write_to] = conditional.rsample(sample_shape).reshape(*sample_shape, -1)
        
        return result
    
    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        # Instances where value does not match conditioned value
        # Automatically broadcast value and distribution shape.
        # nonmatch will have result shape
        is_observed = self.condition.isfinite()
        nonmatch = torch.logical_and(self.condition != value, is_observed).any(-1)
        # Calculate conditional density as p(y|x) = p(y,x)/p(x)
        # Automatically broadcasts in subtraction, result will have
        # result shape.
        result = self.unconditioned.log_prob(value) - self.unconditioned.log_prob(self.condition)
        # Fill in places where conditional values don't match with -inf
        # Performs some unnecessary computation where nonmatch == True, but
        # simplifies the code significantly.
        result[nonmatch] = -torch.inf
        return result