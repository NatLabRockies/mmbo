"""Normalization layers based on means and standard deviations.

The models normalize their inputs and outputs to mean zero and standard
deviation one inside the network, so that their priors apply on a
standard scale. They un-normalize their predictions back to the original
units. This module provides the layers that do this, and
:func:`mean_std`, which computes the statistics while ignoring ``nan``
values.
"""
import torch
from torch import nn
import pyro.nn as pnn

__all__ = ["Normalizer", "PyroNormalizer", "UnNormalizer", "PyroUnNormalizer"]

def mean_std(data: torch.Tensor, ndim=None):
    """Mean and standard deviation of data, ignoring ``nan`` values.

    Parameters
    ----------
    data : torch.Tensor
        The data.
    ndim : int, optional
        Number of leading dimensions to reduce over. Defaults to all but
        the last, giving one mean and standard deviation per column.

    Returns
    -------
    means, stds : torch.Tensor
        The means and the population standard deviations (dividing by the
        number of non-``nan`` values), with the shape of the remaining
        trailing dimensions.
    """
    if ndim is None:
        ndim = data.ndim - 1
    dims = tuple(range(ndim))
    means = data.nanmean(dim=dims)
    stds = (data - means).pow(2).nanmean(dim=dims).sqrt()
    return means,stds

class _MeanStdTransform(nn.Module):
    """Base class for normalization modules based on feature-wise means
    and standard deviations. Allows for both normalization and
    un-normalization based on mean and standard deviation. Is inherited
    by two more specific classes: Normalizer and UnNormalizer, whose
    forward() methods wrap norm() and unnorm(), respectively."""
    means: torch.Tensor
    stds: torch.Tensor

    def __init__(self, means: torch.Tensor, stds: torch.Tensor):
        super().__init__()
        self.register_buffer("means", means)
        self.register_buffer("stds", stds)
        self.eps = 1e-5
    
    @classmethod
    def from_data(cls, X: torch.Tensor, ndim=1):
        """Create a transform fitted to the given data.

        The means and standard deviations are computed from ``X``, so that
        normalizing ``X`` gives mean zero and standard deviation one.

        Parameters
        ----------
        X : torch.Tensor
            The data. ``nan`` values are ignored.
        ndim : int, default 1
            Number of leading dimensions to reduce over when computing the
            means and standard deviations (see :func:`mean_std`).

        Returns
        -------
        Normalizer or UnNormalizer
            A new instance of the class it is called on.
        """
        means,stds = mean_std(X, ndim)
        return cls(means, stds)

    def norm(self, X: torch.Tensor) -> torch.Tensor:
        """Normalize: ``(X - means) / (stds + eps)``."""
        return (X - self.means) / (self.stds + self.eps)

    def unnorm(self, Z: torch.Tensor) -> torch.Tensor:
        """Un-normalize: ``Z * (stds + eps) + means``, the inverse of :meth:`norm`."""
        return Z * (self.stds + self.eps) + self.means

class Normalizer(_MeanStdTransform):
    """Normalize data using fixed means and standard deviations.

    Calling the module computes ``(X - means) / (stds + eps)``, with
    ``eps = 1e-5`` guarding against zero standard deviations. ``means`` and
    ``stds`` broadcast against the trailing dimensions of ``X``, so with
    per-column values the result has mean zero and standard deviation one
    in each column. :meth:`unnorm` gives the inverse.

    ``PyroNormalizer`` is the same class as a :class:`pyro.nn.PyroModule`,
    for use inside Pyro models.

    Parameters
    ----------
    means : torch.Tensor
        Values to subtract, stored as a buffer.
    stds : torch.Tensor
        Values to divide by, stored as a buffer.

    See Also
    --------
    UnNormalizer : The inverse transform as a module.
    """

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.norm(X)

PyroNormalizer = pnn.PyroModule[Normalizer]

class UnNormalizer(_MeanStdTransform):
    """Un-normalize data using fixed means and standard deviations.

    The inverse of :class:`Normalizer`. Calling the module computes
    ``Z * (stds + eps) + means``, with ``eps = 1e-5``. :meth:`norm` gives
    the forward normalization. :class:`~mmbo.nn.RegBNN` uses this to return
    predictions in the original output units, and :meth:`norm` to
    normalize the observed outputs.

    ``PyroUnNormalizer`` is the same class as a :class:`pyro.nn.PyroModule`,
    for use inside Pyro models.

    Parameters
    ----------
    means : torch.Tensor
        Values to add, stored as a buffer.
    stds : torch.Tensor
        Values to multiply by, stored as a buffer.

    See Also
    --------
    Normalizer : The forward transform as a module.
    """

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        return self.unnorm(Z)
    
PyroUnNormalizer = pnn.PyroModule[UnNormalizer]