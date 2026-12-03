"""Feature extraction and dimension reduction for time series modalities.

Time series are tensors of shape ``(*batch_shape, var, time)``.

* :func:`autocovar` summarizes each series by its auto- and
  cross-covariances up to a given lag.
* :class:`TSPCA` and :class:`VarTSPCA` reduce each series to a few
  principal component coefficients and reconstruct series from them. In
  the paper, the time series and daily wind modalities are reduced this
  way before modeling, keeping enough components to explain 95% of the
  variance.
"""

import torch_pca

import torch

__all__ = ["autocovar", "TSPCA", "VarTSPCA"]

###############################################################################
## Auto-cross correlation
###############################################################################

def _cross_covar(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Calculate the cross-covariance matrix for tensors X and Y, with shapes:
    (*X_batch, p, n) and (*Y_batch, q, n) respectively, where X_batch and Y_batch are
    broadcastable. The last second-to-last dimension is the variables and the last
    dimension is the observations. Returns a tensor of shape (*broadcasted_batch, p, q)."""
    X = X.unsqueeze(-2)
    Y = Y.unsqueeze(-3)
    X_mean = X.mean(dim=-1)
    Y_mean = Y.mean(dim=-1)
    XY_mean = (X * Y).mean(dim=-1)
    return XY_mean - X_mean * Y_mean


def autocovar(T: torch.Tensor, k: int = 1, reshape: bool = True) -> torch.Tensor:
    """Auto- and cross-covariances of multivariate time series, up to lag ``k``.

    For each lag ``l = 0, ..., k``, computes the ``p x p`` matrix of sample
    covariances between the series at time ``t + l`` (rows) and at time
    ``t`` (columns), averaging over the overlapping times. Lag 0 is the
    ordinary covariance matrix of the variables. The covariances are
    population covariances (dividing by the number of time points used).
    This gives a fixed-length feature vector for a time series, e.g. for
    use as a modality.

    Parameters
    ----------
    T : torch.Tensor of shape (..., p, time)
        Time series, with ``p`` variables and ``time`` time points. A
        univariate series still needs ``p = 1``.
    k : int, default 1
        Largest lag.
    reshape : bool, default True
        Whether to flatten the result into one vector per series.

    Returns
    -------
    torch.Tensor
        If ``reshape`` is ``False``, shape ``(..., p, p, k + 1)``, where the
        last dimension is the lag. If ``reshape`` is ``True``, the last three
        dimensions are flattened in that order, giving shape
        ``(..., (k + 1) * p^2)``.
    """
    p = T.shape[-2]
    batch_shape = T.shape[:-2]
    result = T.new_empty((*T.shape[:-2], p, p, k+1))
    result[...,0] = _cross_covar(T,T)
    for i in range(1,k+1):
        result[...,i] = _cross_covar(T[...,i:], T[...,:-i])
    if reshape:
        return result.reshape((*batch_shape, -1))
    else:
        return result

###############################################################################
## PCA 
###############################################################################

class TSPCA:
    """Principal component analysis (PCA) of (multivariate) time series.

    Flattens each series of shape ``(var, time)`` into one vector of length
    ``var * time`` and fits a single PCA to these vectors. Used to reduce a
    high-dimensional time series modality to a few PCA coefficients before
    modeling it, and to map model predictions back to time series.

    Time series are tensors of shape ``(*batch_shape, var, time)``, so they
    are always at least 2-dimensional: a univariate series still has a
    ``var`` dimension of length 1.

    Parameters
    ----------
    X : torch.Tensor of shape (*batch_shape, var, time), optional
        Time series to fit to. If omitted, call :meth:`fit` before use.
    n_components : int or float, default 0.95
        Passed to :class:`torch_pca.PCA`. An int is the number of components
        to keep. A float between 0 and 1 keeps the smallest number of
        components that explain at least that fraction of the variance.

    See Also
    --------
    VarTSPCA : Separate PCA for each variable.
    """
    def __init__(self, X: torch.Tensor = None, n_components = 0.95):
        self._pca = torch_pca.PCA(n_components = n_components)
        self._nvar = self._ntime = None
        if X is not None:
            self.fit(X)

    @property
    def _n_components(self):
        return self._pca.n_components_

    def fit(self, X:torch.Tensor) -> "TSPCA":
        """Fit the PCA to time series.

        Parameters
        ----------
        X : torch.Tensor of shape (*batch_shape, var, time)
            Time series. All batch dimensions are treated as observations.

        Returns
        -------
        TSPCA
            This object, fitted.
        """
        batch_shape = X.shape[:-2]
        self._nvar = X.shape[-2]
        self._ntime = X.shape[-1]
        self._pca.fit(X.reshape((-1, self._nvar * self._ntime)))
        return self

    def encode(self, X: torch.Tensor):
        """Project time series onto the principal components.

        Parameters
        ----------
        X : torch.Tensor of shape (*batch_shape, var, time)
            Time series with the same ``var`` and ``time`` as the fitted data.

        Returns
        -------
        torch.Tensor of shape (*batch_shape, n_components)
            PCA coefficients of each series.
        """
        batch_shape = X.shape[:-2]
        assert X.shape[-2] == self._nvar
        assert X.shape[-1] == self._ntime
        return self._pca.transform(X.reshape((-1, self._nvar * self._ntime))).reshape((*batch_shape, -1))

    def decode(self, X: torch.Tensor):
        """Reconstruct time series from PCA coefficients.

        The inverse of :meth:`encode`, up to the variance discarded by
        keeping only some components.

        Parameters
        ----------
        X : torch.Tensor of shape (*batch_shape, n_components)
            PCA coefficients.

        Returns
        -------
        torch.Tensor of shape (*batch_shape, var, time)
            Reconstructed time series.
        """
        batch_shape = X.shape[:-1]
        assert X.shape[-1] == self._n_components
        return self._pca.inverse_transform(X.reshape(-1, self._n_components)).reshape((*batch_shape, self._nvar, self._ntime))

class VarTSPCA:
    """Principal component analysis (PCA) of each variable of a time series.

    Like :class:`TSPCA`, but fits a separate PCA to each variable of the
    time series and concatenates their coefficients, in variable order. Each
    variable keeps enough components to explain ``pct_var`` of its own
    variance, so variables with very different scales are each represented.

    Time series are tensors of shape ``(*batch_shape, var, time)``, so they
    are always at least 2-dimensional: a univariate series still has a
    ``var`` dimension of length 1.

    Parameters
    ----------
    X : torch.Tensor of shape (*batch_shape, var, time), optional
        Time series to fit to. If omitted, call :meth:`fit` before use.
    pct_var : float, default 0.95
        Fraction of each variable's variance to explain, in ``(0, 1]``.

    Attributes
    ----------
    n_components : int
        Total number of components, summed over variables.

    See Also
    --------
    TSPCA : One PCA for all variables together.
    """
    def __init__(self, X: torch.Tensor = None, pct_var: float = 0.95):
        self._nvar = self._ntime = None
        self._timepca = []
        assert pct_var > 0.0
        assert pct_var <= 1.0
        self._pct_var = pct_var
        if X is not None:
            self.fit(X)
    
    @property
    def _ntimecomp(self):
        return [x.n_components_ for x in self._timepca]

    @property
    def n_components(self):
        return sum(self._ntimecomp)

    def fit(self, X: torch.Tensor) -> "VarTSPCA":
        """Fit one PCA per variable to time series.

        Parameters
        ----------
        X : torch.Tensor of shape (*batch_shape, var, time)
            Time series. All batch dimensions are treated as observations.

        Returns
        -------
        VarTSPCA
            This object, fitted.
        """
        self._nvar = X.shape[-2]
        self._ntime = X.shape[-1]
        self._timepca = [None] * self._nvar
        for i in range(self._nvar):
            self._timepca[i] = torch_pca.PCA(n_components = self._pct_var).fit(X[...,i,:].reshape((-1, self._ntime)))
        return self

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        """Project each variable onto its principal components.

        Parameters
        ----------
        X : torch.Tensor of shape (*batch_shape, var, time)
            Time series with the same ``var`` and ``time`` as the fitted data.

        Returns
        -------
        torch.Tensor of shape (*batch_shape, n_components)
            PCA coefficients of each series: those of the first variable,
            then the second, and so on.
        """
        batch_shape = X.shape[:-2]
        pieces = [None] * self._nvar
        for i in range(self._nvar):
            pieces[i] = self._timepca[i].transform(X[...,i,:].reshape((-1, self._ntime)))
        return torch.cat(pieces, dim=-1).reshape((*batch_shape, -1))

    def decode(self, X: torch.Tensor) -> torch.Tensor:
        """Reconstruct time series from PCA coefficients.

        The inverse of :meth:`encode`, up to the variance discarded by
        keeping only some components.

        Parameters
        ----------
        X : torch.Tensor of shape (*batch_shape, n_components)
            PCA coefficients, ordered as returned by :meth:`encode`.

        Returns
        -------
        torch.Tensor of shape (*batch_shape, var, time)
            Reconstructed time series.
        """
        batch_shape = X.shape[:-1]
        decoded_pieces = [None] * self._nvar
        pieces = X.reshape((-1, self.n_components)).split(self._ntimecomp, dim=-1)
        for i,piece in enumerate(pieces):
            decoded_pieces[i] = self._timepca[i].inverse_transform(piece).unsqueeze(-2)
        return torch.cat(decoded_pieces, dim=-2).reshape((*batch_shape, self._nvar, self._ntime))