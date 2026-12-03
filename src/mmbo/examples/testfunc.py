"""Test functions for surrogate modeling and multi-modal experiments.

Most functions take a tensor of inputs with the input dimension last and
return a tensor with an output dimension of length 1 last. Many have
several *modes*, selected by an argument such as ``m`` or ``A1``. These are
alternative versions of the function, such as low-fidelity versions or
different variables, that can serve as auxiliary modalities.

Multi-fidelity functions
    :func:`branin_hf`, :func:`branin_lf`, :func:`paciorek_hf`,
    :func:`paciorek_lf`, :func:`trid_hf` and :func:`trid_lf`. Standard
    optimization test functions with the low-fidelity versions of Toal
    (2015).
Time series
    :func:`timeseries_full`, a synthetic time series controlled by four
    parameters, and :func:`timeseries_stat`, summary statistics of it.
Tabulated data
    :data:`era_wind` (observed and modeled wind at the Argonne tower),
    :data:`li2_energy` and :data:`be2_energy` (bond energy curves). These
    are interpolated by cubic splines, by :func:`make_tablefunc`.
Simple functions
    :func:`nice_periodic` and :func:`noisy_uvadlc`.

The Branin, Paciorek, wind and time series functions are those used for
the paper's simulated datasets (its Appendix A).
"""
from typing import Tuple

import scipy.interpolate as interpolate
import importlib.resources as resources
import pandas as pd
import numpy as np
import torch

__all__ = ["li2_energy", "be2_energy", "era_wind", "nice_periodic", "noisy_uvadlc",
           "branin_hf", "branin_lf", "paciorek_hf", "paciorek_lf", "trid_hf", "trid_lf",
           "timeseries_full", "timeseries_stat"]

# Generate test functions from pandas dataframes by cubic interpolation
def make_tablefunc(data, xcol, default=None):
    """Make a one-dimensional test function from a table of values.

    Fits a cubic spline through each column of ``data`` against the
    column ``xcol``, skipping ``nan`` values in each column. Each column
    other than ``xcol`` becomes one mode of the returned function.

    Parameters
    ----------
    data : pandas.DataFrame
        Table with one input column and one or more output columns.
    xcol : str
        Name of the input column.
    default : str, optional
        Mode to use when the returned function is called without ``m``.

    Returns
    -------
    callable
        A function ``func(x, m=default)``, where ``x`` is a tensor of
        inputs and ``m`` is the name of an output column. It returns a
        tensor of the same shape and dtype as ``x``, with ``nan`` outside
        the range of the data for that column (no extrapolation). The
        function has the attributes ``func.modes``, the list of available
        modes, and ``func.default``.
    """
    functions = {
        col:interpolate.CubicSpline(
            data.loc[~data.loc[:,col].isna(),xcol], 
            data.loc[~data.loc[:,col].isna(),col], 
            extrapolate=False
        ) for col in data.columns if col != xcol
    }
    def func(x, m=default):
        return torch.tensor(functions[m](x), dtype=x.dtype)
    func.modes = [col for col in data.columns if col != xcol]
    func.default = default
    return func

# Load Li2 and Be2 energy data and create test functions
_li2_data = pd.read_csv(resources.files("mmbo.examples").joinpath("Table_Li2.txt"), sep=r"\s+")
_be2_data = pd.read_csv(resources.files("mmbo.examples").joinpath("Table_Be2.txt"), sep=r"\s+")

li2_energy = make_tablefunc(_li2_data, "Dist", "HF")
li2_energy.__doc__ = """Energy of the Li2 molecule as a function of interatomic distance.

    Cubic-spline interpolation of tabulated energies for distances from
    0.5 to 11 angstroms, computed with four electronic-structure methods.
    Each method is one mode: ``"HF"`` (the default), ``"LDA"``, ``"PBE"``
    and ``"B3LYP"``.

    Parameters
    ----------
    x : torch.Tensor
        Interatomic distances, in angstroms.
    m : str, default "HF"
        Method, one of ``li2_energy.modes``.

    Returns
    -------
    torch.Tensor
        Energies, with the same shape as ``x``. ``nan`` outside the range
        of the table.
    """
be2_energy = make_tablefunc(_be2_data, "Dist", "HF")
be2_energy.__doc__ = """Energy of the Be2 molecule as a function of interatomic distance.

    Cubic-spline interpolation of tabulated energies for distances from
    0.5 to 5 angstroms, computed with four electronic-structure methods.
    Each method is one mode: ``"HF"`` (the default), ``"LDA"``, ``"PBE"``
    and ``"B3LYP"``.

    Parameters
    ----------
    x : torch.Tensor
        Interatomic distances, in angstroms.
    m : str, default "HF"
        Method, one of ``be2_energy.modes``.

    Returns
    -------
    torch.Tensor
        Energies, with the same shape as ``x``. ``nan`` outside the range
        of the table.
    """

# Load ERA wind speed data and create test functions
_wind_data = pd.read_csv(resources.files("mmbo.examples").joinpath("il_argonne_obs_era.csv"))
# X variable as scaled time
_wind_data['Time'] = pd.to_datetime(_wind_data['Time'])
_wind_data['X'] = (_wind_data['Time'] - _wind_data['Time'].min()).apply(lambda x: x.days + x.seconds / (24*60*60))
del _wind_data['Time']
# Decompose wind direction
for dircol in ['obs_Dir10m', 'obs_Dir60m', 'era_Dir10m', 'era_Dir100m']:
    _wind_data[dircol+'_sin'] = np.sin(_wind_data[dircol] * np.pi / 180)
    _wind_data[dircol+'_cos'] = np.cos(_wind_data[dircol] * np.pi / 180)
    del _wind_data[dircol]

era_wind = make_tablefunc(_wind_data, "X")
era_wind.__doc__ = """Wind data at the Argonne National Laboratory tower, as a function of time.

    Hourly observed wind measurements from the Argonne tower and modeled
    values from the ERA5 reanalysis, from January 2007 to December 2021,
    interpolated between hours by cubic splines. Each variable is one
    mode (see ``era_wind.modes``):

    * ``obs_Spd10m``, ``obs_Spd60m``: observed wind speed at 10 m and 60 m.
    * ``era_Spd10m``, ``era_Spd60m``, ``era_Spd100m``: modeled wind speed
      at 10 m, 60 m and 100 m.
    * ``era_u10m``, ``era_v10m``, ``era_u100m``, ``era_v100m``: zonal
      (west-east) and meridional (north-south) components of the modeled
      wind at 10 m and 100 m.
    * ``obs_Dir10m_sin``, ``obs_Dir10m_cos``, ``obs_Dir60m_sin``,
      ``obs_Dir60m_cos``, ``era_Dir10m_sin``, ``era_Dir10m_cos``,
      ``era_Dir100m_sin``, ``era_Dir100m_cos``: sine and cosine of the
      observed and modeled wind direction, which avoid wrap-around at
      360 degrees.

    Gaps in each variable's data are filled by the spline. The paper uses
    ``obs_Spd10m`` as the main modality and the others as auxiliary
    modalities.

    Parameters
    ----------
    x : torch.Tensor
        Time in days since the first record, midnight on January 1, 2007.
    m : str
        Variable, one of ``era_wind.modes``. There is no default.

    Returns
    -------
    torch.Tensor
        Values of the variable, with the same shape as ``x``. ``nan``
        outside the range of that variable's data.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022, Appendix A.
    """

# "Friendlier" test functions that are designed to have discrete additive components
def nice_periodic(X: torch.Tensor, m=0):
    """A line plus ``m`` sinusoids of increasing frequency.

    Computes::

        f_m(x) = x + 1 + sum_{k=1}^{m} (2 pi / k^1.01) sin(k x + pi k / 2)

    elementwise. Each mode adds one more sinusoid, so the modes differ by
    discrete additive components.

    Parameters
    ----------
    X : torch.Tensor
        Inputs, of any shape.
    m : int, default 0
        Number of sinusoids. Must be nonnegative.

    Returns
    -------
    torch.Tensor
        Values, with the same shape as ``X``.
    """
    if m < 0:
        raise Exception("m must be nonnegative")
    y = X + 1
    for i in range(m):
        f = i + 1
        y += torch.sin(f * X + (torch.pi * f / 2)) * torch.pi * 2 / (f ** 1.01)
    return y

def noisy_uvadlc(X: torch.Tensor):
    """A noisy one-dimensional wave, for testing regression.

    Computes::

        f(x) = x + 0.3 sin(2 pi (x + e)) + 0.3 sin(4 pi (x + e)) + e

    elementwise, with ``e ~ N(0, 0.02^2)`` drawn independently for each
    element. The same ``e`` is used in all three places. Based on the test
    function of the University of Amsterdam deep learning tutorial on
    Bayesian neural networks.

    Parameters
    ----------
    X : torch.Tensor
        Inputs, of any shape.

    Returns
    -------
    torch.Tensor
        Random values, with the same shape as ``X``.
    """
    # Based on the test function here: 
    # https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/DL2/Bayesian_Neural_Networks/dl2_bnn_tut1_students_with_answers.html
    noise = 0.02 * torch.randn_like(X)
    wave1 = 0.3 * torch.sin(2 * torch.pi * (X + noise))
    wave2 = 0.3 * torch.sin(4 * torch.pi * (X + noise))
    return X + wave1 + wave2 + noise

#################################################################
## Somewhat standard optimization / multifidelity test functions
#################################################################

def branin_hf(X: torch.Tensor):
    """The Branin function (high fidelity).

    Computes::

        f(x1, x2) = a (x2 - b x1^2 + c x1 - r)^2 + s (1 - t) cos(x1) + s

    with ``a = 1``, ``b = 5.1 / (4 pi^2)``, ``c = 5 / pi``, ``r = 6``,
    ``s = 10`` and ``t = 1 / (8 pi)``, on the domain
    ``[-5, 10] x [0, 15]``.

    Parameters
    ----------
    X : torch.Tensor of shape (..., 2)
        Inputs ``(x1, x2)``.

    Returns
    -------
    torch.Tensor of shape (..., 1)
        Function values.

    Raises
    ------
    ValueError
        If any input is outside the domain.

    See Also
    --------
    branin_lf : Low-fidelity versions.

    References
    ----------
    S. Surjanovic and D. Bingham (2013). Virtual Library of Simulation
    Experiments: Test Functions and Datasets.
    https://www.sfu.ca/~ssurjano/
    """
    assert X.shape[-1] == 2
    x1 = X[...,0].unsqueeze(-1)
    x2 = X[...,1].unsqueeze(-1)
    if not torch.all(
        torch.logical_and(
            torch.logical_and(x1 <= 10, x1 >= -5),
            torch.logical_and(x2 <= 15, x2 >= 0))):
        raise ValueError("X values out of bounds: x1 in [-5, 10], x2 in [0, 15]")

    parabola = (x2 - (5.1 / (4 * torch.pi ** 2)) * (x1 ** 2) + (5 / torch.pi) * x1 - 6) ** 2
    periodic = 10 * (1 - 1 / (8 * torch.pi)) * torch.cos(x1)
    return parabola + periodic + 10

def branin_lf(X: torch.Tensor, A1):
    """Low-fidelity versions of the Branin function.

    Computes::

        f_A1(x1, x2) = f(x1, x2) - (A1 + 0.5) a (x2 - b x1^2 + c x1 - r)^2

    where ``f`` is :func:`branin_hf` with the same constants. ``A1``
    adjusts the contribution of the polynomial component, and so the
    correlation and the RMSE between the low- and high-fidelity functions.
    ``branin_demo`` uses ``A1`` in ``{0, 0.514, 1}``, giving high correlation
    with low RMSE, low correlation with moderate RMSE, and high correlation
    with high RMSE.

    Parameters
    ----------
    X : torch.Tensor of shape (..., 2)
        Inputs ``(x1, x2)``, in the domain ``[-5, 10] x [0, 15]``.
    A1 : float
        Fidelity parameter, in ``[0, 1]``.

    Returns
    -------
    torch.Tensor of shape (..., 1)
        Function values.

    Raises
    ------
    ValueError
        If any input is outside the domain.

    See Also
    --------
    branin_hf : High-fidelity version.

    References
    ----------
    D. J. J. Toal (2015). Some considerations regarding the use of
    multi-fidelity Kriging in the construction of surrogate models.
    *Structural and Multidisciplinary Optimization*, 51(6), 1223-1245.
    https://doi.org/10.1007/s00158-014-1209-5
    """
    assert X.shape[-1] == 2
    assert (A1 >= 0) and (A1 <= 1)
    x1 = X[...,0].unsqueeze(-1)
    x2 = X[...,1].unsqueeze(-1)
    parabola = (x2 - (5.1 / (4 * torch.pi ** 2)) * (x1 ** 2) + (5 / torch.pi) * x1 - 6) ** 2
    return branin_hf(X) - (A1 + 0.5) * parabola

def paciorek_hf(X: torch.Tensor):
    """The Paciorek function (high fidelity).

    Computes::

        f(x) = sin(1 / prod_i x_i)

    on the domain ``[0.3, 1]^D``, for any input dimension ``D``.

    Parameters
    ----------
    X : torch.Tensor of shape (..., D)
        Inputs.

    Returns
    -------
    torch.Tensor of shape (..., 1)
        Function values.

    Raises
    ------
    ValueError
        If any input is outside the domain.

    See Also
    --------
    paciorek_lf : Low-fidelity versions.

    References
    ----------
    D. J. J. Toal (2015). Some considerations regarding the use of
    multi-fidelity Kriging in the construction of surrogate models.
    *Structural and Multidisciplinary Optimization*, 51(6), 1223-1245.
    https://doi.org/10.1007/s00158-014-1209-5

    L. Mainini et al. (2022). Analytical benchmark problems for
    multifidelity optimization methods. *Archives of Computational Methods
    in Engineering*, 33(2), 2969-3000.
    """
    d = X.shape[-1]
    if not torch.all(torch.logical_and(X >= 0.3, X <= 1.0)):
        raise ValueError("X values out of bounds: [0.3, 1]")
    return torch.sin(1 / X.prod(dim=-1, keepdim = True))

def paciorek_lf(X: torch.Tensor, A2):
    """Low-fidelity versions of the Paciorek function.

    Computes::

        f_A2(x) = f(x) - 9 A2^2 cos(1 / prod_i x_i)

    where ``f`` is :func:`paciorek_hf`. Larger ``A2`` gives lower correlation
    and higher RMSE relative to the high-fidelity function. ``paciorek_demo``
    uses ``A2`` in ``{0.25, 0.5, 0.75, 1}``.

    Parameters
    ----------
    X : torch.Tensor of shape (..., D)
        Inputs, in the domain ``[0.3, 1]^D``.
    A2 : float
        Fidelity parameter, in ``[0, 1]``.

    Returns
    -------
    torch.Tensor of shape (..., 1)
        Function values.

    Raises
    ------
    ValueError
        If any input is outside the domain.

    See Also
    --------
    paciorek_hf : High-fidelity version.

    References
    ----------
    D. J. J. Toal (2015). Some considerations regarding the use of
    multi-fidelity Kriging in the construction of surrogate models.
    *Structural and Multidisciplinary Optimization*, 51(6), 1223-1245.
    https://doi.org/10.1007/s00158-014-1209-5
    """
    d = X.shape[-1]
    assert (A2 >= 0) and (A2 <= 1)
    return paciorek_hf(X) - 9 * A2**2 * torch.cos(1 / X.prod(dim=-1, keepdim = True))

def trid_hf(X: torch.Tensor):
    """The Trid function (high fidelity).

    Computes::

        f(x) = sum_{i=1}^{D} (x_i - 1)^2 - sum_{i=2}^{D} x_i x_{i-1}

    for any input dimension ``D``. It is usually evaluated on
    ``[-D^2, D^2]^D``, but the domain is not checked.

    Parameters
    ----------
    X : torch.Tensor of shape (..., D)
        Inputs.

    Returns
    -------
    torch.Tensor of shape (..., 1)
        Function values.

    See Also
    --------
    trid_lf : Low-fidelity versions.

    References
    ----------
    S. Surjanovic and D. Bingham (2013). Virtual Library of Simulation
    Experiments: Test Functions and Datasets.
    https://www.sfu.ca/~ssurjano/
    """
    d = X.shape[-1]
    parabola = ((X - 1.0) ** 2).sum(dim=-1, keepdim = True)
    interact = (X[...,1:] * X[...,:-1]).sum(dim=-1, keepdim = True)
    return parabola - interact

def trid_lf(X: torch.Tensor, A4):
    """Low-fidelity versions of the Trid function.

    Computes::

        f_A4(x) = sum_{i=1}^{D} (x_i - A4)^2 - (A4 - 0.65) sum_{i=2}^{D} i x_i x_{i-1}

    ``A4`` controls how closely this matches :func:`trid_hf`.

    Parameters
    ----------
    X : torch.Tensor of shape (..., D)
        Inputs.
    A4 : float
        Fidelity parameter, in ``[0, 1]``.

    Returns
    -------
    torch.Tensor of shape (..., 1)
        Function values.

    See Also
    --------
    trid_hf : High-fidelity version.

    References
    ----------
    D. J. J. Toal (2015). Some considerations regarding the use of
    multi-fidelity Kriging in the construction of surrogate models.
    *Structural and Multidisciplinary Optimization*, 51(6), 1223-1245.
    https://doi.org/10.1007/s00158-014-1209-5
    """
    d = X.shape[-1]
    assert (A4 >= 0) and (A4 <= 1)
    parabola = ((X - A4) ** 2).sum(dim=-1, keepdim = True)
    interact = (A4 - 0.65) * (torch.arange(2, d+1) * X[...,1:] * X[...,:-1]).sum(dim=-1, keepdim = True)
    return parabola - interact

########################################################
## Multimodal data test with time series
########################################################

def _ts_x_unpack(X: torch.Tensor) -> Tuple[torch.Tensor]:
    assert X.shape[-1] == 4
    rate = X[...,0].exp()
    period = X[...,1].exp()
    amp = X[...,2].exp()
    phase = torch.tanh(X[...,3]) * torch.pi
    return rate, period, amp, phase

def timeseries_full(X: torch.Tensor, noise: float = 0.0, res: int = 100):
    """A synthetic time series controlled by four parameters.

    Evaluates::

        f(t) = t^alpha + beta cos(2 pi t / gamma + delta)

    at ``res`` equally spaced times ``t`` in ``[0, 1]``, and adds
    independent ``N(0, noise^2)`` noise. The parameters are unconstrained
    transformations of the input: ``alpha = exp(X[..., 0])``,
    ``gamma = exp(X[..., 1])``, ``beta = exp(X[..., 2])`` and
    ``delta = pi * tanh(X[..., 3])``, so that ``alpha, beta, gamma > 0`` and
    ``-pi < delta < pi``.

    Parameters
    ----------
    X : torch.Tensor of shape (..., 4)
        Inputs ``(log alpha, log gamma, log beta, atanh(delta / pi))``.
    noise : float, default 0.0
        Standard deviation of the added noise.
    res : int, default 100
        Number of time points.

    Returns
    -------
    torch.Tensor of shape (..., res)
        The time series, one per input.

    See Also
    --------
    timeseries_stat : Summary statistics of the noiseless series.

    Notes
    -----
    The paper's Time Series datasets use a three-parameter version of this
    function, with ``beta = 0.25`` fixed.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022, Appendix A.
    """
    rate, period, amp, phase = _ts_x_unpack(X)
    time = torch.linspace(0.0, 1.0, steps = res)
    y = time.pow(rate.unsqueeze(-1)) + amp.unsqueeze(-1) * torch.cos(2.0 * torch.pi * time / period.unsqueeze(-1) + phase.unsqueeze(-1))
    return y + torch.randn_like(y) * noise

def timeseries_stat(X: torch.Tensor, m: str, res: int = 1000):
    """A summary statistic of the noiseless time series from :func:`timeseries_full`.

    Each statistic is one mode (see ``timeseries_stat.modes``). All are
    computed from the series on a grid of ``res`` points in ``[0, 1]``:

    * ``"max"``, ``"min"``: the maximum and minimum value.
    * ``"max_loc"``, ``"min_loc"``: the time of the maximum and minimum.
    * ``"path_length"``: the arc length of the graph of the series.
    * ``"avg_slope"``: ``f(1) - f(0)``.
    * ``"avg_value"``: the mean value.
    * ``"total_dist"``: the total variation, ``sum |f(t_{j+1}) - f(t_j)|``.

    Parameters
    ----------
    X : torch.Tensor of shape (..., 4)
        Inputs, as for :func:`timeseries_full`.
    m : str
        Statistic, one of ``timeseries_stat.modes``.
    res : int, default 1000
        Number of time points used to compute the statistic.

    Returns
    -------
    torch.Tensor of shape (...)
        The statistic, one per input. Unlike the other test functions, there
        is no trailing output dimension of length 1.

    References
    ----------
    I. Taylor, J. Mueller and J. Bessac (2026). Multi-Modal Bayesian Neural
    Network Surrogates with Conjugate Last-Layer Estimation. *Data Science
    in Science*, 5(1), 2678022, Appendix A.
    """
    assert m in ["max", "min", "max_loc", "min_loc", "path_length", "avg_slope", "avg_value", "total_dist"]
    ts = timeseries_full(X, noise = 0.0, res = res)
    if m == "max":
        return ts.max(dim = -1).values
    elif m == "min":
        return ts.min(dim = -1).values
    elif m == "max_loc":
        return ts.max(dim = -1).indices / (res - 1.0)
    elif m == "min_loc":
        return ts.min(dim = -1).indices / (res - 1.0)
    elif m == "path_length":
        delta = 1.0 / (res - 1.0)
        changes = ts[...,1:] - ts[...,:(res-1)]
        return (changes.pow(2) + delta ** 2).sqrt().sum(dim = -1)
    elif m == "avg_slope":
        return ts[...,res-1] - ts[...,0]
    elif m == "avg_value":
        return ts.mean(dim = -1)
    elif m == "total_dist":
        changes = ts[...,1:] - ts[...,:(res-1)]
        return changes.abs().sum(dim = -1)
timeseries_stat.modes = ["max", "min", "max_loc", "min_loc", "path_length", "avg_slope", "avg_value", "total_dist"]
