"""Acquisition functions for Bayesian optimization, and their optimization.

The acquisition functions take a fitted model, posterior samples from
:func:`~mmbo.nn.posterior_samples`, and candidate inputs. They estimate
their value by Monte Carlo over the posterior samples of the model's
mean function. All assume the objective is to be **minimized**.

* Expected improvement: :func:`expected_improvement`,
  :func:`expected_improvement_softplus` and
  :func:`expected_improvement_softplus_batch`.
* Probability of improvement: :func:`probability_improvement`,
  :func:`probability_improvement_sigmoid` and
  :func:`probability_improvement_sigmoid_batch`.
* Lower confidence bound: :func:`lcb`.

The ``softplus`` and ``sigmoid`` variants are smooth, which helps
gradient-based optimization. The ``_batch`` variants use
:func:`~mmbo.nn.predictor_batch`.

:func:`select_next_point` maximizes an acquisition function over a box
to choose the next input to evaluate, and :func:`rect_sample` draws its
starting points.

Examples
--------
>>> objective = lambda X: expected_improvement_softplus(
...     model, samples, X, Y_train.min())
>>> X_next = select_next_point(objective, 10, low_lim, high_lim,
...                            num_raw_samples = 1000)
"""
import warnings

import torch
import botorch
from .nn import predictor, predictor_batch


def expected_improvement(model, posterior_samples, X_test, current_min):
    """Monte Carlo expected improvement, for minimization.

    Estimates the expected improvement of the model's mean function over
    ``current_min``::

        EI(x) = E[max(current_min - mu(x), 0)]

    by averaging over posterior samples. Larger values mark inputs more
    likely to improve on ``current_min``, by a larger amount. For
    :class:`~mmbo.nn.LayeredRegBNN`, ``mu`` is the main modality's mean
    function.

    The ``max(., 0)`` has zero gradient wherever no sample improves on
    ``current_min``, which can stall gradient-based optimization of the
    acquisition function. :func:`expected_improvement_softplus` is a smooth
    alternative.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Extra leading
        batch dimensions are allowed.
    current_min : float or torch.Tensor
        Value to improve on, usually the smallest observed output. Must
        broadcast against outputs of shape ``(n_test, n_out)``.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The estimated expected improvement at each input.

    See Also
    --------
    expected_improvement_softplus : Smooth version.
    expected_improvement_softplus_batch : Smooth, batched version.
    """
    pred = predictor(model, posterior_samples)
    Y_samples = pred(X_test)
    return (current_min - Y_samples).clamp(min=0).mean(dim=0)

def expected_improvement_softplus(model, posterior_samples, X_test, current_min):
    """Smoothed Monte Carlo expected improvement, for minimization.

    Like :func:`expected_improvement`, but with ``max(., 0)`` replaced by
    ``softplus``::

        EI_softplus(x) = E[softplus(current_min - mu(x))]

    ``softplus(z) = log(1 + exp(z))`` is a smooth upper bound on
    ``max(z, 0)``, so the result is always positive and has a nonzero
    gradient everywhere, which helps gradient-based optimization. The
    values are shifted up relative to the true expected improvement, most
    noticeably where ``current_min - mu(x)`` is near zero. This is applied
    on the original output scale, without rescaling.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Extra leading
        batch dimensions are allowed.
    current_min : float or torch.Tensor
        Value to improve on, usually the smallest observed output. Must
        broadcast against outputs of shape ``(n_test, n_out)``.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The smoothed expected improvement at each input.

    See Also
    --------
    expected_improvement : Unsmoothed version.
    expected_improvement_softplus_batch : Batched version.
    """
    pred = predictor(model, posterior_samples)
    Y_samples = pred(X_test)
    return torch.nn.functional.softplus(current_min - Y_samples).mean(dim=0)

def expected_improvement_softplus_batch(model, posterior_samples, X_test, current_min):
    """Smoothed Monte Carlo expected improvement, using the batched predictor.

    Gives the same values as :func:`expected_improvement_softplus`, but
    uses :func:`~mmbo.nn.predictor_batch` instead of looping over posterior
    samples, which is much faster for many samples.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Must be
        2-dimensional.
    current_min : float or torch.Tensor
        Value to improve on, usually the smallest observed output. Must
        broadcast against outputs of shape ``(n_test, n_out)``.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The smoothed expected improvement at each input.

    See Also
    --------
    expected_improvement_softplus : Unbatched version.
    """
    pred = predictor_batch(model, posterior_samples)
    Y_samples = pred(X_test)
    return torch.nn.functional.softplus(current_min - Y_samples).mean(dim=0)

def lcb(model, posterior_samples, X_test, quantile=0.05):
    """Lower confidence bound of the mean function.

    Estimates the ``quantile``-level quantile of the model's mean function
    at each input from the posterior samples. Small values mark inputs
    that are either predicted to be small or have high uncertainty, so for
    minimization this is **minimized**, unlike the other acquisition
    functions in this module. Negate it before passing it to
    :func:`select_next_point`, which maximizes its objective. For
    :class:`~mmbo.nn.LayeredRegBNN`, the mean function is that of the main
    modality.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Extra leading
        batch dimensions are allowed.
    quantile : float, default 0.05
        Quantile of the posterior distribution of the mean function to
        return. Smaller values favour exploration.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The estimated quantile at each input.

    See Also
    --------
    expected_improvement : Expected improvement.
    probability_improvement : Probability of improvement.
    """
    pred = predictor(model, posterior_samples)
    Y_samples = pred(X_test)
    return Y_samples.quantile(quantile, dim=0)

def probability_improvement(model, posterior_samples, X_test, current_min):
    """Monte Carlo probability of improvement, for minimization.

    Estimates the posterior probability that the model's mean function is
    below ``current_min``::

        PI(x) = P(mu(x) < current_min)

    as the fraction of posterior samples that improve on ``current_min``.
    For :class:`~mmbo.nn.LayeredRegBNN`, ``mu`` is the main modality's mean
    function.

    The result is piecewise constant in ``X_test``, so its gradient is zero
    almost everywhere and it cannot be optimized by gradient.
    :func:`probability_improvement_sigmoid` is a smooth alternative.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Extra leading
        batch dimensions are allowed.
    current_min : float or torch.Tensor
        Value to improve on, usually the smallest observed output. Must
        broadcast against outputs of shape ``(n_test, n_out)``.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The estimated probability of improvement at each input.

    See Also
    --------
    probability_improvement_sigmoid : Smooth version.
    probability_improvement_sigmoid_batch : Smooth, batched version.
    """
    pred = predictor(model, posterior_samples)
    Y_samples = pred(X_test)
    return ((current_min - Y_samples > 0) * 1.0).mean(dim=0)

def probability_improvement_sigmoid(model, posterior_samples, X_test, current_min):
    """Smoothed Monte Carlo probability of improvement, for minimization.

    Like :func:`probability_improvement`, but with the indicator of
    improvement replaced by a sigmoid::

        PI_sigmoid(x) = E[sigmoid(current_min - mu(x))]

    The result is smooth, with a nonzero gradient everywhere, which helps
    gradient-based optimization. The sigmoid is applied to
    ``current_min - mu(x)`` on the original output scale, without any
    rescaling, so how closely it approximates the indicator depends on the
    scale of the outputs.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Extra leading
        batch dimensions are allowed.
    current_min : float or torch.Tensor
        Value to improve on, usually the smallest observed output. Must
        broadcast against outputs of shape ``(n_test, n_out)``.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The smoothed probability of improvement at each input.

    See Also
    --------
    probability_improvement : Unsmoothed version.
    probability_improvement_sigmoid_batch : Batched version.
    """
    pred = predictor(model, posterior_samples)
    Y_samples = pred(X_test)
    return torch.nn.functional.sigmoid(current_min - Y_samples).mean(dim=0)

def probability_improvement_sigmoid_batch(model, posterior_samples, X_test, current_min):
    """Smoothed Monte Carlo probability of improvement, using the batched predictor.

    Gives the same values as :func:`probability_improvement_sigmoid`, but
    uses :func:`~mmbo.nn.predictor_batch` instead of looping over posterior
    samples, which is much faster for many samples.

    Parameters
    ----------
    model : RegBNN or LayeredRegBNN
        The fitted model.
    posterior_samples : dict of str to torch.Tensor
        Samples returned by :func:`~mmbo.nn.posterior_samples`.
    X_test : torch.Tensor of shape (n_test, n_feat)
        Inputs at which to evaluate the acquisition function. Must be
        2-dimensional.
    current_min : float or torch.Tensor
        Value to improve on, usually the smallest observed output. Must
        broadcast against outputs of shape ``(n_test, n_out)``.

    Returns
    -------
    torch.Tensor of shape (n_test, n_out)
        The smoothed probability of improvement at each input.

    See Also
    --------
    probability_improvement_sigmoid : Unbatched version.
    """
    pred = predictor_batch(model, posterior_samples)
    Y_samples = pred(X_test)
    return torch.nn.functional.sigmoid(current_min - Y_samples).mean(dim=0)

def rect_sample(n: int, low_lim: torch.Tensor, high_lim: torch.Tensor) -> torch.Tensor:
    """Draw points uniformly at random from a box.

    Parameters
    ----------
    n : int
        Number of points to draw.
    low_lim, high_lim : torch.Tensor of shape (n_feat,)
        Lower and upper limits of the box in each dimension.

    Returns
    -------
    torch.Tensor of shape (n, n_feat)
        The sampled points.
    """
    assert low_lim.shape == high_lim.shape
    return torch.rand((n, *low_lim.shape)) * (high_lim - low_lim) + low_lim

def select_next_point(objective, num_candidates, low_lim, high_lim, num_raw_samples=None, initial_samples=None):
    """Find the input that maximizes an acquisition function within a box.

    Evaluates ``objective`` at a set of starting points, keeps the
    ``num_candidates`` best, and refines each with a bounded gradient-based
    optimizer (SLSQP, via :func:`botorch.gen_candidates_scipy`). Returns the
    best of the refined points.

    ``objective`` is **maximized**. The expected improvement and
    probability of improvement functions in this module can be used
    directly, after fixing their other arguments, but :func:`lcb` must be
    negated.

    Parameters
    ----------
    objective : callable
        Function taking inputs of shape ``(n, n_feat)`` and returning one
        value per input, of shape ``(n,)`` or ``(n, 1)``. It must be
        differentiable with respect to its input. botorch also calls it with
        a leading batch dimension, ``(1, num_candidates, n_feat)``, so the
        ``_batch`` acquisition functions, which require 2-dimensional
        inputs, cannot be used here.
    num_candidates : int
        Number of starting points to refine with the optimizer.
    low_lim, high_lim : torch.Tensor of shape (n_feat,)
        Lower and upper limits of the search box in each dimension.
    num_raw_samples : int, optional
        Number of starting points to draw uniformly from the box with
        :func:`rect_sample`. Ignored, with a warning, if ``initial_samples``
        is given.
    initial_samples : torch.Tensor of shape (n, n_feat), optional
        Starting points to use instead of random ones. One of
        ``num_raw_samples`` and ``initial_samples`` is required.

    Returns
    -------
    torch.Tensor of shape (1, n_feat)
        The best point found.

    Raises
    ------
    ValueError
        If neither ``num_raw_samples`` nor ``initial_samples`` is given.

    Examples
    --------
    >>> samples = posterior_samples(guide, params, 1000,
    ...                             X_train = X_train, Y_train = Y_train)
    >>> objective = lambda X: expected_improvement_softplus(
    ...     model, samples, X, Y_train.min())
    >>> X_next = select_next_point(objective, 10, low_lim, high_lim,
    ...                            num_raw_samples = 1000)
    """
    if num_raw_samples is None and initial_samples is None:
        raise ValueError("Must supply either num_raw_samples or initial_samples")
    if num_raw_samples is not None and initial_samples is not None:
        warnings.warn("num_raw_samples is ignored if initial_samples is given")
    if initial_samples is None:
        initial_samples = rect_sample(num_raw_samples, low_lim, high_lim)
    # Select the top 'num_candidates' of the initial samples to use as starting points
    raw_objective = objective(initial_samples)
    _,bestidx = torch.topk(raw_objective.squeeze(), num_candidates)
    candidates = initial_samples[bestidx]
    # Use the botorch SLSQP optimizer and select the best final position
    final_samples,final_objective = botorch.gen_candidates_scipy(candidates, objective, low_lim, high_lim, options={"method":"SLSQP"})
    _,finalidx = torch.topk(final_objective.squeeze(), 1)
    return final_samples[finalidx]