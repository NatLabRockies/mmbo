"""Training of models by stochastic variational inference.

Provides :func:`do_svi`, which runs Pyro's SVI with a stopping rule based
on the trend of the loss. Each call uses its own parameter store scope.
"""
import statistics
import scipy.stats as stats
import copy
import datetime

import torch
import pyro

def do_svi(svi, *args, check_interval=1000, min_iter = 0, max_nonimproved = 3, params = None, **kwargs):
    """Run stochastic variational inference until the loss stops decreasing.

    Repeatedly calls ``svi.step`` inside a dedicated Pyro parameter store
    scope. Every ``check_interval`` steps, the losses from the most recent
    ``check_interval`` steps are averaged and regressed linearly on the step
    number. If a one-sided test finds no significant downward slope
    (p-value > 0.1), the check counts as non-improving; otherwise the count
    resets. Training stops after ``max_nonimproved`` consecutive
    non-improving checks, provided at least ``min_iter`` steps have run.

    A progress line is printed at each check, showing the mean loss over
    the window (+/- 2 standard deviations), the fitted slope per 1000 steps
    (+/- 2 standard errors), and the p-value. A trailing ``+`` marks a new
    best window, and each ``*`` counts one consecutive non-improving check.

    Parameters
    ----------
    svi : pyro.infer.SVI
        The SVI object to train, combining a model, guide, optimizer and loss.
    *args
        Positional arguments passed on to ``svi.step``.
    check_interval : int, default 1000
        Number of steps between convergence checks. Also the size of the
        window of losses used at each check.
    min_iter : int, default 0
        Minimum number of steps to run before training may stop.
    max_nonimproved : int, default 3
        Number of consecutive checks without a significant decrease in the
        loss after which training stops.
    params : dict, optional
        A parameter store state returned by an earlier call to ``do_svi``,
        to continue training from (e.g. with a smaller learning rate). If
        omitted, training starts in a new, empty parameter store scope, so
        several models can be trained in the same session without their
        parameters colliding.

        **This dict is modified in place.** Training updates the parameters
        it holds at every step, so after the call it contains the final
        parameters of this run, not the ones it held before. To keep an
        earlier set of parameters, pass a copy, e.g.
        ``do_svi(svi, params = copy.deepcopy(params), ...)``.
    **kwargs
        Keyword arguments passed on to ``svi.step``, and from there to the
        model and guide. This is how the training data is supplied: e.g.
        ``X_train`` and ``Y_train`` for :class:`~mmbo.nn.RegBNN`, or
        ``X_train_main``, ``Y_train_main``, ``X_train_aux`` and
        ``Y_train_aux`` for :class:`~mmbo.nn.LayeredRegBNN`. Model options
        such as ``sample_missing`` are passed the same way.

    Returns
    -------
    best_params : dict
        A separate copy of the parameter store state at the end of the
        window with the lowest mean loss. Pass it to
        :func:`~mmbo.nn.posterior_samples`, or back to ``do_svi`` as
        ``params``.
    losses : list of float
        The loss at every step.

    Examples
    --------
    >>> adam = pyro.optim.Adam({"lr": 0.001})
    >>> svi = pyro.infer.SVI(model, guide, adam, pyro.infer.Trace_ELBO())
    >>> params, losses = do_svi(svi, X_train = X, Y_train = Y)
    """
    losses = []
    current_loss = 0
    nonimproved = 0
    best_loss = torch.inf
    if params is None:
        with pyro.get_param_store().scope() as params:
            pass
    best_params = copy.deepcopy(params)
    print("{} - Start".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    while (len(losses) < min_iter) or (nonimproved < max_nonimproved):
        with pyro.get_param_store().scope(params):
            loss = svi.step(*args, **kwargs)
        losses.append(loss)
        if len(losses) >= check_interval and len(losses) % check_interval == 0:
            current_loss = statistics.mean(losses[-check_interval:])
            if current_loss < best_loss:
                best_loss = current_loss
                best_params = copy.deepcopy(params)
                params_updated = True
            else:
                params_updated = False
            current_loss_std = statistics.stdev(losses[-check_interval:])
            reg = stats.linregress(range(check_interval), losses[-check_interval:], alternative = "less")
            if reg.pvalue > 0.1:
                nonimproved += 1
            else:
                nonimproved = 0
            print("{} - Step {}, Elbo loss: {:.1f} +/- {:.1f} (slope = {:.3f} +/- {:.3f} loss/k-iter, p-value = {:.3f}){} {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), len(losses), current_loss, 2 * current_loss_std, 1000*reg.slope, 1000*2*reg.stderr, reg.pvalue, ' +'*params_updated, '*'*nonimproved))
    return best_params, losses