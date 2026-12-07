#!/usr/bin/env python
# Created by "Thieu" at 22:23, 17/03/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import warnings

import numpy as np

from clypto.optimizer.native.utils import validator

_ALLOWED = ("max_epoch", "max_fe", "max_time", "max_early_stop", "epsilon", "criteria")


def _check(dtype, value, bound, name):
    """``validator`` with ValueError instead of TypeError, and no silent truncation of 10.5 to 10."""
    if dtype is int and isinstance(value, float) and not value.is_integer():
        raise ValueError(f"'{name}' should be an integer, got {value!r}.")
    try:
        return validator(dtype, value, bound, name)
    except TypeError as exc:
        raise ValueError(str(exc)) from None


class RunState:
    """Read-only snapshot of a run, handed to every stop criterion after each epoch.

    ``epoch`` (1-based), ``n_evals`` (objective evaluations so far), ``elapsed`` (seconds since ``solve()`` started),
    ``best_fitness`` / ``best_solution`` (best ever found; ``best_solution`` is a copy made on access), ``sense`` (``"min"`` or ``"max"``),
    ``history`` (best fitness after each epoch, a tuple made on access), ``stalled_epochs`` (consecutive epochs in which the best fitness
    changed by no more than the Termination's ``epsilon``). ``fitness_ago(k)`` is the best fitness ``k`` epochs before this one (``None`` if
    the run is shorter) and ``is_better(a, b)`` compares two fitness values according to ``sense``.
    """

    __slots__ = ("_epoch", "_n_evals", "_elapsed", "_best", "_sense", "_history", "_stalled")

    def __init__(self, epoch, n_evals, elapsed, best, sense, history, stalled_epochs):
        self._epoch = epoch
        self._n_evals = n_evals
        self._elapsed = elapsed
        self._best = best
        self._sense = sense
        self._history = history
        self._stalled = stalled_epochs

    epoch = property(lambda self: self._epoch)
    n_evals = property(lambda self: self._n_evals)
    elapsed = property(lambda self: self._elapsed)
    sense = property(lambda self: self._sense)
    stalled_epochs = property(lambda self: self._stalled)
    best_fitness = property(lambda self: self._best.fitness)
    best_solution = property(lambda self: np.array(self._best.solution, copy=True))
    history = property(lambda self: tuple(self._history))

    def fitness_ago(self, k):
        idx = len(self._history) - 1 - k
        return self._history[idx] if 0 <= idx else None

    def is_better(self, a, b):
        return a < b if self._sense == "min" else a > b


class StopCriterion:
    """Base class of a stop criterion. Subclass it and implement ``should_stop``; ``reset`` and ``message`` are optional.

    ``should_stop(state)`` is called once after every epoch and must return a bool (True stops the run). ``reset()`` is called at the start
    of every ``solve()``, so a criterion that keeps state (counters, ...) can be reused. ``message`` is stored in ``termination.message``
    when this criterion stops the run. Criteria combine with ``a | b`` (any of them) and ``a & b`` (all of them).
    """

    name = "custom"
    message = None

    def reset(self):
        pass

    def should_stop(self, state):
        raise NotImplementedError(f"{type(self).__name__} must implement should_stop(state).")

    def __or__(self, other):
        return _Combined((self, _as_criterion(other)), any_of=True)

    def __and__(self, other):
        return _Combined((self, _as_criterion(other)), any_of=False)

    def __ror__(self, other):
        return _Combined((_as_criterion(other), self), any_of=True)

    def __rand__(self, other):
        return _Combined((_as_criterion(other), self), any_of=False)


class _Callable(StopCriterion):
    def __init__(self, fn):
        self.fn = fn
        self.name = getattr(fn, "__name__", "custom")

    def should_stop(self, state):
        return self.fn(state)


def _as_criterion(item):
    if isinstance(item, StopCriterion):
        return item
    if callable(item):
        return _Callable(item)
    raise ValueError(f"A stop criterion must be a StopCriterion or a callable f(state) -> bool, got {type(item).__name__}.")


def _truth(result, criterion):
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    raise TypeError(f"stop criterion '{criterion.name}' must return a bool, got {type(result).__name__}.")


def _message(criterion):
    return criterion.message or f"Stopping criterion '{criterion.name}' occurred. End program!"


class _Combined(StopCriterion):
    """``a | b`` (any) or ``a & b`` (all). Every child is evaluated each epoch so stateful children keep counting."""

    def __init__(self, children, any_of):
        self.children = children
        self.any_of = any_of
        self.name = (" | " if any_of else " & ").join(c.name for c in children)

    def reset(self):
        for child in self.children:
            child.reset()

    def should_stop(self, state):
        fired = [c for c in self.children if _truth(c.should_stop(state), c)]
        if (len(fired) > 0) if self.any_of else (len(fired) == len(self.children)):
            self.message = "; ".join(_message(c) for c in fired)
            return True
        return False


class MaxEpochs(StopCriterion):
    """MG: stop after ``n`` epochs (integer in [1, 10000000])."""

    name = "MG"
    message = "Stopping criterion with maximum number of epochs/generations/iterations (MG) occurred. End program!"

    def __init__(self, n):
        self.n = _check(int, n, [1, 10000000], "max_epoch")

    def should_stop(self, state):
        return state.epoch >= self.n


class MaxEvals(StopCriterion):
    """FE: stop once the problem has been evaluated ``n`` times (integer in [10, 1000000000])."""

    name = "FE"
    message = "Stopping criterion with maximum number of function evaluations (FE) occurred. End program!"

    def __init__(self, n):
        self.n = _check(int, n, [10, 1000000000], "max_fe")

    def should_stop(self, state):
        return state.n_evals >= self.n


class MaxTime(StopCriterion):
    """TB: stop after ``seconds`` of wall-clock time since ``solve()`` started (float in [0.1, 1000000])."""

    name = "TB"
    message = "Stopping criterion with maximum running time/time bound (TB) (seconds) occurred. End program!"

    def __init__(self, seconds):
        self.seconds = _check(float, seconds, [0.1, 1000000], "max_time")

    def should_stop(self, state):
        return state.elapsed >= self.seconds


class EarlyStop(StopCriterion):
    """ES: stop after ``epochs`` consecutive epochs without the best fitness changing by more than ``Termination.epsilon``."""

    name = "ES"
    message = "Stopping criterion with early stopping (ES) (fitness-based) occurred. End program!"

    def __init__(self, epochs):
        self.epochs = _check(int, epochs, [1, 100000], "max_early_stop")

    def should_stop(self, state):
        return state.stalled_epochs >= self.epochs


class TargetFitness(StopCriterion):
    """Stop once the best fitness reaches ``value`` (``<=`` for ``sense="min"``, ``>=`` for ``"max"``)."""

    name = "TargetFitness"

    def __init__(self, value):
        self.value = _check(float, value, None, "value")

    def should_stop(self, state):
        best = state.best_fitness
        return best <= self.value if state.sense == "min" else best >= self.value

    @property
    def message(self):
        return f"Stopping criterion with target fitness {self.value} (TargetFitness) occurred. End program!"


class RelativeStagnation(StopCriterion):
    """Stop when, over the last ``epochs`` epochs, the best fitness improved by no more than ``rel_tol`` relative to its earlier value."""

    name = "RelativeStagnation"

    def __init__(self, epochs, rel_tol=1e-3):
        self.epochs = _check(int, epochs, [1, 100000], "epochs")
        self.rel_tol = _check(float, rel_tol, [0, 1], "rel_tol")

    def should_stop(self, state):
        old = state.fitness_ago(self.epochs)
        if old is None:
            return False
        return abs(state.best_fitness - old) <= self.rel_tol * max(abs(old), 1e-300)


class Termination:
    """
    Define custom single/multiple Stopping Conditions (termination criteria) for the Optimizer.

    Notes
    ~~~~~
    + By default, the stopping condition in the Optimizer class is based on the maximum number of generations (``epoch``).
    + Using this class adds earlier stopping conditions. ``epoch`` stays a hard cap: a ``max_epoch`` larger than the optimizer's ``epoch``
      never fires (``solve()`` emits a ``UserWarning``).
    + If multiple stopping conditions are specified, the first one that occurs is used. They are checked after every epoch, in the
      order MG, FE, TB, ES, so FE and TB can overshoot their limit by up to one epoch.

    + There are four types of termination criteria: MG, FE, TB, and ES.
        + MG: Maximum Generations / Epochs / Iterations
        + FE: Maximum Number of Function Evaluations
        + TB: Time Bound - If you want your algorithm to run for a fixed amount of time (e.g., K seconds), especially when comparing different algorithms.
        + ES: Early Stopping - stop when the global best fitness has changed by no more than ``epsilon`` for K consecutive epochs.

    + Parameters, set to None the ones you do not want (``criteria`` takes a list of custom criteria). At least one criterion is required;
      an invalid value or an unknown option raises ValueError.
        + max_epoch (int): MG, integer in [1, 10000000].
        + max_fe (int): FE, integer in [10, 1000000000].
        + max_time (float): TB, seconds, in [0.1, 1000000].
        + max_early_stop (int): ES, number of epochs, integer in [1, 100000].
        + epsilon (float): ES tolerance in [0, 1] (default 1e-10).
    + Integral floats (``10.0``) are accepted for the integer parameters; ``10.5`` is not. Booleans and strings are rejected.

    + Custom criteria: pass ``criteria=[...]`` (or a list / a single criterion / a callable as ``solve(termination=...)``). Each item is a
      ``StopCriterion`` subclass instance or any callable ``f(state) -> bool``, called after every epoch with a read-only ``RunState``.
      They run after the four built-in ones, in the given order; the first one that returns True stops the run.

    Examples
    ~~~~~~~~
    >>> from clypto.native.collection.swarm_based import PSO
    >>> import numpy as np
    >>> from clypto import NumberBounds
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> p1 = {
    >>>     "bounds": NumberBounds(float, low=(-10.,) * 30, up=(10.,) * 30, name="C-params"),
    >>>     "sense": "min",
    >>>     "obj_func": objective_function,
    >>>     "name": "Test Function"
    >>> }
    >>>
    >>> term_dict = {
    >>>     "max_epoch": 1000,
    >>>     "max_fe": 100000,  # 100000 number of function evaluation
    >>>     "max_time": 10,     # 10 seconds to run the program
    >>>     "max_early_stop": 15    # 15 epochs if the best fitness is not getting better we stop the program
    >>> }
    >>> model1 = PSO.OriginalPSO(epoch=1000, pop_size=50)
    >>> model1.solve(p1, termination=term_dict)
    """

    def __init__(self, max_epoch=None, max_fe=None, max_time=None, max_early_stop=None, epsilon=1e-10, criteria=None, **kwargs):
        if kwargs:
            raise ValueError(f"Unknown termination option(s) {sorted(kwargs)}; valid options: {list(_ALLOWED)}.")
        if criteria is not None and not isinstance(criteria, (list, tuple)):
            raise ValueError(f"'criteria' should be a list or tuple of stop criteria, got {type(criteria).__name__}.")
        custom = [_as_criterion(item) for item in (criteria or ())]
        if max_epoch is None and max_fe is None and max_time is None and max_early_stop is None and not custom:
            raise ValueError(
                "Please set at least one stopping condition with parameter 'max_epoch' or 'max_fe' or 'max_time' or 'max_early_stop' or 'criteria'"
            )
        builtin = []
        self.max_epoch = self.max_fe = self.max_time = self.max_early_stop = None
        if max_epoch is not None:
            builtin.append(MaxEpochs(max_epoch))
            self.max_epoch = builtin[-1].n
        if max_fe is not None:
            builtin.append(MaxEvals(max_fe))
            self.max_fe = builtin[-1].n
        if max_time is not None:
            builtin.append(MaxTime(max_time))
            self.max_time = builtin[-1].seconds
        if max_early_stop is not None:
            builtin.append(EarlyStop(max_early_stop))
            self.max_early_stop = builtin[-1].epochs
        self.epsilon = _check(float, epsilon, [0, 1], "epsilon")
        self.criteria = tuple(custom)
        self._criteria = tuple(builtin) + self.criteria  # evaluation order: MG, FE, TB, ES, then the custom ones
        self.name, self.message, self.log_to, self.log_file = "Termination", "", None, None
        self.start_epoch, self.start_fe, self.start_time, self.start_threshold = 0, 0, 0.0, 0
        self._history = []
        self._stalled = 0

    @classmethod
    def coerce(cls, termination):
        """The Termination for what ``solve(termination=...)`` accepts: None, a Termination, a dict of its options, a criterion,
        a callable ``f(state) -> bool`` or a list/tuple of criteria."""
        if termination is None or isinstance(termination, cls):
            return termination
        if isinstance(termination, dict):
            return cls(**termination)
        if isinstance(termination, (list, tuple)):
            return cls(criteria=termination)
        if isinstance(termination, StopCriterion) or callable(termination):
            return cls(criteria=[termination])
        raise ValueError("Termination needs to be a dict, a list of criteria, a criterion/callable or an instance of Termination class.")

    def check_epoch_cap(self, epoch):
        """Warn when ``max_epoch`` can never fire because the optimizer's own ``epoch`` is smaller (``epoch`` is the hard cap)."""
        if self.max_epoch is not None and self.max_epoch > epoch:
            warnings.warn(
                f"max_epoch={self.max_epoch} exceeds the optimizer's epoch={epoch}: the run stops after {epoch} epochs.",
                UserWarning,
                stacklevel=3,
            )

    def get_name(self):
        return self.name

    def set_start_values(self, start_epoch, start_fe, start_time, start_threshold):
        """Called by ``solve()`` before the run: records the start and clears the per-run state of this object and its criteria."""
        self.start_epoch = start_epoch
        self.start_fe = start_fe
        self.start_time = start_time
        self.start_threshold = start_threshold
        self._history = []
        self._stalled = 0
        self.message = ""
        for criterion in self._criteria:
            criterion.reset()

    def update(self, epoch, n_evals, now, best, sense):
        """Called by ``solve()`` after every epoch with the best agent so far; True means stop (the reason is in ``message``)."""
        fit = best.fitness
        if self._history and abs(fit - self._history[-1]) <= self.epsilon:
            self._stalled += 1
        else:
            self._stalled = 0
        self._history.append(fit)
        state = RunState(epoch, n_evals, now - self.start_time, best, sense, self._history, self._stalled)
        for criterion in self._criteria:
            if _truth(criterion.should_stop(state), criterion):
                self.message = _message(criterion)
                return True
        return False

    def should_terminate(self, current_epoch, current_fe, current_time, current_threshold):
        """Built-in criteria only, from raw counters (kept for callers that drive Termination themselves; ``solve()`` uses ``update``)."""
        if self.max_epoch is not None and current_epoch >= self.max_epoch:
            self.message = MaxEpochs.message
            return True
        if self.max_fe is not None and current_fe >= self.max_fe:
            self.message = MaxEvals.message
            return True
        if self.max_time is not None and current_time - self.start_time >= self.max_time:
            self.message = MaxTime.message
            return True
        if self.max_early_stop is not None and current_threshold >= self.max_early_stop:
            self.message = EarlyStop.message
            return True
        return False
