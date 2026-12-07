import numpy as np
from collections.abc import Callable, Sequence
from typing import Any, Literal
from clypto.optimizer.native.utils import validator as validator

Sense = Literal["min", "max"]

class RunState:
    """Read-only snapshot of a run, handed to every stop criterion after each epoch."""
    @property
    def epoch(self) -> int: ...
    @property
    def n_evals(self) -> int: ...
    @property
    def elapsed(self) -> float: ...
    @property
    def sense(self) -> Sense: ...
    @property
    def stalled_epochs(self) -> int: ...
    @property
    def best_fitness(self) -> float: ...
    @property
    def best_solution(self) -> np.ndarray: ...
    @property
    def history(self) -> tuple[float, ...]: ...
    def fitness_ago(self, k: int) -> float | None: ...
    def is_better(self, a: float, b: float) -> bool: ...

class StopCriterion:
    """Base class of a stop criterion: implement ``should_stop(state) -> bool``; ``reset()`` and ``message`` are optional."""
    name: str
    message: str | None
    def reset(self) -> None: ...
    def should_stop(self, state: RunState) -> bool: ...
    def __or__(self, other: StopCriterion | Callable[[RunState], bool]) -> StopCriterion: ...
    def __and__(self, other: StopCriterion | Callable[[RunState], bool]) -> StopCriterion: ...
    def __ror__(self, other: StopCriterion | Callable[[RunState], bool]) -> StopCriterion: ...
    def __rand__(self, other: StopCriterion | Callable[[RunState], bool]) -> StopCriterion: ...

class MaxEpochs(StopCriterion):
    n: int
    def __init__(self, n: int | float) -> None: ...

class MaxEvals(StopCriterion):
    n: int
    def __init__(self, n: int | float) -> None: ...

class MaxTime(StopCriterion):
    seconds: float
    def __init__(self, seconds: float) -> None: ...

class EarlyStop(StopCriterion):
    epochs: int
    def __init__(self, epochs: int | float) -> None: ...

class TargetFitness(StopCriterion):
    value: float
    def __init__(self, value: float) -> None: ...

class RelativeStagnation(StopCriterion):
    epochs: int
    rel_tol: float
    def __init__(self, epochs: int | float, rel_tol: float = 1e-3) -> None: ...

StopLike = StopCriterion | Callable[[RunState], bool]

class Termination:
    '''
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
    '''
    max_epoch: int | None
    max_fe: int | None
    max_time: float | None
    max_early_stop: int | None
    epsilon: float
    criteria: tuple[StopCriterion, ...]
    name: str
    message: str
    log_to: Any
    log_file: Any
    start_epoch: int
    start_fe: int
    start_time: float
    start_threshold: int
    def __init__(
        self,
        max_epoch: int | float | None = None,
        max_fe: int | float | None = None,
        max_time: float | None = None,
        max_early_stop: int | float | None = None,
        epsilon: float = 1e-10,
        criteria: Sequence[StopLike] | None = None,
        **kwargs: Any,
    ) -> None: ...
    @classmethod
    def coerce(cls, termination: Termination | dict[str, Any] | Sequence[StopLike] | StopLike | None) -> Termination | None: ...
    def check_epoch_cap(self, epoch: int) -> None: ...
    def get_name(self) -> str: ...
    def set_start_values(self, start_epoch: int, start_fe: int, start_time: float, start_threshold: int) -> None: ...
    def update(self, epoch: int, n_evals: int, now: float, best: Any, sense: Sense) -> bool: ...
    def should_terminate(self, current_epoch: int, current_fe: int, current_time: float, current_threshold: int) -> bool: ...
