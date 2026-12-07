#!/usr/bin/env python
# Created by "Thieu" at 07:57, 16/03/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import warnings

import numpy as np
import pytest

import clypto as cy
from clypto import Termination
from clypto.native.collection.swarm_based import PSO

BOUNDS = cy.NumberBounds(float, low=(-5.0,) * 3, up=(5.0,) * 3)
POP = 10

# name -> (smallest valid, largest valid)
LIMITS = {
    "max_epoch": (1, 10_000_000),
    "max_fe": (10, 1_000_000_000),
    "max_time": (0.1, 1_000_000.0),
    "max_early_stop": (1, 100_000),
}
BAD_TYPES = ["FA", [1, 2], (0.3, 2), True, float("nan")]


@pytest.mark.parametrize("name", LIMITS)
def test_limits_are_inclusive(name):
    low, high = LIMITS[name]
    assert getattr(Termination(**{name: low}), name) == low
    assert getattr(Termination(**{name: high}), name) == high


@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("scale", [0.5, 1.5])
def test_out_of_range(name, scale):
    low, high = LIMITS[name]
    value = low - 1 if scale < 1 else high + 1
    if name == "max_time":
        value = 0.05 if scale < 1 else high * 2
    with pytest.raises(ValueError, match=name):
        Termination(**{name: value})


@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("value", BAD_TYPES + [-1, 0])
def test_bad_values(name, value):
    with pytest.raises(ValueError, match=name):
        Termination(**{name: value})


def test_integer_parameters_reject_fractions_but_accept_integral_floats():
    for name in ("max_epoch", "max_fe", "max_early_stop"):
        with pytest.raises(ValueError, match=name):
            Termination(**{name: 10.5})
        assert getattr(Termination(**{name: 20.0}), name) == 20
    assert Termination(max_time=10).max_time == 10.0
    assert isinstance(Termination(max_time=10).max_time, float)


def test_at_least_one_criterion():
    with pytest.raises(ValueError, match="at least one"):
        Termination()
    with pytest.raises(ValueError, match="at least one"):
        Termination(epsilon=1e-3)


def test_unknown_options_are_rejected():
    with pytest.raises(ValueError, match="max_epochs"):
        Termination(max_epoch=5, max_epochs=6)
    with pytest.raises(ValueError, match="termination"):
        Termination(termination={"max_epoch": 5})
    with pytest.raises(ValueError, match="max_epochs"):
        PSO.OriginalPSO(epoch=5, pop_size=POP).solve(_problem(), termination={"max_epoch": 3, "max_epochs": 4}, seed=1)


def test_epsilon():
    assert Termination(max_early_stop=3).epsilon == 1e-10
    assert Termination(max_early_stop=3, epsilon=1e-3).epsilon == 1e-3
    assert Termination(max_early_stop=3, epsilon=0).epsilon == 0
    for bad in (-1e-3, 1.5, "x", None):
        with pytest.raises(ValueError, match="epsilon"):
            Termination(max_early_stop=3, epsilon=bad)


def test_should_terminate_without_start_values():
    term = Termination(max_time=0.1)
    assert term.should_terminate(1, 0, 0.05, 0) is False


def _problem():
    return {"bounds": BOUNDS, "obj_func": lambda x: float(np.sum(x**2)), "sense": "min"}


def _evals(term, epoch, seed=1):
    n = [0]

    def f(x):
        n[0] += 1
        return float(np.sum(x**2))

    model = PSO.OriginalPSO(epoch=epoch, pop_size=POP)
    model.solve({"bounds": BOUNDS, "obj_func": f, "sense": "min"}, termination=term, seed=seed)
    return n[0], model


def _per_epoch_baseline():
    """(evaluations spent before the loop, evaluations per epoch) measured with no termination."""
    n1, n2 = _evals(None, 1)[0], _evals(None, 2)[0]
    return n1 - (n2 - n1), n2 - n1


def _after(epochs):
    init, per_epoch = _per_epoch_baseline()
    return init + per_epoch * epochs


def test_default_runs_epoch_generations():
    assert _per_epoch_baseline()[1] == POP
    assert _evals(None, 6)[0] == _after(6)


def test_max_epoch_stops_early():
    n, model = _evals({"max_epoch": 7}, 1000)
    assert n == _after(7)
    assert "(MG)" in model.termination.message


def test_max_fe_stops_at_epoch_boundary():
    n, model = _evals({"max_fe": 100}, 1000)
    assert 100 <= n <= 100 + POP
    assert "(FE)" in model.termination.message


def test_max_time_stops():
    _, model = _evals({"max_time": 0.1}, 100_000)
    assert "(TB)" in model.termination.message


def test_early_stop_stops():
    _, model = _evals({"max_early_stop": 3}, 100_000)
    assert "(ES)" in model.termination.message


def test_first_criterion_wins():
    n, model = _evals({"max_epoch": 500, "max_fe": 100}, 1000)
    assert n <= 100 + POP and "(FE)" in model.termination.message
    n, model = _evals({"max_epoch": 5, "max_fe": 10_000}, 1000)
    assert n == _after(5) and "(MG)" in model.termination.message


def test_termination_object_and_dict_are_equivalent():
    assert _evals({"max_fe": 100}, 1000)[0] == _evals(Termination(max_fe=100), 1000)[0]


def test_max_epoch_above_epoch_warns_and_epoch_is_the_cap():
    with pytest.warns(UserWarning, match="max_epoch=50 exceeds the optimizer's epoch=5"):
        n, _ = _evals({"max_epoch": 50}, 5)
    assert n == _after(5)


def test_no_warning_when_max_epoch_fits():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _evals({"max_epoch": 5}, 5)
        _evals({"max_fe": 100}, 5)


@cy.optimizer
class _Idle:
    def evolve(self, epoch):
        pass


def test_decorated_optimizer_warns_too():
    with pytest.warns(UserWarning, match="max_epoch=50 exceeds the optimizer's epoch=3"):
        _Idle(epoch=3, pop_size=5).solve(_problem(), termination={"max_epoch": 50}, seed=1)


# --- custom criteria -------------------------------------------------------------------------------------------------------------------


class StopAtEpoch(cy.StopCriterion):
    name = "StopAtEpoch"

    def __init__(self, n):
        self.n = n
        self.resets = 0

    def reset(self):
        self.resets += 1

    def should_stop(self, state):
        return state.epoch >= self.n


def test_custom_class_criterion_stops_and_reports():
    crit = StopAtEpoch(4)
    n, model = _evals(Termination(criteria=[crit]), 1000)
    assert n == _after(4)
    assert "StopAtEpoch" in model.termination.message


def test_custom_criterion_is_reusable_across_solves():
    crit = StopAtEpoch(3)
    term = Termination(criteria=[crit])
    assert _evals(term, 100)[0] == _after(3)
    assert _evals(term, 100)[0] == _after(3)
    assert crit.resets == 2


@pytest.mark.parametrize("form", ["callable", "list", "criterion"])
def test_shortcut_forms(form):
    term = {
        "callable": lambda s: s.epoch >= 3,
        "list": [lambda s: s.epoch >= 3],
        "criterion": StopAtEpoch(3),
    }[form]
    assert _evals(term, 100)[0] == _after(3)


def test_state_is_read_only_and_complete():
    seen = []

    def rule(state):
        seen.append((state.epoch, state.n_evals, state.best_fitness, state.sense, state.stalled_epochs, state.history, state.elapsed))
        with pytest.raises(AttributeError):
            state.epoch = 99
        assert isinstance(state.best_solution, np.ndarray) and state.best_solution.shape == (3,)
        return state.epoch >= 4

    _evals(rule, 100)
    assert [s[0] for s in seen] == [1, 2, 3, 4]
    assert all(s[3] == "min" for s in seen)
    assert len(seen[-1][5]) == 4 and seen[-1][5][-1] == seen[-1][2]
    assert seen[-1][6] >= 0 and seen[-1][1] == POP * (4 + 1)  # problem.n_evals; the n_objs probe call is not counted


def test_custom_runs_after_builtins_and_builtin_message_wins_ties():
    n, model = _evals(Termination(max_epoch=3, criteria=[lambda s: s.epoch >= 3]), 100)
    assert "(MG)" in model.termination.message and n == _after(3)


def test_combinators():
    a, b = StopAtEpoch(3), StopAtEpoch(6)
    assert _evals(a | b, 100)[0] == _after(3)
    assert _evals(a & b, 100)[0] == _after(6)
    assert _evals(lambda s: s.epoch >= 2 and False, 4)[0] == _after(4)
    _, model = _evals(Termination(criteria=[a | StopAtEpoch(9)]), 100)
    assert "StopAtEpoch" in model.termination.message


def test_non_bool_result_is_a_type_error():
    with pytest.raises(TypeError, match="must return a bool"):
        _evals(lambda s: 1, 10)
    with pytest.raises(TypeError, match="must return a bool"):
        _evals(lambda s: None, 10)


def test_numpy_bool_is_accepted():
    assert _evals(lambda s: np.float64(s.epoch) >= 2, 10)[0] == _after(2)


def test_criterion_exceptions_propagate():
    def boom(state):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _evals(boom, 10)


def test_invalid_criteria_are_rejected():
    for bad in (42, "x", [42], {"max_epoch": 3, "criteria": 5}):
        with pytest.raises(ValueError):
            Termination.coerce(bad) if not isinstance(bad, dict) else Termination.coerce(bad)
    with pytest.raises(NotImplementedError):
        cy.StopCriterion().should_stop(None)


def test_target_fitness_min_and_max():
    n, model = _evals(cy.TargetFitness(1e9), 100)
    assert n == _after(1) and "TargetFitness" in model.termination.message
    n_max = [0]

    def f(x):
        n_max[0] += 1
        return float(-np.sum(x**2))

    model = PSO.OriginalPSO(epoch=1000, pop_size=POP)
    model.solve({"bounds": BOUNDS, "obj_func": f, "sense": "max"}, termination=cy.TargetFitness(-1e-3), seed=1)
    assert model.g_best.fitness >= -1e-3
    assert model.g_best.fitness == max(model.g_best.fitness, -1e-3) and n_max[0] < POP * 1001


def test_relative_stagnation():
    _, model = _evals(cy.RelativeStagnation(5, rel_tol=0.5), 100_000)
    assert "RelativeStagnation" in model.termination.message
    with pytest.raises(ValueError):
        cy.RelativeStagnation(0)


def test_builtin_classes_match_the_options():
    pairs = [
        ({"max_epoch": 7}, cy.MaxEpochs(7)),
        ({"max_fe": 100}, cy.MaxEvals(100)),
        ({"max_early_stop": 3}, cy.EarlyStop(3)),
    ]
    for opts, crit in pairs:
        assert _evals(opts, 1000)[0] == _evals(crit, 1000)[0]
    _, model = _evals(cy.MaxTime(0.1), 100_000)
    assert "(TB)" in model.termination.message


def test_custom_criterion_with_decorated_optimizer():
    seen = []
    _Idle(epoch=10, pop_size=5).solve(_problem(), termination=lambda s: seen.append(s.epoch) or s.epoch >= 3, seed=1)
    assert seen == [1, 2, 3]


def test_criteria_count_as_a_stopping_condition():
    assert Termination(criteria=[lambda s: True]).criteria
    with pytest.raises(ValueError, match="at least one"):
        Termination(criteria=[])
