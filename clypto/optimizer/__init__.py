"""Reusable Python API for writing optimizers (decorator-based) and the engine classes."""
# precompile must load before agents: agents.declaration imports
# precompile.decoration, whose package __init__ imports agents back.
from clypto.optimizer.precompile import Argument, DecoratedOptimizer, optimizer, problem
from clypto.optimizer.agents import Attribute, RuntimeAgent, agent
from clypto.optimizer.bounds import (
    BaseBounds,
    Bounds,
    NumberBounds,
    PermutationBounds,
    SequenceBounds,
    StringBounds,
    TransferBounds,
)
from clypto.optimizer.history import DefaultMetrics, Tracker, metrics
from clypto.optimizer.native.agent import Agent, duplicate_agent
from clypto.optimizer.native.legacy import LegacyOptimizer
from clypto.optimizer.native.population import (
    Population, correct_solution, empty_snapshot, opposite_solution, population, population_with_factory,
    reset_solution, snapshot,
)
from clypto.optimizer.native.problem import Problem
from clypto.optimizer.native.utils import validator
from clypto.optimizer.termination import (
    EarlyStop, MaxEpochs, MaxEvals, MaxTime, RelativeStagnation, RunState, StopCriterion, TargetFitness, Termination,
)

Optimizer = LegacyOptimizer

__all__ = [
    "Agent",
    "Argument",
    "Attribute",
    "BaseBounds",
    "Bounds",
    "DecoratedOptimizer",
    "DefaultMetrics",
    "LegacyOptimizer",
    "NumberBounds",
    "Optimizer",
    "PermutationBounds",
    "Population",
    "Problem",
    "RuntimeAgent",
    "SequenceBounds",
    "StringBounds",
    "Termination",
    "EarlyStop",
    "MaxEpochs",
    "MaxEvals",
    "MaxTime",
    "RelativeStagnation",
    "RunState",
    "StopCriterion",
    "TargetFitness",
    "TransferBounds",
    "Tracker",
    "agent",
    "correct_solution",
    "duplicate_agent",
    "empty_snapshot",
    "metrics",
    "opposite_solution",
    "optimizer",
    "population",
    "population_with_factory",
    "problem",
    "reset_solution",
    "snapshot",
    "validator",
]
