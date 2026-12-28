"""Reduce the drag of an airfoil at one or more fixed lifts, without losing thickness.

The search uses differential evolution. It keeps a group of shapes, mixes them to create new
ones and keeps the better of each pair. It needs no derivatives, so it can cope with XFOIL
results that have small jumps or are missing.
"""

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from .geometry import Airfoil
from .parsec import ParsecParameters, fit_parsec
from .xfoil import find_xfoil, run_xfoil_at_lift

# The trailing edge keeps its position and gap: they depend on how the wing is built.
FIXED = ("z_trailing_edge", "trailing_edge_gap")
FREE = tuple(f.name for f in fields(ParsecParameters) if f.name not in FIXED)

# Scores for shapes that are not valid. Any real drag coefficient is much lower.
HIGH_MOMENT = 0.5
NO_SOLUTION = 1.0
TOO_THIN = 2.0
IMPOSSIBLE = 3.0


@dataclass(frozen=True)
class OptimizationResult:
    """The three shapes to compare, and a record of the search.

    Compare ``best`` with ``fit`` to see what the search achieved, and with ``original`` to
    see the total change. The fit alone already changes the drag a little.
    """

    original: Airfoil
    fit: Airfoil
    best: Airfoil
    parameters: ParsecParameters  # of the best shape
    drag: float  # mean over the lifts, for the best shape, as seen during the search
    history: tuple[float, ...]  # best score after each generation; the first is the start
    evaluations: int  # shapes tried
    not_analyzed: int  # shapes rejected by their geometry, without running XFOIL
    not_converged: int  # shapes where XFOIL failed for at least one lift
    over_moment: int  # shapes rejected because of their pitching moment
    at_limit: tuple[str, ...]  # parameters that ended at the limit of their range


def optimize_drag(
    airfoil: Airfoil,
    lifts: float | Sequence[float],
    reynolds: float,
    *,
    moment_limit: float | None = None,
    margin: float = 0.3,
    generations: int = 40,
    population: int = 80,
    seed: int = 0,
    workers: int | None = None,
    timeout: float = 10.0,
    executable: str | Path | None = None,
) -> OptimizationResult:
    """Search for the shape with the least drag, averaged over one or more lift coefficients.

    With ``moment_limit``, the size of the moment coefficient cannot be higher at any lift.

    Each free PARSEC parameter can change by ``margin`` (0.3 is 30%) from the original fit.
    The maximum thickness cannot be lower than in the original airfoil.
    """
    if not 0 < margin < 1:
        raise ValueError("margin must be between 0 and 1")
    if generations < 1 or population < 5:
        raise ValueError("at least 1 generation and a population of 5 are needed")
    if moment_limit is not None and not moment_limit > 0:
        raise ValueError("moment_limit must be positive")
    targets = [float(lift) for lift in np.atleast_1d(lifts)]
    program = find_xfoil(executable)
    start = fit_parsec(airfoil).parameters
    min_thickness = airfoil.max_thickness()

    def build(values: np.ndarray) -> ParsecParameters:
        fixed = {name: getattr(start, name) for name in FIXED}
        return ParsecParameters(**fixed, **dict(zip(FREE, map(float, values), strict=True)))

    def score(values: np.ndarray) -> float:
        try:
            shape = build(values).to_airfoil()
        except (ValueError, np.linalg.LinAlgError):
            return IMPOSSIBLE
        if shape.surfaces_cross():
            return IMPOSSIBLE
        missing = min_thickness - shape.max_thickness()
        if missing > 0:
            return TOO_THIN + missing  # less bad when closer to the limit
        polar = run_xfoil_at_lift(shape, targets, reynolds, timeout=timeout, executable=program)
        if not polar.converged.all():
            # An average without the missing lifts would hide the points that fail.
            return NO_SOLUTION
        if moment_limit is not None:
            excess = np.abs(polar.cm).max() - moment_limit
            if excess > 0:
                return HIGH_MOMENT + excess
        return float(polar.cd.mean())

    center = np.array([getattr(start, name) for name in FREE])
    if np.any(center == 0):
        raise ValueError("a PARSEC parameter is zero, so its range would be empty")
    reach = margin * np.abs(center)
    lower, upper = center - reach, center + reach
    scores: list[float] = []
    history: list[float] = []

    with ThreadPoolExecutor(workers or max(1, (os.cpu_count() or 2) // 2)) as pool:

        def evaluate(function: Callable, shapes: Iterable) -> list[float]:
            batch = list(pool.map(function, shapes))
            scores.extend(batch)
            history.append(min(scores))
            return batch

        generator = np.random.default_rng(seed)
        group = generator.uniform(lower, upper, (population, center.size))
        group[0] = center
        found = differential_evolution(
            score,
            np.column_stack([lower, upper]),
            init=group,
            maxiter=generations,
            tol=0,  # always use every generation
            polish=False,  # the last step would need derivatives
            seed=generator,
            updating="deferred",
            workers=evaluate,
        )

    if found.fun >= HIGH_MOMENT:
        raise RuntimeError("the search found no valid shape")
    best = build(found.x)
    near = np.minimum(found.x - lower, upper - found.x) < 0.01 * (upper - lower)
    return OptimizationResult(
        original=airfoil,
        fit=start.to_airfoil(f"{airfoil.name} PARSEC fit"),
        best=best.to_airfoil(f"{airfoil.name} optimized"),
        parameters=best,
        drag=float(found.fun),
        history=tuple(history),
        evaluations=len(scores),
        not_analyzed=sum(value >= TOO_THIN for value in scores),
        not_converged=sum(value == NO_SOLUTION for value in scores),
        over_moment=sum(HIGH_MOMENT <= value < NO_SOLUTION for value in scores),
        at_limit=tuple(name for name, limit in zip(FREE, near, strict=True) if limit),
    )
