"""Run XFOIL and read its results.

XFOIL ends with exit code 0 even when it fails, so the exit code says nothing. What counts
is the results table: XFOIL adds one row for each angle that converges and skips the others.
"""

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Airfoil

COLUMNS = ("cl", "cd", "cdp", "cm", "transition_upper", "transition_lower")
RETRY_STEP = 0.5  # degrees
RETRY_LIMIT = 20.0  # degrees; beyond this, airfoils are stalled and a retry only takes time


class XfoilError(RuntimeError):
    """XFOIL could not be found, or it stopped before starting the analysis."""


@dataclass(frozen=True)
class Polar:
    """Aerodynamic results, with one value per requested angle or lift coefficient.

    Points without a valid solution contain NaN. They are never filled in or removed.
    """

    alpha: np.ndarray  # degrees
    cl: np.ndarray
    cd: np.ndarray
    cdp: np.ndarray  # pressure drag, included in cd
    cm: np.ndarray
    transition_upper: np.ndarray  # x / chord
    transition_lower: np.ndarray
    timed_out: bool  # True if XFOIL had to be stopped at least once

    @property
    def converged(self) -> np.ndarray:
        """Return True for each point that has a valid solution."""
        return np.isfinite(self.cl)


def find_xfoil(executable: str | Path | None = None) -> Path:
    """Find XFOIL: first the argument, then the XFOIL_PATH variable, then the system PATH."""
    chosen = executable or os.environ.get("XFOIL_PATH")
    if chosen:
        path = Path(chosen).resolve()
        if not path.is_file():
            raise XfoilError(f"XFOIL was not found at {path}")
        return path
    found = shutil.which("xfoil")
    if found is None:
        raise XfoilError("XFOIL was not found; set XFOIL_PATH to the location of the program")
    return Path(found).resolve()


def run_xfoil(
    airfoil: Airfoil,
    alphas: Sequence[float],
    reynolds: float,
    *,
    mach: float = 0.0,
    n_crit: float = 9.0,
    panels: int = 200,
    max_iterations: int = 100,
    timeout: float = 30.0,
    executable: str | Path | None = None,
) -> Polar:
    """Analyze an airfoil with viscous flow at several angles of attack, in degrees.

    The timeout, in seconds, applies to each XFOIL process; there are at most four.
    """
    angles = np.round(np.asarray(alphas, dtype=float), 3)  # XFOIL writes three decimals
    if angles.ndim != 1 or angles.size == 0 or not np.all(np.isfinite(angles)):
        raise ValueError("alphas must be a non-empty list of finite angles")
    _check_inputs(airfoil, reynolds, mach)
    program = find_xfoil(executable)

    def run(branch: list[float]) -> tuple[dict[float, tuple[float, ...]], bool]:
        commands = [f"ALFA {alpha:.3f}" for alpha in branch]
        script = _script(commands, reynolds, mach, n_crit, panels, max_iterations)
        return _run_once(program, airfoil, script, timeout)

    # Each solution is the starting point of the next one. Going from small to large angles
    # helps, so positive and negative angles run separately.
    unique = sorted({float(angle) for angle in angles}, key=abs)
    rows: dict[float, tuple[float, ...]] = {}
    timed_out = False
    for branch in ([a for a in unique if a >= 0], [a for a in unique if a < 0]):
        if not branch:
            continue
        found, stopped = run(branch)
        within_limit = [angle for angle in branch if abs(angle) <= RETRY_LIMIT]
        if not stopped and any(angle not in found for angle in within_limit):
            # Try again with smaller steps, but keep every solution already found.
            retry, stopped = run(_smaller_steps(within_limit))
            found = retry | found
        rows.update(found)
        timed_out |= stopped

    missing = (np.nan,) * len(COLUMNS)
    table = np.array([rows.get(float(angle), missing) for angle in angles])
    return Polar(angles, *table.T, timed_out=timed_out)


def run_xfoil_at_lift(
    airfoil: Airfoil,
    lifts: Sequence[float],
    reynolds: float,
    *,
    mach: float = 0.0,
    n_crit: float = 9.0,
    panels: int = 200,
    max_iterations: int = 100,
    timeout: float = 30.0,
    executable: str | Path | None = None,
) -> Polar:
    """Analyze an airfoil at several lift coefficients. XFOIL finds the angle for each one.

    The timeout, in seconds, applies to each XFOIL process; there is one for all
    the lifts, plus one for each lift that fails.
    """
    targets = np.asarray(lifts, dtype=float)
    if targets.ndim != 1 or targets.size == 0 or not np.all(np.isfinite(targets)):
        raise ValueError("lifts must be a non-empty list of finite numbers")
    _check_inputs(airfoil, reynolds, mach)
    program = find_xfoil(executable)

    def run(commands: list[str], wanted: Sequence[float]) -> bool:
        """Run XFOIL, store the wanted lifts that it finds and return if it was stopped."""
        script = _script(commands, reynolds, mach, n_crit, panels, max_iterations)
        rows, stopped = _run_once(program, airfoil, script, timeout)
        for lift in wanted:
            # The table also has the starting angle, so look for the row with this lift.
            match = [(alpha, *row) for alpha, row in rows.items() if abs(row[0] - lift) < 0.001]
            if match:
                found[lift] = match[-1]
        return stopped

    # Many failures depend on the starting point, so try two. First, all the lifts in order,
    # from an angle near the first one. Then each missing lift alone, without a previous angle.
    unique = sorted({float(lift) for lift in targets}, key=abs)
    found: dict[float, tuple[float, ...]] = {}
    commands = [f"ALFA {4 * unique[0]:.3f}", *(f"CL {lift:.5f}" for lift in unique)]
    timed_out = run(commands, unique)
    for lift in unique:
        if lift not in found and not timed_out:
            timed_out = run([f"CL {lift:.5f}"], [lift])
    missing = (np.nan,) * (1 + len(COLUMNS))
    points = [found.get(float(lift), missing) for lift in targets]
    return Polar(*np.array(points).T, timed_out=timed_out)


def _check_inputs(airfoil: Airfoil, reynolds: float, mach: float) -> None:
    if not (np.isfinite(reynolds) and reynolds > 0):
        raise ValueError("reynolds must be positive")
    if not 0 <= mach < 1:
        raise ValueError("mach must be at least 0 and less than 1")
    if airfoil.surfaces_cross():
        # XFOIL can run forever with these shapes.
        raise ValueError("the airfoil surfaces cross")


def _smaller_steps(branch: list[float]) -> list[float]:
    """Add angles from zero to the largest one, in steps of RETRY_STEP."""
    last = branch[-1]
    extra = np.arange(0.0, abs(last), RETRY_STEP) * np.sign(last)
    return sorted({*branch, *(float(angle) for angle in extra)}, key=abs)


def _script(
    commands: list[str], reynolds: float, mach: float, n_crit: float, panels: int, iterations: int
) -> str:
    """Return the text that a person would type in XFOIL. Empty lines leave a menu."""
    lines = ["PLOP", "G F", ""]  # no graphics window
    lines += ["LOAD airfoil.dat", "PPAR", f"N {panels}", "", ""]
    lines += ["OPER", "VPAR", f"N {n_crit}", "", f"VISC {reynolds}", f"MACH {mach}"]
    lines += [f"ITER {iterations}", "PACC", "polar.txt", ""]
    lines += commands
    lines += ["PACC", "", "QUIT", ""]
    return "\n".join(lines)


def _run_once(
    program: Path, airfoil: Airfoil, script: str, timeout: float
) -> tuple[dict[float, tuple[float, ...]], bool]:
    """Run XFOIL in its own temporary folder. Return the rows found and if it was stopped."""
    with tempfile.TemporaryDirectory(prefix="xfoil_") as folder:
        # A fixed name: XFOIL would read a name that starts with numbers as a coordinate.
        path = airfoil.coordinates()
        text = "\n".join(["airfoil", *(f"{x:.7f} {y:.7f}" for x, y in path)]) + "\n"
        Path(folder, "airfoil.dat").write_text(text, encoding="ascii")
        stopped = False
        try:
            subprocess.run(
                [str(program)],
                input=script,
                text=True,
                cwd=folder,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            stopped = True
        except OSError as error:
            raise XfoilError(f"XFOIL could not start: {error}") from error
        polar = Path(folder, "polar.txt")
        if polar.exists():
            # XFOIL writes each row as soon as it is ready, so a stopped run keeps its rows.
            return _read_polar(polar.read_text(encoding="ascii", errors="replace")), stopped
        if stopped:
            return {}, True
        raise XfoilError("XFOIL ended without starting the analysis; check the airfoil shape")


def _read_polar(text: str) -> dict[float, tuple[float, ...]]:
    """Return the valid rows of an XFOIL results table, by angle."""
    rows = {}
    _, _, body = text.partition("------")
    for line in body.splitlines()[1:]:
        try:
            alpha, *values = (float(value) for value in line.split())
        except ValueError:
            continue  # empty line, or a number too long for its column (*****)
        # A converged solution can still be meaningless: drag must be positive.
        if len(values) == len(COLUMNS) and np.all(np.isfinite(values)) and values[1] > 0:
            rows[alpha] = tuple(values)
    return rows
