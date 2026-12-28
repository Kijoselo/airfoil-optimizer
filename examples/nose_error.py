"""Measure how much the PARSEC fit error changes the XFOIL results, and where it comes from.

Four shapes are compared with the original airfoil under the same conditions:
  fit    the complete PARSEC fit
  nose   PARSEC only at the nose, original shape behind it
  rest   original nose, PARSEC only behind it
  mesh   the original airfoil with more panels, to see how much XFOIL itself varies

Usage: python examples/nose_error.py   (needs XFOIL; see the README)
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from airfoil_optimizer import Airfoil, cosine_spacing, find_xfoil, fit_parsec, naca4, run_xfoil
from airfoil_optimizer.parsec import evaluate_surface

CODES = ("0012", "0015", "2412", "4415")
REYNOLDS = (1e6, 3e6)
ALPHAS = np.arange(-4.0, 13.0)
BLEND = (0.05, 0.15)  # the two shapes mix gradually here, to avoid a step


def nose_and_rest(code: str) -> tuple[Airfoil, Airfoil]:
    """Build the two mixed airfoils: PARSEC only at the nose, and PARSEC only behind it."""
    airfoil, fine = naca4(code), naca4(code, n_points=4001)
    upper, lower = fit_parsec(airfoil).parameters.coefficients()

    def behind(x):
        t = np.clip((x - BLEND[0]) / (BLEND[1] - BLEND[0]), 0, 1)
        return t * t * (3 - 2 * t)

    nose, rest = [], []
    grid = cosine_spacing(101)
    for a, x, y, x_fine, y_fine in (
        (upper, airfoil.x_upper, airfoil.y_upper, fine.x_upper, fine.y_upper),
        (lower, airfoil.x_lower, airfoil.y_lower, fine.x_lower, fine.y_lower),
    ):
        order = np.argsort(x_fine)
        original = np.interp(grid, x_fine[order], y_fine[order])
        w = behind(grid)
        nose += [grid, (1 - w) * evaluate_surface(a, grid) + w * original]
        w = behind(x)
        rest += [x, w * evaluate_surface(a, np.maximum(x, 0)) + (1 - w) * y]
    return Airfoil("nose", *nose), Airfoil("rest", *rest)


def main() -> None:
    find_xfoil()  # fail now, with a clear message, if XFOIL is missing
    jobs = {}
    for code in CODES:
        original = naca4(code)
        nose, rest = nose_and_rest(code)
        shapes = {
            "original": (original, 200),
            "fit": (fit_parsec(original).parameters.to_airfoil(), 200),
            "nose": (nose, 200),
            "rest": (rest, 200),
            "mesh": (original, 240),
        }
        for reynolds in REYNOLDS:
            for name, (shape, panels) in shapes.items():
                jobs[code, reynolds, name] = (shape, reynolds, panels)

    def run(job):
        shape, reynolds, panels = job
        return run_xfoil(shape, ALPHAS, reynolds, panels=panels)

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        results = dict(zip(jobs, pool.map(run, jobs.values()), strict=True))

    print("Change from the original airfoil, for angles from -4 to 12 degrees")
    print("airfoil  Reynolds  shape  angles  CL mean  CL max   CD mean  CD max  CD bias")
    for code in CODES:
        for reynolds in REYNOLDS:
            base = results[code, reynolds, "original"]
            for name in ("fit", "nose", "rest", "mesh"):
                other = results[code, reynolds, name]
                both = base.converged & other.converged
                label = f"{code}     {reynolds:.0e}     {name:5s}  {both.sum():2d}/{ALPHAS.size}"
                if not both.any():
                    print(f"{label}   no angles in common")
                    continue
                lift = np.abs(other.cl - base.cl)[both]
                drag = 100 * (other.cd / base.cd - 1)[both]
                size = np.abs(drag)
                print(
                    f"{label}   {lift.mean():.4f}   {lift.max():.4f}"
                    f"   {size.mean():5.2f}%  {size.max():5.2f}%  {drag.mean():+5.2f}%"
                )


if __name__ == "__main__":
    main()
