"""Optimize the NACA 2412 in two ways, then compare them in conditions the searches never saw.

  one point       least drag at a lift coefficient of 0.5
  several points  least mean drag at 0.2, 0.4, 0.6 and 0.8, with no more pitching moment
                  than the NACA 2412

Usage: python examples/optimize_2412.py [seed]   (needs XFOIL; see the README)
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from airfoil_optimizer import (
    Airfoil,
    OptimizationResult,
    naca4,
    optimize_drag,
    run_xfoil_at_lift,
)

ONE_POINT = [0.5]
SEVERAL_POINTS = [0.2, 0.4, 0.6, 0.8]
REYNOLDS = 1e6
DOCS = Path(__file__).parents[1] / "docs"
PLOT_LIFTS = np.round(np.arange(-0.2, 1.21, 0.05), 2)

# Unless a check says otherwise, it shows the mean drag at the four lifts.
CHECKS = {
    "Mean of the four lifts": {},
    "  with 160 panels": {"panels": 160},
    "  with 240 panels": {"panels": 240},
    "Lift 0.0": {"lifts": [0.0]},
    "Lift 0.2": {"lifts": [0.2]},
    "Lift 0.3 (not in the search)": {"lifts": [0.3]},
    "Lift 0.5 (not in the search)": {"lifts": [0.5]},
    "Lift 0.7 (not in the search)": {"lifts": [0.7]},
    "Lift 0.8": {"lifts": [0.8]},
    "Lift 1.0": {"lifts": [1.0]},
    "Reynolds 0.3 million": {"reynolds": 3e5},
    "Reynolds 0.5 million": {"reynolds": 5e5},
    "Reynolds 3 million": {"reynolds": 3e6},
    "Turbulent air (n_crit 5)": {"n_crit": 5},
    "Very turbulent (n_crit 3)": {"n_crit": 3},
}


def print_search(title: str, result: OptimizationResult) -> None:
    print(f"\n{title}: {result.evaluations} shapes tried")
    print(f"  rejected by their geometry: {result.not_analyzed}")
    print(f"  without an XFOIL solution:  {result.not_converged}")
    print(f"  with too much moment:       {result.over_moment}")
    print(f"  parameters at their limit:  {', '.join(result.at_limit) or 'none'}")
    for name, value in vars(result.parameters).items():
        print(f"    {name:22s} {value: .5f}")


def print_checks(shapes: dict[str, Airfoil]) -> None:
    def drag(job):
        shape, options = job
        conditions = {"lifts": SEVERAL_POINTS, "reynolds": REYNOLDS, **options}
        # A missing lift makes the mean NaN, so a failure is never hidden.
        return run_xfoil_at_lift(shape, **conditions).cd.mean()

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        jobs = [(shape, options) for options in CHECKS.values() for shape in shapes.values()]
        table = np.array(list(pool.map(drag, jobs))).reshape(-1, len(shapes))

    print("\nDrag coefficient x 10,000 ('nan' means that XFOIL failed), and change from NACA 2412")
    print(f"{'':30s}" + "".join(f"{name:>20s}" for name in shapes))
    for name, row in zip(CHECKS, table, strict=True):
        cells = [f"{1e4 * cd:9.1f} ({100 * (cd / row[0] - 1):+6.1f}%)" for cd in row]
        print(f"{name:30s}" + "".join(f"{cell:>20s}" for cell in cells))

    for name, shape in shapes.items():
        polar = run_xfoil_at_lift(shape, SEVERAL_POINTS, REYNOLDS)
        moments = " ".join(f"{value:.4f}" for value in polar.cm)
        print(f"{name:16s} thickness {shape.max_thickness():.4f}  moment at each lift {moments}")


def plot(shapes: dict[str, Airfoil]) -> Path:
    ink, muted, surface = "#191919", "#666666", "#ffffff"
    colors = ("#257de0", "#f47230", "#00b894")
    plt.rcParams.update(
        {"text.color": ink, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted}
    )
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 7), layout="constrained", height_ratios=[1, 2.2], facecolor=surface
    )
    markers = ("o", "s", "D")
    for (name, shape), color, marker in zip(shapes.items(), colors, markers, strict=True):
        style = {"color": color, "linewidth": 2, "marker": marker, "markersize": 4.5}
        path = shape.coordinates()
        top.plot(*path.T, **{**style, "markevery": 12}, label=name)
        polar = run_xfoil_at_lift(shape, PLOT_LIFTS, REYNOLDS)
        # A missing point leaves a gap in the line, so it is not hidden.
        bottom.plot(PLOT_LIFTS, 1e4 * polar.cd, **style)
    top.set_aspect("equal")
    top.set_xlabel("x / chord")
    top.set_ylabel("y / chord")
    top.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)

    low, high = min(SEVERAL_POINTS), max(SEVERAL_POINTS)
    bottom.axvspan(low, high, color="#efefef", linewidth=0)
    bottom.annotate(
        "Range used for several points", (low, 0.95), xycoords=("data", "axes fraction"),
        xytext=(6, 0), textcoords="offset points", color=muted,
    )  # fmt: skip
    bottom.set_ylim(bottom=0)
    bottom.set_xlabel("Lift coefficient")
    bottom.set_ylabel("Drag coefficient x 10,000")
    bottom.grid(axis="y", color="#d9d9d9", linewidth=0.8)
    bottom.set_axisbelow(True)
    for axis in (top, bottom):
        axis.set_facecolor(surface)
        axis.spines[["top", "right"]].set_visible(False)
    output = DOCS / "optimized_2412.png"
    fig.savefig(output, dpi=130)
    return output


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    airfoil = naca4("2412")
    reference = run_xfoil_at_lift(airfoil, SEVERAL_POINTS, REYNOLDS)
    moment_limit = float(np.abs(reference.cm).max())
    print(f"Moment limit: {moment_limit:.4f}, the highest of the NACA 2412 at the four lifts")

    print("Searching twice; this takes several minutes...", flush=True)
    one = optimize_drag(airfoil, ONE_POINT, REYNOLDS, seed=seed)
    print_search("One point", one)
    several = optimize_drag(airfoil, SEVERAL_POINTS, REYNOLDS, moment_limit=moment_limit, seed=seed)
    print_search("Several points", several)

    names = ("NACA 2412", "One point", "Several points")
    shapes = dict(zip(names, (airfoil, one.best, several.best), strict=True))
    print_checks({"NACA 2412": airfoil, "PARSEC fit": one.fit, **shapes})
    one.best.save_dat(DOCS / "optimized_2412_one_point.dat")
    several.best.save_dat(DOCS / "optimized_2412_several_points.dat")
    print(f"\nSaved {plot(shapes)}")


if __name__ == "__main__":
    main()
