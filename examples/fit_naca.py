"""Fit PARSEC to a NACA airfoil and plot both shapes.

Usage: python examples/fit_naca.py 2412
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from airfoil_optimizer import fit_parsec, naca4
from airfoil_optimizer.parsec import evaluate_surface


def main() -> None:
    code = sys.argv[1] if len(sys.argv) > 1 else "2412"
    airfoil = naca4(code)
    fit = fit_parsec(airfoil)
    rebuilt = fit.parameters.to_airfoil()

    print(f"{airfoil.name}: RMS error {fit.rms_error:.2e}, maximum error {fit.max_error:.2e}")
    for name, value in vars(fit.parameters).items():
        print(f"  {name:22s} {value: .5f}")

    fig, (shape, error) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
    path, fitted = airfoil.coordinates(), rebuilt.coordinates()
    shape.plot(path[:, 0], path[:, 1], color="0.7", linewidth=5, label=airfoil.name)
    shape.plot(fitted[:, 0], fitted[:, 1], color="tab:blue", linewidth=1.5, label="PARSEC fit")
    shape.set_aspect("equal")
    shape.set_ylabel("y / chord")
    shape.legend(loc="upper right")

    surfaces = [
        ("Upper surface", airfoil.x_upper, airfoil.y_upper),
        ("Lower surface", airfoil.x_lower, airfoil.y_lower),
    ]
    for (label, x, y), a in zip(surfaces, fit.parameters.coefficients(), strict=True):
        inside = x >= 0
        error.plot(x[inside], 1e4 * (evaluate_surface(a, x[inside]) - y[inside]), label=label)
    error.axhline(0, color="0.6", linewidth=0.8)
    error.set_xlabel("x / chord")
    error.set_ylabel("Fit error (chord / 10,000)")
    error.legend()

    output = Path(__file__).parents[1] / "docs" / f"parsec_fit_{code}.png"
    fig.savefig(output, dpi=130)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
