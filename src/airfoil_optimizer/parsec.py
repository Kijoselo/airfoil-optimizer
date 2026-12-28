"""PARSEC: describe an airfoil with 12 parameters that have a geometric meaning.

The classic method has 11 parameters because both surfaces share one leading edge radius.
Here each surface has its own, which fits cambered airfoils much better.

Each surface is a sum of six terms, z(x) = a1 x^0.5 + a2 x^1.5 + ... + a6 x^5.5.
The parameters set six conditions per surface, which give the six coefficients.
"""

from dataclasses import dataclass

import numpy as np

from .geometry import Airfoil, cosine_spacing

EXPONENTS = np.arange(6) + 0.5


@dataclass(frozen=True)
class ParsecParameters:
    """The 12 PARSEC parameters. Lengths are fractions of the chord; angles are in radians.

    A crest is the highest point of the upper surface or the lowest of the lower surface.
    """

    radius_upper: float  # leading edge radius of the upper surface
    x_upper: float  # position of the upper crest
    z_upper: float  # height of the upper crest
    curvature_upper: float  # second derivative at the upper crest (negative)
    radius_lower: float
    x_lower: float
    z_lower: float
    curvature_lower: float  # usually positive
    z_trailing_edge: float  # height of the middle of the trailing edge
    trailing_edge_gap: float
    trailing_edge_angle: float  # mean slope angle; negative points down
    wedge_angle: float  # angle between both surfaces at the trailing edge

    def coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the polynomial coefficients of the upper and lower surfaces."""
        if self.radius_upper <= 0 or self.radius_lower <= 0:
            raise ValueError("leading edge radii must be positive")
        if not (0 < self.x_upper < 1 and 0 < self.x_lower < 1):
            raise ValueError("crest positions must be between 0 and 1")
        half_gap, half_wedge = self.trailing_edge_gap / 2, self.wedge_angle / 2
        upper = _solve_surface(
            np.sqrt(2 * self.radius_upper),
            self.x_upper,
            self.z_upper,
            self.curvature_upper,
            self.z_trailing_edge + half_gap,
            np.tan(self.trailing_edge_angle - half_wedge),
        )
        lower = _solve_surface(
            -np.sqrt(2 * self.radius_lower),
            self.x_lower,
            self.z_lower,
            self.curvature_lower,
            self.z_trailing_edge - half_gap,
            np.tan(self.trailing_edge_angle + half_wedge),
        )
        return upper, lower

    def to_airfoil(self, name: str = "PARSEC", n_points: int = 101) -> Airfoil:
        """Build the airfoil described by these parameters."""
        x = cosine_spacing(n_points)
        upper, lower = self.coefficients()
        return Airfoil(name, x, evaluate_surface(upper, x), x.copy(), evaluate_surface(lower, x))


@dataclass(frozen=True)
class ParsecFit:
    """Result of a fit. Errors are vertical distances, as fractions of the chord."""

    parameters: ParsecParameters
    rms_error: float
    max_error: float


def evaluate_surface(coefficients: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return the height of a surface at the positions x."""
    return np.power.outer(np.asarray(x, dtype=float), EXPONENTS) @ coefficients


def _solve_surface(
    first: float, x_crest: float, z_crest: float, curvature: float, z_end: float, slope_end: float
) -> np.ndarray:
    """Find the six coefficients. The nose radius fixes the first; five equations give the rest."""
    p = EXPONENTS
    matrix = np.array(
        [
            x_crest**p,  # height at the crest
            p * x_crest ** (p - 1),  # slope at the crest, which is zero
            p * (p - 1) * x_crest ** (p - 2),  # curvature at the crest
            np.ones(6),  # height at the trailing edge
            p,  # slope at the trailing edge
        ]
    )
    target = np.array([z_crest, 0.0, curvature, z_end, slope_end])
    rest = np.linalg.solve(matrix[:, 1:], target - matrix[:, 0] * first)
    return np.concatenate([[first], rest])


def fit_parsec(airfoil: Airfoil) -> ParsecFit:
    """Find the PARSEC parameters that best match an airfoil, by least squares.

    Twelve parameters and twelve coefficients describe the same shapes. The best
    coefficients come from a linear fit, and the parameters are then read from the curves.
    """
    # The PARSEC equation has no values for x < 0, where a cambered nose can have points.
    use_up, use_low = airfoil.x_upper >= 0, airfoil.x_lower >= 0
    x_up, y_up = airfoil.x_upper[use_up], airfoil.y_upper[use_up]
    x_low, y_low = airfoil.x_lower[use_low], airfoil.y_lower[use_low]

    upper, lower = _fit_surface(x_up, y_up), _fit_surface(x_low, y_low)
    if upper[0] <= 0 or lower[0] >= 0:
        raise ValueError("PARSEC cannot describe the leading edge of this airfoil")
    x_crest_up, x_crest_low = _find_crest(upper, 1), _find_crest(lower, -1)
    angle_up, angle_low = np.arctan(EXPONENTS @ upper), np.arctan(EXPONENTS @ lower)
    values = {
        "radius_upper": upper[0] ** 2 / 2,
        "x_upper": x_crest_up,
        "z_upper": evaluate_surface(upper, x_crest_up),
        "curvature_upper": _curvature(upper, x_crest_up),
        "radius_lower": lower[0] ** 2 / 2,
        "x_lower": x_crest_low,
        "z_lower": evaluate_surface(lower, x_crest_low),
        "curvature_lower": _curvature(lower, x_crest_low),
        "z_trailing_edge": (upper.sum() + lower.sum()) / 2,
        "trailing_edge_gap": upper.sum() - lower.sum(),
        "trailing_edge_angle": (angle_up + angle_low) / 2,
        "wedge_angle": angle_low - angle_up,
    }
    parameters = ParsecParameters(**{name: float(value) for name, value in values.items()})

    # Measure the error on the shape rebuilt from the parameters, not on the linear fit.
    upper, lower = parameters.coefficients()
    errors = np.concatenate(
        [evaluate_surface(upper, x_up) - y_up, evaluate_surface(lower, x_low) - y_low]
    )
    return ParsecFit(
        parameters=parameters,
        rms_error=float(np.sqrt(np.mean(errors**2))),
        max_error=float(np.max(np.abs(errors))),
    )


def _fit_surface(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the six coefficients that best match the points of one surface."""
    return np.linalg.lstsq(np.power.outer(x, EXPONENTS), y, rcond=None)[0]


def _find_crest(coefficients: np.ndarray, side: int) -> float:
    """Return where the surface is farthest out: side is 1 for upper and -1 for lower."""
    # The slope is x^-0.5 times a fifth-degree polynomial, so its zeros are easy to find.
    roots = np.roots((EXPONENTS * coefficients)[::-1])
    flat = roots.real[(np.abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < 1)]
    flat = flat[side * _curvature(coefficients, flat) < 0]
    if flat.size == 0:
        raise ValueError("a surface has no crest, so PARSEC cannot describe this airfoil")
    return float(flat[np.argmax(side * evaluate_surface(coefficients, flat))])


def _curvature(coefficients: np.ndarray, x: np.ndarray | float) -> np.ndarray:
    """Return the second derivative of a surface at the positions x."""
    p = EXPONENTS
    return np.power.outer(np.asarray(x, dtype=float), p - 2) @ (p * (p - 1) * coefficients)
