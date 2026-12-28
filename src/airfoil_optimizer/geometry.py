"""Airfoil geometry shared by every parameterization.

Coordinates are divided by the chord, so x goes from 0 (leading edge) to 1 (trailing edge).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def cosine_spacing(n_points: int) -> np.ndarray:
    """Return points from 0 to 1, closer together near both ends.

    The leading edge is strongly curved, so it needs more points than the middle.
    """
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_points)))


@dataclass(frozen=True)
class Airfoil:
    """An airfoil stored as two surfaces, each ordered from leading to trailing edge."""

    name: str
    x_upper: np.ndarray
    y_upper: np.ndarray
    x_lower: np.ndarray
    y_lower: np.ndarray

    def __post_init__(self) -> None:
        for x, y in ((self.x_upper, self.y_upper), (self.x_lower, self.y_lower)):
            if np.ndim(x) != 1 or np.shape(x) != np.shape(y):
                raise ValueError("each surface needs x and y arrays of the same length")
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
                raise ValueError("coordinates must be finite")

    def coordinates(self) -> np.ndarray:
        """Return one closed path: trailing edge, upper surface, leading edge, lower surface.

        This is the order that XFOIL expects. The leading edge point appears only once.
        """
        upper = np.column_stack([self.x_upper, self.y_upper])[::-1]
        lower = np.column_stack([self.x_lower, self.y_lower])[1:]
        return np.vstack([upper, lower])

    def thickness(self, x: np.ndarray) -> np.ndarray:
        """Return the vertical distance between both surfaces at the positions x."""
        # A cambered nose can go slightly past x = 0, so sort before interpolating.
        up, low = np.argsort(self.x_upper), np.argsort(self.x_lower)
        y_upper = np.interp(x, self.x_upper[up], self.y_upper[up])
        y_lower = np.interp(x, self.x_lower[low], self.y_lower[low])
        return y_upper - y_lower

    def max_thickness(self) -> float:
        """Return the largest vertical thickness, as a fraction of the chord."""
        return float(self.thickness(np.linspace(0.0, 1.0, 2001)).max())

    def surfaces_cross(self) -> bool:
        """Return True if the surfaces touch or cross between the two edges."""
        return bool(np.any(self.thickness(np.linspace(0.001, 0.999, 999)) <= 0.0))

    def save_dat(self, path: str | Path) -> None:
        """Write a coordinate file that XFOIL can load."""
        lines = [self.name, *(f"{x:.6f} {y:.6f}" for x, y in self.coordinates())]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
