"""NACA 4-digit airfoils, generated from their published equations."""

import numpy as np

from .geometry import Airfoil, cosine_spacing


def naca4(code: str, n_points: int = 101, closed_trailing_edge: bool = False) -> Airfoil:
    """Generate a NACA 4-digit airfoil, for example ``naca4("2412")``.

    The digits give the maximum camber (2%), its position (40% of the chord) and the
    maximum thickness (12%). The original equation leaves a small gap at the trailing
    edge; ``closed_trailing_edge`` changes its last coefficient to remove it.
    """
    if len(code) != 4 or not (code.isascii() and code.isdigit()):
        raise ValueError(f"expected four digits, got {code!r}")
    camber = int(code[0]) / 100
    position = int(code[1]) / 10
    thickness = int(code[2:]) / 100
    if thickness == 0:
        raise ValueError("thickness cannot be zero")
    if (camber == 0) != (position == 0):
        raise ValueError("camber and its position must both be zero or both be non-zero")

    x = cosine_spacing(n_points)
    last = -0.1036 if closed_trailing_edge else -0.1015
    half_thickness = (
        5
        * thickness
        * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 + last * x**4)
    )

    camber_line = np.zeros_like(x)
    slope = np.zeros_like(x)
    if camber > 0:
        front = x < position
        # Two parabolas that meet at the point of maximum camber.
        scale = np.where(front, camber / position**2, camber / (1 - position) ** 2)
        start = np.where(front, 0.0, 1 - 2 * position)
        camber_line = scale * (start + 2 * position * x - x**2)
        slope = 2 * scale * (position - x)

    # Thickness is added perpendicular to the camber line, not vertically.
    angle = np.arctan(slope)
    return Airfoil(
        name=f"NACA {code}",
        x_upper=x - half_thickness * np.sin(angle),
        y_upper=camber_line + half_thickness * np.cos(angle),
        x_lower=x + half_thickness * np.sin(angle),
        y_lower=camber_line - half_thickness * np.cos(angle),
    )
