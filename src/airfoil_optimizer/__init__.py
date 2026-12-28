"""Airfoil shape optimization with PARSEC and XFOIL."""

from .geometry import Airfoil, cosine_spacing
from .naca import naca4
from .optimize import OptimizationResult, optimize_drag
from .parsec import ParsecFit, ParsecParameters, fit_parsec
from .xfoil import Polar, XfoilError, find_xfoil, run_xfoil, run_xfoil_at_lift

__all__ = [
    "Airfoil",
    "OptimizationResult",
    "ParsecFit",
    "ParsecParameters",
    "Polar",
    "XfoilError",
    "cosine_spacing",
    "find_xfoil",
    "fit_parsec",
    "naca4",
    "optimize_drag",
    "run_xfoil",
    "run_xfoil_at_lift",
]
